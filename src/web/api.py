"""Backend FastAPI local (solo 127.0.0.1) para revisar, corregir y aprobar videos."""

from __future__ import annotations

import importlib
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.analytics import build_experiments_summary
from src.db import get_job, init_db, list_jobs
from src.models import (
    AudioManifest,
    Chapter,
    MetadataDocument,
    ScriptDocument,
    VideoManifest,
    load_json_model,
    save_json_model,
)
from src.utils import get_logger
from src.youtube_uploader import upload_video

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

SCRIPT_FILENAME = "02_script.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
MASTER_AUDIO_FILENAME = "03_master.wav"
FINAL_VIDEO_FILENAME = "05_final.mp4"
VIDEO_MANIFEST_FILENAME = "05_video_manifest.json"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_PNG_FILENAME = "06_thumbnail.png"
THUMBNAIL_JPG_FILENAME = "06_thumbnail.jpg"
ERROR_LOG_FILENAME = "error.log"

ALLOWED_RERUN_STAGES = ("audio", "video", "package")
JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class MetadataPatchRequest(BaseModel):
    """Payload para editar título seleccionado, texto de título, descripción o capítulos."""

    model_config = ConfigDict(extra="forbid")

    selected_title_index: int | None = Field(default=None, ge=0, le=4)
    selected_title: str | None = Field(default=None, min_length=1)
    title_options: list[str] | None = Field(default=None, min_length=5, max_length=5)
    description: str | None = Field(default=None, min_length=1)
    chapters: list[Chapter] | None = None


class UploadTriggerRequest(BaseModel):
    """Payload opcional para disparar la subida a borradores (`private`) de YouTube."""

    model_config = ConfigDict(extra="forbid")

    title_index: int | None = Field(default=None, ge=0, le=4)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_job_id(job_id: str) -> str:
    if not JOB_ID_PATTERN.match(job_id) or ".." in job_id:
        raise HTTPException(status_code=400, detail="Identificador de job inválido.")
    return job_id


def _try_load_model(model_cls: type[Any], path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return load_json_model(model_cls, path)
    except (ValidationError, OSError):
        return None


def _resolve_thumbnail_file(run_dir: Path, metadata: MetadataDocument | None) -> Path | None:
    candidates: list[Path] = []
    if metadata is not None and metadata.thumbnail_path:
        raw = Path(metadata.thumbnail_path)
        candidates.append(raw if raw.is_absolute() else raw)
        candidates.append(run_dir / raw.name)
    candidates.append(run_dir / THUMBNAIL_PNG_FILENAME)
    candidates.append(run_dir / THUMBNAIL_JPG_FILENAME)

    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _compute_stage_statuses(
    job_row: dict[str, Any],
    *,
    has_script: bool,
    has_audio: bool,
    has_video: bool,
    has_packaging: bool,
    has_uploaded: bool,
    active_task: dict[str, Any] | None,
) -> dict[str, str]:
    """Devuelve el estado (`done`, `running`, `failed`, `pending`) para cada etapa."""
    job_status = str(job_row.get("status") or "pending")
    current_stage = str(job_row.get("current_stage") or "")

    stages = {
        "script": "done" if has_script else "pending",
        "audio": "done" if has_audio else "pending",
        "video": "done" if has_video else "pending",
        "packaging": "done" if has_packaging else "pending",
        "uploaded": "done" if has_uploaded else "pending",
    }

    stage_map = {
        "01_script": "script",
        "02_audio": "audio",
        "03_video": "video",
        "04_package": "packaging",
        "05_upload": "uploaded",
        "audio": "audio",
        "video": "video",
        "package": "packaging",
        "upload": "uploaded",
    }

    if active_task and active_task.get("status") == "running":
        mapped = stage_map.get(str(active_task.get("action") or ""))
        if mapped:
            stages[mapped] = "running"
    elif job_status == "running":
        mapped = stage_map.get(current_stage)
        if mapped:
            stages[mapped] = "running"
    elif job_status == "failed":
        mapped = stage_map.get(current_stage)
        if mapped and stages[mapped] != "done":
            stages[mapped] = "failed"

    return stages


class BackgroundTaskRegistry:
    """Registro en memoria (thread-safe) de tareas en background por `job_id`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks_by_job: dict[str, dict[str, Any]] = {}

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks_by_job.get(job_id)
            return dict(task) if task is not None else None

    def start(self, job_id: str, action: str, target_fn: Any) -> dict[str, Any]:
        with self._lock:
            existing = self._tasks_by_job.get(job_id)
            if existing is not None and existing.get("status") == "running":
                raise HTTPException(
                    status_code=409,
                    detail=f"Ya hay una tarea en ejecución para el job `{job_id}` ({existing['action']}).",
                )
            task = {
                "task_id": uuid.uuid4().hex[:12],
                "job_id": job_id,
                "action": action,
                "status": "running",
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "error": None,
            }
            self._tasks_by_job[job_id] = task
            snapshot = dict(task)

        def _runner() -> None:
            logger = get_logger(__name__)
            try:
                target_fn()
            except Exception as exc:
                logger.exception("Error en tarea background %s para job=%s", action, job_id)
                with self._lock:
                    self._tasks_by_job[job_id]["status"] = "failed"
                    self._tasks_by_job[job_id]["finished_at"] = _utc_now_iso()
                    self._tasks_by_job[job_id]["error"] = str(exc)
            else:
                with self._lock:
                    self._tasks_by_job[job_id]["status"] = "completed"
                    self._tasks_by_job[job_id]["finished_at"] = _utc_now_iso()
                    self._tasks_by_job[job_id]["error"] = None

        thread = threading.Thread(target=_runner, name=f"ui-{action}-{job_id}", daemon=True)
        thread.start()
        return snapshot


def create_app(
    *,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    db_path: str | Path | None = None,
    web_dist_dir: str | Path = Path("web/dist"),
) -> FastAPI:
    """Construye la aplicación FastAPI local para revisión y aprobación de videos."""
    init_db(db_path)

    runs_root = Path(runs_dir)
    channels_root = Path(channels_dir)
    dist_root = Path(web_dist_dir)
    tasks = BackgroundTaskRegistry()

    api = FastAPI(
        title="yt-story-lab Studio UI",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    # Permite desarrollo local con Vite dev server (`127.0.0.1:5173` / `localhost:5173`)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_job_or_404(job_id: str) -> dict[str, Any]:
        safe_id = _validate_job_id(job_id)
        job_row = get_job(safe_id, db_path=db_path)
        if job_row is None:
            raise HTTPException(status_code=404, detail=f"Job no encontrado: {safe_id}")
        return job_row

    def _build_job_list_item(job_row: dict[str, Any]) -> dict[str, Any]:
        job_id = str(job_row["job_id"])
        run_dir = runs_root / job_id

        script = _try_load_model(ScriptDocument, run_dir / SCRIPT_FILENAME)
        audio_manifest = _try_load_model(AudioManifest, run_dir / AUDIO_MANIFEST_FILENAME)
        video_manifest = _try_load_model(VideoManifest, run_dir / VIDEO_MANIFEST_FILENAME)
        metadata = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME)
        thumb_file = _resolve_thumbnail_file(run_dir, metadata)
        video_file = run_dir / FINAL_VIDEO_FILENAME

        duration_sec: float | None = None
        if video_manifest is not None:
            duration_sec = float(video_manifest.duration_sec)
        elif audio_manifest is not None:
            duration_sec = float(audio_manifest.duration_sec)

        title: str | None = None
        if metadata is not None and metadata.title_options:
            title = metadata.title_options[metadata.selected_title_index]
        elif script is not None:
            title = script.title

        youtube_video_id = metadata.youtube_video_id if metadata is not None else None
        active_task = tasks.get(job_id)

        stages = _compute_stage_statuses(
            job_row,
            has_script=script is not None,
            has_audio=audio_manifest is not None,
            has_video=video_manifest is not None and video_file.is_file(),
            has_packaging=metadata is not None and thumb_file is not None,
            has_uploaded=bool(youtube_video_id),
            active_task=active_task,
        )

        return {
            "job_id": job_id,
            "channel_id": job_row["channel_id"],
            "title": title,
            "status": job_row["status"],
            "current_stage": job_row["current_stage"],
            "test_mode": bool(job_row["test_mode"]),
            "duration_sec": duration_sec,
            "estimated_cost_usd": float(job_row.get("estimated_cost_usd") or 0.0),
            "created_at": job_row["created_at"],
            "updated_at": job_row["updated_at"],
            "error_message": job_row.get("error_message"),
            "youtube_video_id": youtube_video_id,
            "thumbnail_url": f"/api/jobs/{job_id}/media/thumbnail" if thumb_file is not None else None,
            "stages": stages,
            "active_task": active_task,
        }

    @api.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/api/experiments")
    def get_experiments() -> dict[str, Any]:
        return build_experiments_summary(
            runs_dir=runs_root,
            channels_dir=channels_root,
            db_path=db_path,
        )

    @api.get("/api/jobs")
    def get_jobs() -> dict[str, Any]:
        rows = list_jobs(db_path=db_path)
        items = [_build_job_list_item(row) for row in rows]
        return {"jobs": items}

    @api.get("/api/jobs/{job_id}")
    def get_job_detail(job_id: str) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        script = _try_load_model(ScriptDocument, run_dir / SCRIPT_FILENAME)
        audio_manifest = _try_load_model(AudioManifest, run_dir / AUDIO_MANIFEST_FILENAME)
        video_manifest = _try_load_model(VideoManifest, run_dir / VIDEO_MANIFEST_FILENAME)
        metadata = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME)

        video_file = run_dir / FINAL_VIDEO_FILENAME
        audio_file = run_dir / MASTER_AUDIO_FILENAME
        thumb_file = _resolve_thumbnail_file(run_dir, metadata)
        error_log_file = run_dir / ERROR_LOG_FILENAME
        error_log = error_log_file.read_text(encoding="utf-8") if error_log_file.is_file() else None

        summary = _build_job_list_item(job_row)
        return {
            "job": summary,
            "script": script.model_dump(mode="json") if script is not None else None,
            "audio_manifest": audio_manifest.model_dump(mode="json") if audio_manifest is not None else None,
            "video_manifest": video_manifest.model_dump(mode="json") if video_manifest is not None else None,
            "metadata": metadata.model_dump(mode="json") if metadata is not None else None,
            "error_log": error_log,
            "media": {
                "video_url": f"/api/jobs/{safe_id}/media/video" if video_file.is_file() else None,
                "audio_url": f"/api/jobs/{safe_id}/media/audio" if audio_file.is_file() else None,
                "thumbnail_url": f"/api/jobs/{safe_id}/media/thumbnail" if thumb_file is not None else None,
            },
            "active_task": tasks.get(safe_id),
        }

    @api.get("/api/jobs/{job_id}/task")
    def get_job_task(job_id: str) -> dict[str, Any]:
        _get_job_or_404(job_id)
        return {"task": tasks.get(job_id)}

    @api.get("/api/jobs/{job_id}/media/video")
    def stream_video(job_id: str) -> FileResponse:
        _get_job_or_404(job_id)
        video_path = runs_root / job_id / FINAL_VIDEO_FILENAME
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="Archivo de video `05_final.mp4` no encontrado.")
        return FileResponse(path=video_path, media_type="video/mp4", filename=FINAL_VIDEO_FILENAME)

    @api.get("/api/jobs/{job_id}/media/audio")
    def stream_audio(job_id: str) -> FileResponse:
        _get_job_or_404(job_id)
        audio_path = runs_root / job_id / MASTER_AUDIO_FILENAME
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Archivo de audio `03_master.wav` no encontrado.")
        return FileResponse(path=audio_path, media_type="audio/wav", filename=MASTER_AUDIO_FILENAME)

    @api.get("/api/jobs/{job_id}/media/thumbnail")
    def stream_thumbnail(job_id: str) -> FileResponse:
        _get_job_or_404(job_id)
        run_dir = runs_root / job_id
        metadata = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME)
        thumb_path = _resolve_thumbnail_file(run_dir, metadata)
        if thumb_path is None:
            raise HTTPException(status_code=404, detail="Miniatura `06_thumbnail.png` no encontrada.")
        media_type = "image/jpeg" if thumb_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        return FileResponse(path=thumb_path, media_type=media_type, filename=thumb_path.name)

    @api.post("/api/jobs/{job_id}/rerun/{stage}", status_code=202)
    def rerun_stage(
        job_id: str,
        stage: Literal["audio", "video", "package"],
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        is_test_mode = bool(job_row.get("test_mode"))

        if stage not in ALLOWED_RERUN_STAGES:
            raise HTTPException(status_code=400, detail=f"Etapa no soportada para rerun: {stage}")

        def _execute() -> None:
            if stage == "audio":
                mod = importlib.import_module("src.stages.02_audio")
                mod.run_audio_stage(
                    safe_id,
                    test_mode=is_test_mode,
                    force=True,
                    runs_dir=runs_root,
                    channels_dir=channels_root,
                    db_path=db_path,
                )
            elif stage == "video":
                mod = importlib.import_module("src.stages.03_video")
                mod.run_video_stage(
                    safe_id,
                    test_mode=is_test_mode,
                    force=True,
                    runs_dir=runs_root,
                    channels_dir=channels_root,
                    db_path=db_path,
                )
            elif stage == "package":
                mod = importlib.import_module("src.stages.04_package")
                mod.run_package_stage(
                    safe_id,
                    test_mode=is_test_mode,
                    force=True,
                    runs_dir=runs_root,
                    channels_dir=channels_root,
                    db_path=db_path,
                )

        task = tasks.start(safe_id, stage, _execute)
        return {"task": task}

    @api.patch("/api/jobs/{job_id}/metadata")
    def patch_metadata(job_id: str, payload: MetadataPatchRequest) -> dict[str, Any]:
        _get_job_or_404(job_id)
        metadata_path = runs_root / job_id / METADATA_FILENAME
        if not metadata_path.is_file():
            raise HTTPException(status_code=404, detail="`06_metadata.json` no existe para este job.")

        try:
            current = load_json_model(MetadataDocument, metadata_path)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"`06_metadata.json` actual inválido: {exc}") from exc

        updated_data = current.model_dump()

        if payload.title_options is not None:
            updated_data["title_options"] = [t.strip() for t in payload.title_options]

        if payload.selected_title_index is not None:
            updated_data["selected_title_index"] = payload.selected_title_index

        if payload.selected_title is not None:
            idx = updated_data["selected_title_index"]
            options = list(updated_data["title_options"])
            options[idx] = payload.selected_title.strip()
            updated_data["title_options"] = options

        if payload.description is not None:
            updated_data["description"] = payload.description.strip()

        if payload.chapters is not None:
            updated_data["chapters"] = [ch.model_dump() for ch in payload.chapters]

        try:
            validated = MetadataDocument.model_validate(updated_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

        save_json_model(validated, metadata_path)
        return {"metadata": validated.model_dump(mode="json")}

    @api.post("/api/jobs/{job_id}/upload", status_code=202)
    def trigger_upload(
        job_id: str,
        payload: UploadTriggerRequest | None = None,
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        metadata_path = run_dir / METADATA_FILENAME
        video_path = run_dir / FINAL_VIDEO_FILENAME
        if not metadata_path.is_file():
            raise HTTPException(status_code=400, detail="Falta `06_metadata.json`. Ejecutá `package` primero.")
        if not video_path.is_file():
            raise HTTPException(status_code=400, detail="Falta `05_final.mp4`. Ejecutá `video` primero.")

        metadata = _try_load_model(MetadataDocument, metadata_path)
        if metadata is None:
            raise HTTPException(status_code=422, detail="`06_metadata.json` no pasa validación Pydantic.")

        title_index = (
            payload.title_index
            if payload is not None and payload.title_index is not None
            else metadata.selected_title_index
        )

        def _execute_upload() -> None:
            upload_video(
                safe_id,
                title_index=title_index,
                dry_run=False,
                runs_dir=runs_root,
                db_path=db_path,
                show_progress=False,
            )

        task = tasks.start(safe_id, "upload", _execute_upload)
        return {"task": task, "privacy_status": "private", "title_index": title_index}

    # Servir frontend compilado (`web/dist`) si existe
    if dist_root.is_dir():
        assets_dir = dist_root / "assets"
        if assets_dir.is_dir():
            api.mount("/assets", StaticFiles(directory=assets_dir), name="web-assets")

        index_file = dist_root / "index.html"
        if index_file.is_file():
            @api.get("/", include_in_schema=False)
            def serve_spa_root() -> FileResponse:
                return FileResponse(index_file)

            @api.get("/{full_path:path}", include_in_schema=False)
            def serve_spa_fallback(full_path: str) -> FileResponse:
                if full_path.startswith("api/"):
                    raise HTTPException(status_code=404, detail="Endpoint no encontrado.")
                candidate = (dist_root / full_path).resolve()
                if candidate.is_file() and str(candidate).startswith(str(dist_root.resolve())):
                    return FileResponse(candidate)
                return FileResponse(index_file)

    return api


app = create_app()


def run_server(*, port: int = DEFAULT_PORT, reload: bool = False) -> None:
    """Levanta el servidor local exclusivamente en `127.0.0.1`."""
    import uvicorn

    uvicorn.run(
        "src.web.api:app",
        host=DEFAULT_HOST,
        port=port,
        reload=reload,
    )
