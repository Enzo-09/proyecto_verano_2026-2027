"""Backend FastAPI local (solo 127.0.0.1) para revisar, corregir y aprobar videos."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import html
import importlib
import io
import json
import mimetypes
import os
import random
import re
import secrets
import shutil
import tempfile
import threading
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal, get_args

import httpx
import yaml
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.analytics import build_experiments_summary
from src.batch import BatchQueueItem, load_batch_queue
from src.db import (
    count_jobs_by_channel,
    delete_jobs_by_ids,
    get_daily_upload_stats,
    get_job,
    get_processed_source_ids,
    init_db,
    list_jobs,
    update_job_stage,
)
from src.i18n import is_spanish_language
from src.metadata_gen import resolve_hook_word_limits
from src.models import (
    AudioManifest,
    ChannelConfig,
    Chapter,
    HexColorStr,
    JobRunConfig,
    JobSourceMode,
    MetadataDocument,
    NonBlankStr,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAReport,
    StrictModel,
    TTSProviderType,
    ThumbnailParams,
    VideoManifest,
    VisualMode,
    load_json_model,
    save_json_model,
)
from src.providers.image import (
    LocalDiffusersOrComfyProvider,
    MockPlaceholderImageProvider,
    build_image_provider,
    generate_scene_image,
    parse_resolution,
    scene_image_path,
)
from src.providers.tts import build_tts_provider, get_curated_tts_voices, get_tts_providers_catalog
from src.script_guards import normalize_spanish_dialogue_quotes
from src.sources.reddit import search_reddit_posts
from src.thumbnails import (
    THUMBNAIL_HEIGHT,
    THUMBNAIL_WIDTH,
    ThumbnailVariantRequest,
    _load_optional_historical_context,
    _load_optional_sleep_story_context,
    _sanitize_sleep_thumbnail_badge,
    build_sleep_thumbnail_bg_prompt,
    render_thumbnail_variants,
    resolve_confesiones_quote,
    resolve_template_path,
)
from src.utils import (
    JOB_CONFIG_FILENAME,
    generate_job_id,
    get_logger,
    load_channel_config,
    load_effective_channel_config,
    run_cmd,
)
from src.web.upload_manager import UploadManager
from src.web.worker import (
    LAST_ERROR_FILENAME,
    STAGE_LOGS_DIRNAME,
    TERMINAL_JOB_STATUSES,
    WORKER_LOG_FILENAME,
    StudioWorker,
    detect_mixed_ollama_models,
    extract_subprocess_error_summary,
)
from src.youtube_uploader import (
    DEFAULT_CREDENTIALS_DIR,
    DEFAULT_OAUTH_FLOW_TIMEOUT_SEC,
    FORCED_PRIVACY_STATUS,
    MAX_TITLE_CHARS,
    SHARED_CLIENT_SECRET_FILENAME,
    YOUTUBE_DAILY_QUOTA_LIMIT,
    YOUTUBE_DAILY_VIDEOS_ESTIMATE,
    DuplicateYouTubeChannelError,
    build_channel_oauth_authorization_url,
    check_expected_handle_mismatch,
    complete_channel_oauth_callback,
    disconnect_channel_oauth,
    get_channel_credential_paths,
    get_gcp_project_key,
    get_oauth_redirect_uri,
    inspect_channel_oauth_status,
    normalize_youtube_handle,
    resolve_client_secret_path,
    run_channel_oauth_flow,
    upload_video,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

SCRIPT_FILENAME = "02_script.json"
SCRIPT_BACKUP_FILENAME = "02_script.bak.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
SCRIPT_QA_FILENAME = "02b_script_qa.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
MASTER_AUDIO_FILENAME = "03_master.wav"
FINAL_VIDEO_FILENAME = "05_final.mp4"
VIDEO_MANIFEST_FILENAME = "05_video_manifest.json"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_PNG_FILENAME = "06_thumbnail.png"
THUMBNAIL_JPG_FILENAME = "06_thumbnail.jpg"
ERROR_LOG_FILENAME = "error.log"

JOB_ARTIFACT_FILENAMES: frozenset[str] = frozenset(
    {
        JOB_CONFIG_FILENAME,
        "01_source.json",
        SCRIPT_FILENAME,
        BLUEPRINT_FILENAME,
        "02a_historical_card.json",
        "02a_fact_sheet.json",
        "02a_fact_pack.json",
        "02a_story_bible.json",
        "02a_sleep_scene_bible.json",
        "02a_blocks_progress.json",
        SCRIPT_QA_FILENAME,
        AUDIO_MANIFEST_FILENAME,
        "03_voice_clean.wav",
        MASTER_AUDIO_FILENAME,
        "04_timestamps.json",
        "04_subtitles.ass",
        VIDEO_MANIFEST_FILENAME,
        FINAL_VIDEO_FILENAME,
        "05_captions.srt",
        METADATA_FILENAME,
        THUMBNAIL_PNG_FILENAME,
        THUMBNAIL_JPG_FILENAME,
        ERROR_LOG_FILENAME,
    }
)


class BulkDeleteJobsRequest(StrictModel):
    """Payload para eliminar múltiples jobs en lote (DB + carpeta `runs/{job_id}`)."""

    job_ids: list[str] = Field(min_length=1)


class CleanIntermediatesRequest(StrictModel):
    """Payload opcional para liberar archivos intermedios pesados de un job o todos los finalizados."""

    include_final_video: bool = False


INTERMEDIATE_DIR_NAMES: tuple[str, ...] = ("tmp_clips", "clips")
INTERMEDIATE_FILE_NAMES: tuple[str, ...] = (
    "03_voice_clean.wav",
    MASTER_AUDIO_FILENAME,
    "05_final_preview_2m.mp4",
)


def _path_size_bytes(path: Path) -> int:
    """Calcula el tamaño en bytes de un archivo o directorio (ignorando symlinks)."""
    try:
        if path.is_symlink() or not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        if not path.is_dir():
            return 0
    except OSError:
        return 0

    total = 0
    stack: list[Path] = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _collect_intermediate_targets(
    run_dir: Path,
    *,
    include_final_video: bool = False,
) -> list[Path]:
    """Devuelve rutas de archivos/directorios intermedios dentro de `run_dir`."""
    if not run_dir.is_dir() or run_dir.is_symlink():
        return []
    targets: list[Path] = []
    seen: set[Path] = set()

    for dirname in INTERMEDIATE_DIR_NAMES:
        candidate = run_dir / dirname
        if candidate.exists() and not candidate.is_symlink() and candidate.is_dir():
            targets.append(candidate)
            seen.add(candidate)

    file_names = list(INTERMEDIATE_FILE_NAMES)
    if include_final_video:
        file_names.append(FINAL_VIDEO_FILENAME)

    for filename in file_names:
        candidate = run_dir / filename
        if candidate.exists() and not candidate.is_symlink() and candidate.is_file():
            targets.append(candidate)
            seen.add(candidate)

    # También limpiar temporales sueltos (*.tmp.mp4, *.tmp.wav, .*.tmp.*)
    try:
        for entry in run_dir.iterdir():
            if entry in seen or entry.is_symlink() or not entry.is_file():
                continue
            lower_name = entry.name.lower()
            if ".tmp." in lower_name or lower_name.endswith(".tmp"):
                targets.append(entry)
                seen.add(entry)
    except OSError:
        pass

    return targets


def _clean_job_intermediates_on_disk(
    run_dir: Path,
    *,
    include_final_video: bool = False,
) -> tuple[int, int, list[str]]:
    """Borra archivos intermedios de `run_dir` y devuelve `(freed_bytes, remaining_bytes, removed_items)`."""
    targets = _collect_intermediate_targets(run_dir, include_final_video=include_final_video)
    freed_bytes = 0
    removed_items: list[str] = []

    for target in targets:
        size = _path_size_bytes(target)
        try:
            if target.is_dir():
                shutil.rmtree(target)
                removed_items.append(f"{target.name}/")
            else:
                target.unlink(missing_ok=True)
                removed_items.append(target.name)
            freed_bytes += size
        except OSError:
            continue

    remaining_bytes = _path_size_bytes(run_dir)
    return freed_bytes, remaining_bytes, removed_items


def _resolve_safe_job_dir(runs_root: Path, job_id: str) -> tuple[str, Path]:
    """Valida `job_id` y garantiza que `runs/{job_id}` resuelva estrictamente dentro de `runs/`."""
    safe_id = _validate_job_id(job_id)
    base_resolved = runs_root.resolve()
    raw_candidate = base_resolved / safe_id
    if raw_candidate.is_symlink():
        raise HTTPException(status_code=403, detail="No se permiten enlaces simbólicos en `runs/`.")
    candidate = raw_candidate.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Path traversal no permitido fuera de `runs/`.",
        ) from exc
    if candidate == base_resolved:
        raise HTTPException(status_code=400, detail="Identificador de job inválido.")
    return safe_id, candidate


def is_orphan_job_dir(run_dir: Path) -> bool:
    """Devuelve True si la carpeta del job no existe o no contiene ningún archivo de config/salida."""
    if not run_dir.is_dir():
        return True
    return not any((run_dir / filename).is_file() for filename in JOB_ARTIFACT_FILENAMES)


def prune_orphan_jobs(
    *,
    runs_dir: str | Path = "runs",
    db_path: str | Path | None = None,
    active_job_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Elimina de SQLite los jobs cuya carpeta `runs/{job_id}` falta o no tiene config/salidas."""
    runs_root = Path(runs_dir)
    protected = active_job_ids or set()
    rows = list_jobs(db_path=db_path)

    orphan_ids: list[str] = []
    skipped_running = 0

    for row in rows:
        job_id = str(row["job_id"])
        if job_id in protected:
            if is_orphan_job_dir(runs_root / job_id):
                skipped_running += 1
            continue
        if is_orphan_job_dir(runs_root / job_id):
            orphan_ids.append(job_id)

    deleted_count = delete_jobs_by_ids(orphan_ids, db_path=db_path)
    return {
        "pruned_count": deleted_count,
        "pruned_job_ids": orphan_ids,
        "skipped_running_count": skipped_running,
    }

ALLOWED_RERUN_STAGES = ("audio", "video", "package")
JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
CHANNEL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,48}$")
BATCH_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PROMPT_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}|\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}")
CACHE_KEY_PATTERN = re.compile(r"^[a-f0-9]{16,64}$")
SCENE_FILENAME_RE = re.compile(r"scene[_-]?(\d+)", re.IGNORECASE)
MUSIC_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus"}
MUSIC_UPLOAD_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a"}
LOOP_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".png", ".jpg", ".jpeg", ".webp"}
LOOP_UPLOAD_EXTENSIONS = {".mp4", ".webm", ".mov", ".png", ".jpg", ".jpeg"}
MAX_MUSIC_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB
MAX_LOOP_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
THUMB_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_UPLOAD_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
ALLOWED_PIL_FORMATS: dict[str, str] = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
MAX_THUMB_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_JOB_IMAGE_ROOT_FILES = {"06_thumbnail.png", "06_thumbnail.jpg", "06_thumbnail_bg.png"}
ALLOWED_JOB_IMAGE_SUBDIRS = {"scenes", "thumb_assets", "thumb_variants"}
VARIANT_ACCENT_PALETTE = ("#F59E0B", "#22D3EE", "#EF4444", "#A855F7", "#10B981")
DEFAULT_VOICE_PREVIEW_CACHE_DIR = Path(".cache/voice_previews")
DEFAULT_VOICE_PREVIEW_SAMPLES: dict[str, str] = {
    "es": "Esta es una prueba de voz para tu próximo video narrado en yt-story-lab.",
    "en": "This is a voice preview for your next narrated story on yt-story-lab.",
    "pt": "Esta é uma prévia de voz para a sua próxima história narrada no yt-story-lab.",
    "fr": "Ceci est un aperçu vocal pour votre prochaine histoire narrée sur yt-story-lab.",
}
DEFAULT_SUBTITLE_STYLES = ["clean_bottom", "subtle_bottom"]
WORDS_PER_MINUTE_ESTIMATE = 150


def _format_sse_event(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _resolve_safe_asset(base_dir: Path, filename: str) -> Path:
    """Valida que `filename` pertenezca estrictamente a `base_dir` sin path traversal."""
    if (
        not filename
        or "\x00" in filename
        or filename.startswith("/")
        or filename.startswith("\\")
    ):
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")

    parts = Path(filename.replace("\\", "/")).parts
    if any(part in {"..", "."} for part in parts):
        raise HTTPException(status_code=403, detail="Path traversal no permitido.")

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / filename).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Acceso denegado fuera del directorio de assets.") from exc

    if candidate == base_resolved or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Asset no encontrado: {filename}")
    return candidate


def _guess_media_type(path: Path, default: str = "application/octet-stream") -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or default


def _template_label(stem: str) -> str:
    return " ".join(part.capitalize() for part in stem.replace("-", "_").split("_") if part)


def _scan_catalog(
    *,
    channels_root: Path,
    templates_root: Path,
    assets_root: Path,
    prompts_root: Path,
) -> dict[str, Any]:
    """Escanea el disco dinámicamente y devuelve el catálogo completo del Studio."""
    logger = get_logger(__name__)

    channels_list: list[dict[str, Any]] = []
    if channels_root.is_dir():
        for yaml_path in sorted(channels_root.glob("*.yaml")):
            try:
                cfg, _ = load_channel_config(yaml_path, channels_dir=channels_root)
                channels_list.append(
                    {
                        "slug": cfg.channel_id,
                        "filename": yaml_path.name,
                        "config": cfg.model_dump(mode="json"),
                    }
                )
            except Exception as exc:
                logger.warning("Canal inválido omitido en catálogo (%s): %s", yaml_path.name, exc)

    thumbs_dir = templates_root / "thumbnails"
    thumbnail_templates: list[dict[str, Any]] = []
    if thumbs_dir.is_dir():
        for html_path in sorted(thumbs_dir.glob("*.html")):
            thumbnail_templates.append(
                {
                    "id": html_path.stem,
                    "filename": html_path.name,
                    "label": _template_label(html_path.stem),
                }
            )

    music_dir = assets_root / "music"
    music_items: list[dict[str, Any]] = []
    if music_dir.is_dir():
        for file_path in sorted(music_dir.iterdir()):
            if file_path.is_file() and not file_path.name.startswith(".") and file_path.suffix.lower() in MUSIC_EXTENSIONS:
                music_items.append(
                    {
                        "filename": file_path.name,
                        "size_bytes": file_path.stat().st_size,
                        "url": f"/api/assets/music/{file_path.name}",
                    }
                )

    loops_dir = assets_root / "loops"
    loop_items: list[dict[str, Any]] = []
    if loops_dir.is_dir():
        for file_path in sorted(loops_dir.iterdir()):
            if file_path.is_file() and not file_path.name.startswith(".") and file_path.suffix.lower() in LOOP_EXTENSIONS:
                loop_items.append(
                    {
                        "filename": file_path.name,
                        "size_bytes": file_path.stat().st_size,
                        "media_type": _guess_media_type(file_path),
                        "url": f"/api/assets/loops/{file_path.name}",
                    }
                )

    prompt_items: list[dict[str, Any]] = []
    if prompts_root.is_dir():
        for md_path in sorted(prompts_root.glob("*.md")):
            if md_path.is_file():
                prompt_items.append(
                    {
                        "path": f"prompts/{md_path.name}",
                        "name": md_path.name,
                        "size_bytes": md_path.stat().st_size,
                    }
                )

    subtitle_styles_set = set(DEFAULT_SUBTITLE_STYLES)
    for ch in channels_list:
        style = (ch.get("config") or {}).get("visual", {}).get("subtitle_style")
        if isinstance(style, str) and style.strip():
            subtitle_styles_set.add(style.strip())

    return {
        "channels": channels_list,
        "thumbnail_templates": thumbnail_templates,
        "music": music_items,
        "loops": loop_items,
        "prompts": prompt_items,
        "tts_providers": get_tts_providers_catalog(),
        "visual_modes": list(get_args(VisualMode)),
        "subtitle_styles": sorted(subtitle_styles_set),
    }


class CreateJobRequest(BaseModel):
    """Payload para crear, validar y encolar un nuevo video desde el Studio."""

    model_config = ConfigDict(extra="forbid")

    base_channel: str = Field(min_length=1)
    source_mode: JobSourceMode = "channel_default"
    custom_topic: str | None = None
    custom_tone: str | None = None
    target_duration_minutes: float | None = Field(default=None, gt=0)
    target_words: int | None = Field(default=None, ge=1)
    pinned_reddit_post_id: str | None = None
    pinned_reddit_post: dict[str, Any] | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    test_mode: bool = False
    pause_after_script: bool = False


class TTSPreviewRequest(BaseModel):
    """Payload para generar o recuperar del caché una vista previa de voz TTS."""

    model_config = ConfigDict(extra="forbid")

    provider: TTSProviderType
    voice: str = Field(min_length=1)
    language: str = Field(default="en", min_length=2, max_length=10)
    speed: float = Field(default=1.0, gt=0.25, le=4.0)
    text: str | None = Field(default=None, max_length=180)


class MetadataPatchRequest(BaseModel):
    """Payload para editar título seleccionado, texto de título, descripción, tags, capítulos o packaging."""

    model_config = ConfigDict(extra="forbid")

    selected_title_index: int | None = Field(default=None, ge=0, le=4)
    selected_title: str | None = Field(default=None, min_length=1)
    title_options: list[str] | None = Field(default=None, min_length=5, max_length=5)
    description: str | None = Field(default=None, min_length=1)
    tags: list[str] | None = None
    chapters: list[Chapter] | None = None
    thumbnail_eyebrow: str | None = None
    thumbnail_hook: str | None = None


class ScriptScenePatch(StrictModel):
    """Parche parcial sobre una escena existente de `02_script.json`."""

    scene_id: int = Field(ge=1)
    chapter_title: str | None = None
    narration_text: str | None = None
    visual_prompt: str | None = None
    mood: str | None = None
    pause_after_ms: int | None = None


class ScriptPatchRequest(StrictModel):
    """Payload para guardar el guión completo o aplicar parches por escena."""

    title: str | None = None
    language: str | None = None
    target_duration_sec: int | None = None
    scenes: list[dict[str, Any]] | None = None
    patches: list[ScriptScenePatch] | None = None


class RegenerateSceneImageRequest(StrictModel):
    """Payload opcional para regenerar una única imagen de escena."""

    visual_prompt: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None


class RerenderJobRequest(StrictModel):
    """Payload para encolar un re-render desde la etapa mínima necesaria."""

    from_stage: Literal["audio", "video", "package"]
    ignore_stale_checkpoint: bool = False


def _compute_script_stats(script: ScriptDocument) -> dict[str, int]:
    """Calcula estadísticas derivadas (escenas, palabras y duración estimada en segundos)."""
    scene_count = len(script.scenes)
    total_words = sum(len(scene.narration_text.split()) for scene in script.scenes)
    total_pause_ms = sum(scene.pause_after_ms for scene in script.scenes)
    speech_sec = (total_words / float(WORDS_PER_MINUTE_ESTIMATE)) * 60.0
    estimated_duration_sec = max(1, int(round(speech_sec + (total_pause_ms / 1000.0))))
    return {
        "scene_count": scene_count,
        "total_words": total_words,
        "estimated_duration_sec": estimated_duration_sec,
    }


def _build_script_scenes_media(
    job_id: str,
    run_dir: Path,
    script: ScriptDocument,
) -> list[dict[str, Any]]:
    """Adjunta para cada escena la URL actual de `scenes/scene_XXXX.png` y su timestamp."""
    media_items: list[dict[str, Any]] = []
    for scene in script.scenes:
        img_path = scene_image_path(run_dir, scene.scene_id)
        rel_path = f"scenes/{img_path.name}"
        exists = img_path.is_file() and img_path.stat().st_size > 0
        updated_at = int(img_path.stat().st_mtime * 1000) if exists else None
        image_url = (
            f"/api/jobs/{job_id}/files/{rel_path}?t={updated_at}"
            if exists and updated_at is not None
            else None
        )
        media_items.append(
            {
                "scene_id": scene.scene_id,
                "image_exists": exists,
                "image_url": image_url,
                "updated_at": updated_at,
                "relative_path": rel_path,
            }
        )
    return media_items


_STAGE_LOG_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_WORKER_LOG_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s+\[[^\]]+\]\s+\[(stdout|stderr|system)\]\s?(.*)$")
_EXIT_CODE_RE = re.compile(r"c[oó]digo\s+(-?\d+)|exit\s+code\s+(-?\d+)", re.IGNORECASE)
_DB_STAGE_TO_SHORT: dict[str, str] = {
    "01_script": "script",
    "02_audio": "audio",
    "03_video": "video",
    "04_package_metadata": "package_metadata",
    "04_package_thumbnails": "package_thumbnails",
    "04_package": "package",
    "05_upload": "upload",
}


def _list_available_stage_logs(run_dir: Path) -> list[str]:
    logs_dir = run_dir / STAGE_LOGS_DIRNAME
    stages: list[str] = []
    if logs_dir.is_dir():
        for entry in sorted(logs_dir.iterdir()):
            if entry.is_file() and entry.suffix == ".log" and _STAGE_LOG_NAME_RE.match(entry.stem):
                stages.append(entry.stem)
    if (run_dir / WORKER_LOG_FILENAME).is_file():
        stages.append("worker")
    return stages


def _read_job_error_detail(run_dir: Path, job_row: dict[str, Any]) -> dict[str, Any] | None:
    """Construye el detalle de error real desde `logs/last_error.json`, `error.log`, `worker.log` o SQLite."""
    available_logs = _list_available_stage_logs(run_dir)
    last_error_path = run_dir / STAGE_LOGS_DIRNAME / LAST_ERROR_FILENAME
    if last_error_path.is_file():
        try:
            raw = json.loads(last_error_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("summary"), str) and raw["summary"].strip():
                return {
                    "stage": raw.get("stage"),
                    "exit_code": raw.get("exit_code"),
                    "summary": raw["summary"],
                    "log_file": raw.get("log_file"),
                    "timestamp": raw.get("timestamp"),
                    "available_stage_logs": available_logs,
                }
        except (OSError, ValueError):
            pass

    status = str(job_row.get("status") or "")
    db_error = str(job_row.get("error_message") or "").strip()
    error_log_file = run_dir / ERROR_LOG_FILENAME
    error_log_text = (
        error_log_file.read_text(encoding="utf-8", errors="replace").strip()
        if error_log_file.is_file()
        else ""
    )

    if status != "failed" and not db_error and not error_log_text:
        return None

    raw_stage = str(job_row.get("current_stage") or "").strip()
    stage = _DB_STAGE_TO_SHORT.get(raw_stage, raw_stage or None)
    exit_code: int | None = None
    match_code = _EXIT_CODE_RE.search(db_error)
    if match_code:
        raw_num = match_code.group(1) or match_code.group(2)
        if raw_num is not None:
            exit_code = int(raw_num)

    summary = error_log_text or db_error
    # Si SQLite solo tiene el mensaje genérico ("El subproceso (...) terminó con código 1"),
    # intentar enriquecer con las últimas líneas reales de `worker.log` (jobs previos al cambio).
    worker_log_file = run_dir / WORKER_LOG_FILENAME
    if (not summary or (len(summary.splitlines()) <= 1 and "terminó con código" in summary)) and worker_log_file.is_file():
        try:
            raw_lines = worker_log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-120:]
            stderr_lines: list[str] = []
            combined_lines: list[str] = []
            for line in raw_lines:
                m = _WORKER_LOG_PREFIX_RE.match(line)
                if m:
                    stream_name, content = m.group(1), m.group(2)
                    combined_lines.append(content)
                    if stream_name == "stderr":
                        stderr_lines.append(content)
                else:
                    combined_lines.append(line)
            if combined_lines or stderr_lines:
                summary = extract_subprocess_error_summary(
                    stage or "pipeline",
                    exit_code if exit_code is not None else 1,
                    stderr_lines,
                    combined_lines,
                )
        except OSError:
            pass

    if not summary:
        summary = f"El job falló en la etapa `{stage or 'desconocida'}`."

    log_file = (
        f"{STAGE_LOGS_DIRNAME}/{stage}.log"
        if stage and stage in available_logs
        else (WORKER_LOG_FILENAME if "worker" in available_logs else None)
    )
    return {
        "stage": stage,
        "exit_code": exit_code,
        "summary": summary,
        "log_file": log_file,
        "timestamp": job_row.get("updated_at"),
        "available_stage_logs": available_logs,
    }


def _ensure_script_backup(run_dir: Path, script_path: Path) -> bool:
    """Crea `02_script.bak.json` una única vez antes de sobrescribir `02_script.json`."""
    backup_path = run_dir / SCRIPT_BACKUP_FILENAME
    if backup_path.exists() or not script_path.is_file():
        return False
    _atomic_copy_bytes(script_path.read_bytes(), backup_path)
    return True


def _is_local_gpu_image_provider(provider: Any) -> bool:
    return isinstance(provider, LocalDiffusersOrComfyProvider)


class CreateChannelRequest(StrictModel):
    """Payload para crear un nuevo canal YAML en `channels/`."""

    slug: str
    config: dict[str, Any]


class CloneChannelRequest(StrictModel):
    """Payload para clonar un canal existente a un nuevo slug."""

    new_slug: str
    new_name: str | None = None


class UpdatePromptRequest(StrictModel):
    """Payload para guardar el contenido de una plantilla Markdown en `prompts/`."""

    content: str


class BatchConfigPayload(StrictModel):
    """Payload compatible con `BatchQueueItem` para guardar una plantilla en `queues/`."""

    items: list[BatchQueueItem] = Field(min_length=1)
    max_cost_usd: float | None = Field(default=None, ge=0.0)


class SaveBatchRequest(StrictModel):
    """Payload para guardar una plantilla de lote en `queues/{name}.yaml`."""

    name: str
    batch: BatchConfigPayload | list[BatchQueueItem]


class BatchRunItemRequest(StrictModel):
    """Ítem individual configurable para lanzar un lote visualmente en `StudioWorker`."""

    base_channel: str = Field(min_length=1)
    count: int = Field(default=1, ge=0, le=50)
    source_mode: JobSourceMode = "channel_default"
    custom_topic: str | None = None
    custom_tone: str | None = None
    target_duration_minutes: float | None = Field(default=None, gt=0)
    target_words: int | None = Field(default=None, ge=1)
    pinned_reddit_post_id: str | None = None
    pinned_reddit_post: dict[str, Any] | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    test_mode: bool = False
    pause_after_script: bool = False


class RunBatchRequest(StrictModel):
    """Payload para lanzar un lote en `StudioWorker` con tope de costo y Round-Robin opcional."""

    items: list[BatchRunItemRequest] = Field(min_length=1)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    save_as: str | None = None
    round_robin: bool = False


def _atomic_write_text(text: str, target: Path) -> Path:
    """Escribe texto UTF-8 con saltos de línea LF de forma atómica (`mkstemp` + `os.replace`)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _atomic_copy_bytes(normalized.encode("utf-8"), target)


def _dump_channel_yaml(cfg: ChannelConfig) -> str:
    return yaml.safe_dump(
        cfg.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )


def _validate_channel_slug(slug: str) -> str:
    cleaned = slug.strip()
    if not CHANNEL_SLUG_RE.match(cleaned):
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "loc": ["body", "slug"],
                    "msg": (
                        "El slug debe cumplir `^[a-z0-9][a-z0-9_-]{1,48}$` "
                        "(minúsculas, números, guiones o guión bajo, 2 a 49 caracteres)."
                    ),
                    "type": "value_error",
                }
            ],
        )
    return cleaned


def _validate_batch_name(name: str) -> str:
    cleaned = name.strip().removesuffix(".yaml").removesuffix(".yml")
    if not cleaned or not BATCH_NAME_RE.match(cleaned) or ".." in cleaned:
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "loc": ["body", "name"],
                    "msg": (
                        "El nombre de la plantilla debe cumplir `^[a-z0-9][a-z0-9_-]{0,63}$`."
                    ),
                    "type": "value_error",
                }
            ],
        )
    return cleaned


def _resolve_safe_prompt_path(prompts_root: Path, prompt_path: str) -> tuple[Path, str]:
    """Valida que `prompt_path` viva estrictamente dentro de `prompts/` y termine en `.md`."""
    raw = prompt_path.replace("\\", "/").strip()
    if not raw or "\x00" in raw or raw.startswith("/"):
        raise HTTPException(status_code=403, detail="Ruta de prompt inválida.")

    if raw.startswith("prompts/"):
        raw = raw[len("prompts/"):]

    parts = Path(raw).parts
    if not parts or any(part in {"..", "."} for part in parts):
        raise HTTPException(status_code=403, detail="Path traversal no permitido en prompts.")

    base_resolved = prompts_root.resolve()
    candidate = (base_resolved / raw).resolve()
    try:
        rel = candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Acceso denegado fuera de `prompts/`.") from exc

    if candidate.suffix.lower() != ".md":
        raise HTTPException(status_code=400, detail="Solo se permiten archivos Markdown (`.md`) en `prompts/`.")

    return candidate, rel.as_posix()


def _extract_prompt_variables(content: str) -> list[str]:
    """Extrae placeholders `{var}` y `{{var}}` preservando orden de aparición."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in PROMPT_VAR_RE.finditer(content):
        name = match.group(1) or match.group(2)
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _sanitize_upload_filename(raw_filename: str, allowed_exts: set[str]) -> tuple[str, str]:
    """Valida extensión permitida, bloquea path traversal y devuelve `(safe_filename, ext)`."""
    if not raw_filename or "\x00" in raw_filename:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido.")
    if ".." in raw_filename or "/" in raw_filename or "\\" in raw_filename:
        raise HTTPException(status_code=403, detail="Path traversal no permitido en el nombre del archivo.")

    ext = Path(raw_filename).suffix.lower()
    if ext not in allowed_exts:
        allowed_str = ", ".join(sorted(allowed_exts))
        raise HTTPException(
            status_code=400,
            detail=f"Extensión `{ext or 'sin extensión'}` no permitida. Permitidas: {allowed_str}.",
        )

    stem = Path(raw_filename).stem.strip().lower()
    safe_stem = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_-")
    if not safe_stem:
        safe_stem = f"asset_{int(time.time())}"
    safe_stem = safe_stem[:64]
    return f"{safe_stem}{ext}", ext


class UploadTriggerRequest(BaseModel):
    """Payload opcional para disparar la subida a borradores (`private`) de YouTube."""

    model_config = ConfigDict(extra="forbid")

    title_index: int | None = Field(default=None, ge=0, le=4)


class BatchUploadItemRequest(BaseModel):
    """Ítem individual de una subida en lote multi-canal (siempre `private`)."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    title: str | None = None
    title_index: int | None = Field(default=None, ge=0, le=4)
    thumbnail_variant_index: int | None = Field(default=None, ge=0)


class BatchUploadRequest(BaseModel):
    """Payload para encolar múltiples subidas concurrentes en `UploadManager`."""

    model_config = ConfigDict(extra="forbid")

    items: list[BatchUploadItemRequest] = Field(min_length=1)
    dry_run: bool = False


def _clean_hook_text(value: str) -> str:
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        raise ValueError("`hook_text` no puede estar vacío.")
    return cleaned


def _enforce_hook_word_limits(hook_text: str, channel_mode: str | None) -> None:
    """Rechaza con 422 un `hook_text` fuera del rango del canal (2–4 en todos)."""
    # `sleep_history` conserva en el Studio el rango genérico 2–4 que ya tenía.
    min_words, max_words = resolve_hook_word_limits(
        channel_mode if channel_mode == "confesiones_venganza" else None
    )
    count = len(hook_text.split())
    if not min_words <= count <= max_words:
        raise HTTPException(
            status_code=422,
            detail=f"`hook_text` debe tener entre {min_words} y {max_words} palabras (recibido: {count}).",
        )


class ThumbnailGenerateBgRequest(StrictModel):
    """Payload para generar 1 fondo 16:9 dedicado para Thumbnail Studio."""

    prompt: NonBlankStr
    style: str | None = None


class ThumbnailRenderRequest(StrictModel):
    """Payload para renderizar 1 o 3 variantes de miniatura en vivo."""

    template_id: NonBlankStr
    hook_text: str
    subtitle_badge: str = ""
    accent_color: HexColorStr
    background_path: NonBlankStr
    variants: int = Field(default=1, ge=1, le=3)

    @field_validator("hook_text")
    @classmethod
    def _check_hook_text(cls, value: str) -> str:
        return _clean_hook_text(value)


class ThumbnailSelectRequest(StrictModel):
    """Payload para promover una variante a miniatura oficial `06_thumbnail.png`."""

    variant_path: NonBlankStr
    template_id: NonBlankStr
    hook_text: str
    subtitle_badge: str = ""
    accent_color: HexColorStr
    background_path: NonBlankStr

    @field_validator("hook_text")
    @classmethod
    def _check_hook_text(cls, value: str) -> str:
        return _clean_hook_text(value)


class ThumbnailPickRequest(StrictModel):
    """Payload para selección instantánea en 1 clic de una variante generada en Etapa 04."""

    variant_index: Literal[0, 1, 2]


def _atomic_copy_bytes(data: bytes, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _resolve_safe_job_image(run_dir: Path, rel_path: str) -> Path:
    """Resuelve una imagen permitida dentro de `runs/{job_id}/` bloqueando path traversal."""
    normalized = rel_path.replace("\\", "/").strip()
    if not normalized or "\x00" in normalized or normalized.startswith("/"):
        raise HTTPException(status_code=400, detail="Ruta de archivo inválida.")

    parts = Path(normalized).parts
    if any(part in {"..", "."} for part in parts):
        raise HTTPException(status_code=403, detail="Path traversal no permitido.")

    if len(parts) == 1:
        if parts[0] not in ALLOWED_JOB_IMAGE_ROOT_FILES:
            raise HTTPException(status_code=403, detail="Archivo no permitido en la raíz del job.")
    elif parts[0] not in ALLOWED_JOB_IMAGE_SUBDIRS:
        raise HTTPException(status_code=403, detail="Directorio no permitido dentro del job.")

    base_resolved = run_dir.resolve()
    candidate = (base_resolved / normalized).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Acceso denegado fuera del directorio del job.") from exc

    if candidate.suffix.lower() not in THUMB_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Tipo de imagen no soportado.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Imagen no encontrada: {normalized}")
    return candidate


def _resolve_safe_background_path(
    raw_path: str,
    *,
    run_dir: Path,
    job_id: str,
    assets_root: Path,
) -> tuple[Path, str]:
    """Resuelve `background_path` validando que viva dentro de `runs/{job_id}/` o `assets/`."""
    cleaned = raw_path.replace("\\", "/").strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith("/"):
        raise HTTPException(status_code=400, detail="Ruta de fondo inválida.")

    parts = Path(cleaned).parts
    if any(part in {"..", "."} for part in parts):
        raise HTTPException(status_code=403, detail="Path traversal no permitido en `background_path`.")

    run_resolved = run_dir.resolve()
    assets_resolved = assets_root.resolve()

    # Permitir prefijo explícito `runs/{job_id}/...` o relativo al job (`scenes/...`, `thumb_assets/...`)
    job_prefix = f"runs/{job_id}/"
    if cleaned.startswith(job_prefix):
        rel_inside_job = cleaned[len(job_prefix):]
        candidate = (run_resolved / rel_inside_job).resolve()
        try:
            rel = candidate.relative_to(run_resolved)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Acceso denegado fuera del job.") from exc
        if candidate.suffix.lower() not in THUMB_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Extensión de imagen de fondo no soportada.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Imagen de fondo no encontrada: {cleaned}")
        return candidate, rel.as_posix()

    if cleaned.startswith("assets/"):
        rel_inside_assets = cleaned[len("assets/"):]
        candidate = (assets_resolved / rel_inside_assets).resolve()
        try:
            rel = candidate.relative_to(assets_resolved)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Acceso denegado fuera de `assets/`.") from exc
        if candidate.suffix.lower() not in THUMB_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Extensión de imagen de fondo no soportada.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Imagen de fondo no encontrada: {cleaned}")
        return candidate, f"assets/{rel.as_posix()}"

    candidate = (run_resolved / cleaned).resolve()
    try:
        rel = candidate.relative_to(run_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Acceso denegado fuera del directorio del job.") from exc
    if candidate.suffix.lower() not in THUMB_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Extensión de imagen de fondo no soportada.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Imagen de fondo no encontrada: {cleaned}")
    return candidate, rel.as_posix()


def _pick_alternate_accent(current_hex: str) -> str:
    norm = current_hex.strip().upper()
    for candidate in VARIANT_ACCENT_PALETTE:
        if candidate.upper() != norm:
            return candidate
    return "#22D3EE"


def _pick_alternate_template_id(current_template_id: str, thumbs_dir: Path) -> str:
    current_stem = Path(current_template_id).stem
    available = sorted(p.stem for p in thumbs_dir.glob("*.html") if p.is_file())
    if not available:
        return current_stem
    if current_stem in available and len(available) > 1:
        idx = available.index(current_stem)
        return available[(idx + 1) % len(available)]
    for stem in available:
        if stem != current_stem:
            return stem
    return current_stem


_FLAT_OVERRIDE_MAP: dict[str, tuple[str, ...]] = {
    "language": ("language",),
    "tts_provider": ("tts", "provider"),
    "tts_voice": ("tts", "voice"),
    "tts_speed": ("tts", "speed"),
    "tts_pacing_profile": ("tts", "pacing_profile"),
    "visual_mode": ("visual", "mode"),
    "subtitles_enabled": ("visual", "subtitles_enabled"),
    "enable_subtitles": ("visual", "enable_subtitles"),
    "burn_subtitles": ("visual", "burn_subtitles"),
    "subtitle_style": ("visual", "subtitle_style"),
    "image_provider": ("visual", "image_provider"),
    "loop_asset": ("visual", "loop_asset"),
    "fallback_loop_asset": ("visual", "fallback_loop_asset"),
    "gameplay_backgrounds_dir": ("visual", "gameplay_backgrounds_dir"),
    "gameplay_crop_margin_pct": ("visual", "gameplay_crop_margin_pct"),
    "intro_card_enabled": ("visual", "intro_card_enabled"),
    "intro_card_theme": ("visual", "intro_card_theme"),
    "rotation_clip_count": ("visual", "rotation_clip_count"),
    "crossfade_sec": ("visual", "crossfade_sec"),
    "resolution": ("visual", "resolution"),
    "fps": ("visual", "fps"),
    "ambient_track": ("audio", "ambient_track"),
    "music_dir": ("audio", "music_dir"),
    "music_mode": ("audio", "music_mode"),
    "music_loop_crossfade_sec": ("audio", "music_loop_crossfade_sec"),
    "enable_title_intro": ("audio", "enable_title_intro"),
    "enable_intro_cta": ("audio", "enable_intro_cta"),
    "intro_cta_text": ("audio", "intro_cta_text"),
    "enable_update_sfx": ("audio", "enable_update_sfx"),
    "enable_card_sfx": ("audio", "enable_card_sfx"),
    "dialogue_voice_shift": ("audio", "dialogue_voice_shift"),
    "secondary_voice": ("audio", "secondary_voice"),
    "ambient_db": ("audio", "ambient_db"),
    "target_lufs": ("audio", "target_lufs"),
    "target_voice_lufs": ("audio", "target_voice_lufs"),
    "music_gain_db_under_voice": ("audio", "music_gain_db_under_voice"),
    "enable_ducking": ("audio", "enable_ducking"),
    "voice_postprocess_profile": ("audio", "voice_postprocess_profile"),
    "flatten_music_dynamics": ("audio", "flatten_music_dynamics"),
    "ambient_bed_track": ("audio", "ambient_bed_track"),
    "ambient_bed_db": ("audio", "ambient_bed_db"),
    "music_style_hint": ("audio", "music_style_hint"),
    "min_dialogue_ratio": ("script", "min_dialogue_ratio"),
    "thumbnail_template": ("packaging", "thumbnail_template"),
}


def _set_nested(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cursor = target
    for key in path[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[path[-1]] = value


def _flatten_overrides(raw: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, val in raw.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict):
            items.extend(_flatten_overrides(val, full_key))
        else:
            items.append((full_key, val))
    return items


def _clean_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _apply_channel_overrides(
    base_config: ChannelConfig,
    payload: CreateJobRequest,
) -> tuple[dict[str, Any], dict[str, Any], float | None, int | None]:
    """Aplica los overrides de `CreateJobRequest` sobre `base_config` y devuelve el dict listo para validar."""
    resolved = copy.deepcopy(base_config.model_dump(mode="python"))
    recorded_overrides: dict[str, Any] = {}

    target_duration_minutes = payload.target_duration_minutes
    target_words = payload.target_words

    for key, val in _flatten_overrides(payload.overrides):
        if key in {"visual_loop", "loop", "visual.loop"}:
            cleaned_loop = _clean_optional_str(val) if isinstance(val, str) else val
            if cleaned_loop:
                recorded_overrides["visual_loop"] = cleaned_loop
            continue

        if key == "target_duration_minutes":
            if val is not None:
                target_duration_minutes = val
                recorded_overrides["target_duration_minutes"] = val
            continue

        if key == "target_words":
            if val is not None:
                target_words = val
                recorded_overrides["target_words"] = val
            continue

        if key == "subreddit":
            if isinstance(val, str):
                cleaned_sub = val.strip().removeprefix("r/").removeprefix("/r/").strip("/")
                if cleaned_sub:
                    _set_nested(resolved, ("source", "subreddits"), [cleaned_sub])
                    recorded_overrides["source.subreddits"] = [cleaned_sub]
            elif isinstance(val, list):
                _set_nested(resolved, ("source", "subreddits"), val)
                recorded_overrides["source.subreddits"] = val
            continue

        if key in _FLAT_OVERRIDE_MAP:
            path = _FLAT_OVERRIDE_MAP[key]
            _set_nested(resolved, path, val)
            recorded_overrides[".".join(path)] = val
            continue

        if "." in key:
            path = tuple(key.split("."))
            _set_nested(resolved, path, val)
            recorded_overrides[key] = val
            continue

        resolved[key] = val
        recorded_overrides[key] = val

    if payload.source_mode == "original":
        resolved["source"]["type"] = "original"
        recorded_overrides["source.type"] = "original"
    elif payload.source_mode == "reddit":
        resolved["source"]["type"] = "reddit"
        recorded_overrides["source.type"] = "reddit"
        if not resolved["source"].get("subreddits"):
            pinned_sub = None
            if isinstance(payload.pinned_reddit_post, dict):
                raw_sub = payload.pinned_reddit_post.get("subreddit")
                if isinstance(raw_sub, str) and raw_sub.strip():
                    pinned_sub = raw_sub.strip().removeprefix("r/").strip()
            if pinned_sub:
                resolved["source"]["subreddits"] = [pinned_sub]

    if target_duration_minutes is not None:
        if isinstance(target_duration_minutes, (int, float)) and target_duration_minutes > 0:
            duration_sec = max(1, round(float(target_duration_minutes) * 60))
            _set_nested(resolved, ("script", "target_duration_sec"), duration_sec)
            if target_words is None:
                target_words = max(1, round(float(target_duration_minutes) * WORDS_PER_MINUTE_ESTIMATE))
            recorded_overrides["target_duration_minutes"] = float(target_duration_minutes)

    return resolved, recorded_overrides, target_duration_minutes, target_words


def _next_unique_job_id(runs_root: Path, *, db_path: str | Path | None = None) -> str:
    """Genera un `job_id` secuencial diario que no colisione ni en `runs/` ni en SQLite."""
    candidate = generate_job_id(runs_dir=runs_root)
    if get_job(candidate, db_path=db_path) is None and not (runs_root / candidate).exists():
        return candidate

    prefix, seq_str = candidate.rsplit("_", 1)
    seq = int(seq_str)
    while True:
        seq += 1
        next_id = f"{prefix}_{seq:03d}"
        if get_job(next_id, db_path=db_path) is None and not (runs_root / next_id).exists():
            return next_id


def _resolve_voice_preview_text(language: str, text: str | None) -> str:
    cleaned = _clean_optional_str(text)
    if cleaned is not None:
        return cleaned
    lang_base = language.strip().lower().split("-", 1)[0]
    return DEFAULT_VOICE_PREVIEW_SAMPLES.get(lang_base, DEFAULT_VOICE_PREVIEW_SAMPLES["en"])


def _resolve_channel_tts_voice(
    channel_cfg: ChannelConfig,
    recorded_overrides: dict[str, Any],
    *,
    prior_channel_jobs: int = 0,
    rng: random.Random | None = None,
) -> tuple[ChannelConfig, dict[str, Any]]:
    """Resuelve la voz concreta para un job según `voice_rotation` y `voice_pool`.

    Si existe un override explícito de `tts.voice`, se respeta sin modificarlo.
    Para `round_robin` o `random` con voces en `voice_pool`, escribe la voz resuelta en
    `resolved_channel_config.tts.voice` y en `overrides` para mantener `02_audio.py`
    100% determinista e idempotente.
    """
    if "tts.voice" in recorded_overrides:
        return channel_cfg, recorded_overrides

    rotation = channel_cfg.tts.voice_rotation
    pool = [v.strip() for v in channel_cfg.tts.voice_pool if v and v.strip()]
    if rotation == "fixed" or not pool:
        return channel_cfg, recorded_overrides

    if rotation == "round_robin":
        chosen_voice = pool[prior_channel_jobs % len(pool)]
    else:
        chooser = rng if rng is not None else random
        chosen_voice = chooser.choice(pool)

    updated_tts = channel_cfg.tts.model_copy(update={"voice": chosen_voice})
    updated_cfg = channel_cfg.model_copy(update={"tts": updated_tts})
    updated_overrides = dict(recorded_overrides)
    updated_overrides["tts.voice"] = chosen_voice
    updated_overrides["tts.voice_rotation_applied"] = rotation
    return updated_cfg, updated_overrides


def _voice_preview_cache_key(
    provider: str,
    voice: str,
    language: str,
    text: str,
    speed: float = 1.0,
) -> str:
    raw = (
        f"{provider.strip().lower()}|{voice.strip()}|{language.strip().lower()}|"
        f"{speed:.2f}|{text.strip()}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _serialize_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Convierte `ValidationError` de Pydantic v2 en una lista 100% JSON-serializable."""
    return list(json.loads(exc.json()))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_job_id(job_id: str) -> str:
    if not JOB_ID_PATTERN.match(job_id) or ".." in job_id:
        raise HTTPException(status_code=400, detail="Identificador de job inválido.")
    return job_id


def _sanitize_download_stem(title: str | None, fallback: str) -> str:
    """Normaliza un título a un nombre de archivo ASCII seguro para Content-Disposition."""
    raw = (title or "").strip()
    if raw:
        normalized = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", normalized).strip("_-")
        cleaned = re.sub(r"_+", "_", cleaned)
        if cleaned:
            return cleaned[:80]
    return fallback


def _ensure_video_preview_2m(video_path: Path, preview_path: Path) -> Path:
    """Genera o reutiliza en caché el recorte sin re-encode de los primeros 120 segundos."""
    if preview_path.is_file() and preview_path.stat().st_size > 0:
        if preview_path.stat().st_mtime >= video_path.stat().st_mtime:
            return preview_path

    logger = get_logger(__name__)
    tmp_output = preview_path.parent / f".{preview_path.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        "0",
        "-i",
        str(video_path),
        "-t",
        "120",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(tmp_output),
    ]
    try:
        result = run_cmd(cmd, check=False, logger=logger)
    except OSError as exc:
        tmp_output.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"No se pudo ejecutar FFmpeg para generar el recorte de 2 minutos: {exc}",
        ) from exc

    if result.returncode != 0:
        tmp_output.unlink(missing_ok=True)
        stderr_detail = (result.stderr or "").strip() or f"FFmpeg finalizó con código {result.returncode}."
        raise HTTPException(
            status_code=500,
            detail=f"Error al generar recorte de 2 minutos con FFmpeg: {stderr_detail}",
        )

    if not tmp_output.is_file() or tmp_output.stat().st_size == 0:
        tmp_output.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="FFmpeg finalizó sin generar un archivo de recorte válido.",
        )

    os.replace(tmp_output, preview_path)
    return preview_path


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
        "04_package_metadata": "packaging",
        "04_package_thumbnails": "packaging",
        "05_upload": "uploaded",
        "audio": "audio",
        "video": "video",
        "package": "packaging",
        "package_metadata": "packaging",
        "package_thumbnails": "packaging",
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


class OAuthFlowRegistry:
    """Registro thread-safe de flujos OAuth web con `state` validado en backend por canal."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flows_by_channel: dict[str, dict[str, Any]] = {}
        self._pending_states: dict[str, dict[str, Any]] = {}

    def _prune_expired_locked(self, now_mono: float) -> None:
        expired_states = [
            st for st, info in self._pending_states.items() if now_mono >= float(info["expires_at_mono"])
        ]
        for st in expired_states:
            info = self._pending_states.pop(st)
            cid = info["channel_id"]
            flow = self._flows_by_channel.get(cid)
            if flow is not None and flow.get("flow_id") == info["flow_id"] and flow.get("status") == "running":
                flow["status"] = "timeout"
                flow["finished_at"] = _utc_now_iso()
                flow["error"] = (
                    f"El flujo OAuth para `{cid}` expiró sin completarse. Volvé a hacer clic en Conectar."
                )

    def get(self, channel_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            flow = self._flows_by_channel.get(channel_id)
            return dict(flow) if flow is not None else None

    def clear(self, channel_id: str) -> None:
        with self._lock:
            self._flows_by_channel.pop(channel_id, None)
            stale = [st for st, info in self._pending_states.items() if info["channel_id"] == channel_id]
            for st in stale:
                self._pending_states.pop(st, None)

    def start_web_flow(
        self,
        channel_id: str,
        *,
        credentials_dir: Path,
        redirect_uri: str,
        timeout_sec: float = DEFAULT_OAUTH_FLOW_TIMEOUT_SEC,
        force: bool = False,
    ) -> dict[str, Any]:
        now_mono = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now_mono)
            existing = self._flows_by_channel.get(channel_id)
            if existing is not None and existing.get("status") == "running":
                if not force:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Ya hay un flujo OAuth en curso para el canal `{channel_id}`.",
                    )
                stale = [st for st, info in self._pending_states.items() if info["channel_id"] == channel_id]
                for st in stale:
                    self._pending_states.pop(st, None)

            flow_id = uuid.uuid4().hex[:12]
            state = f"{channel_id}:{secrets.token_urlsafe(24)}"

        auth_url, code_verifier = build_channel_oauth_authorization_url(
            channel_id,
            state=state,
            redirect_uri=redirect_uri,
            credentials_dir=credentials_dir,
        )

        with self._lock:
            flow_state = {
                "flow_id": flow_id,
                "channel_id": channel_id,
                "status": "running",
                "timeout_sec": int(timeout_sec),
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "error": None,
                "warning": None,
                "youtube_channel_id": None,
                "youtube_channel_title": None,
                "youtube_custom_url": None,
            }
            self._flows_by_channel[channel_id] = flow_state
            self._pending_states[state] = {
                "state": state,
                "flow_id": flow_id,
                "channel_id": channel_id,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
                "expires_at_mono": time.monotonic() + float(timeout_sec),
            }
            snapshot = dict(flow_state)

        return {
            "flow": snapshot,
            "auth_url": auth_url,
            "redirect_uri": redirect_uri,
            "state": state,
        }

    def consume_state(self, state: str) -> dict[str, Any] | None:
        cleaned = (state or "").strip()
        if not cleaned:
            return None
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            entry = self._pending_states.pop(cleaned, None)
            return dict(entry) if entry is not None else None

    def mark_completed(self, channel_id: str, *, result: dict[str, Any]) -> None:
        with self._lock:
            flow = self._flows_by_channel.get(channel_id)
            if flow is None:
                flow = {
                    "flow_id": uuid.uuid4().hex[:12],
                    "channel_id": channel_id,
                    "timeout_sec": int(DEFAULT_OAUTH_FLOW_TIMEOUT_SEC),
                    "started_at": _utc_now_iso(),
                }
                self._flows_by_channel[channel_id] = flow
            flow["status"] = "completed"
            flow["finished_at"] = _utc_now_iso()
            flow["error"] = None
            flow["warning"] = result.get("handle_warning")
            flow["youtube_channel_id"] = result.get("youtube_channel_id")
            flow["youtube_channel_title"] = result.get("youtube_channel_title")
            flow["youtube_custom_url"] = result.get("youtube_custom_url")

    def mark_failed(self, channel_id: str, *, error: str) -> None:
        with self._lock:
            flow = self._flows_by_channel.get(channel_id)
            if flow is None:
                flow = {
                    "flow_id": uuid.uuid4().hex[:12],
                    "channel_id": channel_id,
                    "timeout_sec": int(DEFAULT_OAUTH_FLOW_TIMEOUT_SEC),
                    "started_at": _utc_now_iso(),
                }
                self._flows_by_channel[channel_id] = flow
            flow["status"] = "failed"
            flow["finished_at"] = _utc_now_iso()
            flow["error"] = error
            flow["warning"] = None


def _render_oauth_callback_html(
    *,
    ok: bool,
    channel_id: str | None,
    title: str,
    message: str,
    warning: str | None = None,
    youtube_channel_title: str | None = None,
    youtube_custom_url: str | None = None,
) -> str:
    payload = {
        "type": "yt_oauth_result",
        "ok": ok,
        "channel_id": channel_id,
        "message": message,
        "warning": warning,
        "youtube_channel_title": youtube_channel_title,
        "youtube_custom_url": youtube_custom_url,
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    badge_color = "#10b981" if ok else "#f43f5e"
    badge_bg = "rgba(16,185,129,0.12)" if ok else "rgba(244,63,94,0.12)"
    warning_block = (
        f'<div class="warn"><strong>Advertencia:</strong> {html.escape(warning)}</div>'
        if warning
        else ""
    )
    auto_close_ms = 4000 if warning else (1600 if ok else 0)
    auto_close_js = (
        f"setTimeout(function() {{ window.close(); }}, {auto_close_ms});"
        if auto_close_ms > 0
        else ""
    )
    return f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)} · YT Story Lab</title>
  <style>
    body {{
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      background: #09090b; color: #f4f4f5;
      display: flex; min-height: 100vh; align-items: center; justify-content: center; padding: 24px;
    }}
    .card {{
      max-width: 480px; width: 100%; border-radius: 14px;
      border: 1px solid #27272a; background: #18181b; padding: 24px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.45);
    }}
    .badge {{
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      font-size: 12px; font-weight: 600; color: {badge_color}; background: {badge_bg};
      border: 1px solid {badge_color}; margin-bottom: 12px;
    }}
    h1 {{ margin: 0 0 10px; font-size: 18px; }}
    p {{ margin: 0 0 14px; font-size: 14px; line-height: 1.5; color: #d4d4d8; }}
    .warn {{
      margin: 12px 0; padding: 10px 12px; border-radius: 8px;
      background: rgba(245,158,11,0.14); border: 1px solid rgba(245,158,11,0.45);
      color: #fde68a; font-size: 13px; line-height: 1.45;
    }}
    button {{
      margin-top: 8px; padding: 8px 14px; border-radius: 8px; border: 1px solid #3f3f46;
      background: #27272a; color: #f4f4f5; font-size: 13px; cursor: pointer;
    }}
    button:hover {{ background: #3f3f46; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="badge">{"Conexión completada" if ok else "Error de conexión"}</div>
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(message)}</p>
    {warning_block}
    <button type="button" onclick="window.close()">Cerrar ventana</button>
  </div>
  <script>
    (function() {{
      var data = {payload_json};
      try {{
        if (window.opener && !window.opener.closed) {{
          window.opener.postMessage(data, "*");
        }}
      }} catch (e) {{}}
      {auto_close_js}
    }})();
  </script>
</body>
</html>"""


def create_app(
    *,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    assets_dir: str | Path = "assets",
    templates_dir: str | Path = "templates",
    prompts_dir: str | Path = "prompts",
    queues_dir: str | Path = "queues",
    credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
    db_path: str | Path | None = None,
    web_dist_dir: str | Path = Path("web/dist"),
    voice_preview_cache_dir: str | Path = DEFAULT_VOICE_PREVIEW_CACHE_DIR,
    worker: StudioWorker | None = None,
    upload_manager: UploadManager | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI local para revisión y aprobación de videos."""
    init_db(db_path)

    runs_root = Path(runs_dir)
    channels_root = Path(channels_dir)
    assets_root = Path(assets_dir)
    templates_root = Path(templates_dir)
    prompts_root = Path(prompts_dir)
    queues_root = Path(queues_dir)
    credentials_root = Path(credentials_dir)
    dist_root = Path(web_dist_dir)
    preview_cache_root = Path(voice_preview_cache_dir)
    tasks = BackgroundTaskRegistry()
    oauth_flows = OAuthFlowRegistry()
    gpu_image_lock = threading.Lock()
    studio_worker = worker or StudioWorker(
        runs_dir=runs_root,
        channels_dir=channels_root,
        db_path=db_path,
    )
    upload_mgr = upload_manager or UploadManager(
        runs_dir=runs_root,
        credentials_dir=credentials_root,
        db_path=db_path,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await studio_worker.start()
        await upload_mgr.start()
        try:
            yield
        finally:
            await upload_mgr.stop()
            await studio_worker.stop()

    api = FastAPI(
        title="yt-story-lab Studio UI",
        version="0.2.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    api.state.worker = studio_worker
    api.state.upload_manager = upload_mgr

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

        thumb_version: int | None = None
        if thumb_file is not None and thumb_file.is_file():
            thumb_version = int(thumb_file.stat().st_mtime * 1000)

        thumbnail_variants_payload: list[dict[str, Any]] = []
        if metadata is not None and metadata.thumbnail_variants:
            for variant in metadata.thumbnail_variants:
                rel_vpath = variant.path.replace("\\", "/").lstrip("/")
                v_file = run_dir / rel_vpath
                v_ver = int(v_file.stat().st_mtime * 1000) if v_file.is_file() else thumb_version
                v_url = f"/api/jobs/{job_id}/files/{rel_vpath}"
                if v_ver is not None:
                    v_url = f"{v_url}?v={v_ver}"
                thumbnail_variants_payload.append(
                    {
                        "index": variant.index,
                        "label": variant.label,
                        "path": rel_vpath,
                        "url": v_url,
                        "hook_text": variant.hook_text,
                        "template_id": variant.template_id,
                        "accent_color": variant.accent_color,
                    }
                )

        worker_state = studio_worker.get_job_state(job_id)
        effective_status = str(job_row["status"])
        effective_stage = job_row["current_stage"]
        if worker_state is not None and worker_state.get("status") in {"queued", "running"}:
            effective_status = str(worker_state["status"])
            if worker_state.get("stage"):
                effective_stage = str(worker_state["stage"])

        disk_usage_bytes = _path_size_bytes(run_dir)
        cleanable_bytes = sum(
            _path_size_bytes(t)
            for t in _collect_intermediate_targets(run_dir, include_final_video=False)
        )

        return {
            "job_id": job_id,
            "channel_id": job_row["channel_id"],
            "title": title,
            "title_options": list(metadata.title_options) if metadata is not None else [],
            "selected_title_index": metadata.selected_title_index if metadata is not None else 0,
            "status": effective_status,
            "current_stage": effective_stage,
            "test_mode": bool(job_row["test_mode"]),
            "duration_sec": duration_sec,
            "estimated_cost_usd": float(job_row.get("estimated_cost_usd") or 0.0),
            "disk_usage_bytes": disk_usage_bytes,
            "cleanable_bytes": cleanable_bytes,
            "created_at": job_row["created_at"],
            "updated_at": job_row["updated_at"],
            "error_message": job_row.get("error_message"),
            "youtube_video_id": youtube_video_id,
            "thumbnail_url": f"/api/jobs/{job_id}/media/thumbnail" if thumb_file is not None else None,
            "thumbnail_version": thumb_version,
            "thumbnail_hook": metadata.thumbnail_hook if metadata is not None else None,
            "thumbnail_variants": thumbnail_variants_payload,
            "selected_thumbnail_index": metadata.selected_thumbnail_index if metadata is not None else 0,
            "video_url": f"/api/jobs/{job_id}/media/video" if video_file.is_file() else None,
            "stages": stages,
            "active_task": active_task,
        }

    @api.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/api/catalog")
    def get_catalog() -> dict[str, Any]:
        return _scan_catalog(
            channels_root=channels_root,
            templates_root=templates_root,
            assets_root=assets_root,
            prompts_root=prompts_root,
        )

    @api.post("/api/jobs/create", status_code=201)
    async def create_and_enqueue_job(payload: CreateJobRequest) -> dict[str, Any]:
        base_slug = payload.base_channel.strip()
        if not base_slug or "/" in base_slug or "\\" in base_slug or ".." in base_slug:
            raise HTTPException(status_code=422, detail=[{
                "loc": ["body", "base_channel"],
                "msg": "Nombre de canal base inválido.",
                "type": "value_error",
            }])

        try:
            base_cfg, _ = load_channel_config(base_slug, channels_dir=channels_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Canal base no encontrado: {base_slug}") from exc
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        resolved_dict, recorded_overrides, target_duration_minutes, target_words = _apply_channel_overrides(
            base_cfg,
            payload,
        )

        try:
            resolved_cfg = ChannelConfig.model_validate(resolved_dict)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        prior_jobs = count_jobs_by_channel(resolved_cfg.channel_id, db_path=db_path)
        resolved_cfg, recorded_overrides = _resolve_channel_tts_voice(
            resolved_cfg,
            recorded_overrides,
            prior_channel_jobs=prior_jobs,
        )

        job_id = _next_unique_job_id(runs_root, db_path=db_path)

        try:
            job_run_config = JobRunConfig(
                job_id=job_id,
                base_channel=base_cfg.channel_id,
                resolved_channel_config=resolved_cfg,
                overrides=recorded_overrides,
                source_mode=payload.source_mode,
                custom_topic=_clean_optional_str(payload.custom_topic),
                custom_tone=_clean_optional_str(payload.custom_tone),
                target_duration_minutes=target_duration_minutes,
                target_words=target_words,
                pinned_reddit_post_id=_clean_optional_str(payload.pinned_reddit_post_id),
                pinned_reddit_post=payload.pinned_reddit_post,
                test_mode=payload.test_mode,
                pause_after_script=payload.pause_after_script,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        config_path = runs_root / job_id / JOB_CONFIG_FILENAME
        save_json_model(job_run_config, config_path)

        try:
            await studio_worker.enqueue(
                job_id=job_id,
                channel_id=resolved_cfg.channel_id,
                test_mode=payload.test_mode,
                pause_after_script=payload.pause_after_script,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "job_id": job_id,
            "status": "queued",
            "config": job_run_config.model_dump(mode="json"),
        }

    @api.post("/api/jobs/{job_id}/approve-script")
    async def approve_job_script(job_id: str) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        script_path = runs_root / safe_id / SCRIPT_FILENAME
        if not script_path.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"El job `{safe_id}` no tiene `{SCRIPT_FILENAME}` generado para aprobar.",
            )

        try:
            queue_item = await studio_worker.enqueue(
                job_id=safe_id,
                channel_id=str(job_row["channel_id"]),
                test_mode=bool(job_row.get("test_mode")),
                from_stage="audio",
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "job_id": safe_id,
            "status": "queued",
            "from_stage": "audio",
            "queue_item": queue_item,
        }

    @api.get("/api/jobs/{job_id}/script")
    def get_job_script(job_id: str) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id
        script_path = run_dir / SCRIPT_FILENAME
        if not script_path.is_file():
            error_detail = _read_job_error_detail(run_dir, job_row)
            if error_detail is not None:
                failed_stage = error_detail.get("stage") or "script"
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"El guión `{SCRIPT_FILENAME}` no se generó porque falló la etapa `{failed_stage}`:\n"
                        f"{error_detail['summary']}"
                    ),
                )
            raise HTTPException(
                status_code=404,
                detail=f"El guión `{SCRIPT_FILENAME}` todavía no existe para el job `{safe_id}`.",
            )

        try:
            script = load_json_model(ScriptDocument, script_path)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        return {
            "job_id": safe_id,
            "status": str(job_row["status"]),
            "script": script.model_dump(mode="json"),
            "stats": _compute_script_stats(script),
            "scenes_media": _build_script_scenes_media(safe_id, run_dir, script),
        }

    @api.patch("/api/jobs/{job_id}/script")
    def patch_job_script(job_id: str, payload: ScriptPatchRequest) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id
        script_path = run_dir / SCRIPT_FILENAME
        if not script_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"El guión `{SCRIPT_FILENAME}` todavía no existe para el job `{safe_id}`.",
            )

        try:
            current = load_json_model(ScriptDocument, script_path)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        updated_data = current.model_dump(mode="python")

        if payload.title is not None:
            updated_data["title"] = payload.title
        if payload.language is not None:
            updated_data["language"] = payload.language
        if payload.target_duration_sec is not None:
            updated_data["target_duration_sec"] = payload.target_duration_sec

        if payload.scenes is not None:
            updated_data["scenes"] = payload.scenes
        elif payload.patches is not None:
            scenes_by_id: dict[int, dict[str, Any]] = {
                int(scene["scene_id"]): dict(scene) for scene in updated_data["scenes"]
            }
            for patch_idx, scene_patch in enumerate(payload.patches):
                target_scene = scenes_by_id.get(scene_patch.scene_id)
                if target_scene is None:
                    raise HTTPException(
                        status_code=422,
                        detail=[
                            {
                                "loc": ["body", "patches", patch_idx, "scene_id"],
                                "msg": f"Escena {scene_patch.scene_id} no existe en el guión.",
                                "type": "value_error",
                            }
                        ],
                    )
                for field_name in scene_patch.model_fields_set:
                    if field_name == "scene_id":
                        continue
                    target_scene[field_name] = getattr(scene_patch, field_name)
            updated_data["scenes"] = [
                scenes_by_id[int(scene["scene_id"])] for scene in updated_data["scenes"]
            ]

        try:
            validated = ScriptDocument.model_validate(updated_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        if is_spanish_language(validated.language):
            # Un diálogo editado con `'...'` perdería las comillas al generar voz y subtítulos.
            validated = validated.model_copy(
                update={
                    "scenes": [
                        sc.model_copy(
                            update={"narration_text": normalize_spanish_dialogue_quotes(sc.narration_text)}
                        )
                        for sc in validated.scenes
                    ]
                }
            )

        narration_changed = len(current.scenes) != len(validated.scenes)
        visuals_changed = len(current.scenes) != len(validated.scenes)
        if not narration_changed:
            for old_scene, new_scene in zip(current.scenes, validated.scenes):
                if (
                    old_scene.narration_text != new_scene.narration_text
                    or old_scene.pause_after_ms != new_scene.pause_after_ms
                ):
                    narration_changed = True
                if (
                    old_scene.visual_prompt != new_scene.visual_prompt
                    or old_scene.mood != new_scene.mood
                ):
                    visuals_changed = True

        backup_created = _ensure_script_backup(run_dir, script_path)
        save_json_model(validated, script_path)

        return {
            "job_id": safe_id,
            "status": str(job_row["status"]),
            "script": validated.model_dump(mode="json"),
            "stats": _compute_script_stats(validated),
            "narration_changed": narration_changed,
            "visuals_changed": visuals_changed,
            "backup_created": backup_created,
        }

    @api.post("/api/jobs/{job_id}/scenes/{scene_id}/regenerate-image")
    def regenerate_scene_image_endpoint(
        job_id: str,
        scene_id: int,
        payload: RegenerateSceneImageRequest | None = None,
    ) -> dict[str, Any]:
        if scene_id < 1:
            raise HTTPException(status_code=400, detail="`scene_id` debe ser >= 1.")

        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id
        script_path = run_dir / SCRIPT_FILENAME
        if not script_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"El guión `{SCRIPT_FILENAME}` todavía no existe para el job `{safe_id}`.",
            )

        try:
            script = load_json_model(ScriptDocument, script_path)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        target_idx = next(
            (idx for idx, sc in enumerate(script.scenes) if sc.scene_id == scene_id),
            None,
        )
        if target_idx is None:
            raise HTTPException(
                status_code=404,
                detail=f"La escena #{scene_id} no existe en `{SCRIPT_FILENAME}`.",
            )

        req_payload = payload or RegenerateSceneImageRequest()
        target_scene = script.scenes[target_idx]

        # Si viene un nuevo visual_prompt, validarlo y persistirlo atómicamente en 02_script.json
        if req_payload.visual_prompt is not None:
            cleaned_prompt = req_payload.visual_prompt.strip()
            if not cleaned_prompt:
                raise HTTPException(
                    status_code=422,
                    detail=[
                        {
                            "loc": ["body", "visual_prompt"],
                            "msg": "El `visual_prompt` no puede estar vacío.",
                            "type": "value_error",
                        }
                    ],
                )
            if cleaned_prompt != target_scene.visual_prompt:
                updated_scenes = [sc.model_dump(mode="python") for sc in script.scenes]
                updated_scenes[target_idx]["visual_prompt"] = cleaned_prompt
                updated_dict = script.model_dump(mode="python")
                updated_dict["scenes"] = updated_scenes
                try:
                    script = ScriptDocument.model_validate(updated_dict)
                except ValidationError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=_serialize_validation_errors(exc),
                    ) from exc
                _ensure_script_backup(run_dir, script_path)
                save_json_model(script, script_path)
                target_scene = script.scenes[target_idx]

        channel_cfg: ChannelConfig | None = None
        try:
            channel_cfg, _ = load_effective_channel_config(
                run_dir,
                str(job_row["channel_id"]),
                channels_dir=channels_root,
            )
        except Exception:
            channel_cfg = None

        width, height = (1920, 1080)
        if channel_cfg is not None:
            try:
                width, height = parse_resolution(channel_cfg.visual.resolution)
            except ValueError:
                width, height = (1920, 1080)

        try:
            provider = build_image_provider(
                channel_cfg,
                fallback_to_mock=bool(job_row.get("test_mode")),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        uses_local_gpu = _is_local_gpu_image_provider(provider)
        lock_acquired = False
        if uses_local_gpu:
            if studio_worker.worker_status == "busy":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Hay un job pesado ejecutándose en el worker. Esperá a que termine "
                        "antes de regenerar con proveedor de GPU local para no saturar la VRAM."
                    ),
                )
            lock_acquired = gpu_image_lock.acquire(blocking=False)
            if not lock_acquired:
                raise HTTPException(
                    status_code=409,
                    detail="Ya hay una regeneración de imagen usando la GPU local en curso. Reintentá en unos segundos.",
                )

        try:
            result = generate_scene_image(
                provider,
                run_dir=run_dir,
                scene_id=scene_id,
                prompt=target_scene.visual_prompt,
                width=width,
                height=height,
                seed=req_payload.seed,
                mood=target_scene.mood,
                force=True,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"No se pudo regenerar la imagen de la escena #{scene_id}: {exc}",
            ) from exc
        finally:
            if lock_acquired:
                gpu_image_lock.release()

        # Invalidar únicamente el clip cacheado de esta escena para que el próximo re-render solo la regenere a ella
        scene_clip = run_dir / "tmp_clips" / f"clip_{scene_id:04d}.mp4"
        if scene_clip.is_file():
            scene_clip.unlink(missing_ok=True)

        cost_val = round(float(result.cost_usd), 8)
        if cost_val > 0:
            prev_cost = float(job_row.get("estimated_cost_usd") or 0.0)
            update_job_stage(
                safe_id,
                estimated_cost_usd=round(prev_cost + cost_val, 8),
                db_path=db_path,
            )

        updated_at = int(result.path.stat().st_mtime * 1000)
        rel_path = f"scenes/{result.path.name}"
        return {
            "scene_id": scene_id,
            "visual_prompt": target_scene.visual_prompt,
            "image_url": f"/api/jobs/{safe_id}/files/{rel_path}?t={updated_at}",
            "updated_at": updated_at,
            "cost_usd": cost_val,
        }

    @api.post("/api/jobs/{job_id}/rerender")
    async def rerender_job_from_stage(
        job_id: str,
        payload: RerenderJobRequest,
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id
        from_stage = payload.from_stage

        script_path = run_dir / SCRIPT_FILENAME
        audio_manifest_path = run_dir / AUDIO_MANIFEST_FILENAME
        video_manifest_path = run_dir / VIDEO_MANIFEST_FILENAME
        final_video_path = run_dir / FINAL_VIDEO_FILENAME

        if not script_path.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Falta `{SCRIPT_FILENAME}`. No se puede re-renderizar desde `{from_stage}` sin guión.",
            )

        if from_stage in {"video", "package"}:
            if not audio_manifest_path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Falta `{AUDIO_MANIFEST_FILENAME}`. Ejecutá la etapa `audio` antes de re-renderizar `{from_stage}`.",
                )
            audio_manifest = _try_load_model(AudioManifest, audio_manifest_path)
            if audio_manifest is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"`{AUDIO_MANIFEST_FILENAME}` es inválido. Re-generá el audio primero.",
                )
            master_audio = Path(audio_manifest.master_audio_path)
            fallback_audio = run_dir / MASTER_AUDIO_FILENAME
            if not master_audio.is_file() and not fallback_audio.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Falta `{MASTER_AUDIO_FILENAME}`. Ejecutá la etapa `audio` antes de re-renderizar `{from_stage}`.",
                )

        if from_stage == "package":
            if not final_video_path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Falta `{FINAL_VIDEO_FILENAME}`. Ejecutá la etapa `video` antes de re-renderizar `package`.",
                )

        # Invalidar únicamente los manifiestos necesarios para re-ejecutar desde `from_stage`
        # sin forzar la regeneración de imágenes existentes en `scenes/`.
        if from_stage == "audio":
            audio_manifest_path.unlink(missing_ok=True)
            video_manifest_path.unlink(missing_ok=True)
            tmp_clips_dir = run_dir / "tmp_clips"
            if tmp_clips_dir.is_dir():
                shutil.rmtree(tmp_clips_dir, ignore_errors=True)
        elif from_stage == "video":
            video_manifest_path.unlink(missing_ok=True)
        elif from_stage == "package":
            (run_dir / METADATA_FILENAME).unlink(missing_ok=True)

        try:
            custom_cmd = (
                studio_worker.build_cli_command(
                    job_id=safe_id,
                    channel_id=str(job_row["channel_id"]),
                    test_mode=bool(job_row.get("test_mode")),
                    from_stage=from_stage,
                    ignore_stale_checkpoint=True,
                )
                if payload.ignore_stale_checkpoint
                else None
            )
            await studio_worker.enqueue(
                job_id=safe_id,
                channel_id=str(job_row["channel_id"]),
                command=custom_cmd,
                test_mode=bool(job_row.get("test_mode")),
                from_stage=from_stage,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "job_id": safe_id,
            "status": "queued",
            "from_stage": from_stage,
        }

    @api.post("/api/jobs/{job_id}/retry")
    async def retry_failed_job(job_id: str) -> dict[str, Any]:
        """Reencola un job fallido desde la primera etapa incompleta sin borrar artefactos válidos."""
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        script_ok = _try_load_model(ScriptDocument, run_dir / SCRIPT_FILENAME) is not None
        audio_ok = _try_load_model(AudioManifest, run_dir / AUDIO_MANIFEST_FILENAME) is not None
        video_manifest_ok = _try_load_model(VideoManifest, run_dir / VIDEO_MANIFEST_FILENAME) is not None
        video_ok = video_manifest_ok and (run_dir / FINAL_VIDEO_FILENAME).is_file()
        metadata_ok = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME) is not None

        if not script_ok:
            from_stage = "script"
        elif not audio_ok:
            from_stage = "audio"
        elif not video_ok:
            from_stage = "video"
        elif not metadata_ok:
            from_stage = "package_metadata"
        else:
            from_stage = "package_thumbnails"

        try:
            await studio_worker.enqueue(
                job_id=safe_id,
                channel_id=str(job_row["channel_id"]),
                test_mode=bool(job_row.get("test_mode")),
                force=False,
                from_stage=from_stage,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "job_id": safe_id,
            "status": "queued",
            "from_stage": from_stage,
        }

    @api.get("/api/sources/reddit/search")
    def reddit_search(
        subreddit: str = Query(..., min_length=1),
        sort: Literal["hot", "top", "new"] = "top",
        time_filter: Literal["day", "week", "month", "year", "all"] = "week",
        limit: int = Query(default=15, ge=1, le=50),
        min_words: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        try:
            raw_posts = search_reddit_posts(
                subreddit,
                sort=sort,
                time_filter=time_filter,
                limit=limit,
                min_words=min_words,
            )
        except (ValueError, ImportError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else 502
            if status_code == 429:
                msg = "Reddit devolvió rate limit (429). Esperá unos segundos y reintentá."
            elif status_code == 403:
                msg = (
                    "Reddit bloqueó la petición (403). Configurá `REDDIT_MODE=arctic_shift` "
                    "o credenciales `praw` en `.env`."
                )
            elif status_code == 404:
                msg = f"No se encontró el subreddit `r/{subreddit}` en Reddit."
            else:
                msg = f"Error HTTP {status_code} al consultar Reddit."
            raise HTTPException(status_code=502, detail=msg) from exc
        except (httpx.HTTPError, OSError) as exc:
            raise HTTPException(status_code=502, detail=f"Error de red al consultar Reddit: {exc}") from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"No se pudo consultar Reddit: {exc}") from exc

        used_ids = get_processed_source_ids("reddit", db_path=db_path)
        enriched_posts: list[dict[str, Any]] = []
        for post in raw_posts:
            post_id = str(post["id"])
            bare_id = post_id.removeprefix("t3_")
            already_used = (
                post_id in used_ids
                or bare_id in used_ids
                or f"t3_{bare_id}" in used_ids
            )
            enriched_posts.append({**post, "already_used": already_used})

        return {
            "subreddit": subreddit.strip().removeprefix("r/").removeprefix("/r/").strip("/"),
            "sort": sort,
            "time_filter": time_filter,
            "posts": enriched_posts,
        }

    @api.get("/api/tts/voices")
    def list_tts_voices(
        provider: str | None = Query(default=None),
        language: str | None = Query(default=None),
    ) -> dict[str, Any]:
        voices = get_curated_tts_voices(provider=provider, language=language)
        return {
            "voices": voices,
            "count": len(voices),
        }

    @api.post("/api/tts/preview")
    def generate_tts_preview(payload: TTSPreviewRequest) -> dict[str, Any]:
        sample_text = _resolve_voice_preview_text(payload.language, payload.text)
        cache_key = _voice_preview_cache_key(
            payload.provider,
            payload.voice,
            payload.language,
            sample_text,
            speed=payload.speed,
        )
        preview_cache_root.mkdir(parents=True, exist_ok=True)

        mp3_path = preview_cache_root / f"{cache_key}.mp3"
        wav_path = preview_cache_root / f"{cache_key}.wav"

        if mp3_path.is_file() and mp3_path.stat().st_size > 0:
            return {
                "url": f"/api/tts/preview/{cache_key}",
                "cached": True,
                "content_type": "audio/mpeg",
            }
        if wav_path.is_file() and wav_path.stat().st_size > 0:
            return {
                "url": f"/api/tts/preview/{cache_key}",
                "cached": True,
                "content_type": "audio/wav",
            }

        try:
            tts_provider = build_tts_provider(payload.provider, language=payload.language)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_key}_", suffix=".wav", dir=preview_cache_root)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tts_provider.synthesize(sample_text, payload.voice.strip(), tmp_path, speed=payload.speed)
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise RuntimeError("El proveedor TTS no generó audio válido para el preview.")
            os.replace(tmp_path, wav_path)
        except (ValueError, NotImplementedError) as exc:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=502, detail=f"Error al generar preview TTS: {exc}") from exc

        return {
            "url": f"/api/tts/preview/{cache_key}",
            "cached": False,
            "content_type": "audio/wav",
        }

    @api.get("/api/tts/preview/{cache_key}")
    def get_tts_preview(cache_key: str) -> FileResponse:
        if not CACHE_KEY_PATTERN.match(cache_key):
            raise HTTPException(status_code=400, detail="Clave de caché de preview inválida.")

        mp3_path = preview_cache_root / f"{cache_key}.mp3"
        if mp3_path.is_file() and mp3_path.stat().st_size > 0:
            return FileResponse(path=mp3_path, media_type="audio/mpeg", filename=mp3_path.name)

        wav_path = preview_cache_root / f"{cache_key}.wav"
        if wav_path.is_file() and wav_path.stat().st_size > 0:
            return FileResponse(path=wav_path, media_type="audio/wav", filename=wav_path.name)

        raise HTTPException(status_code=404, detail="Preview de voz no encontrado en caché.")

    @api.get("/api/assets/music/{filename:path}")
    def get_music_asset(filename: str) -> FileResponse:
        asset_path = _resolve_safe_asset(assets_root / "music", filename)
        return FileResponse(
            path=asset_path,
            media_type=_guess_media_type(asset_path, "audio/wav"),
            filename=asset_path.name,
        )

    @api.get("/api/assets/loops/{filename:path}")
    def get_loop_asset(filename: str) -> FileResponse:
        asset_path = _resolve_safe_asset(assets_root / "loops", filename)
        return FileResponse(
            path=asset_path,
            media_type=_guess_media_type(asset_path, "video/mp4"),
            filename=asset_path.name,
        )

    @api.post("/api/assets/music/upload", status_code=201)
    async def upload_music_asset(file: UploadFile = File(...)) -> dict[str, Any]:
        safe_name, _ = _sanitize_upload_filename(file.filename or "", MUSIC_UPLOAD_EXTENSIONS)
        data = await file.read(MAX_MUSIC_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")
        if len(data) > MAX_MUSIC_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="El archivo de audio supera el límite máximo permitido de 30 MB.",
            )

        target = assets_root / "music" / safe_name
        if target.exists():
            stem = target.stem
            ext = target.suffix
            target = assets_root / "music" / f"{stem}_{int(time.time())}{ext}"
            safe_name = target.name

        _atomic_copy_bytes(data, target)
        return {
            "filename": safe_name,
            "size_bytes": len(data),
            "url": f"/api/assets/music/{safe_name}",
        }

    @api.post("/api/assets/loops/upload", status_code=201)
    async def upload_loop_asset(file: UploadFile = File(...)) -> dict[str, Any]:
        safe_name, _ = _sanitize_upload_filename(file.filename or "", LOOP_UPLOAD_EXTENSIONS)
        data = await file.read(MAX_LOOP_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="El archivo de loop está vacío.")
        if len(data) > MAX_LOOP_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="El archivo de loop supera el límite máximo permitido de 100 MB.",
            )

        target = assets_root / "loops" / safe_name
        if target.exists():
            stem = target.stem
            ext = target.suffix
            target = assets_root / "loops" / f"{stem}_{int(time.time())}{ext}"
            safe_name = target.name

        _atomic_copy_bytes(data, target)
        return {
            "filename": safe_name,
            "size_bytes": len(data),
            "media_type": _guess_media_type(target, "video/mp4"),
            "url": f"/api/assets/loops/{safe_name}",
        }

    # -----------------------------------------------------------------------
    # Fase E — CRUD de Canales (`channels/*.yaml`)
    # -----------------------------------------------------------------------

    def _load_channels_summary() -> list[tuple[str, str]]:
        """Devuelve lista ordenada de `(channel_id, display_name)` para todos los canales válidos."""
        logger = get_logger(__name__)
        found: list[tuple[str, str]] = []
        if channels_root.is_dir():
            for yaml_path in sorted(channels_root.glob("*.yaml")):
                try:
                    cfg, _ = load_channel_config(yaml_path, channels_dir=channels_root)
                    found.append((cfg.channel_id, cfg.name))
                except Exception as exc:
                    logger.warning("Canal inválido omitido (%s): %s", yaml_path.name, exc)
        return found

    def _build_quota_summary() -> dict[str, Any]:
        """Calcula la cuota diaria por canal y por proyecto GCP desde SQLite + `credentials/`."""
        daily_stats = get_daily_upload_stats(db_path=db_path)
        by_channel_stats: dict[str, dict[str, int]] = daily_stats["by_channel"]
        by_project_stats: dict[str, dict[str, int]] = daily_stats["by_project"]

        channels_info = _load_channels_summary()
        project_to_channels: dict[str, list[str]] = {}
        channel_to_project: dict[str, str | None] = {}

        for cid, _display_name in channels_info:
            project_key = get_gcp_project_key(cid, credentials_dir=credentials_root)
            channel_to_project[cid] = project_key
            if project_key is not None:
                project_to_channels.setdefault(project_key, []).append(cid)

        channels_quota: dict[str, dict[str, Any]] = {}
        for cid, display_name in channels_info:
            project_key = channel_to_project[cid]
            ch_stat = by_channel_stats.get(cid, {"uploads": 0, "quota_units": 0})
            if project_key is not None:
                proj_stat = by_project_stats.get(project_key, {"uploads": 0, "quota_units": 0})
                uploads_today = int(proj_stat["uploads"])
                quota_units_today = int(proj_stat["quota_units"])
                shared_channels = [other for other in project_to_channels.get(project_key, []) if other != cid]
            else:
                uploads_today = int(ch_stat["uploads"])
                quota_units_today = int(ch_stat["quota_units"])
                shared_channels = []

            channels_quota[cid] = {
                "channel_id": cid,
                "display_name": display_name,
                "gcp_project_key": project_key,
                "uploads_today": uploads_today,
                "channel_uploads_today": int(ch_stat["uploads"]),
                "quota_units_today": quota_units_today,
                "daily_limit_estimate": YOUTUBE_DAILY_VIDEOS_ESTIMATE,
                "daily_quota_limit": YOUTUBE_DAILY_QUOTA_LIMIT,
                "remaining_today": max(0, YOUTUBE_DAILY_VIDEOS_ESTIMATE - uploads_today),
                "shared_quota_channels": shared_channels,
            }

        projects_summary: list[dict[str, Any]] = []
        for project_key, members in sorted(project_to_channels.items()):
            proj_stat = by_project_stats.get(project_key, {"uploads": 0, "quota_units": 0})
            uploads_today = int(proj_stat["uploads"])
            projects_summary.append(
                {
                    "gcp_project_key": project_key,
                    "channels": list(members),
                    "shared": len(members) > 1,
                    "uploads_today": uploads_today,
                    "quota_units_today": int(proj_stat["quota_units"]),
                    "daily_limit_estimate": YOUTUBE_DAILY_VIDEOS_ESTIMATE,
                    "daily_quota_limit": YOUTUBE_DAILY_QUOTA_LIMIT,
                    "remaining_today": max(0, YOUTUBE_DAILY_VIDEOS_ESTIMATE - uploads_today),
                }
            )

        return {
            "date_utc": daily_stats["date_utc"],
            "channels": channels_quota,
            "projects": projects_summary,
        }

    def _load_expected_youtube_handles() -> dict[str, str | None]:
        handles: dict[str, str | None] = {}
        if channels_root.is_dir():
            for yaml_path in sorted(channels_root.glob("*.yaml")):
                try:
                    cfg, _ = load_channel_config(yaml_path, channels_dir=channels_root)
                    handles[cfg.channel_id] = normalize_youtube_handle(cfg.expected_youtube_handle)
                except Exception:
                    continue
        return handles

    @api.get("/api/channels/auth-status")
    async def get_channels_auth_status() -> dict[str, Any]:
        channels_info = _load_channels_summary()
        expected_handles = _load_expected_youtube_handles()
        quota_summary = _build_quota_summary()
        channels_quota = quota_summary["channels"]
        redirect_uri = get_oauth_redirect_uri()

        inspections = await asyncio.gather(
            *(
                asyncio.to_thread(
                    inspect_channel_oauth_status,
                    cid,
                    credentials_dir=credentials_root,
                )
                for cid, _name in channels_info
            )
        )

        items: list[dict[str, Any]] = []
        for (cid, display_name), diag in zip(channels_info, inspections):
            q = channels_quota[cid]
            expected_handle = expected_handles.get(cid)
            yt_custom_url = diag.get("youtube_custom_url")
            handle_mismatch, handle_warning = check_expected_handle_mismatch(
                yt_custom_url,
                expected_handle,
            )
            items.append(
                {
                    "channel_id": cid,
                    "display_name": display_name,
                    "has_client_secret": bool(diag["has_client_secret"]),
                    "has_token": bool(diag["has_token"]),
                    "has_refresh_token": bool(diag.get("has_refresh_token", False)),
                    "status": diag["status"],
                    "error": diag.get("error"),
                    "youtube_channel_id": diag.get("youtube_channel_id"),
                    "youtube_channel_title": diag.get("youtube_channel_title"),
                    "youtube_custom_url": yt_custom_url,
                    "connected_at": diag.get("connected_at"),
                    "expected_youtube_handle": expected_handle,
                    "handle_mismatch": handle_mismatch,
                    "handle_warning": handle_warning,
                    "gcp_project_key": q["gcp_project_key"],
                    "uploads_today": q["uploads_today"],
                    "channel_uploads_today": q["channel_uploads_today"],
                    "quota_units_today": q["quota_units_today"],
                    "daily_limit_estimate": q["daily_limit_estimate"],
                    "remaining_today": q["remaining_today"],
                    "shared_quota_channels": q["shared_quota_channels"],
                    "auth_flow": oauth_flows.get(cid),
                }
            )

        return {
            "date_utc": quota_summary["date_utc"],
            "redirect_uri": redirect_uri,
            "channels": items,
            "projects": quota_summary["projects"],
        }

    @api.post("/api/channels/{slug}/auth/start", status_code=202)
    def start_channel_oauth_endpoint(
        slug: str,
        force: bool = Query(default=False, description="Si es true, reemplaza un flujo OAuth pendiente anterior."),
    ) -> dict[str, Any]:
        clean_slug = _validate_channel_slug(slug)
        channel_yaml = channels_root / f"{clean_slug}.yaml"
        if not channel_yaml.is_file():
            raise HTTPException(status_code=404, detail=f"Canal no encontrado: {clean_slug}")

        client_secret_path = resolve_client_secret_path(clean_slug, credentials_root)
        if client_secret_path is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Falta el archivo `{SHARED_CLIENT_SECRET_FILENAME}` (o `{clean_slug}_client_secret.json`) "
                    f"en `{credentials_root}`. Descargá tus credenciales OAuth 2.0 desde Google Cloud Console "
                    "y guardalas ahí antes de conectar."
                ),
            )

        redirect_uri = get_oauth_redirect_uri()
        started = oauth_flows.start_web_flow(
            clean_slug,
            credentials_dir=credentials_root,
            redirect_uri=redirect_uri,
            timeout_sec=DEFAULT_OAUTH_FLOW_TIMEOUT_SEC,
            force=force,
        )
        return {
            "channel_id": clean_slug,
            "status": "started",
            "timeout_sec": int(DEFAULT_OAUTH_FLOW_TIMEOUT_SEC),
            "auth_url": started["auth_url"],
            "redirect_uri": started["redirect_uri"],
            "flow": started["flow"],
        }

    @api.get("/api/auth/youtube/callback", response_class=HTMLResponse)
    async def youtube_oauth_callback_endpoint(
        state: str = Query(default=""),
        code: str = Query(default=""),
        error: str = Query(default=""),
        error_description: str = Query(default=""),
    ) -> HTMLResponse:
        logger = get_logger(__name__)
        pending = oauth_flows.consume_state(state)
        if pending is None:
            msg = (
                "El parámetro `state` de OAuth es inválido o expiró. "
                "Cerrá esta ventana y volvé a hacer clic en '+ Conectar' desde el tablero."
            )
            return HTMLResponse(
                content=_render_oauth_callback_html(
                    ok=False,
                    channel_id=None,
                    title="Sesión OAuth inválida o expirada",
                    message=msg,
                ),
                status_code=400,
            )

        channel_id = str(pending["channel_id"])
        redirect_uri = str(pending["redirect_uri"])
        code_verifier = pending.get("code_verifier")

        if error.strip():
            detail = f"Autorización cancelada o rechazada por Google ({error.strip()})"
            if error_description.strip():
                detail = f"{detail}: {error_description.strip()}"
            oauth_flows.mark_failed(channel_id, error=detail)
            return HTMLResponse(
                content=_render_oauth_callback_html(
                    ok=False,
                    channel_id=channel_id,
                    title=f"No se pudo conectar {channel_id}",
                    message=detail,
                ),
                status_code=400,
            )

        if not code.strip():
            detail = "Google no devolvió el código de autorización (`code`)."
            oauth_flows.mark_failed(channel_id, error=detail)
            return HTMLResponse(
                content=_render_oauth_callback_html(
                    ok=False,
                    channel_id=channel_id,
                    title=f"Error al conectar {channel_id}",
                    message=detail,
                ),
                status_code=400,
            )

        expected_handles = _load_expected_youtube_handles()
        display_names = dict(_load_channels_summary())

        try:
            result = await asyncio.to_thread(
                complete_channel_oauth_callback,
                channel_id,
                code=code.strip(),
                redirect_uri=redirect_uri,
                code_verifier=code_verifier,
                credentials_dir=credentials_root,
                expected_youtube_handle=expected_handles.get(channel_id),
                channel_display_names=display_names,
            )
        except DuplicateYouTubeChannelError as exc:
            logger.warning("Rechazada vinculación duplicada para canal=%s: %s", channel_id, exc)
            oauth_flows.mark_failed(channel_id, error=str(exc))
            return HTMLResponse(
                content=_render_oauth_callback_html(
                    ok=False,
                    channel_id=channel_id,
                    title="Cuenta de Marca duplicada",
                    message=str(exc),
                ),
                status_code=409,
            )
        except Exception as exc:
            logger.exception("Error completando callback OAuth para canal=%s", channel_id)
            oauth_flows.mark_failed(channel_id, error=str(exc))
            return HTMLResponse(
                content=_render_oauth_callback_html(
                    ok=False,
                    channel_id=channel_id,
                    title=f"Error al conectar {channel_id}",
                    message=str(exc),
                ),
                status_code=400,
            )

        oauth_flows.mark_completed(channel_id, result=result)
        yt_title = result.get("youtube_channel_title") or channel_id
        yt_handle = result.get("youtube_custom_url")
        label = f"{yt_title} ({yt_handle})" if yt_handle else yt_title
        return HTMLResponse(
            content=_render_oauth_callback_html(
                ok=True,
                channel_id=channel_id,
                title=f"✓ {label}",
                message=f"Canal de YouTube vinculado correctamente al slot `{channel_id}`.",
                warning=result.get("handle_warning"),
                youtube_channel_title=result.get("youtube_channel_title"),
                youtube_custom_url=yt_handle,
            ),
            status_code=200,
        )

    @api.delete("/api/channels/{slug}/auth")
    def disconnect_channel_oauth_endpoint(slug: str) -> dict[str, Any]:
        clean_slug = _validate_channel_slug(slug)
        channel_yaml = channels_root / f"{clean_slug}.yaml"
        if not channel_yaml.is_file():
            raise HTTPException(status_code=404, detail=f"Canal no encontrado: {clean_slug}")

        removed = disconnect_channel_oauth(clean_slug, credentials_dir=credentials_root)
        oauth_flows.clear(clean_slug)
        return {
            "channel_id": clean_slug,
            "status": "disconnected",
            "removed": removed,
        }

    @api.get("/api/channels")
    def list_channels_endpoint() -> dict[str, Any]:
        from src.audio_master import list_channel_music_tracks
        from src.video_render import list_gameplay_background_clips

        logger = get_logger(__name__)
        items: list[dict[str, Any]] = []
        if channels_root.is_dir():
            for yaml_path in sorted(channels_root.glob("*.yaml")):
                try:
                    raw_yaml = yaml_path.read_text(encoding="utf-8")
                    cfg, _ = load_channel_config(yaml_path, channels_dir=channels_root)
                    gameplay_clips = list_gameplay_background_clips(cfg.visual.gameplay_backgrounds_dir)
                    music_tracks = list_channel_music_tracks(cfg.audio.music_dir)
                    items.append(
                        {
                            "slug": yaml_path.stem,
                            "filename": yaml_path.name,
                            "config": cfg.model_dump(mode="json"),
                            "raw_yaml": raw_yaml,
                            "assets_status": {
                                "gameplay_backgrounds_dir": cfg.visual.gameplay_backgrounds_dir,
                                "gameplay_backgrounds_count": len(gameplay_clips),
                                "music_dir": cfg.audio.music_dir,
                                "music_dir_tracks_count": len(music_tracks),
                            },
                        }
                    )
                except Exception as exc:
                    logger.warning("Canal inválido omitido (%s): %s", yaml_path.name, exc)
        return {"channels": items}

    @api.post("/api/channels", status_code=201)
    def create_channel_endpoint(payload: CreateChannelRequest) -> dict[str, Any]:
        slug = _validate_channel_slug(payload.slug)
        target = channels_root / f"{slug}.yaml"
        if target.exists():
            raise HTTPException(
                status_code=409,
                detail=f"El canal `{slug}` ya existe en `channels/{slug}.yaml`.",
            )

        cfg_data = copy.deepcopy(payload.config)
        cfg_data["channel_id"] = slug
        try:
            validated = ChannelConfig.model_validate(cfg_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        yaml_text = _dump_channel_yaml(validated)
        _atomic_write_text(yaml_text, target)
        return {
            "slug": slug,
            "filename": target.name,
            "config": validated.model_dump(mode="json"),
            "raw_yaml": yaml_text,
        }

    @api.put("/api/channels/{slug}")
    def update_channel_endpoint(slug: str, body: dict[str, Any]) -> dict[str, Any]:
        clean_slug = _validate_channel_slug(slug)
        target = channels_root / f"{clean_slug}.yaml"
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Canal no encontrado: {clean_slug}")

        raw_cfg = body.get("config") if isinstance(body.get("config"), dict) else body
        if not isinstance(raw_cfg, dict):
            raise HTTPException(status_code=422, detail="El cuerpo debe contener la configuración del canal.")

        cfg_data = copy.deepcopy(raw_cfg)
        cfg_data["channel_id"] = clean_slug
        try:
            validated = ChannelConfig.model_validate(cfg_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        yaml_text = _dump_channel_yaml(validated)
        _atomic_write_text(yaml_text, target)
        return {
            "slug": clean_slug,
            "filename": target.name,
            "config": validated.model_dump(mode="json"),
            "raw_yaml": yaml_text,
        }

    @api.post("/api/channels/{slug}/clone", status_code=201)
    def clone_channel_endpoint(slug: str, payload: CloneChannelRequest) -> dict[str, Any]:
        src_slug = _validate_channel_slug(slug)
        src_path = channels_root / f"{src_slug}.yaml"
        if not src_path.is_file():
            raise HTTPException(status_code=404, detail=f"Canal origen no encontrado: {src_slug}")

        new_slug = _validate_channel_slug(payload.new_slug)
        dst_path = channels_root / f"{new_slug}.yaml"
        if dst_path.exists():
            raise HTTPException(
                status_code=409,
                detail=f"El canal destino `{new_slug}` ya existe.",
            )

        src_cfg, _ = load_channel_config(src_path, channels_dir=channels_root)
        cloned_data = copy.deepcopy(src_cfg.model_dump(mode="python"))
        cloned_data["channel_id"] = new_slug
        if payload.new_name and payload.new_name.strip():
            cloned_data["name"] = payload.new_name.strip()
        else:
            cloned_data["name"] = f"{src_cfg.name} (Copia)"

        try:
            validated = ChannelConfig.model_validate(cloned_data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

        yaml_text = _dump_channel_yaml(validated)
        _atomic_write_text(yaml_text, dst_path)
        return {
            "slug": new_slug,
            "filename": dst_path.name,
            "config": validated.model_dump(mode="json"),
            "raw_yaml": yaml_text,
        }

    @api.delete("/api/channels/{slug}")
    def delete_channel_endpoint(slug: str) -> dict[str, Any]:
        clean_slug = _validate_channel_slug(slug)
        target = channels_root / f"{clean_slug}.yaml"
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Canal no encontrado: {clean_slug}")

        existing_yamls = [p for p in channels_root.glob("*.yaml") if p.is_file()]
        if len(existing_yamls) <= 1:
            raise HTTPException(
                status_code=400,
                detail="No se puede eliminar el último canal restante del proyecto.",
            )

        target.unlink()
        return {"deleted": True, "slug": clean_slug}

    # -----------------------------------------------------------------------
    # Fase E — Editor de Prompts (`prompts/*.md`)
    # -----------------------------------------------------------------------

    @api.get("/api/prompts")
    def list_prompts_endpoint() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if prompts_root.is_dir():
            base_resolved = prompts_root.resolve()
            for md_path in sorted(prompts_root.rglob("*.md")):
                if not md_path.is_file():
                    continue
                rel_posix = md_path.resolve().relative_to(base_resolved).as_posix()
                st = md_path.stat()
                items.append(
                    {
                        "path": rel_posix,
                        "name": md_path.name,
                        "size_bytes": st.st_size,
                        "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    }
                )
        return {"prompts": items}

    @api.get("/api/prompts/{prompt_path:path}")
    def get_prompt_endpoint(prompt_path: str) -> dict[str, Any]:
        target, rel_posix = _resolve_safe_prompt_path(prompts_root, prompt_path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Prompt no encontrado: {rel_posix}")
        content = target.read_text(encoding="utf-8")
        st = target.stat()
        return {
            "path": rel_posix,
            "name": target.name,
            "content": content,
            "variables": _extract_prompt_variables(content),
            "size_bytes": st.st_size,
            "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        }

    @api.put("/api/prompts/{prompt_path:path}")
    def update_prompt_endpoint(prompt_path: str, payload: UpdatePromptRequest) -> dict[str, Any]:
        target, rel_posix = _resolve_safe_prompt_path(prompts_root, prompt_path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Prompt no encontrado: {rel_posix}")

        if not payload.content or not payload.content.strip():
            raise HTTPException(
                status_code=422,
                detail=[
                    {
                        "loc": ["body", "content"],
                        "msg": "El contenido del prompt no puede estar vacío.",
                        "type": "value_error",
                    }
                ],
            )

        normalized = payload.content.replace("\r\n", "\n").replace("\r", "\n")
        _atomic_write_text(normalized, target)
        st = target.stat()
        return {
            "path": rel_posix,
            "name": target.name,
            "content": normalized,
            "variables": _extract_prompt_variables(normalized),
            "size_bytes": st.st_size,
            "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        }

    # -----------------------------------------------------------------------
    # Fase E — Armador Visual de Batch (`queues/*.yaml` + StudioWorker)
    # -----------------------------------------------------------------------

    @api.get("/api/batches")
    def list_batches_endpoint() -> dict[str, Any]:
        logger = get_logger(__name__)
        items: list[dict[str, Any]] = []
        if queues_root.is_dir():
            for yaml_path in sorted(queues_root.glob("*.yaml")):
                if not yaml_path.is_file():
                    continue
                try:
                    parsed = load_batch_queue(yaml_path)
                    st = yaml_path.stat()
                    items.append(
                        {
                            "name": yaml_path.stem,
                            "filename": yaml_path.name,
                            "items": [entry.model_dump(mode="json") for entry in parsed],
                            "total_jobs": sum(entry.count for entry in parsed),
                            "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                        }
                    )
                except Exception as exc:
                    logger.warning("Plantilla batch inválida omitida (%s): %s", yaml_path.name, exc)
        return {"batches": items}

    @api.post("/api/batches/save", status_code=201)
    def save_batch_template_endpoint(payload: SaveBatchRequest) -> dict[str, Any]:
        clean_name = _validate_batch_name(payload.name)
        entries = payload.batch.items if isinstance(payload.batch, BatchConfigPayload) else payload.batch
        if not entries:
            raise HTTPException(
                status_code=422,
                detail=[{"loc": ["body", "batch"], "msg": "El lote debe contener al menos un ítem."}],
            )

        serialized = [entry.model_dump(mode="json") for entry in entries]
        yaml_text = yaml.safe_dump(serialized, sort_keys=False, allow_unicode=True, default_flow_style=False)
        target = queues_root / f"{clean_name}.yaml"
        _atomic_write_text(yaml_text, target)

        return {
            "name": clean_name,
            "filename": target.name,
            "items": serialized,
            "total_jobs": sum(entry.count for entry in entries),
        }

    @api.post("/api/batches/run", status_code=201)
    async def run_batch_endpoint(payload: RunBatchRequest) -> dict[str, Any]:
        saved_as_filename: str | None = None
        if payload.save_as and payload.save_as.strip():
            clean_save_name = _validate_batch_name(payload.save_as)
        else:
            clean_save_name = None

        # 1. Pre-validar todos los ítems contra ChannelConfig y JobRunConfig antes de crear/encolar
        prepared_entries: list[tuple[CreateJobRequest, ChannelConfig, dict[str, Any], float | None, int | None, int]] = []
        queue_template_items: list[BatchQueueItem] = []

        for idx, item in enumerate(payload.items):
            if item.count == 0:
                continue
            base_slug = item.base_channel.strip()
            if not base_slug or "/" in base_slug or "\\" in base_slug or ".." in base_slug:
                raise HTTPException(
                    status_code=422,
                    detail=[
                        {
                            "loc": ["body", "items", idx, "base_channel"],
                            "msg": "Nombre de canal base inválido.",
                            "type": "value_error",
                        }
                    ],
                )
            try:
                base_cfg, _ = load_channel_config(base_slug, channels_dir=channels_root)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=404,
                    detail=f"Canal base no encontrado en ítem #{idx + 1}: {base_slug}",
                ) from exc
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

            create_req = CreateJobRequest(
                base_channel=base_cfg.channel_id,
                source_mode=item.source_mode,
                custom_topic=item.custom_topic,
                custom_tone=item.custom_tone,
                target_duration_minutes=item.target_duration_minutes,
                target_words=item.target_words,
                pinned_reddit_post_id=item.pinned_reddit_post_id,
                pinned_reddit_post=item.pinned_reddit_post,
                overrides=item.overrides,
                test_mode=item.test_mode,
                pause_after_script=item.pause_after_script,
            )
            resolved_dict, recorded_overrides, target_duration_minutes, target_words = _apply_channel_overrides(
                base_cfg,
                create_req,
            )
            try:
                resolved_cfg = ChannelConfig.model_validate(resolved_dict)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

            prepared_entries.append(
                (
                    create_req,
                    resolved_cfg,
                    recorded_overrides,
                    target_duration_minutes,
                    target_words,
                    item.count,
                )
            )
            queue_template_items.append(
                BatchQueueItem(
                    channel=base_cfg.channel_id,
                    count=item.count,
                    test_mode=item.test_mode,
                )
            )

        if not prepared_entries:
            raise HTTPException(
                status_code=422,
                detail="El lote debe incluir al menos 1 video (todos los canales tienen count=0).",
            )

        # 2. Guardar plantilla YAML si se indicó `save_as`
        if clean_save_name is not None:
            serialized = [entry.model_dump(mode="json") for entry in queue_template_items]
            yaml_text = yaml.safe_dump(serialized, sort_keys=False, allow_unicode=True, default_flow_style=False)
            target_queue = queues_root / f"{clean_save_name}.yaml"
            _atomic_write_text(yaml_text, target_queue)
            saved_as_filename = target_queue.name

        # 3. Crear todos los 00_job_config.json y encolarlos bajo un `batch_id` común (con Round-Robin opcional)
        batch_id = f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        batch_items_to_enqueue: list[dict[str, Any]] = []
        models_by_channel: dict[str, str] = {}
        channel_job_offsets: dict[str, int] = {}
        default_env_model = (os.getenv("LLM_DEFAULT_MODEL") or "").strip()

        for (
            create_req,
            resolved_cfg,
            recorded_overrides,
            target_duration_minutes,
            target_words,
            count,
        ) in prepared_entries:
            eff_model = (resolved_cfg.llm.model or default_env_model or "").strip()
            if eff_model:
                models_by_channel[resolved_cfg.channel_id] = eff_model

            if resolved_cfg.channel_id not in channel_job_offsets:
                channel_job_offsets[resolved_cfg.channel_id] = count_jobs_by_channel(
                    resolved_cfg.channel_id,
                    db_path=db_path,
                )

            for _ in range(count):
                prior_jobs = channel_job_offsets[resolved_cfg.channel_id]
                channel_job_offsets[resolved_cfg.channel_id] = prior_jobs + 1
                job_resolved_cfg, job_recorded_overrides = _resolve_channel_tts_voice(
                    resolved_cfg,
                    recorded_overrides,
                    prior_channel_jobs=prior_jobs,
                )

                job_id = _next_unique_job_id(runs_root, db_path=db_path)
                try:
                    job_run_config = JobRunConfig(
                        job_id=job_id,
                        base_channel=create_req.base_channel,
                        resolved_channel_config=job_resolved_cfg,
                        overrides=job_recorded_overrides,
                        source_mode=create_req.source_mode,
                        custom_topic=_clean_optional_str(create_req.custom_topic),
                        custom_tone=_clean_optional_str(create_req.custom_tone),
                        target_duration_minutes=target_duration_minutes,
                        target_words=target_words,
                        pinned_reddit_post_id=_clean_optional_str(create_req.pinned_reddit_post_id),
                        pinned_reddit_post=create_req.pinned_reddit_post,
                        test_mode=create_req.test_mode,
                        pause_after_script=create_req.pause_after_script,
                    )
                except ValidationError as exc:
                    raise HTTPException(status_code=422, detail=_serialize_validation_errors(exc)) from exc

                save_json_model(job_run_config, runs_root / job_id / JOB_CONFIG_FILENAME)
                batch_items_to_enqueue.append(
                    {
                        "job_id": job_id,
                        "channel_id": job_resolved_cfg.channel_id,
                        "test_mode": create_req.test_mode,
                        "pause_after_script": create_req.pause_after_script,
                    }
                )

        batch_warnings = detect_mixed_ollama_models(models_by_channel)
        if batch_warnings:
            logger = get_logger(__name__)
            for warn_msg in batch_warnings:
                logger.warning("Batch %s: %s", batch_id, warn_msg)

        enqueued_summaries = await studio_worker.enqueue_batch(
            batch_items_to_enqueue,
            batch_id=batch_id,
            max_cost_usd=payload.max_cost_usd,
            name=clean_save_name,
            round_robin=payload.round_robin,
            warnings=batch_warnings,
        )
        created_job_ids = [str(item["job_id"]) for item in enqueued_summaries]

        return {
            "batch_id": batch_id,
            "status": "queued",
            "max_cost_usd": payload.max_cost_usd,
            "round_robin": payload.round_robin,
            "job_ids": created_job_ids,
            "saved_as": saved_as_filename,
            "warnings": batch_warnings,
        }

    @api.get("/api/queue")
    def get_queue_status() -> dict[str, Any]:
        return studio_worker.get_queue_snapshot()

    @api.post("/api/queue/pause")
    def pause_worker_queue() -> dict[str, Any]:
        return studio_worker.pause_queue()

    @api.post("/api/queue/resume")
    def resume_worker_queue() -> dict[str, Any]:
        return studio_worker.resume_queue()

    @api.post("/api/queue/{job_id}/cancel")
    async def cancel_worker_job(job_id: str) -> dict[str, Any]:
        safe_id = _validate_job_id(job_id)
        result = await studio_worker.cancel_job(safe_id)
        if not result["cancelled"]:
            if get_job(safe_id, db_path=db_path) is None:
                raise HTTPException(status_code=404, detail=f"Job no encontrado: {safe_id}")
            raise HTTPException(
                status_code=409,
                detail=f"El job `{safe_id}` no está en cola ni en ejecución.",
            )
        return result

    @api.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
        safe_id = _validate_job_id(job_id)
        initial_state = studio_worker.get_job_state(safe_id)
        if initial_state is None:
            raise HTTPException(status_code=404, detail=f"Job no encontrado: {safe_id}")

        async def _event_generator() -> AsyncIterator[str]:
            sub = studio_worker.subscribe(safe_id)
            try:
                state_now = studio_worker.get_job_state(safe_id) or initial_state
                yield _format_sse_event("status", state_now)

                for log_entry in studio_worker.get_job_logs(safe_id):
                    yield _format_sse_event("log", log_entry)

                if (
                    not studio_worker.is_job_active_or_queued(safe_id)
                    and str(state_now.get("status") or "") in TERMINAL_JOB_STATUSES
                ):
                    if state_now.get("status") == "failed":
                        yield _format_sse_event("error", state_now)
                    yield _format_sse_event("done", state_now)
                    return

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(
                            sub.get(),
                            timeout=studio_worker.heartbeat_interval_sec,
                        )
                    except asyncio.TimeoutError:
                        yield ": heartbeat\n\n"
                        continue

                    event_type = str(evt.get("event") or "log")
                    event_data = evt.get("data") if isinstance(evt.get("data"), dict) else {}
                    yield _format_sse_event(event_type, event_data)
                    if event_type == "done":
                        break
            finally:
                studio_worker.unsubscribe(safe_id, sub)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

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
        total_runs_bytes = _path_size_bytes(runs_root)
        total_cleanable_bytes = sum(int(item.get("cleanable_bytes") or 0) for item in items)
        return {
            "jobs": items,
            "total_runs_bytes": total_runs_bytes,
            "total_cleanable_bytes": total_cleanable_bytes,
        }

    def _is_job_busy_for_delete(job_id: str, job_row: dict[str, Any]) -> bool:
        task = tasks.get(job_id)
        return (
            studio_worker.is_job_active_or_queued(job_id)
            or (task is not None and task.get("status") == "running")
            or upload_mgr.is_job_pending_or_active(job_id)
            or str(job_row.get("status") or "") == "running"
        )

    def _delete_job_disk_and_db(safe_id: str, run_dir: Path) -> bool:
        removed_dir = False
        if run_dir.exists():
            if not run_dir.is_dir():
                raise HTTPException(
                    status_code=400,
                    detail=f"La ruta del job `{safe_id}` no es un directorio válido.",
                )
            shutil.rmtree(run_dir)
            removed_dir = True
        delete_jobs_by_ids([safe_id], db_path=db_path)
        studio_worker.forget_jobs([safe_id])
        return removed_dir

    @api.post("/api/jobs/prune-orphans")
    def prune_orphans() -> dict[str, Any]:
        rows = list_jobs(db_path=db_path)
        active_ids: set[str] = set()
        for row in rows:
            jid = str(row["job_id"])
            task = tasks.get(jid)
            if (
                studio_worker.is_job_active(jid)
                or (task is not None and task.get("status") == "running")
                or upload_mgr.is_job_pending_or_active(jid)
            ):
                active_ids.add(jid)

        result = prune_orphan_jobs(
            runs_dir=runs_root,
            db_path=db_path,
            active_job_ids=active_ids,
        )
        if result["pruned_job_ids"]:
            studio_worker.forget_jobs(result["pruned_job_ids"])
        return result

    @api.post("/api/jobs/bulk-delete")
    def bulk_delete_jobs(payload: BulkDeleteJobsRequest) -> dict[str, Any]:
        unique_pairs: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for raw_id in payload.job_ids:
            safe_id, run_dir = _resolve_safe_job_dir(runs_root, raw_id)
            if safe_id not in seen:
                seen.add(safe_id)
                unique_pairs.append((safe_id, run_dir))

        deleted_ids: list[str] = []
        skipped_running: list[str] = []
        not_found: list[str] = []

        for safe_id, run_dir in unique_pairs:
            job_row = get_job(safe_id, db_path=db_path)
            if job_row is None:
                not_found.append(safe_id)
                continue
            if _is_job_busy_for_delete(safe_id, job_row):
                skipped_running.append(safe_id)
                continue
            _delete_job_disk_and_db(safe_id, run_dir)
            deleted_ids.append(safe_id)

        if not deleted_ids:
            if skipped_running:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "No se pueden eliminar jobs que están en ejecución o en cola activa: "
                        + ", ".join(skipped_running)
                    ),
                )
            raise HTTPException(
                status_code=404,
                detail="Ninguno de los jobs solicitados fue encontrado: " + ", ".join(not_found),
            )

        return {
            "deleted_count": len(deleted_ids),
            "deleted_job_ids": deleted_ids,
            "skipped_running": skipped_running,
            "not_found": not_found,
        }

    @api.post("/api/jobs/clean-all-intermediates")
    def clean_all_intermediates(
        payload: CleanIntermediatesRequest | None = None,
    ) -> dict[str, Any]:
        include_final_video = bool(payload.include_final_video) if payload is not None else False
        rows = list_jobs(db_path=db_path)
        cleaned_jobs: list[dict[str, Any]] = []
        total_freed = 0
        skipped_running = 0

        for row in rows:
            jid = str(row["job_id"])
            status = str(row.get("status") or "")
            if _is_job_busy_for_delete(jid, row) or status not in TERMINAL_JOB_STATUSES:
                skipped_running += 1
                continue
            try:
                safe_id, run_dir = _resolve_safe_job_dir(runs_root, jid)
            except HTTPException:
                continue
            if not run_dir.is_dir():
                continue
            freed_bytes, remaining_bytes, removed_items = _clean_job_intermediates_on_disk(
                run_dir,
                include_final_video=include_final_video,
            )
            if removed_items:
                total_freed += freed_bytes
                cleaned_jobs.append(
                    {
                        "job_id": safe_id,
                        "freed_bytes": freed_bytes,
                        "remaining_bytes": remaining_bytes,
                        "removed_items": removed_items,
                    }
                )

        return {
            "cleaned_jobs_count": len(cleaned_jobs),
            "skipped_running_count": skipped_running,
            "freed_bytes": total_freed,
            "total_runs_bytes": _path_size_bytes(runs_root),
            "include_final_video": include_final_video,
            "jobs": cleaned_jobs,
        }

    @api.post("/api/jobs/{job_id}/clean-intermediates")
    def clean_single_job_intermediates(
        job_id: str,
        payload: CleanIntermediatesRequest | None = None,
    ) -> dict[str, Any]:
        include_final_video = bool(payload.include_final_video) if payload is not None else False
        safe_id, run_dir = _resolve_safe_job_dir(runs_root, job_id)
        job_row = get_job(safe_id, db_path=db_path)
        if job_row is None:
            raise HTTPException(status_code=404, detail=f"Job no encontrado: {safe_id}")
        if _is_job_busy_for_delete(safe_id, job_row):
            raise HTTPException(
                status_code=409,
                detail=f"No se puede limpiar el job `{safe_id}` porque está en ejecución o en cola activa.",
            )
        freed_bytes, remaining_bytes, removed_items = _clean_job_intermediates_on_disk(
            run_dir,
            include_final_video=include_final_video,
        )
        return {
            "job_id": safe_id,
            "freed_bytes": freed_bytes,
            "remaining_bytes": remaining_bytes,
            "removed_items": removed_items,
            "include_final_video": include_final_video,
        }

    @api.delete("/api/jobs/{job_id}")
    def delete_job_endpoint(job_id: str) -> dict[str, Any]:
        safe_id, run_dir = _resolve_safe_job_dir(runs_root, job_id)
        job_row = get_job(safe_id, db_path=db_path)
        if job_row is None:
            raise HTTPException(status_code=404, detail=f"Job no encontrado: {safe_id}")
        if _is_job_busy_for_delete(safe_id, job_row):
            raise HTTPException(
                status_code=409,
                detail=f"No se puede eliminar el job `{safe_id}` porque está en ejecución o en cola activa.",
            )
        removed_dir = _delete_job_disk_and_db(safe_id, run_dir)
        return {
            "deleted": True,
            "job_id": safe_id,
            "removed_dir": removed_dir,
        }

    @api.get("/api/jobs/{job_id}")
    def get_job_detail(job_id: str) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        script = _try_load_model(ScriptDocument, run_dir / SCRIPT_FILENAME)
        blueprint = _try_load_model(ScriptBlueprint, run_dir / BLUEPRINT_FILENAME)
        script_qa = _try_load_model(ScriptQAReport, run_dir / SCRIPT_QA_FILENAME)
        audio_manifest = _try_load_model(AudioManifest, run_dir / AUDIO_MANIFEST_FILENAME)
        video_manifest = _try_load_model(VideoManifest, run_dir / VIDEO_MANIFEST_FILENAME)
        metadata = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME)

        video_file = run_dir / FINAL_VIDEO_FILENAME
        audio_file = run_dir / MASTER_AUDIO_FILENAME
        thumb_file = _resolve_thumbnail_file(run_dir, metadata)
        error_log_file = run_dir / ERROR_LOG_FILENAME
        error_log = error_log_file.read_text(encoding="utf-8") if error_log_file.is_file() else None
        error_detail = _read_job_error_detail(run_dir, job_row)
        if not error_log and error_detail is not None:
            error_log = error_detail["summary"]

        summary = _build_job_list_item(job_row)
        if error_detail is not None and (
            not summary.get("error_message")
            or (
                len(str(summary.get("error_message") or "").splitlines()) <= 1
                and "terminó con código" in str(summary.get("error_message") or "")
            )
        ):
            summary["error_message"] = error_detail["summary"]

        return {
            "job": summary,
            "script": script.model_dump(mode="json") if script is not None else None,
            "blueprint": blueprint.model_dump(mode="json") if blueprint is not None else None,
            "script_qa": (
                script_qa.model_dump(mode="json", by_alias=True) if script_qa is not None else None
            ),
            "audio_manifest": audio_manifest.model_dump(mode="json") if audio_manifest is not None else None,
            "video_manifest": video_manifest.model_dump(mode="json") if video_manifest is not None else None,
            "metadata": metadata.model_dump(mode="json") if metadata is not None else None,
            "error_log": error_log,
            "error_detail": error_detail,
            "media": {
                "video_url": f"/api/jobs/{safe_id}/media/video" if video_file.is_file() else None,
                "audio_url": f"/api/jobs/{safe_id}/media/audio" if audio_file.is_file() else None,
                "thumbnail_url": f"/api/jobs/{safe_id}/media/thumbnail" if thumb_file is not None else None,
            },
            "active_task": tasks.get(safe_id),
        }

    @api.get("/api/jobs/{job_id}/logs/{stage}")
    def get_job_stage_log(job_id: str, stage: str) -> dict[str, Any]:
        """Devuelve el log completo (`stdout` + `stderr`) de una etapa o `worker` de forma path-safe."""
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        clean_stage = stage.strip().lower()
        if not _STAGE_LOG_NAME_RE.match(clean_stage):
            raise HTTPException(status_code=400, detail="Nombre de etapa inválido.")

        run_dir = (runs_root / safe_id).resolve()
        if clean_stage == "worker":
            target = (run_dir / WORKER_LOG_FILENAME).resolve()
        else:
            target = (run_dir / STAGE_LOGS_DIRNAME / f"{clean_stage}.log").resolve()

        if run_dir not in target.parents or not target.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Log de etapa `{clean_stage}` no encontrado para el job `{safe_id}`.",
            )

        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "job_id": safe_id,
            "stage": clean_stage,
            "content": content,
            "line_count": len(content.splitlines()),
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

    @api.get("/api/jobs/{job_id}/preview-2m")
    def download_video_preview_2m(job_id: str) -> FileResponse:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        resolved_runs_root = runs_root.resolve()
        run_dir = (runs_root / safe_id).resolve()
        if resolved_runs_root not in run_dir.parents:
            raise HTTPException(status_code=400, detail="Ruta de job inválida.")

        video_path = (run_dir / FINAL_VIDEO_FILENAME).resolve()
        if run_dir not in video_path.parents or not video_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Archivo de video `05_final.mp4` no encontrado.",
            )

        preview_path = (run_dir / f"{video_path.stem}_preview_2m.mp4").resolve()
        if run_dir not in preview_path.parents:
            raise HTTPException(status_code=400, detail="Ruta de caché inválida.")

        _ensure_video_preview_2m(video_path, preview_path)

        metadata = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME)
        script = _try_load_model(ScriptDocument, run_dir / SCRIPT_FILENAME)
        title: str | None = None
        if metadata is not None and metadata.title_options:
            idx = min(max(0, metadata.selected_title_index), len(metadata.title_options) - 1)
            title = metadata.title_options[idx]
        elif script is not None:
            title = script.title

        download_stem = _sanitize_download_stem(title, safe_id)
        download_filename = f"{download_stem}_2min.mp4"
        return FileResponse(
            path=preview_path,
            media_type="video/mp4",
            headers={
                "Content-Disposition": f'attachment; filename="{download_filename}"',
            },
        )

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
        return FileResponse(
            path=thumb_path,
            media_type=media_type,
            filename=thumb_path.name,
            headers={"Cache-Control": "no-cache"},
        )

    @api.get("/api/jobs/{job_id}/files/{file_path:path}")
    def get_job_image_file(job_id: str, file_path: str) -> FileResponse:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        target = _resolve_safe_job_image(runs_root / safe_id, file_path)
        return FileResponse(
            path=target,
            media_type=_guess_media_type(target, "image/png"),
            filename=target.name,
            headers={"Cache-Control": "no-cache"},
        )

    @api.get("/api/jobs/{job_id}/scenes-media")
    def list_job_scenes_media(job_id: str) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        script = _try_load_model(ScriptDocument, run_dir / SCRIPT_FILENAME)
        prompts_by_scene: dict[int, str] = {}
        if script is not None:
            prompts_by_scene = {scene.scene_id: scene.visual_prompt for scene in script.scenes}

        items: list[dict[str, Any]] = []

        scenes_dir = run_dir / "scenes"
        if scenes_dir.is_dir():
            for img_path in sorted(scenes_dir.iterdir()):
                if not img_path.is_file() or img_path.name.startswith("."):
                    continue
                if img_path.suffix.lower() not in THUMB_IMAGE_EXTENSIONS:
                    continue
                match = SCENE_FILENAME_RE.search(img_path.stem)
                scene_index = int(match.group(1)) if match else None
                rel_path = f"scenes/{img_path.name}"
                items.append(
                    {
                        "id": img_path.stem,
                        "source": "scene",
                        "filename": img_path.name,
                        "relative_path": rel_path,
                        "url": f"/api/jobs/{safe_id}/files/{rel_path}",
                        "scene_index": scene_index,
                        "visual_prompt": prompts_by_scene.get(scene_index) if scene_index is not None else None,
                    }
                )

        thumb_bg = run_dir / "06_thumbnail_bg.png"
        if thumb_bg.is_file() and thumb_bg.stat().st_size > 0:
            items.append(
                {
                    "id": "06_thumbnail_bg",
                    "source": "generated",
                    "filename": thumb_bg.name,
                    "relative_path": thumb_bg.name,
                    "url": f"/api/jobs/{safe_id}/files/{thumb_bg.name}",
                    "scene_index": None,
                    "visual_prompt": "Fondo dedicado generado en empaquetado",
                }
            )

        thumb_assets_dir = run_dir / "thumb_assets"
        if thumb_assets_dir.is_dir():
            for img_path in sorted(thumb_assets_dir.iterdir()):
                if not img_path.is_file() or img_path.name.startswith("."):
                    continue
                if img_path.suffix.lower() not in THUMB_IMAGE_EXTENSIONS:
                    continue
                source: Literal["uploaded", "generated"] = (
                    "generated" if img_path.stem.startswith("gen_") else "uploaded"
                )
                rel_path = f"thumb_assets/{img_path.name}"
                items.append(
                    {
                        "id": img_path.stem,
                        "source": source,
                        "filename": img_path.name,
                        "relative_path": rel_path,
                        "url": f"/api/jobs/{safe_id}/files/{rel_path}",
                        "scene_index": None,
                        "visual_prompt": None,
                    }
                )

        recommended_bg_prompt: str | None = None
        metadata = _try_load_model(MetadataDocument, run_dir / METADATA_FILENAME)
        channel_cfg_for_media: ChannelConfig | None = None
        try:
            channel_cfg_for_media, _ = load_effective_channel_config(
                run_dir,
                str(job_row["channel_id"]),
                channels_dir=channels_root,
            )
        except Exception:
            channel_cfg_for_media = None

        if channel_cfg_for_media is not None and channel_cfg_for_media.channel_mode == "sleep_history":
            hc, bp = _load_optional_historical_context(run_dir)
            ssb, sb = _load_optional_sleep_story_context(run_dir, blueprint=bp)
            recommended_bg_prompt = build_sleep_thumbnail_bg_prompt(
                script=script,
                blueprint=bp,
                historical_card=hc,
                sleep_scene_bible=ssb,
                story_bible=sb,
                metadata_bg_prompt=metadata.thumbnail_bg_prompt if metadata is not None else None,
            )
        elif metadata is not None and metadata.thumbnail_bg_prompt:
            recommended_bg_prompt = metadata.thumbnail_bg_prompt

        return {
            "job_id": safe_id,
            "items": items,
            "recommended_bg_prompt": recommended_bg_prompt,
        }

    @api.post("/api/jobs/{job_id}/thumbnail/upload-bg", status_code=201)
    async def upload_thumbnail_background(
        job_id: str,
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        raw_filename = file.filename or ""
        if ".." in raw_filename or "/" in raw_filename or "\\" in raw_filename or "\x00" in raw_filename:
            raise HTTPException(status_code=403, detail="Nombre de archivo inválido (path traversal no permitido).")

        content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
        if content_type and content_type not in ALLOWED_UPLOAD_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Formato no soportado. Subí una imagen PNG, JPEG o WebP.",
            )

        data = await file.read(MAX_THUMB_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="El archivo subido está vacío.")
        if len(data) > MAX_THUMB_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="La imagen supera el límite máximo permitido de 15 MB.",
            )

        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
                detected_fmt = (img.format or "").upper()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail="El archivo subido no es una imagen válida (PNG, JPEG o WebP).",
            ) from exc

        ext = ALLOWED_PIL_FORMATS.get(detected_fmt)
        if ext is None:
            raise HTTPException(
                status_code=400,
                detail=f"Formato de imagen no permitido: {detected_fmt or 'desconocido'}.",
            )

        ts_ms = int(time.time() * 1000)
        filename = f"upload_{ts_ms}_{uuid.uuid4().hex[:6]}.{ext}"
        rel_path = f"thumb_assets/{filename}"
        target_path = run_dir / rel_path
        _atomic_copy_bytes(data, target_path)

        return {
            "id": target_path.stem,
            "source": "uploaded",
            "filename": filename,
            "relative_path": rel_path,
            "url": f"/api/jobs/{safe_id}/files/{rel_path}?t={ts_ms}",
            "scene_index": None,
            "visual_prompt": None,
        }

    @api.post("/api/jobs/{job_id}/thumbnail/generate-bg", status_code=201)
    def generate_thumbnail_background(
        job_id: str,
        payload: ThumbnailGenerateBgRequest,
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        full_prompt = payload.prompt.strip()
        if payload.style and payload.style.strip():
            full_prompt = f"{full_prompt}, style: {payload.style.strip()}"

        channel_cfg: ChannelConfig | None = None
        try:
            channel_cfg, _ = load_effective_channel_config(
                run_dir,
                str(job_row["channel_id"]),
                channels_dir=channels_root,
            )
        except Exception:
            channel_cfg = None

        if bool(job_row.get("test_mode")):
            provider = MockPlaceholderImageProvider()
        else:
            provider = build_image_provider(channel_cfg, fallback_to_mock=True)

        ts_ms = int(time.time() * 1000)
        filename = f"gen_{ts_ms}_{uuid.uuid4().hex[:6]}.png"
        rel_path = f"thumb_assets/{filename}"
        target_path = run_dir / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            saved_path, cost_usd = provider.generate(
                full_prompt,
                target_path,
                width=THUMBNAIL_WIDTH,
                height=THUMBNAIL_HEIGHT,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"No se pudo generar el fondo de miniatura: {exc}",
            ) from exc

        cost_val = round(float(cost_usd), 8)
        if cost_val > 0:
            prev_cost = float(job_row.get("estimated_cost_usd") or 0.0)
            update_job_stage(
                safe_id,
                estimated_cost_usd=round(prev_cost + cost_val, 8),
                db_path=db_path,
            )

        rel_saved = saved_path.resolve().relative_to(run_dir.resolve()).as_posix()
        return {
            "id": saved_path.stem,
            "source": "generated",
            "filename": saved_path.name,
            "relative_path": rel_saved,
            "url": f"/api/jobs/{safe_id}/files/{rel_saved}?t={ts_ms}",
            "prompt": full_prompt,
            "cost_usd": cost_val,
            "scene_index": None,
            "visual_prompt": full_prompt,
        }

    def _job_channel_mode(job_row: dict[str, Any], run_dir: Path) -> str | None:
        try:
            cfg, _ = load_effective_channel_config(
                run_dir, str(job_row["channel_id"]), channels_dir=channels_root
            )
        except Exception:
            return None
        return cfg.channel_mode

    @api.post("/api/jobs/{job_id}/thumbnail/render")
    def render_thumbnail_studio(
        job_id: str,
        payload: ThumbnailRenderRequest,
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id
        thumbs_dir = templates_root / "thumbnails"
        _enforce_hook_word_limits(payload.hook_text, _job_channel_mode(job_row, run_dir))

        if ".." in payload.template_id or "/" in payload.template_id or "\\" in payload.template_id:
            raise HTTPException(status_code=403, detail="Identificador de plantilla inválido.")

        try:
            primary_tpl = resolve_template_path(payload.template_id, thumbs_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        bg_abs, bg_rel = _resolve_safe_background_path(
            payload.background_path,
            run_dir=run_dir,
            job_id=safe_id,
            assets_root=assets_root,
        )

        variants_dir = run_dir / "thumb_variants"
        variants_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = int(time.time() * 1000)
        batch_token = uuid.uuid4().hex[:6]

        effective_badge = payload.subtitle_badge.strip()
        if primary_tpl.stem.lower() == "sleep_history":
            effective_badge = _sanitize_sleep_thumbnail_badge(effective_badge)

        specs: list[ThumbnailVariantRequest] = []
        if payload.variants == 1:
            specs.append(
                ThumbnailVariantRequest(
                    template_id=primary_tpl.stem,
                    hook_text=payload.hook_text,
                    subtitle_badge=effective_badge,
                    accent_color=payload.accent_color.upper(),
                    background_path=bg_abs,
                    output_path=variants_dir / f"preview_{ts_ms}_{batch_token}.png",
                    label="Vista previa",
                )
            )
        else:
            alt_accent = _pick_alternate_accent(payload.accent_color)
            alt_tpl_id = _pick_alternate_template_id(primary_tpl.stem, thumbs_dir)
            specs.append(
                ThumbnailVariantRequest(
                    template_id=primary_tpl.stem,
                    hook_text=payload.hook_text,
                    subtitle_badge=effective_badge,
                    accent_color=payload.accent_color.upper(),
                    background_path=bg_abs,
                    output_path=variants_dir / f"preview_{ts_ms}_{batch_token}_a.png",
                    label="A · Configuración elegida",
                )
            )
            specs.append(
                ThumbnailVariantRequest(
                    template_id=primary_tpl.stem,
                    hook_text=payload.hook_text,
                    subtitle_badge=effective_badge,
                    accent_color=alt_accent,
                    background_path=bg_abs,
                    output_path=variants_dir / f"preview_{ts_ms}_{batch_token}_b.png",
                    extra_css=(
                        ".bg-image { filter: contrast(1.32) saturate(1.2) brightness(0.72) !important; "
                        "transform: scale(1.10) !important; }"
                    ),
                    label=f"B · Alto contraste ({alt_accent})",
                )
            )
            if payload.variants >= 3:
                specs.append(
                    ThumbnailVariantRequest(
                        template_id=alt_tpl_id,
                        hook_text=payload.hook_text,
                        subtitle_badge=effective_badge,
                        accent_color=payload.accent_color.upper(),
                        background_path=bg_abs,
                        output_path=variants_dir / f"preview_{ts_ms}_{batch_token}_c.png",
                        label=f"C · Plantilla {_template_label(alt_tpl_id)}",
                    )
                )

        if _job_channel_mode(job_row, run_dir) == "confesiones_venganza":
            quote_text = resolve_confesiones_quote(run_dir, hook=payload.hook_text)
            for spec in specs:
                spec.quote_text = quote_text

        try:
            rendered_results = render_thumbnail_variants(specs, templates_dir=thumbs_dir)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Error al renderizar miniatura con Playwright: {exc}",
            ) from exc

        variant_items: list[dict[str, Any]] = []
        for spec, res in zip(specs, rendered_results):
            rel_out = res.output_path.resolve().relative_to(run_dir.resolve()).as_posix()
            variant_items.append(
                {
                    "id": res.output_path.stem,
                    "label": spec.label,
                    "path": rel_out,
                    "url": f"/api/jobs/{safe_id}/files/{rel_out}?t={ts_ms}",
                    "template_id": Path(res.template_name).stem,
                    "hook_text": spec.hook_text,
                    "subtitle_badge": spec.subtitle_badge,
                    "accent_color": spec.accent_color,
                    "background_path": bg_rel,
                }
            )

        return {"job_id": safe_id, "variants": variant_items}

    @api.post("/api/jobs/{job_id}/thumbnail/select")
    def select_official_thumbnail(
        job_id: str,
        payload: ThumbnailSelectRequest,
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id
        _enforce_hook_word_limits(payload.hook_text, _job_channel_mode(job_row, run_dir))

        variant_file = _resolve_safe_job_image(run_dir, payload.variant_path)
        _, bg_rel = _resolve_safe_background_path(
            payload.background_path,
            run_dir=run_dir,
            job_id=safe_id,
            assets_root=assets_root,
        )

        target_thumb = run_dir / THUMBNAIL_PNG_FILENAME
        variant_bytes = variant_file.read_bytes()
        _atomic_copy_bytes(variant_bytes, target_thumb)

        stale_jpg = run_dir / THUMBNAIL_JPG_FILENAME
        if stale_jpg.is_file():
            stale_jpg.unlink(missing_ok=True)

        metadata_path = run_dir / METADATA_FILENAME
        if metadata_path.is_file():
            try:
                current_meta = load_json_model(MetadataDocument, metadata_path)
                updated_meta = current_meta.model_copy(
                    update={
                        "thumbnail_hook": payload.hook_text,
                        "thumbnail_path": str(target_thumb),
                        "thumbnail_params": ThumbnailParams(
                            template_id=Path(payload.template_id).stem,
                            subtitle_badge=payload.subtitle_badge.strip(),
                            accent_color=payload.accent_color.upper(),
                            background_path=bg_rel,
                        ),
                    }
                )
                save_json_model(updated_meta, metadata_path)
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"`06_metadata.json` existente es inválido: {exc}",
                ) from exc

        ts_ms = int(time.time() * 1000)
        return {
            "status": "ok",
            "thumbnail_url": f"/api/jobs/{safe_id}/media/thumbnail?t={ts_ms}",
        }

    @api.post("/api/jobs/{job_id}/thumbnail/pick")
    def pick_thumbnail_variant(
        job_id: str,
        payload: ThumbnailPickRequest,
    ) -> dict[str, Any]:
        job_row = _get_job_or_404(job_id)
        safe_id = str(job_row["job_id"])
        run_dir = runs_root / safe_id

        metadata_path = run_dir / METADATA_FILENAME
        if not metadata_path.is_file():
            raise HTTPException(status_code=404, detail="`06_metadata.json` no existe para este job.")

        try:
            current_meta = load_json_model(MetadataDocument, metadata_path)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"`06_metadata.json` existente es inválido: {exc}",
            ) from exc

        if not current_meta.thumbnail_variants:
            raise HTTPException(
                status_code=404,
                detail="Este job no tiene variantes de miniatura (`thumbnail_variants`) registradas.",
            )

        chosen_pos: int | None = None
        chosen_variant = None
        for pos, variant in enumerate(current_meta.thumbnail_variants):
            if variant.index == payload.variant_index:
                chosen_pos = pos
                chosen_variant = variant
                break
        if chosen_variant is None and payload.variant_index < len(current_meta.thumbnail_variants):
            chosen_pos = payload.variant_index
            chosen_variant = current_meta.thumbnail_variants[payload.variant_index]
        if chosen_variant is None or chosen_pos is None:
            raise HTTPException(
                status_code=404,
                detail=f"Variante de miniatura {payload.variant_index} no encontrada.",
            )

        variant_file = _resolve_safe_job_image(run_dir, chosen_variant.path)
        target_thumb = run_dir / THUMBNAIL_PNG_FILENAME
        _atomic_copy_bytes(variant_file.read_bytes(), target_thumb)

        stale_jpg = run_dir / THUMBNAIL_JPG_FILENAME
        if stale_jpg.is_file():
            stale_jpg.unlink(missing_ok=True)

        updated_meta = current_meta.model_copy(
            update={
                "selected_thumbnail_index": chosen_pos,
                "thumbnail_hook": chosen_variant.hook_text,
                "thumbnail_path": str(target_thumb),
            }
        )
        save_json_model(updated_meta, metadata_path)

        ts_ms = int(time.time() * 1000)
        return {
            "selected_thumbnail_index": chosen_pos,
            "thumbnail_hook": chosen_variant.hook_text,
            "thumbnail_version": ts_ms,
        }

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

        if payload.tags is not None:
            updated_data["tags"] = [t.strip() for t in payload.tags if t.strip()]

        if payload.chapters is not None:
            updated_data["chapters"] = [ch.model_dump() for ch in payload.chapters]

        if "thumbnail_eyebrow" in payload.model_fields_set:
            eyebrow = (payload.thumbnail_eyebrow or "").strip()
            updated_data["thumbnail_eyebrow"] = eyebrow if eyebrow else None

        if "thumbnail_hook" in payload.model_fields_set:
            hook = (payload.thumbnail_hook or "").strip()
            updated_data["thumbnail_hook"] = hook if hook else None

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
                credentials_dir=credentials_root,
                db_path=db_path,
                show_progress=False,
            )

        task = tasks.start(safe_id, "upload", _execute_upload)
        return {"task": task, "privacy_status": FORCED_PRIVACY_STATUS, "title_index": title_index}

    @api.post("/api/uploads/batch", status_code=202)
    async def enqueue_batch_uploads(payload: BatchUploadRequest) -> dict[str, Any]:
        prepared: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for item in payload.items:
            safe_id = _validate_job_id(item.job_id)
            if safe_id in seen_ids:
                raise HTTPException(
                    status_code=409,
                    detail=f"El job `{safe_id}` aparece duplicado en el mismo lote de subida.",
                )
            seen_ids.add(safe_id)

            job_row = get_job(safe_id, db_path=db_path)
            if job_row is None:
                raise HTTPException(status_code=404, detail=f"Job no encontrado: {safe_id}")

            if upload_mgr.is_job_pending_or_active(safe_id):
                raise HTTPException(
                    status_code=409,
                    detail=f"El job `{safe_id}` ya está en cola o subiéndose actualmente.",
                )

            run_dir = runs_root / safe_id
            video_path = run_dir / FINAL_VIDEO_FILENAME
            thumb_path = run_dir / THUMBNAIL_PNG_FILENAME
            metadata_path = run_dir / METADATA_FILENAME

            if not video_path.is_file() or video_path.stat().st_size == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"El job `{safe_id}` no tiene `{FINAL_VIDEO_FILENAME}` listo para subir.",
                )
            if not thumb_path.is_file() or thumb_path.stat().st_size == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"El job `{safe_id}` no tiene `{THUMBNAIL_PNG_FILENAME}` listo para subir.",
                )
            if not metadata_path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"El job `{safe_id}` no tiene `{METADATA_FILENAME}`. Ejecutá `package` primero.",
                )

            metadata = _try_load_model(MetadataDocument, metadata_path)
            if metadata is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"`{METADATA_FILENAME}` del job `{safe_id}` no pasa validación Pydantic.",
                )

            cleaned_title: str | None = None
            if item.title is not None:
                cleaned_title = item.title.strip()
                if not cleaned_title:
                    raise HTTPException(
                        status_code=422,
                        detail=f"El título personalizado para `{safe_id}` no puede estar vacío.",
                    )
                if len(cleaned_title) > MAX_TITLE_CHARS:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"El título para `{safe_id}` excede el límite de YouTube "
                            f"({len(cleaned_title)}/{MAX_TITLE_CHARS} caracteres)."
                        ),
                    )

            if item.thumbnail_variant_index is not None:
                if not metadata.thumbnail_variants:
                    raise HTTPException(
                        status_code=400,
                        detail=f"El job `{safe_id}` no tiene variantes de miniatura registradas.",
                    )
                chosen_variant = next(
                    (v for v in metadata.thumbnail_variants if v.index == item.thumbnail_variant_index),
                    None,
                )
                if chosen_variant is None and item.thumbnail_variant_index < len(metadata.thumbnail_variants):
                    chosen_variant = metadata.thumbnail_variants[item.thumbnail_variant_index]
                if chosen_variant is None:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"Variante de miniatura {item.thumbnail_variant_index} no encontrada "
                            f"para el job `{safe_id}`."
                        ),
                    )
                _resolve_safe_job_image(run_dir, chosen_variant.path)

            prepared.append(
                {
                    "job_id": safe_id,
                    "channel_id": str(job_row["channel_id"]),
                    "title": cleaned_title,
                    "title_index": item.title_index,
                    "thumbnail_variant_index": item.thumbnail_variant_index,
                }
            )

        try:
            enqueued = await upload_mgr.enqueue_batch(prepared, dry_run=payload.dry_run)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "enqueued": enqueued,
            "count": len(enqueued),
            "dry_run": payload.dry_run,
            "privacy_status": FORCED_PRIVACY_STATUS,
        }

    @api.get("/api/uploads/status")
    def get_uploads_status() -> dict[str, Any]:
        status_snapshot = upload_mgr.get_status()
        status_snapshot["quota_summary"] = _build_quota_summary()
        return status_snapshot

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
