"""Gestor asíncrono de subidas concurrentes multi-canal (`UploadManager`).

Totalmente independiente de `StudioWorker` para poder subir videos a YouTube
mientras la IA local genera otra tanda en paralelo.

Garantías:
- Hasta 3 subidas simultáneas (configurable con `max_concurrent_uploads`).
- Máximo 1 subida activa por `channel_id` (sin bloqueo head-of-line entre canales).
- `privacyStatus` permanece estrictamente `"private"` en `src.youtube_uploader`.
- Aplicación atómica de overrides de título y variante de miniatura antes de subir.
- Soporte nativo de `dry_run` para pruebas multi-canal sin consumir cuota real.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from src.models import MetadataDocument, load_json_model, save_json_model
from src.utils import get_logger
from src.youtube_uploader import (
    DEFAULT_CREDENTIALS_DIR,
    FORCED_PRIVACY_STATUS,
    MAX_TITLE_CHARS,
    METADATA_FILENAME,
    THUMBNAIL_FILENAME,
    UploadResult,
    upload_video,
)

UploadItemStatus = Literal["queued", "uploading", "done", "error"]

DEFAULT_MAX_CONCURRENT_UPLOADS = 3
DEFAULT_HISTORY_LIMIT = 100
THUMBNAIL_JPG_FILENAME = "06_thumbnail.jpg"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(data: bytes, target: Path) -> Path:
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


def _resolve_safe_variant_file(run_dir: Path, rel_path: str) -> Path:
    normalized = rel_path.replace("\\", "/").strip()
    if not normalized or "\x00" in normalized or normalized.startswith("/"):
        raise ValueError(f"Ruta de variante inválida: {rel_path!r}")
    parts = Path(normalized).parts
    if any(part in {"..", "."} for part in parts):
        raise ValueError(f"Path traversal no permitido en variante: {rel_path!r}")
    base_resolved = run_dir.resolve()
    candidate = (base_resolved / normalized).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"La variante escapa del directorio del job: {rel_path!r}") from exc
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise FileNotFoundError(f"Archivo de variante no encontrado o vacío: {normalized}")
    return candidate


@dataclass(slots=True)
class UploadQueueItem:
    """Ítem individual gestionado por `UploadManager`."""

    job_id: str
    channel_id: str
    dry_run: bool = False
    title: str | None = None
    title_index: int | None = None
    thumbnail_variant_index: int | None = None
    upload_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: UploadItemStatus = "queued"
    video_id: str | None = None
    error: str | None = None
    enqueued_at: str = field(default_factory=_utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "upload_id": self.upload_id,
            "job_id": self.job_id,
            "channel_id": self.channel_id,
            "status": self.status,
            "dry_run": self.dry_run,
            "privacy_status": FORCED_PRIVACY_STATUS,
            "title": self.title,
            "title_index": self.title_index,
            "thumbnail_variant_index": self.thumbnail_variant_index,
            "video_id": self.video_id,
            "error": self.error,
            "enqueued_at": self.enqueued_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class UploadManager:
    """Gestor de subidas concurrentes (hasta 3 canales en paralelo, 1 slot por canal)."""

    def __init__(
        self,
        *,
        runs_dir: str | Path = "runs",
        credentials_dir: str | Path = DEFAULT_CREDENTIALS_DIR,
        db_path: str | Path | None = None,
        max_concurrent_uploads: int = DEFAULT_MAX_CONCURRENT_UPLOADS,
        history_limit: int = DEFAULT_HISTORY_LIMIT,
        upload_fn: Callable[..., UploadResult] | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.credentials_dir = Path(credentials_dir)
        self.db_path = Path(db_path) if db_path is not None else None
        self.max_concurrent_uploads = max(1, int(max_concurrent_uploads))
        self._upload_fn: Callable[..., UploadResult] = upload_fn or upload_video
        self._logger = get_logger(__name__)

        self._queued: list[UploadQueueItem] = []
        self._active_by_channel: dict[str, UploadQueueItem] = {}
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._history: deque[UploadQueueItem] = deque(maxlen=max(1, int(history_limit)))

        self._condition: asyncio.Condition | None = None
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._stopping: bool = False

    def _ensure_condition(self) -> asyncio.Condition:
        if self._condition is None:
            self._condition = asyncio.Condition()
        return self._condition

    @property
    def is_running(self) -> bool:
        return self._dispatcher_task is not None and not self._dispatcher_task.done()

    async def start(self) -> None:
        """Inicia el dispatcher asíncrono de subidas."""
        if self.is_running:
            return
        self._stopping = False
        self._ensure_condition()
        self._dispatcher_task = asyncio.create_task(self._dispatch_loop(), name="upload-manager-dispatcher")

    async def stop(self) -> None:
        """Detiene el dispatcher y espera/cancela tareas activas de forma limpia."""
        self._stopping = True
        cond = self._condition
        if cond is not None:
            async with cond:
                cond.notify_all()

        if self._dispatcher_task is not None:
            self._dispatcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dispatcher_task
            self._dispatcher_task = None

        if self._active_tasks:
            for task in list(self._active_tasks):
                task.cancel()
            await asyncio.gather(*list(self._active_tasks), return_exceptions=True)
            self._active_tasks.clear()
        self._active_by_channel.clear()
        self._condition = None

    def is_job_pending_or_active(self, job_id: str) -> bool:
        """Indica si `job_id` ya está en cola o subiéndose actualmente."""
        if any(item.job_id == job_id for item in self._queued):
            return True
        if any(item.job_id == job_id for item in self._active_by_channel.values()):
            return True
        return False

    async def enqueue_batch(
        self,
        items: list[dict[str, Any]],
        *,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Encola un lote de subidas y despierta el dispatcher."""
        if not self.is_running:
            await self.start()

        cond = self._ensure_condition()
        created: list[UploadQueueItem] = []

        async with cond:
            seen_batch_ids: set[str] = set()
            for raw in items:
                job_id = str(raw["job_id"])
                if job_id in seen_batch_ids:
                    raise ValueError(f"Job duplicado en el mismo lote de subida: `{job_id}`.")
                if self.is_job_pending_or_active(job_id):
                    raise ValueError(f"El job `{job_id}` ya está en cola o subiéndose actualmente.")
                seen_batch_ids.add(job_id)

            for raw in items:
                entry = UploadQueueItem(
                    job_id=str(raw["job_id"]),
                    channel_id=str(raw["channel_id"]),
                    dry_run=bool(dry_run),
                    title=raw.get("title"),
                    title_index=raw.get("title_index"),
                    thumbnail_variant_index=raw.get("thumbnail_variant_index"),
                )
                self._queued.append(entry)
                created.append(entry)

            cond.notify_all()

        return [item.to_dict() for item in created]

    async def wait_idle(self, timeout: float = 10.0) -> None:
        """Espera hasta que la cola y las subidas activas queden vacías."""
        cond = self._ensure_condition()

        async def _wait() -> None:
            async with cond:
                await cond.wait_for(
                    lambda: not self._queued and not self._active_by_channel and not self._active_tasks
                )

        await asyncio.wait_for(_wait(), timeout=timeout)

    def get_status(self) -> dict[str, Any]:
        """Devuelve una instantánea serializable de la cola, subidas activas e historial."""
        return {
            "max_concurrent_uploads": self.max_concurrent_uploads,
            "active": [item.to_dict() for item in self._active_by_channel.values()],
            "queued": [item.to_dict() for item in self._queued],
            "history": [item.to_dict() for item in reversed(self._history)],
        }

    def _pick_next_eligible_index(self) -> int | None:
        if len(self._active_by_channel) >= self.max_concurrent_uploads:
            return None
        for idx, item in enumerate(self._queued):
            if item.channel_id not in self._active_by_channel:
                return idx
        return None

    async def _dispatch_loop(self) -> None:
        cond = self._ensure_condition()
        while not self._stopping:
            async with cond:
                while not self._stopping:
                    next_idx = self._pick_next_eligible_index()
                    if next_idx is not None:
                        item = self._queued.pop(next_idx)
                        item.status = "uploading"
                        item.started_at = _utc_now_iso()
                        self._active_by_channel[item.channel_id] = item
                        task = asyncio.create_task(
                            self._run_upload_task(item),
                            name=f"upload-{item.channel_id}-{item.job_id}",
                        )
                        self._active_tasks.add(task)
                        task.add_done_callback(self._active_tasks.discard)
                        continue
                    await cond.wait()

    def _apply_pre_upload_overrides(self, item: UploadQueueItem) -> int:
        """Aplica cambios de miniatura y título en disco de forma atómica antes de subir."""
        run_dir = self.runs_dir / item.job_id
        metadata_path = run_dir / METADATA_FILENAME
        metadata = load_json_model(MetadataDocument, metadata_path)

        updated_data = metadata.model_dump(mode="python")
        metadata_dirty = False

        if item.thumbnail_variant_index is not None:
            variants = metadata.thumbnail_variants
            if not variants:
                raise ValueError(
                    f"El job `{item.job_id}` no tiene variantes de miniatura (`thumbnail_variants`)."
                )
            chosen_pos: int | None = None
            chosen_variant = None
            for pos, variant in enumerate(variants):
                if variant.index == item.thumbnail_variant_index:
                    chosen_pos = pos
                    chosen_variant = variant
                    break
            if chosen_variant is None and item.thumbnail_variant_index < len(variants):
                chosen_pos = item.thumbnail_variant_index
                chosen_variant = variants[item.thumbnail_variant_index]
            if chosen_variant is None or chosen_pos is None:
                raise ValueError(
                    f"Variante de miniatura {item.thumbnail_variant_index} no encontrada en `{item.job_id}`."
                )

            variant_file = _resolve_safe_variant_file(run_dir, chosen_variant.path)
            target_thumb = run_dir / THUMBNAIL_FILENAME
            _atomic_write_bytes(variant_file.read_bytes(), target_thumb)

            stale_jpg = run_dir / THUMBNAIL_JPG_FILENAME
            if stale_jpg.is_file():
                stale_jpg.unlink(missing_ok=True)

            updated_data["selected_thumbnail_index"] = chosen_pos
            updated_data["thumbnail_hook"] = chosen_variant.hook_text
            updated_data["thumbnail_path"] = str(target_thumb)
            metadata_dirty = True

        effective_title_index = (
            item.title_index if item.title_index is not None else int(updated_data["selected_title_index"])
        )
        title_options = list(updated_data["title_options"])
        if not (0 <= effective_title_index < len(title_options)):
            raise ValueError(
                f"`title_index` fuera de rango ({effective_title_index}) para el job `{item.job_id}`."
            )

        if effective_title_index != int(updated_data["selected_title_index"]):
            updated_data["selected_title_index"] = effective_title_index
            metadata_dirty = True

        if item.title is not None:
            cleaned_title = item.title.strip()
            if not cleaned_title:
                raise ValueError(f"El título personalizado para `{item.job_id}` no puede estar vacío.")
            if len(cleaned_title) > MAX_TITLE_CHARS:
                raise ValueError(
                    f"El título excede el límite de YouTube ({len(cleaned_title)}/{MAX_TITLE_CHARS} caracteres)."
                )
            if title_options[effective_title_index] != cleaned_title:
                title_options[effective_title_index] = cleaned_title
                updated_data["title_options"] = title_options
                metadata_dirty = True

        if metadata_dirty:
            validated = MetadataDocument.model_validate(updated_data)
            save_json_model(validated, metadata_path)

        return effective_title_index

    def _execute_item_sync(self, item: UploadQueueItem) -> UploadResult:
        effective_title_index = self._apply_pre_upload_overrides(item)
        return self._upload_fn(
            item.job_id,
            title_index=effective_title_index,
            dry_run=item.dry_run,
            channel_id=item.channel_id,
            runs_dir=self.runs_dir,
            credentials_dir=self.credentials_dir,
            db_path=self.db_path,
            show_progress=False,
        )

    async def _run_upload_task(self, item: UploadQueueItem) -> None:
        cond = self._ensure_condition()
        try:
            result = await asyncio.to_thread(self._execute_item_sync, item)
            item.video_id = result.video_id
            item.status = "done"
            item.error = None
        except Exception as exc:
            self._logger.exception(
                "Error subiendo job=%s (canal=%s, dry_run=%s): %s",
                item.job_id,
                item.channel_id,
                item.dry_run,
                exc,
            )
            item.status = "error"
            item.error = str(exc)
        finally:
            item.finished_at = _utc_now_iso()
            current_task = asyncio.current_task()
            async with cond:
                if self._active_by_channel.get(item.channel_id) is item:
                    del self._active_by_channel[item.channel_id]
                if current_task is not None:
                    self._active_tasks.discard(current_task)
                self._history.append(item)
                cond.notify_all()
