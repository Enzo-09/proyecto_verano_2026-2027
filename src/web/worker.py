"""Worker paralelo por carriles (`StudioWorker`) con pipelining por etapas, cola SQLite y Round-Robin.

Calibrado para hardware local (RTX 4060 Laptop 8 GB VRAM, 16 hilos CPU, 15 GiB RAM):
- 4 carriles independientes configurables vía `.env`:
  - `gpu`     (`WORKER_GPU_SLOTS=1`): Etapa 01 LLM + paso LLM de Etapa 04 (`--only-metadata`) + imágenes locales.
  - `audio`   (`WORKER_AUDIO_SLOTS=1`): Etapa 02 TTS + `faster-whisper` forzado a `cpu`/`int8`/`cpu_threads=8`.
  - `render`  (`WORKER_RENDER_SLOTS=1`): Etapa 03 FFmpeg (`h264_nvenc` o fallback `libx264` si hay LLM >= 8B activo).
  - `package` (`WORKER_PACKAGE_SLOTS=1`): Etapa 04 miniaturas Playwright (`--only-thumbnails`).
- Cola persistente en SQLite (`job_queue` en modo WAL) con recuperación automática de jobs `running` -> `queued`.
- Cancelación limpia por process-group (`start_new_session=True` + `os.killpg` SIGTERM -> SIGKILL).
- Scheduling Round-Robin entre canales, control estricto de `max_cost_usd` por lote y SSE con `job_id` + `lane`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import sys
import tempfile
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv

from src.checkpoints import load_stage_status
from src.db import (
    create_job,
    enqueue_job_queue_item,
    get_job,
    init_db,
    list_job_queue_items,
    recover_interrupted_queue_items,
    update_job_queue_item,
    update_job_stage,
)
from src.providers.llm import (
    SAFE_PARALLEL_OLLAMA_MODEL,
    is_large_ollama_model,
    unload_ollama_model,
)
from src.utils import get_logger, load_effective_channel_config, load_job_run_config

T = TypeVar("T")

WORKER_LOG_FILENAME = "worker.log"
STAGE_LOGS_DIRNAME = "logs"
LAST_ERROR_FILENAME = "last_error.json"
ERROR_TAIL_LINES = 30
DEFAULT_LOG_BUFFER_SIZE = 500
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def extract_subprocess_error_summary(
    stage: str,
    return_code: int,
    stderr_lines: list[str],
    combined_lines: list[str],
    *,
    max_lines: int = ERROR_TAIL_LINES,
) -> str:
    """Extrae el resumen del error real (traceback de Python o últimas 20-30 líneas de stderr/salida)."""
    clean_stderr = [_strip_ansi(line).rstrip() for line in stderr_lines if _strip_ansi(line).strip()]
    clean_combined = [_strip_ansi(line).rstrip() for line in combined_lines if _strip_ansi(line).strip()]

    def _slice_from_traceback(lines: list[str]) -> list[str] | None:
        for idx in range(len(lines) - 1, -1, -1):
            if "Traceback (most recent call last):" in lines[idx]:
                return lines[idx:][-max_lines:]
        return None

    selected: list[str] = []
    if clean_stderr:
        selected = _slice_from_traceback(clean_stderr) or clean_stderr[-max_lines:]
    elif clean_combined:
        tb = _slice_from_traceback(clean_combined)
        if tb:
            selected = tb
        else:
            # Rich/Typer suele imprimir errores de etapa a stdout ("Error en etapa ..." / "ERROR ...")
            err_idx: int | None = None
            for idx in range(len(clean_combined) - 1, -1, -1):
                low = clean_combined[idx].lower()
                if "error en etapa" in low or " error " in f" {low} " or "exception" in low:
                    err_idx = idx
                    break
            if err_idx is not None:
                start = max(0, err_idx - 5)
                selected = clean_combined[start:][-max_lines:]
            else:
                selected = clean_combined[-max_lines:]

    header = f"El subproceso ({stage}) terminó con código {return_code}."
    if not selected:
        return header
    body = "\n".join(selected).strip()
    if len(body) > 4000:
        body = "...\n" + body[-3996:]
    return f"{header}\n{body}"


def _write_stage_error_state(
    run_dir: Path,
    *,
    stage: str,
    return_code: int,
    summary: str,
    log_rel_path: str,
) -> None:
    logs_dir = run_dir / STAGE_LOGS_DIRNAME
    logs_dir.mkdir(parents=True, exist_ok=True)
    target = logs_dir / LAST_ERROR_FILENAME
    payload = {
        "stage": stage,
        "exit_code": int(return_code),
        "summary": summary,
        "log_file": log_rel_path,
        "timestamp": _utc_now_iso(),
    }
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(logs_dir), prefix=".last_error.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
DEFAULT_RECENT_JOBS_LIMIT = 20
DEFAULT_GRACE_KILL_TIMEOUT_SEC = 3.0
DEFAULT_HEARTBEAT_INTERVAL_SEC = 15.0
DEFAULT_PARALLEL_WHISPER_THREADS = 8

TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled", "paused_after_script"}

LANE_GPU = "gpu"
LANE_AUDIO = "audio"
LANE_RENDER = "render"
LANE_PACKAGE = "package"

LANE_ORDER: tuple[str, ...] = (LANE_GPU, LANE_AUDIO, LANE_RENDER, LANE_PACKAGE)
LANE_LABELS: dict[str, str] = {
    LANE_GPU: "GPU",
    LANE_AUDIO: "Audio",
    LANE_RENDER: "Render",
    LANE_PACKAGE: "Miniaturas",
}

PIPELINE_STAGES: tuple[str, ...] = (
    "script",
    "audio",
    "video",
    "package_metadata",
    "package_thumbnails",
)

STAGE_TO_DB_STAGE: dict[str, str] = {
    "script": "01_script",
    "audio": "02_audio",
    "video": "03_video",
    "package_metadata": "04_package_metadata",
    "package_thumbnails": "04_package",
    "custom": "running",
}

STAGE_BASE_PROGRESS: dict[str, int] = {
    "script": 10,
    "audio": 35,
    "video": 62,
    "package_metadata": 86,
    "package_thumbnails": 94,
    "custom": 5,
}

STAGE_DONE_PROGRESS: dict[str, int] = {
    "script": 25,
    "audio": 55,
    "video": 82,
    "package_metadata": 92,
    "package_thumbnails": 100,
    "custom": 100,
}

LOCAL_IMAGE_PROVIDERS = frozenset({"local", "a1111", "comfyui", "forge", "diffusers"})

_STAGE_PATTERNS: list[tuple[re.Pattern[str], str, str, int]] = [
    (re.compile(r"(1/4\s+Etapa\s+script|Etapa\s+01|01_script|generando\s+outline)", re.IGNORECASE), "script", "01_script", 15),
    (re.compile(r"(Guion\s+generado|Etapa\s+01\s+completada|Pipeline\s+pausado\s+tras\s+etapa\s+script)", re.IGNORECASE), "script", "01_script", 25),
    (re.compile(r"(2/4\s+Etapa\s+audio|Etapa\s+02|02_audio|sintetizando\s+\d+\s+escena)", re.IGNORECASE), "audio", "02_audio", 40),
    (re.compile(r"(Audio\s+generado|Etapa\s+02\s+completada)", re.IGNORECASE), "audio", "02_audio", 55),
    (re.compile(r"(3/4\s+Etapa\s+video|Etapa\s+03|03_video|renderizando\s+video)", re.IGNORECASE), "video", "03_video", 70),
    (re.compile(r"(Video\s+generado|Etapa\s+03\s+completada)", re.IGNORECASE), "video", "03_video", 85),
    (re.compile(r"(Metadata\s+generada|solo\s+metadata\s+LLM)", re.IGNORECASE), "package_metadata", "04_package_metadata", 90),
    (re.compile(r"(4/4\s+Etapa\s+package|Etapa\s+04|04_package|Empaquetado\s+generado)", re.IGNORECASE), "package", "04_package", 95),
    (re.compile(r"(Pipeline\s+completado|Etapa\s+04\s+completada)", re.IGNORECASE), "package", "04_package", 100),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_slot_env(name: str, default: int = 1) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(1, val)
    except ValueError:
        return default


def detect_stage_from_log_line(line: str) -> tuple[str, str, int] | None:
    """Detecta `(stage_name, db_stage, progress_pct)` a partir de una línea de log."""
    for pattern, stage_name, db_stage, pct in _STAGE_PATTERNS:
        if pattern.search(line):
            return stage_name, db_stage, pct
    return None


def interleave_round_robin(items: list[T], key: Callable[[T], str]) -> list[T]:
    """Intercala ítems por clave (ej. `channel_slug`) en orden Round-Robin para N canales: Ch1 -> Ch2 -> ... -> ChN -> Ch1."""
    buckets: OrderedDict[str, deque[T]] = OrderedDict()
    for item in items:
        k = key(item)
        if k not in buckets:
            buckets[k] = deque()
        buckets[k].append(item)

    result: list[T] = []
    while buckets:
        empty_keys: list[str] = []
        for k, q in buckets.items():
            result.append(q.popleft())
            if not q:
                empty_keys.append(k)
        for k in empty_keys:
            del buckets[k]
    return result


def detect_mixed_ollama_models(models_by_channel: dict[str, str]) -> list[str]:
    """Detecta modelos Ollama distintos en un lote para advertir sobre model thrashing en 8 GB VRAM."""
    warnings: list[str] = []
    unique_models = sorted({m.strip() for m in models_by_channel.values() if m and m.strip()})
    if len(unique_models) > 1:
        detail = ", ".join(f"{ch}={m}" for ch, m in sorted(models_by_channel.items()))
        warnings.append(
            f"Lote con múltiples modelos Ollama ({detail}). Esto puede causar model thrashing en 8 GB VRAM; "
            f"se recomienda unificar en `{SAFE_PARALLEL_OLLAMA_MODEL}` para modo paralelo."
        )
    for model in unique_models:
        if is_large_ollama_model(model):
            warnings.append(
                f"Modelo Ollama grande detectado (`{model}`). Mientras corra en GPU, "
                "el carril Render usará fallback CPU (`libx264`) en lugar de `h264_nvenc` para evitar CUDA OOM."
            )
    return warnings


def normalize_stage_name(from_stage: str | None) -> str:
    """Normaliza un nombre de etapa inicial al identificador interno del pipeline."""
    if not from_stage or from_stage == "script":
        return "script"
    if from_stage in {"audio", "video", "package_metadata", "package_thumbnails"}:
        return from_stage
    if from_stage == "package":
        return "package_metadata"
    return "script"


def next_pipeline_stage(current_stage: str) -> str | None:
    """Devuelve la siguiente etapa en el pipeline, o `None` si ya es la última."""
    if current_stage not in PIPELINE_STAGES:
        return None
    idx = PIPELINE_STAGES.index(current_stage)
    if idx + 1 < len(PIPELINE_STAGES):
        return PIPELINE_STAGES[idx + 1]
    return None


@dataclass(slots=True)
class WorkerJobRequest:
    """Solicitud encolada para ser ejecutada por `StudioWorker` a través de los carriles."""

    job_id: str
    channel_id: str
    command: list[str] | None = None
    enqueued_at: str = field(default_factory=_utc_now_iso)
    test_mode: bool = False
    force: bool = False
    pause_after_script: bool = False
    stage_next: str = "script"
    stage_hint: str | None = None
    batch_id: str | None = None
    priority: int = 0
    enqueue_seq: int = 0
    llm_model: str | None = None
    uses_local_images: bool = False

    def lane_for_current_stage(self) -> str:
        if self.command is not None or self.stage_next == "custom":
            return LANE_GPU
        if self.stage_next in {"script", "package_metadata"}:
            return LANE_GPU
        if self.stage_next == "audio":
            return LANE_AUDIO
        if self.stage_next == "video":
            return LANE_GPU if self.uses_local_images else LANE_RENDER
        if self.stage_next == "package_thumbnails":
            return LANE_PACKAGE
        return LANE_GPU

    def to_summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "channel_id": self.channel_id,
            "status": "queued",
            "stage": self.stage_hint or self.stage_next,
            "lane": self.lane_for_current_stage(),
            "priority": self.priority,
            "test_mode": self.test_mode,
            "enqueued_at": self.enqueued_at,
            "batch_id": self.batch_id,
        }


class StudioWorker:
    """Planificador paralelo por carriles (`gpu`, `audio`, `render`, `package`) con cola persistente SQLite."""

    def __init__(
        self,
        *,
        runs_dir: str | Path = "runs",
        channels_dir: str | Path = "channels",
        db_path: str | Path | None = None,
        cwd: str | Path | None = None,
        log_buffer_size: int = DEFAULT_LOG_BUFFER_SIZE,
        recent_jobs_limit: int = DEFAULT_RECENT_JOBS_LIMIT,
        grace_kill_timeout_sec: float = DEFAULT_GRACE_KILL_TIMEOUT_SEC,
        heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
        gpu_slots: int | None = None,
        audio_slots: int | None = None,
        render_slots: int | None = None,
        package_slots: int | None = None,
    ) -> None:
        load_dotenv()
        self.runs_dir = Path(runs_dir)
        self.channels_dir = Path(channels_dir)
        self.db_path = Path(db_path) if db_path is not None else None
        self.cwd = Path(cwd) if cwd is not None else None
        self.log_buffer_size = max(10, log_buffer_size)
        self.grace_kill_timeout_sec = max(0.1, grace_kill_timeout_sec)
        self.heartbeat_interval_sec = max(0.5, heartbeat_interval_sec)

        self.lane_slots: dict[str, int] = {
            LANE_GPU: max(1, gpu_slots if gpu_slots is not None else _parse_slot_env("WORKER_GPU_SLOTS", 1)),
            LANE_AUDIO: max(1, audio_slots if audio_slots is not None else _parse_slot_env("WORKER_AUDIO_SLOTS", 1)),
            LANE_RENDER: max(1, render_slots if render_slots is not None else _parse_slot_env("WORKER_RENDER_SLOTS", 1)),
            LANE_PACKAGE: max(1, package_slots if package_slots is not None else _parse_slot_env("WORKER_PACKAGE_SLOTS", 1)),
        }

        self._logger = get_logger(__name__)
        self._lane_semaphores: dict[str, asyncio.Semaphore] = {}
        self._pending_jobs: list[WorkerJobRequest] = []
        self._enqueue_counter: int = 0

        # Estado activo multi-carril
        self._active_jobs_by_id: dict[str, dict[str, Any]] = {}
        self._active_reqs_by_id: dict[str, WorkerJobRequest] = {}
        self._active_procs_by_id: dict[str, asyncio.subprocess.Process] = {}
        self._active_tasks_by_id: dict[str, asyncio.Task[None]] = {}
        self._cancel_requested_ids: set[str] = set()
        self._lane_active_ids: dict[str, list[str]] = {lane: [] for lane in LANE_ORDER}

        self._last_ollama_model: str | None = None
        self._queue_paused: bool = False
        self._wake_event: asyncio.Event | None = None
        self._scheduler_task: asyncio.Task[None] | None = None
        self._stopping: bool = False

        self._logs_by_job: dict[str, deque[dict[str, Any]]] = {}
        self._job_states: dict[str, dict[str, Any]] = {}
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._recent_jobs: deque[dict[str, Any]] = deque(maxlen=max(1, recent_jobs_limit))
        self._batches: dict[str, dict[str, Any]] = {}
        self._recovered_job_ids: list[str] = []

    def _ensure_primitives(self) -> asyncio.Event:
        if self._wake_event is None:
            self._wake_event = asyncio.Event()
        if not self._lane_semaphores:
            self._lane_semaphores = {
                lane: asyncio.Semaphore(self.lane_slots[lane]) for lane in LANE_ORDER
            }
        return self._wake_event

    def _wake(self) -> None:
        if self._wake_event is not None:
            self._wake_event.set()

    @property
    def is_running(self) -> bool:
        return self._scheduler_task is not None and not self._scheduler_task.done()

    @property
    def queue_paused(self) -> bool:
        return self._queue_paused

    @property
    def recovered_job_ids(self) -> list[str]:
        return list(self._recovered_job_ids)

    @property
    def worker_status(self) -> str:
        if self._stopping or not self.is_running:
            return "stopped"
        if self._active_jobs_by_id:
            return "busy"
        if self._queue_paused:
            return "paused"
        return "idle"

    def _inspect_job_hardware_profile(self, job_id: str, channel_id: str) -> tuple[str | None, bool]:
        """Inspecciona el modelo LLM efectivo y si el canal usa generación local de imágenes."""
        run_dir = self.runs_dir / job_id
        llm_model: str | None = None
        uses_local_images = False
        try:
            cfg, _ = load_effective_channel_config(
                run_dir,
                channel_id,
                channels_dir=self.channels_dir,
            )
            llm_model = cfg.llm.model or (os.getenv("LLM_DEFAULT_MODEL") or "").strip() or None
            img_provider = (cfg.visual.image_provider or os.getenv("IMAGE_PROVIDER") or "").strip().lower()
            if cfg.visual.mode == "scenes" and img_provider in LOCAL_IMAGE_PROVIDERS:
                uses_local_images = True
        except Exception:
            llm_model = (os.getenv("LLM_DEFAULT_MODEL") or "").strip() or None
        return llm_model, uses_local_images

    async def start(self) -> None:
        """Arranca el planificador por carriles y recupera jobs interrumpidos de SQLite."""
        init_db(self.db_path)
        self._stopping = False
        self._ensure_primitives()

        # Recuperación automática tras cierre inesperado: running -> queued
        recovered = recover_interrupted_queue_items(db_path=self.db_path)
        self._recovered_job_ids = [str(row["job_id"]) for row in recovered]
        if recovered:
            self._logger.warning(
                "Recuperación SQLite: %d job(s) en estado `running` devueltos a `queued`: %s",
                len(recovered),
                ", ".join(self._recovered_job_ids),
            )

        # Recargar cola persistente pendiente en memoria
        persisted_queued = list_job_queue_items(statuses=["queued"], db_path=self.db_path)
        existing_ids = {req.job_id for req in self._pending_jobs} | set(self._active_jobs_by_id.keys())
        for row in persisted_queued:
            jid = str(row["job_id"])
            if jid in existing_ids:
                continue
            channel_id = str(row["channel_slug"])
            stage_next = normalize_stage_name(str(row.get("stage_next") or "script"))
            job_cfg = load_job_run_config(self.runs_dir / jid)
            job_row = get_job(jid, db_path=self.db_path)
            test_mode = bool(
                (job_cfg.test_mode if job_cfg is not None else False)
                or (job_row.get("test_mode") if job_row is not None else False)
            )
            pause_after_script = bool(job_cfg.pause_after_script) if job_cfg is not None else False
            llm_model, uses_local_images = self._inspect_job_hardware_profile(jid, channel_id)
            self._enqueue_counter += 1
            req = WorkerJobRequest(
                job_id=jid,
                channel_id=channel_id,
                command=None,
                enqueued_at=str(row.get("created_at") or _utc_now_iso()),
                test_mode=test_mode,
                force=False,
                pause_after_script=pause_after_script,
                stage_next=stage_next,
                stage_hint=stage_next,
                batch_id=row.get("batch_id"),
                priority=int(row.get("priority") or 0),
                enqueue_seq=self._enqueue_counter,
                llm_model=llm_model,
                uses_local_images=uses_local_images,
            )
            self._pending_jobs.append(req)
            self._logs_by_job.setdefault(jid, deque(maxlen=self.log_buffer_size))
            self._job_states[jid] = {
                "job_id": jid,
                "channel_id": channel_id,
                "status": "queued",
                "stage": stage_next,
                "lane": req.lane_for_current_stage(),
                "progress_pct": STAGE_BASE_PROGRESS.get(stage_next, 0),
                "updated_at": _utc_now_iso(),
            }

        if self._scheduler_task is None or self._scheduler_task.done():
            self._scheduler_task = asyncio.create_task(self._scheduler_loop(), name="studio-worker-scheduler")
        self._wake()

    async def stop(self) -> None:
        """Detiene el planificador y termina limpiamente todos los subprocesos activos en cada carril."""
        self._stopping = True
        self._wake()

        # Terminar todos los subprocesos activos
        procs = list(self._active_procs_by_id.items())
        for jid, proc in procs:
            self._cancel_requested_ids.add(jid)
            if proc.returncode is None:
                await self._terminate_process_group(proc)

        # Esperar cierre de tareas de carril
        tasks = list(self._active_tasks_by_id.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if self._scheduler_task is not None and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._scheduler_task
        self._scheduler_task = None

    def pause_queue(self) -> dict[str, Any]:
        """Pausa el despacho de nuevas etapas/jobs sin interrumpir los subprocesos actualmente en ejecución."""
        self._queue_paused = True
        return self.get_queue_snapshot()

    def resume_queue(self) -> dict[str, Any]:
        """Reanuda el despacho de la cola."""
        self._queue_paused = False
        self._wake()
        return self.get_queue_snapshot()

    def build_cli_command(
        self,
        *,
        job_id: str,
        channel_id: str,
        test_mode: bool = False,
        force: bool = False,
        pause_after_script: bool = False,
        from_stage: str | None = None,
        ignore_stale_checkpoint: bool = False,
    ) -> list[str]:
        """Construye el comando monolítico de CLI (mantenido por retrocompatibilidad)."""
        cmd = [
            sys.executable,
            "-m",
            "src.cli",
            "run",
            "--channel",
            channel_id,
            "--job-id",
            job_id,
        ]
        if test_mode:
            cmd.append("--test-mode")
        if force:
            cmd.append("--force")
        if pause_after_script:
            cmd.extend(["--stop-after", "script"])
        if from_stage:
            cmd.extend(["--from-stage", from_stage])
        if ignore_stale_checkpoint:
            cmd.append("--ignore-stale-checkpoint")
        return cmd

    def build_stage_command(
        self,
        stage: str,
        *,
        job_id: str,
        channel_id: str,
        test_mode: bool = False,
        force: bool = False,
    ) -> list[str]:
        """Construye el comando CLI de una etapa puntual para ejecutarla en su carril dedicado."""
        if stage == "script":
            cmd = [sys.executable, "-m", "src.cli", "script", "--channel", channel_id, "--job", job_id]
        elif stage == "audio":
            cmd = [sys.executable, "-m", "src.cli", "audio", "--channel", channel_id, "--job", job_id]
        elif stage == "video":
            cmd = [sys.executable, "-m", "src.cli", "video", "--channel", channel_id, "--job", job_id]
        elif stage == "package_metadata":
            cmd = [
                sys.executable,
                "-m",
                "src.cli",
                "package",
                "--channel",
                channel_id,
                "--job",
                job_id,
                "--only-metadata",
            ]
        elif stage == "package_thumbnails":
            cmd = [
                sys.executable,
                "-m",
                "src.cli",
                "package",
                "--channel",
                channel_id,
                "--job",
                job_id,
                "--only-thumbnails",
            ]
        else:
            return self.build_cli_command(
                job_id=job_id,
                channel_id=channel_id,
                test_mode=test_mode,
                force=force,
            )

        if test_mode:
            cmd.append("--test-mode")
        if force:
            cmd.append("--force")
        return cmd

    def register_batch(
        self,
        batch_id: str,
        *,
        job_ids: list[str],
        max_cost_usd: float | None = None,
        name: str | None = None,
        round_robin: bool = False,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Registra un lote de jobs encolados con tope de costo acumulado opcional."""
        record = {
            "batch_id": batch_id,
            "name": name,
            "job_ids": list(job_ids),
            "max_cost_usd": float(max_cost_usd) if max_cost_usd is not None else None,
            "accumulated_cost_usd": 0.0,
            "completed_jobs": 0,
            "failed_jobs": 0,
            "stopped_by_budget": False,
            "cancelled_due_to_budget": [],
            "round_robin": bool(round_robin),
            "warnings": list(warnings or []),
            "created_at": _utc_now_iso(),
        }
        self._batches[batch_id] = record
        return dict(record)

    def _is_batch_budget_exceeded(self, batch_id: str) -> bool:
        batch = self._batches.get(batch_id)
        if batch is None:
            return False
        limit = batch.get("max_cost_usd")
        if limit is None:
            return False
        spent = float(batch.get("accumulated_cost_usd") or 0.0)
        if limit == 0.0:
            return spent > 0.0
        return spent >= float(limit)

    def _cancel_remaining_batch_jobs(self, batch_id: str, reason: str) -> list[str]:
        """Cancela los jobs pendientes en cola de `batch_id` tras superar `max_cost_usd`."""
        batch = self._batches.get(batch_id)
        cancelled_ids: list[str] = []
        remaining: list[WorkerJobRequest] = []
        now = _utc_now_iso()

        for item in self._pending_jobs:
            if item.batch_id != batch_id:
                remaining.append(item)
                continue

            cancelled_ids.append(item.job_id)
            update_job_queue_item(
                item.job_id,
                status="cancelled",
                error=reason,
                db_path=self.db_path,
            )
            if get_job(item.job_id, db_path=self.db_path) is not None:
                update_job_stage(
                    item.job_id,
                    status="cancelled",
                    error_message=reason,
                    db_path=self.db_path,
                )

            log_entry = {
                "job_id": item.job_id,
                "lane": item.lane_for_current_stage(),
                "stream": "stderr",
                "line": reason,
                "timestamp": now,
            }
            self._logs_by_job.setdefault(item.job_id, deque(maxlen=self.log_buffer_size)).append(log_entry)
            run_dir = self.runs_dir / item.job_id
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / WORKER_LOG_FILENAME).open("a", encoding="utf-8") as fh:
                fh.write(f"[{now}] [stderr] {reason}\n")

            state = {
                "job_id": item.job_id,
                "channel_id": item.channel_id,
                "status": "cancelled",
                "stage": item.stage_next,
                "lane": item.lane_for_current_stage(),
                "progress_pct": 0,
                "batch_id": batch_id,
                "error": reason,
                "updated_at": now,
                "finished_at": now,
            }
            self._job_states[item.job_id] = state
            self._recent_jobs.appendleft(dict(state))
            self._emit(item.job_id, "log", log_entry)
            self._emit(item.job_id, "status", state)
            self._emit(item.job_id, "done", state)

        self._pending_jobs = remaining
        if batch is not None:
            batch["stopped_by_budget"] = True
            batch["cancelled_due_to_budget"].extend(cancelled_ids)
        return cancelled_ids

    async def enqueue(
        self,
        *,
        job_id: str,
        channel_id: str,
        command: list[str] | None = None,
        test_mode: bool = False,
        force: bool = False,
        pause_after_script: bool = False,
        from_stage: str | None = None,
        stage_hint: str | None = None,
        batch_id: str | None = None,
        priority: int = 0,
    ) -> dict[str, Any]:
        """Encola un job en SQLite (`job_queue`) y en el planificador por carriles."""
        if job_id in self._active_jobs_by_id:
            raise ValueError(f"El job `{job_id}` ya está en ejecución.")
        if any(item.job_id == job_id for item in self._pending_jobs):
            raise ValueError(f"El job `{job_id}` ya está en cola.")

        # Compatibilidad con tests que parchean `worker.build_cli_command` en la instancia
        resolved_cmd: list[str] | None = list(command) if command is not None else None
        if resolved_cmd is None and "build_cli_command" in self.__dict__:
            resolved_cmd = list(
                self.build_cli_command(
                    job_id=job_id,
                    channel_id=channel_id,
                    test_mode=test_mode,
                    force=force,
                    pause_after_script=pause_after_script,
                    from_stage=from_stage,
                )
            )

        initial_stage = "custom" if resolved_cmd is not None else normalize_stage_name(from_stage)
        llm_model, uses_local_images = self._inspect_job_hardware_profile(job_id, channel_id)
        self._enqueue_counter += 1

        req = WorkerJobRequest(
            job_id=job_id,
            channel_id=channel_id,
            command=resolved_cmd,
            test_mode=test_mode,
            force=force,
            pause_after_script=pause_after_script,
            stage_next=initial_stage,
            stage_hint=stage_hint or from_stage or initial_stage,
            batch_id=batch_id,
            priority=priority,
            enqueue_seq=self._enqueue_counter,
            llm_model=llm_model,
            uses_local_images=uses_local_images,
        )

        init_db(self.db_path)
        existing = get_job(job_id, db_path=self.db_path)
        if existing is None:
            create_job(
                job_id,
                channel_id,
                status="queued",
                current_stage=stage_hint or from_stage,
                test_mode=test_mode,
                db_path=self.db_path,
            )
        else:
            update_job_stage(
                job_id,
                status="queued",
                current_stage=stage_hint or from_stage,
                clear_error=True,
                db_path=self.db_path,
            )

        enqueue_job_queue_item(
            job_id,
            channel_id,
            batch_id=batch_id,
            priority=priority,
            stage_next=initial_stage,
            status="queued",
            db_path=self.db_path,
        )

        self._cancel_requested_ids.discard(job_id)
        self._logs_by_job.setdefault(job_id, deque(maxlen=self.log_buffer_size))
        self._job_states[job_id] = {
            "job_id": job_id,
            "channel_id": channel_id,
            "status": "queued",
            "stage": req.stage_hint,
            "lane": req.lane_for_current_stage(),
            "progress_pct": 0,
            "updated_at": _utc_now_iso(),
        }

        self._pending_jobs.append(req)
        self._emit(job_id, "status", self._job_states[job_id])
        self._wake()
        return req.to_summary()

    async def enqueue_batch(
        self,
        items: list[dict[str, Any]],
        *,
        batch_id: str,
        max_cost_usd: float | None = None,
        name: str | None = None,
        round_robin: bool = True,
        warnings: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Encola un lote de jobs aplicando opcionalmente política Round-Robin por canal."""
        ordered = (
            interleave_round_robin(items, key=lambda x: str(x["channel_id"]))
            if round_robin
            else list(items)
        )
        job_ids = [str(item["job_id"]) for item in ordered]
        self.register_batch(
            batch_id,
            job_ids=job_ids,
            max_cost_usd=max_cost_usd,
            name=name,
            round_robin=round_robin,
            warnings=warnings,
        )
        summaries: list[dict[str, Any]] = []
        for idx, item in enumerate(ordered):
            summary = await self.enqueue(
                job_id=str(item["job_id"]),
                channel_id=str(item["channel_id"]),
                command=item.get("command"),
                test_mode=bool(item.get("test_mode", False)),
                force=bool(item.get("force", False)),
                pause_after_script=bool(item.get("pause_after_script", False)),
                from_stage=item.get("from_stage"),
                stage_hint=item.get("stage_hint"),
                batch_id=batch_id,
                priority=idx,
            )
            summaries.append(summary)
        return summaries

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancela un job en cola o termina limpiamente su subproceso sin afectar otros carriles."""
        # 1. Caso en cola
        for idx, item in enumerate(self._pending_jobs):
            if item.job_id == job_id:
                self._pending_jobs.pop(idx)
                self._cancel_requested_ids.add(job_id)
                now = _utc_now_iso()
                update_job_queue_item(job_id, status="cancelled", db_path=self.db_path)
                if get_job(job_id, db_path=self.db_path) is not None:
                    update_job_stage(job_id, status="cancelled", db_path=self.db_path)
                state = {
                    "job_id": job_id,
                    "channel_id": item.channel_id,
                    "status": "cancelled",
                    "stage": item.stage_hint or item.stage_next,
                    "lane": item.lane_for_current_stage(),
                    "progress_pct": 0,
                    "updated_at": now,
                    "finished_at": now,
                }
                self._job_states[job_id] = state
                self._recent_jobs.appendleft(dict(state))
                self._emit(job_id, "status", state)
                self._emit(job_id, "done", state)
                return {"job_id": job_id, "cancelled": True, "was_state": "queued"}

        # 2. Caso en ejecución en alguno de los carriles
        if job_id in self._active_jobs_by_id:
            self._cancel_requested_ids.add(job_id)
            proc = self._active_procs_by_id.get(job_id)
            if proc is not None and proc.returncode is None:
                await self._terminate_process_group(proc)
            return {"job_id": job_id, "cancelled": True, "was_state": "running"}

        return {"job_id": job_id, "cancelled": False, "was_state": None}

    def get_queue_snapshot(self) -> dict[str, Any]:
        """Devuelve estado del worker, los 4 carriles en vivo, `active_jobs`, `active_job` y cola."""
        active_list = [dict(info) for info in self._active_jobs_by_id.values()]
        first_active = active_list[0] if active_list else None

        queued_by_lane: dict[str, int] = {lane: 0 for lane in LANE_ORDER}
        sorted_pending = sorted(self._pending_jobs, key=lambda r: (r.priority, r.enqueue_seq))
        for req in sorted_pending:
            lane = req.lane_for_current_stage()
            queued_by_lane[lane] = queued_by_lane.get(lane, 0) + 1

        lanes_snapshot: list[dict[str, Any]] = []
        for lane in LANE_ORDER:
            lane_job_ids = self._lane_active_ids.get(lane, [])
            lane_active_jobs = [
                dict(self._active_jobs_by_id[jid])
                for jid in lane_job_ids
                if jid in self._active_jobs_by_id
            ]
            lane_status = (
                "busy"
                if lane_active_jobs
                else ("paused" if self._queue_paused else "idle")
            )
            lanes_snapshot.append(
                {
                    "lane_id": lane,
                    "label": LANE_LABELS[lane],
                    "slots": self.lane_slots[lane],
                    "status": lane_status,
                    "active_job": lane_active_jobs[0] if lane_active_jobs else None,
                    "active_jobs": lane_active_jobs,
                    "queued_count": queued_by_lane.get(lane, 0),
                }
            )

        snapshot: dict[str, Any] = {
            "worker_status": self.worker_status,
            "queue_paused": self._queue_paused,
            "active_job": first_active,
            "active_jobs": active_list,
            "lanes": lanes_snapshot,
            "queued_jobs": [item.to_summary() for item in sorted_pending],
            "recent_jobs": list(self._recent_jobs),
        }
        if self._batches:
            snapshot["batches"] = [dict(b) for b in self._batches.values()]
        return snapshot

    def get_job_state(self, job_id: str) -> dict[str, Any] | None:
        if job_id in self._active_jobs_by_id:
            return dict(self._active_jobs_by_id[job_id])
        if job_id in self._job_states:
            return dict(self._job_states[job_id])
        row = get_job(job_id, db_path=self.db_path)
        if row is None:
            return None
        return {
            "job_id": job_id,
            "channel_id": row["channel_id"],
            "status": row["status"],
            "stage": row["current_stage"],
            "progress_pct": 100 if row["status"] == "completed" else 0,
            "updated_at": row["updated_at"],
            "error": row.get("error_message"),
        }

    def get_job_logs(self, job_id: str) -> list[dict[str, Any]]:
        """Devuelve el historial reciente de logs (ring buffer en memoria o `worker.log` en disco)."""
        buf = self._logs_by_job.get(job_id)
        if buf:
            return list(buf)

        log_path = self.runs_dir / job_id / WORKER_LOG_FILENAME
        if not log_path.is_file():
            return []

        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        recent = lines[-self.log_buffer_size :]
        return [
            {
                "job_id": job_id,
                "lane": None,
                "stream": "stdout",
                "line": line,
                "timestamp": None,
            }
            for line in recent
        ]

    def is_job_active(self, job_id: str) -> bool:
        """Devuelve True si el job está actualmente en ejecución en algún carril."""
        return job_id in self._active_jobs_by_id

    def is_job_active_or_queued(self, job_id: str) -> bool:
        if job_id in self._active_jobs_by_id:
            return True
        return any(item.job_id == job_id for item in self._pending_jobs)

    def forget_jobs(self, job_ids: set[str] | list[str]) -> None:
        """Elimina de la memoria del worker jobs ya purgados (ignorando los activos)."""
        targets = {str(jid) for jid in job_ids if str(jid) not in self._active_jobs_by_id}
        if not targets:
            return
        self._pending_jobs = [item for item in self._pending_jobs if item.job_id not in targets]
        for jid in targets:
            self._job_states.pop(jid, None)
            self._logs_by_job.pop(jid, None)
        if self._recent_jobs:
            remaining = [item for item in self._recent_jobs if item.get("job_id") not in targets]
            self._recent_jobs = deque(remaining, maxlen=self._recent_jobs.maxlen)

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        sub: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)
        self._subscribers.setdefault(job_id, set()).add(sub)
        return sub

    def unsubscribe(self, job_id: str, sub: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(job_id)
        if not subs:
            return
        subs.discard(sub)
        if not subs:
            self._subscribers.pop(job_id, None)

    def _emit(self, job_id: str, event_type: str, data: dict[str, Any]) -> None:
        event = {"event": event_type, "data": dict(data)}
        subs = self._subscribers.get(job_id)
        if not subs:
            return
        for sub in list(subs):
            try:
                sub.put_nowait(event)
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    sub.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    sub.put_nowait(event)

    async def _terminate_process_group(self, proc: asyncio.subprocess.Process) -> None:
        """Termina el grupo de procesos completo (`SIGTERM`, espera de gracia y `SIGKILL`)."""
        if proc.returncode is not None:
            return

        pid = proc.pid
        try:
            if os.name == "posix":
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            return
        except OSError:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()

        try:
            await asyncio.wait_for(proc.wait(), timeout=self.grace_kill_timeout_sec)
            return
        except asyncio.TimeoutError:
            pass

        try:
            if os.name == "posix":
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            return
        except OSError:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()

        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=2.0)

    def _is_large_ollama_active_on_gpu(self) -> tuple[bool, str | None]:
        """Devuelve `(True, model)` si hay un modelo Ollama >= 8B activo en el carril GPU."""
        for jid in self._lane_active_ids.get(LANE_GPU, []):
            req = self._active_reqs_by_id.get(jid)
            if req is None:
                continue
            if req.stage_next in {"script", "package_metadata"} and is_large_ollama_model(req.llm_model):
                return True, req.llm_model
        return False, None

    def _build_stage_env(self, req: WorkerJobRequest, stage: str, lane: str) -> tuple[dict[str, str], list[str]]:
        """Construye el entorno del subproceso aplicando las restricciones de hardware por carril."""
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        notes: list[str] = []

        if stage == "audio":
            # En modo paralelo forzamos faster-whisper a CPU int8 con 8 hilos para no saturar VRAM/RAM
            threads = str(_parse_slot_env("WHISPER_CPU_THREADS", DEFAULT_PARALLEL_WHISPER_THREADS))
            env["WHISPER_DEVICE"] = "cpu"
            env["WHISPER_COMPUTE_TYPE"] = "int8"
            env["WHISPER_CPU_THREADS"] = threads

        if stage == "video" and lane == LANE_RENDER:
            large_active, active_model = self._is_large_ollama_active_on_gpu()
            if large_active:
                env["VIDEO_ENCODER"] = "libx264"
                notes.append(
                    f"[hardware-guard] Modelo Ollama grande activo en GPU ({active_model}): "
                    "forzando `VIDEO_ENCODER=libx264` en CPU para evitar colisión VRAM con `h264_nvenc`."
                )

        return env, notes

    def _pick_next_for_lane(self, lane: str) -> WorkerJobRequest | None:
        """Selecciona el próximo job elegible para `lane` respetando prioridad/Round-Robin."""
        candidates = [
            req for req in self._pending_jobs
            if req.lane_for_current_stage() == lane and req.job_id not in self._active_jobs_by_id
        ]
        if not candidates:
            return None
        # En GPU priorizamos terminar `package_metadata` de jobs ya avanzados antes de iniciar guiones nuevos,
        # manteniendo el orden `(priority, enqueue_seq)` entre etapas equivalentes.
        candidates.sort(
            key=lambda r: (
                0 if (lane == LANE_GPU and r.stage_next == "package_metadata") else 1,
                r.priority,
                r.enqueue_seq,
            )
        )
        chosen = candidates[0]
        self._pending_jobs.remove(chosen)
        return chosen

    async def _scheduler_loop(self) -> None:
        wake = self._ensure_primitives()
        while not self._stopping:
            wake.clear()
            if not self._queue_paused:
                dispatched_any = True
                while dispatched_any and not self._stopping and not self._queue_paused:
                    dispatched_any = False
                    for lane in LANE_ORDER:
                        if len(self._lane_active_ids[lane]) >= self.lane_slots[lane]:
                            continue
                        req = self._pick_next_for_lane(lane)
                        if req is None:
                            continue
                        dispatched_any = True
                        self._launch_stage_task(req, lane)

            if self._stopping:
                break
            try:
                await asyncio.wait_for(wake.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

    def _launch_stage_task(self, req: WorkerJobRequest, lane: str) -> None:
        job_id = req.job_id
        stage = req.stage_next
        now = _utc_now_iso()

        prev_state = self._job_states.get(job_id) or {}
        started_at = prev_state.get("started_at") or now
        base_pct = max(int(prev_state.get("progress_pct") or 0), STAGE_BASE_PROGRESS.get(stage, 5))

        job_info = {
            "job_id": job_id,
            "channel_id": req.channel_id,
            "status": "running",
            "stage": stage if stage != "custom" else (req.stage_hint or "starting"),
            "lane": lane,
            "progress_pct": base_pct,
            "started_at": started_at,
            "updated_at": now,
            "pid": None,
            "test_mode": req.test_mode,
            "batch_id": req.batch_id,
        }

        self._lane_active_ids[lane].append(job_id)
        self._active_jobs_by_id[job_id] = job_info
        self._active_reqs_by_id[job_id] = req
        self._job_states[job_id] = dict(job_info)
        self._logs_by_job.setdefault(job_id, deque(maxlen=self.log_buffer_size))

        update_job_queue_item(
            job_id,
            stage_next=stage,
            status="running",
            clear_error=True,
            db_path=self.db_path,
        )
        if get_job(job_id, db_path=self.db_path) is not None:
            update_job_stage(
                job_id,
                status="running",
                current_stage=STAGE_TO_DB_STAGE.get(stage, stage),
                clear_error=True,
                db_path=self.db_path,
            )

        self._emit(job_id, "status", job_info)
        self._emit(
            job_id,
            "stage",
            {
                "job_id": job_id,
                "lane": lane,
                "stage": job_info["stage"],
                "progress_pct": base_pct,
                "timestamp": now,
            },
        )

        task = asyncio.create_task(
            self._run_stage_on_lane(req, stage, lane),
            name=f"worker-{lane}-{job_id}-{stage}",
        )
        self._active_tasks_by_id[job_id] = task

    async def _run_stage_on_lane(self, req: WorkerJobRequest, stage: str, lane: str) -> None:
        job_id = req.job_id
        sem = self._lane_semaphores[lane]
        run_dir = self.runs_dir / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / WORKER_LOG_FILENAME

        requeued = False
        try:
            async with sem:
                if job_id in self._cancel_requested_ids or self._stopping:
                    await self._finalize_job(req, lane, "cancelled", return_code=-1, error_msg=None)
                    return

                # Si este paso usa generación de imágenes local en GPU, descargar Ollama primero (`keep_alive: 0`)
                if stage == "video" and lane == LANE_GPU and req.uses_local_images:
                    unloaded = await asyncio.to_thread(
                        unload_ollama_model,
                        self._last_ollama_model or req.llm_model,
                    )
                    self._append_system_log(
                        job_id,
                        lane,
                        log_path,
                        f"[hardware-guard] Imágenes locales en GPU: Ollama keep_alive=0 ({'OK' if unloaded else 'omitido'}).",
                    )

                if stage in {"script", "package_metadata"} and req.llm_model:
                    self._last_ollama_model = req.llm_model

                cmd = (
                    list(req.command)
                    if req.command is not None
                    else self.build_stage_command(
                        stage,
                        job_id=job_id,
                        channel_id=req.channel_id,
                        test_mode=req.test_mode,
                        force=req.force,
                    )
                )
                env, guard_notes = self._build_stage_env(req, stage, lane)
                for note in guard_notes:
                    self._append_system_log(job_id, lane, log_path, note)

                stage_logs_dir = run_dir / STAGE_LOGS_DIRNAME
                stage_logs_dir.mkdir(parents=True, exist_ok=True)
                safe_stage_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", stage).strip("_") or "stage"
                stage_log_path = stage_logs_dir / f"{safe_stage_name}.log"
                stage_log_rel = f"{STAGE_LOGS_DIRNAME}/{safe_stage_name}.log"

                stderr_tail: deque[str] = deque(maxlen=200)
                combined_tail: deque[str] = deque(maxlen=200)
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(self.cwd) if self.cwd is not None else None,
                    env=env,
                    start_new_session=(os.name == "posix"),
                )
                self._active_procs_by_id[job_id] = proc
                if job_id in self._active_jobs_by_id:
                    self._active_jobs_by_id[job_id]["pid"] = proc.pid
                    self._job_states[job_id] = dict(self._active_jobs_by_id[job_id])

                with (
                    log_path.open("a", encoding="utf-8") as log_fh,
                    stage_log_path.open("w", encoding="utf-8") as stage_log_fh,
                ):
                    async def _pump(stream: asyncio.StreamReader | None, stream_name: str) -> None:
                        if stream is None:
                            return
                        while True:
                            raw_line = await stream.readline()
                            if not raw_line:
                                break
                            text_line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                            ts = _utc_now_iso()
                            formatted_line = f"[{ts}] [{lane}] [{stream_name}] {text_line}\n"
                            log_fh.write(formatted_line)
                            log_fh.flush()
                            stage_log_fh.write(formatted_line)
                            stage_log_fh.flush()

                            entry = {
                                "job_id": job_id,
                                "lane": lane,
                                "stream": stream_name,
                                "line": text_line,
                                "timestamp": ts,
                            }
                            self._logs_by_job[job_id].append(entry)
                            self._emit(job_id, "log", entry)

                            if text_line.strip():
                                combined_tail.append(text_line)
                                if stream_name == "stderr":
                                    stderr_tail.append(text_line)

                            detected = detect_stage_from_log_line(text_line)
                            active_info = self._active_jobs_by_id.get(job_id)
                            if detected is not None and active_info is not None:
                                stage_name, db_stage, pct = detected
                                if (
                                    active_info.get("stage") != stage_name
                                    or int(active_info.get("progress_pct") or 0) < pct
                                ):
                                    active_info["stage"] = stage_name
                                    active_info["progress_pct"] = max(
                                        int(active_info.get("progress_pct") or 0),
                                        pct,
                                    )
                                    active_info["updated_at"] = ts
                                    self._job_states[job_id] = dict(active_info)
                                    if get_job(job_id, db_path=self.db_path) is not None:
                                        update_job_stage(
                                            job_id,
                                            current_stage=db_stage,
                                            db_path=self.db_path,
                                        )
                                    self._emit(
                                        job_id,
                                        "stage",
                                        {
                                            "job_id": job_id,
                                            "lane": lane,
                                            "stage": stage_name,
                                            "progress_pct": active_info["progress_pct"],
                                            "timestamp": ts,
                                        },
                                    )

                    await asyncio.gather(
                        _pump(proc.stdout, "stdout"),
                        _pump(proc.stderr, "stderr"),
                    )
                    return_code = await proc.wait()

                if job_id in self._cancel_requested_ids:
                    await self._finalize_job(req, lane, "cancelled", return_code=return_code, error_msg=None)
                    return

                if return_code != 0:
                    err_msg = extract_subprocess_error_summary(
                        stage,
                        return_code,
                        list(stderr_tail),
                        list(combined_tail),
                    )
                    _write_stage_error_state(
                        run_dir,
                        stage=stage,
                        return_code=return_code,
                        summary=err_msg,
                        log_rel_path=stage_log_rel,
                    )
                    await self._finalize_job(req, lane, "failed", return_code=return_code, error_msg=err_msg)
                    return

                # Etapa exitosa: limpiar estado de error previo si existía
                (stage_logs_dir / LAST_ERROR_FILENAME).unlink(missing_ok=True)

                # Guard de checkpoint: antes de avanzar de `script` a `audio`, verificar que
                # `stage_status.json` (si fue escrito por la etapa) confirme `script=completed` sin error
                # y que `02_script.json` exista en disco.
                if stage == "script":
                    stage_doc = load_stage_status(run_dir)
                    if stage_doc is not None:
                        script_ck = stage_doc.stages.get("script")
                        script_file = run_dir / "02_script.json"
                        if (
                            script_ck is None
                            or script_ck.status != "completed"
                            or script_ck.error
                            or not script_file.is_file()
                        ):
                            ck_err = (
                                "Etapa `script` no completó correctamente según `stage_status.json` "
                                f"(status={script_ck.status if script_ck else 'missing'}, "
                                f"02_script_exists={script_file.is_file()}); se bloquea avance a `audio`."
                            )
                            self._write_last_error(
                                run_dir,
                                stage=stage,
                                return_code=1,
                                summary=ck_err,
                                log_rel_path=stage_log_rel,
                            )
                            await self._finalize_job(req, lane, "failed", return_code=1, error_msg=ck_err)
                            return

                # Etapa exitosa: determinar si pausa tras script, avanza a la siguiente etapa o termina el job
                if stage == "script" and req.pause_after_script:
                    if get_job(job_id, db_path=self.db_path) is not None:
                        update_job_stage(
                            job_id,
                            status="paused_after_script",
                            current_stage="01_script",
                            clear_error=True,
                            db_path=self.db_path,
                        )
                    await self._finalize_job(
                        req,
                        lane,
                        "paused_after_script",
                        return_code=0,
                        error_msg=None,
                        override_pct=25,
                    )
                    return

                next_stage = None if stage == "custom" else next_pipeline_stage(stage)
                if next_stage is not None:
                    req.stage_next = next_stage
                    req.stage_hint = next_stage
                    done_pct = STAGE_DONE_PROGRESS.get(stage, 50)
                    now = _utc_now_iso()
                    update_job_queue_item(
                        job_id,
                        stage_next=next_stage,
                        status="queued",
                        clear_error=True,
                        db_path=self.db_path,
                    )
                    if get_job(job_id, db_path=self.db_path) is not None:
                        update_job_stage(
                            job_id,
                            status="running",
                            current_stage=next_stage,
                            clear_error=True,
                            db_path=self.db_path,
                        )
                    queued_state = {
                        "job_id": job_id,
                        "channel_id": req.channel_id,
                        "status": "queued",
                        "stage": next_stage,
                        "lane": req.lane_for_current_stage(),
                        "progress_pct": done_pct,
                        "started_at": self._active_jobs_by_id.get(job_id, {}).get("started_at"),
                        "updated_at": now,
                        "batch_id": req.batch_id,
                    }
                    self._job_states[job_id] = queued_state
                    self._pending_jobs.append(req)
                    requeued = True
                    self._emit(job_id, "status", queued_state)
                    return

                # Última etapa completada
                db_row = get_job(job_id, db_path=self.db_path)
                if db_row is not None and db_row.get("status") == "paused_after_script":
                    await self._finalize_job(
                        req,
                        lane,
                        "paused_after_script",
                        return_code=0,
                        error_msg=None,
                        override_pct=25,
                    )
                else:
                    await self._finalize_job(req, lane, "completed", return_code=0, error_msg=None)

        except asyncio.CancelledError:
            if not requeued and job_id in self._active_jobs_by_id:
                await self._finalize_job(req, lane, "cancelled", return_code=-1, error_msg=None)
            raise
        except Exception as exc:
            await self._finalize_job(req, lane, "failed", return_code=-1, error_msg=str(exc))
        finally:
            self._active_procs_by_id.pop(job_id, None)
            self._active_jobs_by_id.pop(job_id, None)
            self._active_reqs_by_id.pop(job_id, None)
            self._active_tasks_by_id.pop(job_id, None)
            if job_id in self._lane_active_ids[lane]:
                self._lane_active_ids[lane].remove(job_id)
            self._cancel_requested_ids.discard(job_id)
            self._wake()

    def _append_system_log(self, job_id: str, lane: str, log_path: Path, message: str) -> None:
        ts = _utc_now_iso()
        entry = {
            "job_id": job_id,
            "lane": lane,
            "stream": "stdout",
            "line": message,
            "timestamp": ts,
        }
        self._logs_by_job.setdefault(job_id, deque(maxlen=self.log_buffer_size)).append(entry)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] [{lane}] [system] {message}\n")
        self._emit(job_id, "log", entry)

    async def _finalize_job(
        self,
        req: WorkerJobRequest,
        lane: str,
        final_status: str,
        *,
        return_code: int,
        error_msg: str | None,
        override_pct: int | None = None,
    ) -> None:
        job_id = req.job_id
        finished_at = _utc_now_iso()
        active_info = self._active_jobs_by_id.get(job_id) or {}
        if override_pct is not None:
            final_pct = override_pct
        elif final_status == "completed":
            final_pct = 100
        else:
            final_pct = int(active_info.get("progress_pct") or 0)

        update_job_queue_item(
            job_id,
            status=final_status,
            error=error_msg,
            clear_error=(error_msg is None),
            db_path=self.db_path,
        )

        db_row = get_job(job_id, db_path=self.db_path)
        if db_row is not None:
            if final_status == "completed":
                update_job_stage(job_id, status="completed", clear_error=True, db_path=self.db_path)
            elif final_status == "cancelled":
                update_job_stage(job_id, status="cancelled", db_path=self.db_path)
            elif final_status == "failed":
                update_job_stage(
                    job_id,
                    status="failed",
                    error_message=error_msg or f"Exit code {return_code}",
                    db_path=self.db_path,
                )

        final_state: dict[str, Any] = {
            "job_id": job_id,
            "channel_id": req.channel_id,
            "status": final_status,
            "stage": active_info.get("stage") or req.stage_next,
            "lane": lane,
            "progress_pct": final_pct,
            "return_code": return_code,
            "started_at": active_info.get("started_at"),
            "finished_at": finished_at,
            "updated_at": finished_at,
            "batch_id": req.batch_id,
        }
        if final_status == "failed":
            final_state["error"] = error_msg or f"Exit code {return_code}"

        self._job_states[job_id] = final_state
        self._recent_jobs.appendleft(dict(final_state))

        # Contabilizar costo del lote y cancelar jobs pendientes si se alcanza max_cost_usd
        if req.batch_id and req.batch_id in self._batches:
            batch_rec = self._batches[req.batch_id]
            db_row_after = get_job(job_id, db_path=self.db_path)
            job_cost = float((db_row_after or {}).get("estimated_cost_usd") or 0.0)
            batch_rec["accumulated_cost_usd"] = round(
                float(batch_rec.get("accumulated_cost_usd") or 0.0) + job_cost,
                8,
            )
            if final_status == "completed":
                batch_rec["completed_jobs"] = int(batch_rec.get("completed_jobs") or 0) + 1
            elif final_status == "failed":
                batch_rec["failed_jobs"] = int(batch_rec.get("failed_jobs") or 0) + 1

            if self._is_batch_budget_exceeded(req.batch_id):
                limit = float(batch_rec["max_cost_usd"])
                spent = float(batch_rec["accumulated_cost_usd"])
                reason = (
                    f"Lote {req.batch_id} detenido por tope de presupuesto "
                    f"(${spent:.4f} / ${limit:.4f}). Jobs restantes cancelados automáticamente."
                )
                self._logger.warning(reason)
                self._cancel_remaining_batch_jobs(req.batch_id, reason)

        self._emit(job_id, "status", final_state)
        if final_status == "failed":
            self._emit(job_id, "error", final_state)
        self._emit(job_id, "done", final_state)
