"""Worker secuencial asíncrono (`StudioWorker`) para ejecutar jobs del pipeline sin saturar VRAM.

Características principales:
- Concurrencia estricta = 1 subproceso pesado a la vez (`asyncio.Queue`).
- Invoca la CLI real (`sys.executable -m src.cli ...`) con `PYTHONUNBUFFERED=1`.
- Cancelación limpia del grupo de procesos (`start_new_session=True` + `os.killpg` SIGTERM -> SIGKILL).
- Captura de `stdout`/`stderr` línea por línea en `runs/{job_id}/worker.log` y ring buffer en memoria.
- Detección de etapa activa y difusión de eventos SSE (`status`, `stage`, `log`, `done`, `error`).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.db import create_job, get_job, init_db, update_job_stage
from src.utils import get_logger

WORKER_LOG_FILENAME = "worker.log"
DEFAULT_LOG_BUFFER_SIZE = 500
DEFAULT_RECENT_JOBS_LIMIT = 20
DEFAULT_GRACE_KILL_TIMEOUT_SEC = 3.0
DEFAULT_HEARTBEAT_INTERVAL_SEC = 15.0

TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled", "paused_after_script"}

_STAGE_PATTERNS: list[tuple[re.Pattern[str], str, str, int]] = [
    (re.compile(r"(1/4\s+Etapa\s+script|Etapa\s+01|01_script|generando\s+outline)", re.IGNORECASE), "script", "01_script", 15),
    (re.compile(r"(Guion\s+generado|Etapa\s+01\s+completada|Pipeline\s+pausado\s+tras\s+etapa\s+script)", re.IGNORECASE), "script", "01_script", 25),
    (re.compile(r"(2/4\s+Etapa\s+audio|Etapa\s+02|02_audio|sintetizando\s+\d+\s+escena)", re.IGNORECASE), "audio", "02_audio", 40),
    (re.compile(r"(Audio\s+generado|Etapa\s+02\s+completada)", re.IGNORECASE), "audio", "02_audio", 55),
    (re.compile(r"(3/4\s+Etapa\s+video|Etapa\s+03|03_video|renderizando\s+video)", re.IGNORECASE), "video", "03_video", 70),
    (re.compile(r"(Video\s+generado|Etapa\s+03\s+completada)", re.IGNORECASE), "video", "03_video", 85),
    (re.compile(r"(4/4\s+Etapa\s+package|Etapa\s+04|04_package|Empaquetado\s+generado)", re.IGNORECASE), "package", "04_package", 92),
    (re.compile(r"(Pipeline\s+completado|Etapa\s+04\s+completada)", re.IGNORECASE), "package", "04_package", 100),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_stage_from_log_line(line: str) -> tuple[str, str, int] | None:
    """Detecta `(stage_name, db_stage, progress_pct)` a partir de una línea de log."""
    for pattern, stage_name, db_stage, pct in _STAGE_PATTERNS:
        if pattern.search(line):
            return stage_name, db_stage, pct
    return None


@dataclass(slots=True)
class WorkerJobRequest:
    """Solicitud encolada para ser ejecutada secuencialmente por `StudioWorker`."""

    job_id: str
    channel_id: str
    command: list[str]
    enqueued_at: str = field(default_factory=_utc_now_iso)
    test_mode: bool = False
    stage_hint: str | None = None
    batch_id: str | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "channel_id": self.channel_id,
            "status": "queued",
            "stage": self.stage_hint,
            "test_mode": self.test_mode,
            "enqueued_at": self.enqueued_at,
            "batch_id": self.batch_id,
        }


class StudioWorker:
    """Cola secuencial (1 job a la vez) basada en `asyncio.Queue` y subprocesos CLI."""

    def __init__(
        self,
        *,
        runs_dir: str | Path = "runs",
        db_path: str | Path | None = None,
        cwd: str | Path | None = None,
        log_buffer_size: int = DEFAULT_LOG_BUFFER_SIZE,
        recent_jobs_limit: int = DEFAULT_RECENT_JOBS_LIMIT,
        grace_kill_timeout_sec: float = DEFAULT_GRACE_KILL_TIMEOUT_SEC,
        heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.db_path = Path(db_path) if db_path is not None else None
        self.cwd = Path(cwd) if cwd is not None else None
        self.log_buffer_size = max(10, log_buffer_size)
        self.grace_kill_timeout_sec = max(0.1, grace_kill_timeout_sec)
        self.heartbeat_interval_sec = max(0.5, heartbeat_interval_sec)

        self._logger = get_logger(__name__)
        self._queue: asyncio.Queue[WorkerJobRequest] = asyncio.Queue()
        self._queued_items: list[WorkerJobRequest] = []
        self._cancelled_queued_ids: set[str] = set()

        self._active_job: dict[str, Any] | None = None
        self._active_process: asyncio.subprocess.Process | None = None
        self._active_cancel_requested: bool = False

        self._queue_paused: bool = False
        self._resume_event: asyncio.Event | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping: bool = False

        self._logs_by_job: dict[str, deque[dict[str, Any]]] = {}
        self._job_states: dict[str, dict[str, Any]] = {}
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._recent_jobs: deque[dict[str, Any]] = deque(maxlen=max(1, recent_jobs_limit))
        self._batches: dict[str, dict[str, Any]] = {}

    def _ensure_event(self) -> asyncio.Event:
        if self._resume_event is None:
            self._resume_event = asyncio.Event()
            if not self._queue_paused:
                self._resume_event.set()
        return self._resume_event

    @property
    def is_running(self) -> bool:
        return self._worker_task is not None and not self._worker_task.done()

    @property
    def queue_paused(self) -> bool:
        return self._queue_paused

    @property
    def worker_status(self) -> str:
        if self._stopping or not self.is_running:
            return "stopped"
        if self._active_job is not None:
            return "busy"
        if self._queue_paused:
            return "paused"
        return "idle"

    async def start(self) -> None:
        """Arranca el loop consumidor del worker dentro del event loop actual."""
        init_db(self.db_path)
        self._stopping = False
        self._ensure_event()
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._run_loop(), name="studio-worker-loop")

    async def stop(self) -> None:
        """Detiene el worker y termina limpiamente cualquier subproceso activo."""
        self._stopping = True
        if self._resume_event is not None:
            self._resume_event.set()

        proc = self._active_process
        if proc is not None and proc.returncode is None:
            self._active_cancel_requested = True
            await self._terminate_process_group(proc)

        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        self._worker_task = None

    def pause_queue(self) -> dict[str, Any]:
        """Pausa la toma de nuevos jobs de la cola sin interrumpir el job en ejecución."""
        self._queue_paused = True
        if self._resume_event is not None:
            self._resume_event.clear()
        return self.get_queue_snapshot()

    def resume_queue(self) -> dict[str, Any]:
        """Reanuda la toma de nuevos jobs de la cola."""
        self._queue_paused = False
        if self._resume_event is not None:
            self._resume_event.set()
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
    ) -> list[str]:
        """Construye el comando exacto de CLI para ejecutar un job como subproceso."""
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
        return cmd

    def register_batch(
        self,
        batch_id: str,
        *,
        job_ids: list[str],
        max_cost_usd: float | None = None,
        name: str | None = None,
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

        for item in self._queued_items:
            if item.batch_id != batch_id:
                remaining.append(item)
                continue

            self._cancelled_queued_ids.add(item.job_id)
            cancelled_ids.append(item.job_id)
            if get_job(item.job_id, db_path=self.db_path) is not None:
                update_job_stage(
                    item.job_id,
                    status="cancelled",
                    error_message=reason,
                    db_path=self.db_path,
                )

            log_entry = {
                "job_id": item.job_id,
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
                "stage": item.stage_hint,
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

        self._queued_items = remaining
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
    ) -> dict[str, Any]:
        """Encola un job para ejecución estrictamente secuencial."""
        if self._active_job is not None and self._active_job["job_id"] == job_id:
            raise ValueError(f"El job `{job_id}` ya está en ejecución.")
        if any(item.job_id == job_id for item in self._queued_items):
            raise ValueError(f"El job `{job_id}` ya está en cola.")

        resolved_cmd = command or self.build_cli_command(
            job_id=job_id,
            channel_id=channel_id,
            test_mode=test_mode,
            force=force,
            pause_after_script=pause_after_script,
            from_stage=from_stage,
        )

        self._cancelled_queued_ids.discard(job_id)
        req = WorkerJobRequest(
            job_id=job_id,
            channel_id=channel_id,
            command=list(resolved_cmd),
            test_mode=test_mode,
            stage_hint=stage_hint or from_stage,
            batch_id=batch_id,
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

        self._logs_by_job.setdefault(job_id, deque(maxlen=self.log_buffer_size))
        self._job_states[job_id] = {
            "job_id": job_id,
            "channel_id": channel_id,
            "status": "queued",
            "stage": req.stage_hint,
            "progress_pct": 0,
            "updated_at": _utc_now_iso(),
        }

        self._queued_items.append(req)
        await self._queue.put(req)
        self._emit(job_id, "status", self._job_states[job_id])
        return req.to_summary()

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancela un job en cola o termina limpiamente el subproceso si está corriendo."""
        # 1. Caso en cola
        for idx, item in enumerate(self._queued_items):
            if item.job_id == job_id:
                self._queued_items.pop(idx)
                self._cancelled_queued_ids.add(job_id)
                now = _utc_now_iso()
                if get_job(job_id, db_path=self.db_path) is not None:
                    update_job_stage(job_id, status="cancelled", db_path=self.db_path)
                state = {
                    "job_id": job_id,
                    "channel_id": item.channel_id,
                    "status": "cancelled",
                    "stage": item.stage_hint,
                    "progress_pct": 0,
                    "updated_at": now,
                    "finished_at": now,
                }
                self._job_states[job_id] = state
                self._recent_jobs.appendleft(dict(state))
                self._emit(job_id, "status", state)
                self._emit(job_id, "done", state)
                return {"job_id": job_id, "cancelled": True, "was_state": "queued"}

        # 2. Caso en ejecución
        if self._active_job is not None and self._active_job["job_id"] == job_id:
            self._active_cancel_requested = True
            proc = self._active_process
            if proc is not None and proc.returncode is None:
                await self._terminate_process_group(proc)
            return {"job_id": job_id, "cancelled": True, "was_state": "running"}

        return {"job_id": job_id, "cancelled": False, "was_state": None}

    def get_queue_snapshot(self) -> dict[str, Any]:
        """Devuelve el estado actual del worker, job activo, cola, trabajos recientes y lotes."""
        snapshot: dict[str, Any] = {
            "worker_status": self.worker_status,
            "queue_paused": self._queue_paused,
            "active_job": dict(self._active_job) if self._active_job is not None else None,
            "queued_jobs": [item.to_summary() for item in self._queued_items],
            "recent_jobs": list(self._recent_jobs),
        }
        if self._batches:
            snapshot["batches"] = [dict(b) for b in self._batches.values()]
        return snapshot

    def get_job_state(self, job_id: str) -> dict[str, Any] | None:
        if self._active_job is not None and self._active_job["job_id"] == job_id:
            return dict(self._active_job)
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
                "stream": "stdout",
                "line": line,
                "timestamp": None,
            }
            for line in recent
        ]

    def is_job_active_or_queued(self, job_id: str) -> bool:
        if self._active_job is not None and self._active_job["job_id"] == job_id:
            return True
        return any(item.job_id == job_id for item in self._queued_items)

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

    async def _run_loop(self) -> None:
        resume_event = self._ensure_event()
        while not self._stopping:
            await resume_event.wait()
            if self._stopping:
                break

            req = await self._queue.get()
            try:
                if self._stopping:
                    break
                if req.job_id in self._cancelled_queued_ids:
                    self._cancelled_queued_ids.discard(req.job_id)
                    continue

                if self._queue_paused:
                    # Si pausaron justo mientras esperábamos, esperamos reanudación antes de arrancar.
                    await resume_event.wait()
                    if self._stopping or req.job_id in self._cancelled_queued_ids:
                        self._cancelled_queued_ids.discard(req.job_id)
                        continue

                self._queued_items = [item for item in self._queued_items if item.job_id != req.job_id]
                await self._execute_job(req)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._logger.exception("Error inesperado en loop de StudioWorker para job=%s: %s", req.job_id, exc)
            finally:
                self._queue.task_done()

    async def _execute_job(self, req: WorkerJobRequest) -> None:
        job_id = req.job_id
        run_dir = self.runs_dir / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / WORKER_LOG_FILENAME

        now = _utc_now_iso()
        self._active_cancel_requested = False
        self._active_job = {
            "job_id": job_id,
            "channel_id": req.channel_id,
            "status": "running",
            "stage": req.stage_hint or "starting",
            "progress_pct": 5,
            "started_at": now,
            "updated_at": now,
            "pid": None,
            "test_mode": req.test_mode,
            "batch_id": req.batch_id,
        }
        self._job_states[job_id] = dict(self._active_job)
        self._logs_by_job.setdefault(job_id, deque(maxlen=self.log_buffer_size))

        if get_job(job_id, db_path=self.db_path) is not None:
            update_job_stage(
                job_id,
                status="running",
                current_stage=req.stage_hint,
                clear_error=True,
                db_path=self.db_path,
            )

        self._emit(job_id, "status", self._active_job)

        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"

        proc: asyncio.subprocess.Process | None = None
        last_error_line: str | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *req.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.cwd) if self.cwd is not None else None,
                env=env,
                start_new_session=(os.name == "posix"),
            )
            self._active_process = proc
            self._active_job["pid"] = proc.pid
            self._job_states[job_id] = dict(self._active_job)

            with log_path.open("a", encoding="utf-8") as log_fh:
                async def _pump(stream: asyncio.StreamReader | None, stream_name: str) -> None:
                    nonlocal last_error_line
                    if stream is None:
                        return
                    while True:
                        raw_line = await stream.readline()
                        if not raw_line:
                            break
                        text_line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                        ts = _utc_now_iso()
                        log_fh.write(f"[{ts}] [{stream_name}] {text_line}\n")
                        log_fh.flush()

                        entry = {
                            "job_id": job_id,
                            "stream": stream_name,
                            "line": text_line,
                            "timestamp": ts,
                        }
                        self._logs_by_job[job_id].append(entry)
                        self._emit(job_id, "log", entry)

                        if stream_name == "stderr" and text_line.strip():
                            last_error_line = text_line.strip()

                        detected = detect_stage_from_log_line(text_line)
                        if detected is not None and self._active_job is not None:
                            stage_name, db_stage, pct = detected
                            if (
                                self._active_job.get("stage") != stage_name
                                or int(self._active_job.get("progress_pct") or 0) < pct
                            ):
                                self._active_job["stage"] = stage_name
                                self._active_job["progress_pct"] = max(
                                    int(self._active_job.get("progress_pct") or 0),
                                    pct,
                                )
                                self._active_job["updated_at"] = ts
                                self._job_states[job_id] = dict(self._active_job)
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
                                        "stage": stage_name,
                                        "progress_pct": self._active_job["progress_pct"],
                                        "timestamp": ts,
                                    },
                                )

                await asyncio.gather(
                    _pump(proc.stdout, "stdout"),
                    _pump(proc.stderr, "stderr"),
                )
                return_code = await proc.wait()

            finished_at = _utc_now_iso()
            if self._active_cancel_requested:
                final_status = "cancelled"
                final_pct = int(self._active_job.get("progress_pct") or 0)
                if get_job(job_id, db_path=self.db_path) is not None:
                    update_job_stage(job_id, status="cancelled", db_path=self.db_path)
            elif return_code == 0:
                db_row = get_job(job_id, db_path=self.db_path)
                if db_row is not None and db_row.get("status") == "paused_after_script":
                    final_status = "paused_after_script"
                    final_pct = 25
                else:
                    final_status = "completed"
                    final_pct = 100
                    if db_row is not None:
                        update_job_stage(job_id, status="completed", clear_error=True, db_path=self.db_path)
            else:
                final_status = "failed"
                final_pct = int(self._active_job.get("progress_pct") or 0)
                err_msg = last_error_line or f"El subproceso terminó con código {return_code}."
                if get_job(job_id, db_path=self.db_path) is not None:
                    update_job_stage(job_id, status="failed", error_message=err_msg, db_path=self.db_path)

            final_state = {
                "job_id": job_id,
                "channel_id": req.channel_id,
                "status": final_status,
                "stage": self._active_job.get("stage"),
                "progress_pct": final_pct,
                "return_code": return_code,
                "started_at": self._active_job.get("started_at"),
                "finished_at": finished_at,
                "updated_at": finished_at,
                "batch_id": req.batch_id,
            }
            if final_status == "failed":
                final_state["error"] = last_error_line or f"Exit code {return_code}"

            self._job_states[job_id] = final_state
            self._recent_jobs.appendleft(dict(final_state))

            # Contabilizar costo del lote y cancelar jobs restantes si se alcanza max_cost_usd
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

        except Exception as exc:
            finished_at = _utc_now_iso()
            err_state = {
                "job_id": job_id,
                "channel_id": req.channel_id,
                "status": "failed",
                "stage": self._active_job.get("stage") if self._active_job else None,
                "progress_pct": int(self._active_job.get("progress_pct") or 0) if self._active_job else 0,
                "error": str(exc),
                "finished_at": finished_at,
                "updated_at": finished_at,
            }
            if get_job(job_id, db_path=self.db_path) is not None:
                update_job_stage(job_id, status="failed", error_message=str(exc), db_path=self.db_path)
            self._job_states[job_id] = err_state
            self._recent_jobs.appendleft(dict(err_state))
            self._emit(job_id, "error", err_state)
            self._emit(job_id, "done", err_state)
        finally:
            self._active_process = None
            self._active_job = None
            self._active_cancel_requested = False
