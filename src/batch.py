"""Ejecutor por lotes (batch runner) confiable para corridas secuenciales nocturnas."""

from __future__ import annotations

import importlib
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.console import Console
from rich.table import Table

from src.db import create_job, get_job, init_db, update_job_stage
from src.models import ChannelConfig
from src.utils import console as default_console
from src.utils import generate_job_id, get_logger, load_channel_config

ERROR_LOG_FILENAME = "error.log"
MAX_ERROR_MESSAGE_CHARS = 2000
MAX_TRACEBACK_FRAMES = 8


class BatchQueueItem(BaseModel):
    """Elemento individual dentro de un archivo YAML de cola de trabajos."""

    model_config = ConfigDict(extra="forbid")

    channel: str = Field(min_length=1)
    count: int = Field(default=1, ge=1)
    test_mode: bool = False

    @field_validator("channel")
    @classmethod
    def _validate_channel_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("`channel` no puede estar vacío.")
        return cleaned


@dataclass(slots=True)
class BatchTask:
    """Unidad individual de trabajo expandida desde la cola o flags CLI."""

    channel: str
    test_mode: bool = False


@dataclass(slots=True)
class SingleJobExecution:
    """Resultado de ejecutar un único job completo dentro de un lote."""

    job_id: str
    video_duration_sec: float | None = None
    estimated_cost_usd: float = 0.0


@dataclass(slots=True)
class BatchJobSummary:
    """Resumen de ejecución de un job procesado por el batch runner."""

    job_id: str
    channel_id: str
    status: str
    test_mode: bool
    video_duration_sec: float | None
    estimated_cost_usd: float
    compute_time_sec: float
    error_message: str | None = None
    error_log_path: Path | None = None


@dataclass(slots=True)
class BatchRunResult:
    """Resultado agregado de una corrida por lotes."""

    jobs: list[BatchJobSummary]
    total_cost_usd: float
    total_compute_time_sec: float
    stopped_by_budget: bool
    max_cost_usd: float | None
    skipped_due_to_budget: int = 0

    @property
    def completed_count(self) -> int:
        return sum(1 for item in self.jobs if item.status == "completed")

    @property
    def failed_count(self) -> int:
        return sum(1 for item in self.jobs if item.status == "failed")


JobRunnerFn = Callable[..., SingleJobExecution | None]


def load_batch_queue(queue_path: str | Path) -> list[BatchQueueItem]:
    """Carga y valida una cola YAML de trabajos (`[{channel, count, test_mode}, ...]`)."""
    path = Path(queue_path)
    if not path.is_file():
        raise FileNotFoundError(f"Archivo de cola no encontrado: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "jobs" in raw:
            entries = raw["jobs"]
        elif "queue" in raw:
            entries = raw["queue"]
        else:
            raise ValueError(
                f"El archivo YAML `{path}` debe ser una lista o un objeto con clave `jobs`/`queue`."
            )
    else:
        entries = raw

    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError(f"La cola `{path}` debe contener al menos un elemento.")

    return [BatchQueueItem.model_validate(entry) for entry in entries]


def expand_batch_tasks(
    items: Sequence[BatchQueueItem],
    *,
    force_test_mode: bool = False,
) -> list[BatchTask]:
    """Expande los ítems de cola según `count` en tareas individuales secuenciales."""
    tasks: list[BatchTask] = []
    for item in items:
        effective_test_mode = bool(item.test_mode or force_test_mode)
        for _ in range(item.count):
            tasks.append(BatchTask(channel=item.channel, test_mode=effective_test_mode))
    return tasks


def resolve_batch_tasks(
    *,
    queue_path: str | Path | None = None,
    channel: str | None = None,
    count: int | None = None,
    test_mode: bool = False,
) -> list[BatchTask]:
    """Construye la lista secuencial de tareas desde un YAML o desde `--channel`/`--count`."""
    if queue_path is not None and channel is not None:
        raise ValueError("Indicá `--queue` o `--channel`, pero no ambos a la vez.")
    if queue_path is None and channel is None:
        raise ValueError("Debés indicar `--queue <archivo.yaml>` o `--channel <canal>`.")

    if queue_path is not None:
        items = load_batch_queue(queue_path)
        return expand_batch_tasks(items, force_test_mode=test_mode)

    assert channel is not None
    resolved_count = 1 if count is None else count
    if resolved_count < 1:
        raise ValueError("`--count` debe ser mayor o igual a 1.")

    item = BatchQueueItem(channel=channel, count=resolved_count, test_mode=test_mode)
    return expand_batch_tasks([item], force_test_mode=test_mode)


def format_summarized_traceback(
    exc: BaseException,
    *,
    max_frames: int = MAX_TRACEBACK_FRAMES,
) -> str:
    """Devuelve un traceback resumido con los últimos `max_frames` frames y el error final."""
    extracted = traceback.extract_tb(exc.__traceback__)
    lines: list[str] = ["Traceback (resumido):"]
    if extracted:
        omitted = max(0, len(extracted) - max_frames)
        if omitted > 0:
            lines.append(f"  ... ({omitted} frame(s) anteriores omitidos)")
        for frame in extracted[-max_frames:]:
            lines.append(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}')
            if frame.line:
                lines.append(f"    {frame.line.strip()}")
    lines.append(f"{type(exc).__name__}: {exc}")
    summary = "\n".join(lines)
    if len(summary) > MAX_ERROR_MESSAGE_CHARS:
        return summary[: MAX_ERROR_MESSAGE_CHARS - 3] + "..."
    return summary


def _budget_exceeded(accumulated_cost_usd: float, max_cost_usd: float | None) -> bool:
    if max_cost_usd is None:
        return False
    if max_cost_usd == 0.0:
        return accumulated_cost_usd > 0.0
    return accumulated_cost_usd >= max_cost_usd


def run_single_job_pipeline(
    channel_cfg: ChannelConfig,
    *,
    job_id: str,
    test_mode: bool = False,
    force: bool = False,
    clean_tmp: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    db_path: str | Path | None = None,
) -> SingleJobExecution:
    """Ejecuta el pipeline completo (`01_script -> 02_audio -> 03_video -> 04_package`) para un job."""
    script_mod = importlib.import_module("src.stages.01_script")
    audio_mod = importlib.import_module("src.stages.02_audio")
    video_mod = importlib.import_module("src.stages.03_video")
    package_mod = importlib.import_module("src.stages.04_package")

    script_res = script_mod.run_script_stage(
        channel_cfg,
        job_id=job_id,
        test_mode=test_mode,
        force=force,
        runs_dir=runs_dir,
        db_path=db_path,
    )
    active_job_id = script_res.job_id

    audio_mod.run_audio_stage(
        active_job_id,
        channel_cfg=channel_cfg,
        test_mode=test_mode,
        force=force,
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        db_path=db_path,
    )

    video_res = video_mod.run_video_stage(
        active_job_id,
        channel_cfg=channel_cfg,
        test_mode=test_mode,
        force=force,
        clean_tmp=clean_tmp,
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        db_path=db_path,
    )

    package_res = package_mod.run_package_stage(
        active_job_id,
        channel_cfg=channel_cfg,
        test_mode=test_mode,
        force=force,
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        db_path=db_path,
    )

    job_row = get_job(active_job_id, db_path=db_path)
    db_cost = float((job_row or {}).get("estimated_cost_usd") or 0.0)
    stage_cost = round(
        float(script_res.estimated_cost_usd)
        + float(video_res.image_cost_usd)
        + float(package_res.total_cost_usd),
        8,
    )
    return SingleJobExecution(
        job_id=active_job_id,
        video_duration_sec=float(video_res.manifest.duration_sec),
        estimated_cost_usd=max(db_cost, stage_cost),
    )


def run_batch(
    *,
    queue_path: str | Path | None = None,
    channel: str | None = None,
    count: int | None = None,
    test_mode: bool = False,
    force: bool = False,
    clean_tmp: bool = False,
    max_cost_usd: float | None = None,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    db_path: str | Path | None = None,
    job_runner: JobRunnerFn | None = None,
) -> BatchRunResult:
    """Procesa una cola de videos secuencialmente con aislamiento de fallos y tope de costo."""
    if max_cost_usd is not None and max_cost_usd < 0.0:
        raise ValueError("`--max-cost-usd` debe ser mayor o igual a 0.")

    logger = get_logger(__name__)
    init_db(db_path)

    tasks = resolve_batch_tasks(
        queue_path=queue_path,
        channel=channel,
        count=count,
        test_mode=test_mode,
    )

    runner = job_runner or run_single_job_pipeline
    runs_root = Path(runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)

    summaries: list[BatchJobSummary] = []
    accumulated_cost = 0.0
    stopped_by_budget = False
    skipped_due_to_budget = 0
    batch_started_at = time.monotonic()

    total_tasks = len(tasks)
    logger.info(
        "Iniciando batch de %d job(s) (max_cost_usd=%s).",
        total_tasks,
        f"${max_cost_usd:.4f}" if max_cost_usd is not None else "sin límite",
    )

    for idx, task in enumerate(tasks, start=1):
        if _budget_exceeded(accumulated_cost, max_cost_usd):
            stopped_by_budget = True
            skipped_due_to_budget = total_tasks - (idx - 1)
            logger.warning(
                "Tope de presupuesto alcanzado ($%.4f / $%.4f). Se detienen %d job(s) restante(s).",
                accumulated_cost,
                max_cost_usd,
                skipped_due_to_budget,
            )
            break

        job_id = generate_job_id(runs_dir=runs_root)
        run_dir = runs_root / job_id
        run_dir.mkdir(parents=True, exist_ok=True)

        started_at = time.monotonic()
        resolved_channel_id = task.channel
        logger.info(
            "Batch [%d/%d] iniciando job=%s (canal=%s, test_mode=%s)",
            idx,
            total_tasks,
            job_id,
            task.channel,
            task.test_mode,
        )

        try:
            channel_cfg, _ = load_channel_config(task.channel, channels_dir=channels_dir)
            resolved_channel_id = channel_cfg.channel_id

            if get_job(job_id, db_path=db_path) is None:
                create_job(
                    job_id,
                    resolved_channel_id,
                    status="running",
                    current_stage="batch",
                    test_mode=task.test_mode,
                    db_path=db_path,
                )

            exec_result = runner(
                channel_cfg,
                job_id=job_id,
                test_mode=task.test_mode,
                force=force,
                clean_tmp=clean_tmp,
                runs_dir=runs_root,
                channels_dir=channels_dir,
                db_path=db_path,
            )

            compute_time_sec = time.monotonic() - started_at
            db_row = get_job(job_id, db_path=db_path)
            db_cost = float((db_row or {}).get("estimated_cost_usd") or 0.0)
            returned_cost = float(exec_result.estimated_cost_usd) if exec_result is not None else 0.0
            job_cost = round(max(db_cost, returned_cost), 8)
            video_duration = exec_result.video_duration_sec if exec_result is not None else None

            if db_row is None:
                create_job(
                    job_id,
                    resolved_channel_id,
                    status="completed",
                    current_stage="04_package",
                    test_mode=task.test_mode,
                    estimated_cost_usd=job_cost,
                    db_path=db_path,
                )
            else:
                update_job_stage(
                    job_id,
                    status="completed",
                    estimated_cost_usd=job_cost,
                    clear_error=True,
                    db_path=db_path,
                )

            accumulated_cost = round(accumulated_cost + job_cost, 8)
            summaries.append(
                BatchJobSummary(
                    job_id=job_id,
                    channel_id=resolved_channel_id,
                    status="completed",
                    test_mode=task.test_mode,
                    video_duration_sec=video_duration,
                    estimated_cost_usd=job_cost,
                    compute_time_sec=compute_time_sec,
                )
            )
            logger.info(
                "Batch [%d/%d] completado: job=%s, duración=%s, costo=$%.6f, tiempo=%.2fs",
                idx,
                total_tasks,
                job_id,
                f"{video_duration:.2f}s" if video_duration is not None else "-",
                job_cost,
                compute_time_sec,
            )

        except Exception as exc:
            compute_time_sec = time.monotonic() - started_at
            tb_summary = format_summarized_traceback(exc)
            error_log_path = run_dir / ERROR_LOG_FILENAME
            timestamp_iso = datetime.now(timezone.utc).isoformat()
            error_log_content = (
                f"job_id: {job_id}\n"
                f"channel: {resolved_channel_id}\n"
                f"timestamp_utc: {timestamp_iso}\n\n"
                f"{tb_summary}\n"
            )
            error_log_path.write_text(error_log_content, encoding="utf-8")

            db_row = get_job(job_id, db_path=db_path)
            partial_cost = round(float((db_row or {}).get("estimated_cost_usd") or 0.0), 8)
            if db_row is None:
                create_job(
                    job_id,
                    resolved_channel_id,
                    status="failed",
                    current_stage="batch",
                    test_mode=task.test_mode,
                    estimated_cost_usd=partial_cost,
                    error_message=tb_summary,
                    db_path=db_path,
                )
            else:
                update_job_stage(
                    job_id,
                    status="failed",
                    error_message=tb_summary,
                    db_path=db_path,
                )

            accumulated_cost = round(accumulated_cost + partial_cost, 8)
            summaries.append(
                BatchJobSummary(
                    job_id=job_id,
                    channel_id=resolved_channel_id,
                    status="failed",
                    test_mode=task.test_mode,
                    video_duration_sec=None,
                    estimated_cost_usd=partial_cost,
                    compute_time_sec=compute_time_sec,
                    error_message=tb_summary,
                    error_log_path=error_log_path,
                )
            )
            logger.error(
                "Batch [%d/%d] falló job=%s (%s). Log guardado en %s. Continuando con la cola...",
                idx,
                total_tasks,
                job_id,
                exc,
                error_log_path,
            )

    total_compute_time = time.monotonic() - batch_started_at
    return BatchRunResult(
        jobs=summaries,
        total_cost_usd=round(accumulated_cost, 8),
        total_compute_time_sec=total_compute_time,
        stopped_by_budget=stopped_by_budget,
        max_cost_usd=max_cost_usd,
        skipped_due_to_budget=skipped_due_to_budget,
    )


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    total_sec = int(round(seconds))
    minutes, rem = divmod(total_sec, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {rem:02d}s"
    return f"{minutes}m {rem:02d}s"


def build_batch_summary_table(result: BatchRunResult) -> Table:
    """Construye la tabla Rich con el resumen final de todos los jobs del batch."""
    table = Table(title="Resumen de ejecución batch", show_lines=False)
    table.add_column("Job ID", style="bold")
    table.add_column("Canal")
    table.add_column("Estado", justify="center")
    table.add_column("Duración video", justify="right")
    table.add_column("Costo estimado", justify="right")
    table.add_column("Tiempo cómputo", justify="right")

    for job in result.jobs:
        if job.status == "completed":
            status_cell = "[bold green]completed[/bold green]"
        else:
            status_cell = "[bold red]failed[/bold red]"
        table.add_row(
            job.job_id,
            job.channel_id,
            status_cell,
            _format_duration(job.video_duration_sec),
            f"${job.estimated_cost_usd:.4f}",
            _format_duration(job.compute_time_sec),
        )

    return table


def print_batch_summary(
    result: BatchRunResult,
    *,
    target_console: Console | None = None,
) -> None:
    """Imprime la tabla resumen y los totales globales del batch con Rich."""
    out = target_console or default_console
    out.print(build_batch_summary_table(result))

    summary_parts = [
        f"Completados: [bold green]{result.completed_count}[/bold green]",
        f"Fallidos: [bold red]{result.failed_count}[/bold red]",
        f"Costo total: [bold]${result.total_cost_usd:.4f}[/bold]",
        f"Tiempo total: [bold]{_format_duration(result.total_compute_time_sec)}[/bold]",
    ]
    if result.stopped_by_budget and result.max_cost_usd is not None:
        summary_parts.append(
            f"[bold yellow]Detenido por presupuesto (${result.max_cost_usd:.4f}); "
            f"{result.skipped_due_to_budget} omitido(s)[/bold yellow]"
        )
    out.print(" | ".join(summary_parts))
