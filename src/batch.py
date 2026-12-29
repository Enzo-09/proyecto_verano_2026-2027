"""Ejecutor por lotes (batch runner) confiable para corridas secuenciales nocturnas."""

from __future__ import annotations

import importlib
import json
import os
import re
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from rich.console import Console
from rich.table import Table

from src.db import create_job, get_job, init_db, update_job_stage
from src.models import (
    ChannelConfig,
    ScriptDocument,
    ScriptQAReport,
    VideoVisualQAReport,
    load_json_model,
)
from src.preflight import DEFAULT_ACTIVE_CHANNELS
from src.providers.llm import unload_ollama_models_for_vram_hygiene
from src.utils import console as default_console
from src.utils import generate_job_id, get_logger, load_channel_config
from src.video_qa import CONTACT_SHEET_FILENAME, VISUAL_QA_REPORT_FILENAME

ERROR_LOG_FILENAME = "error.log"
BATCH_SCRIPTS_REVIEW_FILENAME = "batch_scripts_review.md"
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
    smoke: bool = False


@dataclass(slots=True)
class SingleJobExecution:
    """Resultado de ejecutar un único job completo dentro de un lote."""

    job_id: str
    video_duration_sec: float | None = None
    estimated_cost_usd: float = 0.0
    visual_qa_status: str | None = None
    contact_sheet_path: Path | None = None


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
    visual_qa_status: str | None = None
    contact_sheet_path: Path | None = None


@dataclass(slots=True)
class BatchRunResult:
    """Resultado agregado de una corrida por lotes."""

    jobs: list[BatchJobSummary]
    total_cost_usd: float
    total_compute_time_sec: float
    stopped_by_budget: bool
    max_cost_usd: float | None
    skipped_due_to_budget: int = 0
    review_report_path: Path | None = None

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
    force_smoke: bool = False,
) -> list[BatchTask]:
    """Expande los ítems de cola según `count` en tareas individuales secuenciales."""
    tasks: list[BatchTask] = []
    for item in items:
        effective_test_mode = bool(item.test_mode or force_test_mode or force_smoke)
        for _ in range(item.count):
            tasks.append(
                BatchTask(
                    channel=item.channel,
                    test_mode=effective_test_mode,
                    smoke=bool(force_smoke),
                )
            )
    return tasks


def resolve_default_batch_channels(channels_dir: str | Path = "channels") -> list[str]:
    """Devuelve los canales activos disponibles en `channels_dir` (o todos los YAMLs si no hay match)."""
    root = Path(channels_dir)
    if not root.is_dir():
        return list(DEFAULT_ACTIVE_CHANNELS)
    active = [ch for ch in DEFAULT_ACTIVE_CHANNELS if (root / f"{ch}.yaml").is_file()]
    if active:
        return active
    return sorted(p.stem for p in root.glob("*.yaml") if p.is_file())


def resolve_batch_tasks(
    *,
    queue_path: str | Path | None = None,
    channel: str | None = None,
    count: int | None = None,
    test_mode: bool = False,
    smoke: bool = False,
    scripts_only: bool = False,
    channels_dir: str | Path = "channels",
) -> list[BatchTask]:
    """Construye la lista secuencial de tareas desde un YAML, `--channel`/`--count` o los canales activos en `--smoke`/`--scripts-only`."""
    if queue_path is not None and channel is not None:
        raise ValueError("Indicá `--queue` o `--channel`, pero no ambos a la vez.")
    if queue_path is None and channel is None:
        if smoke or scripts_only:
            default_channels = resolve_default_batch_channels(channels_dir)
            if not default_channels:
                raise ValueError(f"No se encontraron canales YAML en `{channels_dir}`.")
            resolved_count = 1 if count is None else count
            items = [
                BatchQueueItem(channel=ch, count=resolved_count, test_mode=bool(test_mode or smoke))
                for ch in default_channels
            ]
            return expand_batch_tasks(items, force_test_mode=test_mode, force_smoke=smoke)
        raise ValueError("Debés indicar `--queue <archivo.yaml>` o `--channel <canal>`.")

    if queue_path is not None:
        items = load_batch_queue(queue_path)
        return expand_batch_tasks(items, force_test_mode=test_mode, force_smoke=smoke)

    assert channel is not None
    resolved_count = 1 if count is None else count
    if resolved_count < 1:
        raise ValueError("`--count` debe ser mayor o igual a 1.")

    item = BatchQueueItem(channel=channel, count=resolved_count, test_mode=bool(test_mode or smoke))
    return expand_batch_tasks([item], force_test_mode=test_mode, force_smoke=smoke)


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


def extract_first_and_last_paragraph(text: str) -> tuple[str, str]:
    """Devuelve `(primer_párrafo, último_párrafo)` normalizados de una escena."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "", ""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    if not paragraphs:
        return cleaned, cleaned
    return paragraphs[0], paragraphs[-1]


def collect_script_qa_warnings(run_dir: Path) -> list[str]:
    """Recolecta warnings de QA desde `02b_script_qa.json` y `02_script_qa_report.json` si existen."""
    warnings: list[str] = []
    qa_path = run_dir / "02b_script_qa.json"
    if qa_path.is_file():
        try:
            qa = load_json_model(ScriptQAReport, qa_path)
            for issue in qa.issues:
                warnings.append(
                    f"[{qa.severity}] Escena {issue.block_index} ({issue.type}): {issue.fix_instruction}"
                )
        except (ValidationError, ValueError, OSError):
            pass

    preflight_qa_path = run_dir / "02_script_qa_report.json"
    if preflight_qa_path.is_file():
        try:
            raw = json.loads(preflight_qa_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("status") == "fallback" and raw.get("error"):
                    warnings.append(f"[preflight_qa fallback] {raw['error']}")
                for fix in raw.get("qa_fixes_applied") or []:
                    if isinstance(fix, str) and fix.strip():
                        warnings.append(f"[qa_fix] {fix.strip()}")
                for flag in raw.get("tts_pronunciation_flags") or []:
                    if isinstance(flag, str) and flag.strip():
                        warnings.append(f"[tts_pronunciation] {flag.strip()}")
        except (ValueError, OSError):
            pass

    return warnings


def generate_batch_scripts_review_markdown(
    summaries: Sequence[BatchJobSummary],
    *,
    runs_dir: str | Path = "runs",
    output_path: str | Path | None = None,
) -> Path:
    """Genera `batch_scripts_review.md` legible para revisar todos los guiones antes de TTS y video."""
    runs_root = Path(runs_dir)
    dst = Path(output_path) if output_path is not None else runs_root / BATCH_SCRIPTS_REVIEW_FILENAME
    dst.parent.mkdir(parents=True, exist_ok=True)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# Batch Scripts Review",
        "",
        f"- **Generado:** {now_iso}",
        f"- **Jobs incluidos:** {len(summaries)}",
        "",
        "---",
        "",
    ]

    for summary in summaries:
        run_dir = runs_root / summary.job_id
        script_path = run_dir / "02_script.json"
        lines.append(f"## Canal: `{summary.channel_id}` — Job `{summary.job_id}` ({summary.status})")
        lines.append("")

        if not script_path.is_file():
            lines.append(f"> ⚠️ No se encontró `02_script.json`. Error: `{summary.error_message or 'desconocido'}`")
            lines.append("")
            lines.append("---")
            lines.append("")
            continue

        try:
            script = load_json_model(ScriptDocument, script_path)
        except Exception as exc:
            lines.append(f"> ⚠️ `02_script.json` inválido: `{exc}`")
            lines.append("")
            lines.append("---")
            lines.append("")
            continue

        total_words = sum(len((sc.narration_text or "").split()) for sc in script.scenes)
        qa_warnings = collect_script_qa_warnings(run_dir)

        lines.append(f"- **Título:** {script.title}")
        lines.append(f"- **Escenas:** {len(script.scenes)} | **Palabras:** {total_words}")
        lines.append(f"- **Duración objetivo:** {script.target_duration_sec}s | **Idioma:** `{script.language}`")
        lines.append("")
        lines.append("### Warnings de QA")
        if qa_warnings:
            for warn in qa_warnings:
                lines.append(f"- {warn}")
        else:
            lines.append("- Ninguno.")
        lines.append("")
        lines.append("### Escenas (primer y último párrafo)")
        lines.append("")

        for sc in script.scenes:
            sc_words = len((sc.narration_text or "").split())
            heading = f"#### Escena {sc.scene_id}"
            if sc.chapter_title:
                heading += f": {sc.chapter_title}"
            heading += f" ({sc_words} palabras)"
            lines.append(heading)
            lines.append("")
            first_p, last_p = extract_first_and_last_paragraph(sc.narration_text)
            if first_p == last_p:
                lines.append(f"**Párrafo único:** {first_p}")
            else:
                lines.append(f"**Primer párrafo:** {first_p}")
                lines.append("")
                lines.append(f"**Último párrafo:** {last_p}")
            lines.append("")

        lines.append("---")
        lines.append("")

    content = "\n".join(lines).rstrip() + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def run_single_job_pipeline(
    channel_cfg: ChannelConfig,
    *,
    job_id: str,
    test_mode: bool = False,
    smoke: bool = False,
    scripts_only: bool = False,
    force: bool = False,
    clean_tmp: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    db_path: str | Path | None = None,
) -> SingleJobExecution:
    """Ejecuta el pipeline completo (`01_script -> 02_audio -> 03_video -> 04_package`) para un job.

    - Si `scripts_only=True`, corre únicamente `01_script`.
    - Si `smoke=True`, corre `01_script -> 02_audio -> 03_video` (2 escenas cortas ~20–25s, sin empaquetado final).
    """
    script_mod = importlib.import_module("src.stages.01_script")
    audio_mod = importlib.import_module("src.stages.02_audio")
    video_mod = importlib.import_module("src.stages.03_video")
    package_mod = importlib.import_module("src.stages.04_package")

    effective_test = bool(test_mode or smoke)

    script_res = script_mod.run_script_stage(
        channel_cfg,
        job_id=job_id,
        test_mode=effective_test,
        smoke=smoke,
        force=force,
        runs_dir=runs_dir,
        db_path=db_path,
    )
    active_job_id = script_res.job_id

    if scripts_only:
        job_row = get_job(active_job_id, db_path=db_path)
        db_cost = float((job_row or {}).get("estimated_cost_usd") or 0.0)
        return SingleJobExecution(
            job_id=active_job_id,
            video_duration_sec=None,
            estimated_cost_usd=max(db_cost, float(script_res.estimated_cost_usd)),
        )

    audio_mod.run_audio_stage(
        active_job_id,
        channel_cfg=channel_cfg,
        test_mode=effective_test,
        smoke=smoke,
        force=force,
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        db_path=db_path,
    )

    video_res = video_mod.run_video_stage(
        active_job_id,
        channel_cfg=channel_cfg,
        test_mode=effective_test,
        smoke=smoke,
        force=force,
        clean_tmp=clean_tmp,
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        db_path=db_path,
    )

    package_cost = 0.0
    if not smoke:
        package_res = package_mod.run_package_stage(
            active_job_id,
            channel_cfg=channel_cfg,
            test_mode=effective_test,
            force=force,
            runs_dir=runs_dir,
            channels_dir=channels_dir,
            db_path=db_path,
        )
        package_cost = float(package_res.total_cost_usd)

    job_row = get_job(active_job_id, db_path=db_path)
    db_cost = float((job_row or {}).get("estimated_cost_usd") or 0.0)
    stage_cost = round(
        float(script_res.estimated_cost_usd)
        + float(video_res.image_cost_usd)
        + package_cost,
        8,
    )
    return SingleJobExecution(
        job_id=active_job_id,
        video_duration_sec=float(video_res.manifest.duration_sec),
        estimated_cost_usd=max(db_cost, stage_cost),
        visual_qa_status=video_res.visual_qa_status,
        contact_sheet_path=video_res.contact_sheet_path,
    )


def run_batch(
    *,
    queue_path: str | Path | None = None,
    channel: str | None = None,
    count: int | None = None,
    test_mode: bool = False,
    smoke: bool = False,
    scripts_only: bool = False,
    review_output: str | Path | None = None,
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
        smoke=smoke,
        scripts_only=scripts_only,
        channels_dir=channels_dir,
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

            runner_kwargs: dict[str, object] = {
                "job_id": job_id,
                "test_mode": task.test_mode,
                "force": force,
                "clean_tmp": clean_tmp,
                "runs_dir": runs_root,
                "channels_dir": channels_dir,
                "db_path": db_path,
            }
            if job_runner is None:
                runner_kwargs["smoke"] = task.smoke
                runner_kwargs["scripts_only"] = scripts_only

            exec_result = runner(channel_cfg, **runner_kwargs)

            compute_time_sec = time.monotonic() - started_at
            db_row = get_job(job_id, db_path=db_path)
            db_cost = float((db_row or {}).get("estimated_cost_usd") or 0.0)
            returned_cost = float(exec_result.estimated_cost_usd) if exec_result is not None else 0.0
            job_cost = round(max(db_cost, returned_cost), 8)
            video_duration = exec_result.video_duration_sec if exec_result is not None else None
            visual_qa_status = exec_result.visual_qa_status if exec_result is not None else None
            contact_sheet_path = exec_result.contact_sheet_path if exec_result is not None else None

            if visual_qa_status is None:
                qa_file = run_dir / VISUAL_QA_REPORT_FILENAME
                if qa_file.is_file():
                    try:
                        qa_rep = load_json_model(VideoVisualQAReport, qa_file)
                        visual_qa_status = qa_rep.status
                    except (ValidationError, ValueError, OSError):
                        pass
            if contact_sheet_path is None:
                sheet_file = run_dir / CONTACT_SHEET_FILENAME
                if sheet_file.is_file():
                    contact_sheet_path = sheet_file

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
                    visual_qa_status=visual_qa_status,
                    contact_sheet_path=contact_sheet_path,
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
            # Asegurar higiene de VRAM si el job falló en mitad de Ollama antes de pasar al siguiente canal
            if job_runner is None:
                try:
                    unload_ollama_models_for_vram_hygiene(
                        include_env_defaults=True,
                        verify_release=True,
                    )
                except Exception:
                    pass

    total_compute_time = time.monotonic() - batch_started_at
    review_report_path: Path | None = None
    if scripts_only:
        review_report_path = generate_batch_scripts_review_markdown(
            summaries,
            runs_dir=runs_root,
            output_path=review_output,
        )
        logger.info("Resumen de revisión de guiones generado en %s", review_report_path)

    return BatchRunResult(
        jobs=summaries,
        total_cost_usd=round(accumulated_cost, 8),
        total_compute_time_sec=total_compute_time,
        stopped_by_budget=stopped_by_budget,
        max_cost_usd=max_cost_usd,
        skipped_due_to_budget=skipped_due_to_budget,
        review_report_path=review_report_path,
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
    table.add_column("Visual QA", justify="center")
    table.add_column("Duración video", justify="right")
    table.add_column("Costo estimado", justify="right")
    table.add_column("Tiempo cómputo", justify="right")

    for job in result.jobs:
        if job.status == "completed":
            status_cell = "[bold green]completed[/bold green]"
        else:
            status_cell = "[bold red]failed[/bold red]"

        if job.visual_qa_status == "PASS":
            qa_cell = "[bold green]PASS[/bold green]"
        elif job.visual_qa_status == "WARN":
            qa_cell = "[bold yellow]WARN[/bold yellow]"
        elif job.visual_qa_status == "FAIL":
            qa_cell = "[bold red]FAIL[/bold red]"
        else:
            qa_cell = "-"

        table.add_row(
            job.job_id,
            job.channel_id,
            status_cell,
            qa_cell,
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
    qa_pass = sum(1 for j in result.jobs if j.visual_qa_status == "PASS")
    qa_warn = sum(1 for j in result.jobs if j.visual_qa_status == "WARN")
    qa_fail = sum(1 for j in result.jobs if j.visual_qa_status == "FAIL")
    if qa_pass or qa_warn or qa_fail:
        summary_parts.append(
            f"Visual QA: [bold green]{qa_pass} PASS[/bold green] / "
            f"[bold yellow]{qa_warn} WARN[/bold yellow] / "
            f"[bold red]{qa_fail} FAIL[/bold red]"
        )
    if result.stopped_by_budget and result.max_cost_usd is not None:
        summary_parts.append(
            f"[bold yellow]Detenido por presupuesto (${result.max_cost_usd:.4f}); "
            f"{result.skipped_due_to_budget} omitido(s)[/bold yellow]"
        )
    out.print(" | ".join(summary_parts))

    sheets = [
        (j.channel_id, j.job_id, j.visual_qa_status or "-", j.contact_sheet_path)
        for j in result.jobs
        if j.contact_sheet_path is not None
    ]
    if sheets:
        out.print("[bold cyan]Contact sheets generados:[/bold cyan]")
        for ch_id, j_id, qa_st, s_path in sheets:
            out.print(f"  - [{qa_st}] {ch_id} ({j_id}): {s_path}")

    failed_jobs = [j for j in result.jobs if j.status == "failed"]
    if failed_jobs:
        out.print("[bold red]Errores registrados en el lote:[/bold red]")
        for fj in failed_jobs:
            err_lines = [ln.strip() for ln in (fj.error_message or "").splitlines() if ln.strip()]
            headline = err_lines[-1] if err_lines else "Error desconocido"
            log_ref = f" (log: {fj.error_log_path})" if fj.error_log_path is not None else ""
            out.print(f"  - [bold]{fj.channel_id}[/bold] ({fj.job_id}): {headline}{log_ref}")
