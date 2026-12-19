"""Etapa 04 — Empaquetado final para publicación (`06_metadata.json` + `06_thumbnail.png`).

Orquesta de forma idempotente:
1. Generación de metadatos y capítulos reales vía `src/metadata_gen.py`.
2. Generación de miniatura 1280x720 vía `src/thumbnails.py` (usando el `thumbnail_hook`
   generado y actualizando `thumbnail_path` en `06_metadata.json` si se comprimió a `.jpg`).
3. Registro de estado y acumulación de costo en SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.db import create_job, get_job, init_db, update_job_stage
from src.metadata_gen import generate_metadata
from src.models import ChannelConfig, MetadataDocument, ScriptDocument, load_json_model, save_json_model
from src.providers.image import ImageProvider
from src.providers.llm import LLMProvider
from src.thumbnails import (
    DEFAULT_TEMPLATES_DIR,
    THUMBNAIL_FILENAME,
    generate_thumbnail,
)
from src.utils import get_logger, load_effective_channel_config

SCRIPT_FILENAME = "02_script.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"


@dataclass(slots=True)
class PackageStageResult:
    """Resultado de ejecutar la etapa 04 (empaquetado)."""

    job_id: str
    metadata: MetadataDocument
    metadata_path: Path
    thumbnail_path: Path
    metadata_skipped: bool
    thumbnail_skipped: bool
    skipped: bool
    total_cost_usd: float


def run_package_stage(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    test_mode: bool = False,
    force: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    prompts_dir: str | Path = "prompts",
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    image_provider: ImageProvider | None = None,
) -> PackageStageResult:
    """Ejecuta la etapa 04 para `job_id` produciendo `06_metadata.json` y `06_thumbnail.png`."""
    logger = get_logger(__name__)
    init_db(db_path)

    run_dir = Path(runs_dir) / job_id
    script_path = run_dir / SCRIPT_FILENAME
    audio_manifest_path = run_dir / AUDIO_MANIFEST_FILENAME
    if not script_path.is_file():
        raise FileNotFoundError(f"Guion no encontrado: {script_path}. Ejecutá primero la etapa `script`.")
    if not audio_manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifiesto de audio no encontrado: {audio_manifest_path}. Ejecutá primero la etapa `audio`."
        )

    script = load_json_model(ScriptDocument, script_path)
    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )

    existing_job = get_job(job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            job_id,
            resolved_channel.channel_id,
            status="running",
            current_stage="04_package",
            test_mode=test_mode,
            db_path=db_path,
        )
    else:
        update_job_stage(
            job_id,
            status="running",
            current_stage="04_package",
            clear_error=True,
            db_path=db_path,
        )

    try:
        meta_result = generate_metadata(
            job_id,
            channel_cfg=resolved_channel,
            force=force,
            test_mode=test_mode,
            runs_dir=runs_dir,
            channels_dir=channels_dir,
            prompts_dir=prompts_dir,
            db_path=db_path,
            llm=llm,
            thumbnail_path=run_dir / THUMBNAIL_FILENAME,
        )

        thumb_result = generate_thumbnail(
            job_id,
            channel_cfg=resolved_channel,
            hook_text=meta_result.metadata.thumbnail_hook,
            force=force,
            test_mode=test_mode,
            runs_dir=runs_dir,
            channels_dir=channels_dir,
            templates_dir=templates_dir,
            image_provider=image_provider,
        )

        final_metadata = meta_result.metadata
        if final_metadata.thumbnail_path != str(thumb_result.output_path):
            final_metadata = final_metadata.model_copy(
                update={"thumbnail_path": str(thumb_result.output_path)}
            )
            save_json_model(final_metadata, meta_result.metadata_path)

        if thumb_result.image_cost_usd > 0:
            current_job = get_job(job_id, db_path=db_path)
            prev_cost = float((current_job or {}).get("estimated_cost_usd") or 0.0)
            update_job_stage(
                job_id,
                estimated_cost_usd=round(prev_cost + thumb_result.image_cost_usd, 8),
                db_path=db_path,
            )

        update_job_stage(
            job_id,
            status="completed",
            current_stage="04_package",
            clear_error=True,
            db_path=db_path,
        )

        skipped = meta_result.skipped and thumb_result.skipped
        total_cost = round(meta_result.estimated_cost_usd + thumb_result.image_cost_usd, 8)
        logger.info(
            "Etapa 04 %s: job=%s, metadata=%s, miniatura=%s, costo=$%.6f",
            "omitida (idempotencia)" if skipped else "completada",
            job_id,
            meta_result.metadata_path,
            thumb_result.output_path,
            total_cost,
        )
        return PackageStageResult(
            job_id=job_id,
            metadata=final_metadata,
            metadata_path=meta_result.metadata_path,
            thumbnail_path=thumb_result.output_path,
            metadata_skipped=meta_result.skipped,
            thumbnail_skipped=thumb_result.skipped,
            skipped=skipped,
            total_cost_usd=total_cost,
        )
    except Exception as exc:
        update_job_stage(
            job_id,
            status="failed",
            current_stage="04_package",
            error_message=str(exc),
            db_path=db_path,
        )
        raise
