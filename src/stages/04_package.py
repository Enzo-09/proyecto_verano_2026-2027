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
from src.metadata_gen import METADATA_FILENAME, generate_metadata
from src.models import ChannelConfig, MetadataDocument, ScriptDocument, load_json_model, save_json_model
from src.providers.image import ImageProvider
from src.providers.llm import LLMProvider
from src.thumbnails import (
    DEFAULT_LOOPS_DIR,
    DEFAULT_TEMPLATES_DIR,
    THUMBNAIL_FILENAME,
    generate_thumbnail_variants_for_job,
)
from src.tts_text_normalizer import strip_script_dialogue_voice_tags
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
    ignore_stale_checkpoint: bool = False,
    only_metadata: bool = False,
    only_thumbnails: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    prompts_dir: str | Path = "prompts",
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    image_provider: ImageProvider | None = None,
) -> PackageStageResult:
    """Ejecuta la etapa 04 para `job_id` produciendo `06_metadata.json`, 3 variantes y `06_thumbnail.png`.

    Flags opcionales para pipelining por carriles:
    - `only_metadata=True`: ejecuta solo el paso LLM (`06_metadata.json`, carril GPU).
    - `only_thumbnails=True`: ejecuta solo el render de miniaturas en Playwright (carril Package),
      requiriendo `06_metadata.json` previo.
    """
    if only_metadata and only_thumbnails:
        raise ValueError("No podés combinar `only_metadata=True` y `only_thumbnails=True` simultáneamente.")

    _ = ignore_stale_checkpoint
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

    script = strip_script_dialogue_voice_tags(load_json_model(ScriptDocument, script_path))
    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )

    stage_label = (
        "04_package_metadata"
        if only_metadata
        else ("04_package_thumbnails" if only_thumbnails else "04_package")
    )

    existing_job = get_job(job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            job_id,
            resolved_channel.channel_id,
            status="running",
            current_stage=stage_label,
            test_mode=test_mode,
            db_path=db_path,
        )
    else:
        update_job_stage(
            job_id,
            status="running",
            current_stage=stage_label,
            clear_error=True,
            db_path=db_path,
        )

    try:
        metadata_path = run_dir / METADATA_FILENAME
        metadata_skipped = True
        metadata_cost_usd = 0.0

        if only_thumbnails:
            if not metadata_path.is_file():
                raise FileNotFoundError(
                    f"Metadatos no encontrados: {metadata_path}. Ejecutá primero `package --only-metadata`."
                )
            base_metadata = load_json_model(MetadataDocument, metadata_path)
        else:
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
            base_metadata = meta_result.metadata
            metadata_path = meta_result.metadata_path
            metadata_skipped = meta_result.skipped
            metadata_cost_usd = meta_result.estimated_cost_usd

        if only_metadata:
            update_job_stage(
                job_id,
                status="running",
                current_stage="04_package_metadata",
                clear_error=True,
                db_path=db_path,
            )
            logger.info(
                "Etapa 04 (solo metadata LLM) %s: job=%s, metadata=%s, costo=$%.6f",
                "omitida (idempotencia)" if metadata_skipped else "completada",
                job_id,
                metadata_path,
                metadata_cost_usd,
            )
            return PackageStageResult(
                job_id=job_id,
                metadata=base_metadata,
                metadata_path=metadata_path,
                thumbnail_path=run_dir / THUMBNAIL_FILENAME,
                metadata_skipped=metadata_skipped,
                thumbnail_skipped=True,
                skipped=metadata_skipped,
                total_cost_usd=round(metadata_cost_usd, 8),
            )

        variants_result = generate_thumbnail_variants_for_job(
            job_id,
            channel_cfg=resolved_channel,
            hooks=base_metadata.thumbnail_hooks or None,
            highlight_span=base_metadata.thumbnail_highlight_span,
            existing_variants=base_metadata.thumbnail_variants or None,
            subtitle_badge=base_metadata.thumbnail_eyebrow,
            force=force,
            test_mode=test_mode,
            runs_dir=runs_dir,
            channels_dir=channels_dir,
            templates_dir=templates_dir,
            loops_dir=loops_dir,
            image_provider=image_provider,
        )

        final_metadata = base_metadata
        selected_idx = (
            final_metadata.selected_thumbnail_index
            if variants_result.skipped and final_metadata.selected_thumbnail_index < len(variants_result.variants)
            else 0
        )
        synced_hook = (
            variants_result.variants[selected_idx].hook_text
            if variants_result.variants
            else final_metadata.thumbnail_hook
        )
        updates: dict[str, object] = {}
        if final_metadata.thumbnail_path != str(variants_result.thumbnail_path):
            updates["thumbnail_path"] = str(variants_result.thumbnail_path)
        if final_metadata.thumbnail_variants != variants_result.variants:
            updates["thumbnail_variants"] = variants_result.variants
        if final_metadata.selected_thumbnail_index != selected_idx:
            updates["selected_thumbnail_index"] = selected_idx
        if synced_hook is not None and final_metadata.thumbnail_hook != synced_hook:
            updates["thumbnail_hook"] = synced_hook
        if updates:
            final_metadata = final_metadata.model_copy(update=updates)
            save_json_model(final_metadata, metadata_path)

        if variants_result.image_cost_usd > 0:
            current_job = get_job(job_id, db_path=db_path)
            prev_cost = float((current_job or {}).get("estimated_cost_usd") or 0.0)
            update_job_stage(
                job_id,
                estimated_cost_usd=round(prev_cost + variants_result.image_cost_usd, 8),
                db_path=db_path,
            )

        update_job_stage(
            job_id,
            status="completed",
            current_stage="04_package",
            clear_error=True,
            db_path=db_path,
        )

        skipped = (variants_result.skipped if only_thumbnails else (metadata_skipped and variants_result.skipped))
        total_cost = round(metadata_cost_usd + variants_result.image_cost_usd, 8)
        logger.info(
            "Etapa 04 %s: job=%s, metadata=%s, miniatura=%s, variantes=%d, costo=$%.6f",
            "omitida (idempotencia)" if skipped else "completada",
            job_id,
            metadata_path,
            variants_result.thumbnail_path,
            len(variants_result.variants),
            total_cost,
        )
        return PackageStageResult(
            job_id=job_id,
            metadata=final_metadata,
            metadata_path=metadata_path,
            thumbnail_path=variants_result.thumbnail_path,
            metadata_skipped=metadata_skipped,
            thumbnail_skipped=variants_result.skipped,
            skipped=skipped,
            total_cost_usd=total_cost,
        )
    except Exception as exc:
        update_job_stage(
            job_id,
            status="failed",
            current_stage=stage_label,
            error_message=str(exc),
            db_path=db_path,
        )
        raise
