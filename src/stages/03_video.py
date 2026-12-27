"""Etapa 03 — Composición y renderizado de video (`02_script.json` + `03_audio_manifest.json` -> `05_final.mp4`).

Orquesta de forma idempotente:
1. En modo `scenes`, genera/valida las imágenes de escena vía `src/providers/image.py`.
2. Renderiza el track de video base sin audio vía `src/video_render.py` (`scenes` o `atmosphere`).
3. Ensambla `05_final.mp4` uniendo el video base + `03_master.wav` (AAC 192k, 48kHz),
   quemando `04_subtitles.ass` si `enable_subtitles` está activo y el archivo existe,
   o haciendo remux directo (`-c:v copy`) en caso contrario.
4. Verifica la duración final con `ffprobe`, loguea el delta en ms y guarda `05_video_manifest.json`.
5. Actualiza SQLite y limpia `tmp_clips/` solo si se pasa `clean_tmp=True` (`--clean-tmp`).
"""

from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.db import create_job, get_job, init_db, update_job_stage
from src.models import (
    AudioManifest,
    ChannelConfig,
    FactPack,
    FactSheet,
    HistoricalCard,
    ScriptBlueprint,
    ScriptDocument,
    StoryBible,
    TimestampsDocument,
    VideoManifest,
    load_json_model,
    save_json_model,
)
from src.providers.image import (
    ImageProvider,
    build_image_provider,
    generate_scenes_images,
    parse_resolution,
)
from src.providers.llm import unload_ollama_models_for_vram_hygiene
from src.script_guards import (
    check_historical_temporal_consistency,
    collect_verified_brief_corpus,
    collect_verified_brief_timeline_years,
    enforce_script_qa_gate,
    log_script_console_qa_report,
    run_script_console_qa_gate,
)
from src.subtitles import (
    CAPTIONS_SRT_FILENAME,
    SUBTITLES_FILENAME,
    TIMESTAMPS_FILENAME,
    align_timestamps_with_script,
    check_subtitles_file_for_markdown,
    compile_ass_subtitles,
    compile_srt_captions,
    count_ass_dialogue_lines,
    count_srt_cue_blocks,
    export_srt_from_ass,
    resolve_subtitle_style,
)
from src.utils import get_logger, load_effective_channel_config, load_job_run_config, run_cmd
from src.video_render import (
    DEFAULT_LOOPS_DIR,
    SUPPORTED_LOOP_IMAGE_EXTENSIONS,
    TMP_CLIPS_DIRNAME,
    _is_valid_video_file,
    detect_video_encoder,
    get_encoder_args,
    get_media_duration_sec,
    render_atmosphere_video,
    render_scenes_video,
)
from src.visual_scenes import (
    _extract_year_bounds,
    is_broken_or_incomplete_bullet,
    is_truncated_or_broken_title,
    validate_map_route_node_specs,
)

SCRIPT_FILENAME = "02_script.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
FACT_SHEET_FILENAME = "02a_fact_sheet.json"
STORY_BIBLE_FILENAME = "02a_story_bible.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
FINAL_VIDEO_FILENAME = "05_final.mp4"
VIDEO_MANIFEST_FILENAME = "05_video_manifest.json"
BASE_VIDEO_FILENAME = "video_base.mp4"

FINAL_AUDIO_BITRATE = "192k"
FINAL_AUDIO_SAMPLE_RATE = 48000


@dataclass(slots=True)
class VideoStageResult:
    """Resultado de ejecutar la etapa 03."""

    job_id: str
    manifest: VideoManifest
    manifest_path: Path
    output_path: Path
    subtitles_burned: bool
    duration_delta_ms: float
    image_cost_usd: float
    skipped: bool


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escapa una ruta de archivo en dos niveles según `ffmpeg-filters(1)` para `ass=filename=...`."""
    raw = str(Path(path).resolve())
    # Nivel 1: valor de opción del filtro (`:`, `'`, `\`).
    raw = raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    # Nivel 2: parser del filtergraph (`\`, `'`, `[`, `]`, `,`, `;`).
    raw = (
        raw.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )
    return raw


def validate_scenes_visual_payload(
    script: ScriptDocument,
    *,
    channel_mode: str = "archive_documentary",
    map_nodes: list[dict[str, Any]] | None = None,
    brief_corpus: str = "",
    timeline_years: list[int] | tuple[int, ...] = (),
) -> list[str]:
    """Validador determinístico pre-render de escenas/fichas: bloquea títulos truncados, nodos de mapa inválidos, anacronismos y discrepancias de año."""
    errors: list[str] = []

    if map_nodes is not None:
        ok_map, _valid_nodes, map_reasons = validate_map_route_node_specs(map_nodes)
        if not ok_map:
            errors.extend(f"map_nodes: {r}" for r in map_reasons)

    if channel_mode != "archive_documentary":
        return errors

    for scene in script.scenes:
        if scene.chapter_title:
            title_err = is_truncated_or_broken_title(scene.chapter_title, max_words=5)
            if title_err is not None:
                errors.append(f"scene {scene.scene_id} chapter_title: {title_err}")

        ref_date = scene.date_label or scene.primary_year
        ref_bounds = _extract_year_bounds(ref_date) if ref_date else None
        ref_years = list(ref_bounds) if ref_bounds is not None else []

        for b_idx, bullet in enumerate(scene.evidence_bullets, start=1):
            b_err = is_broken_or_incomplete_bullet(bullet)
            if b_err is not None:
                errors.append(f"scene {scene.scene_id} evidence_bullets[{b_idx}]: {b_err}")
            if ref_bounds is not None:
                b_bounds = _extract_year_bounds(bullet)
                if b_bounds is not None and not (
                    ref_bounds[0] <= b_bounds[0] <= ref_bounds[1]
                    and ref_bounds[0] <= b_bounds[1] <= ref_bounds[1]
                ):
                    errors.append(
                        f"scene {scene.scene_id} year discrepancy: scene date {ref_date!r} "
                        f"conflicts with evidence_bullets[{b_idx}] ({b_bounds[0]}–{b_bounds[1]})"
                    )
            for hc_issue in check_historical_temporal_consistency(
                bullet,
                scene_id=scene.scene_id,
                source="evidence_bullet",
                reference_years=ref_years,
                brief_corpus=brief_corpus,
                timeline_years=timeline_years,
            ):
                errors.append(
                    f"scene {scene.scene_id} evidence_bullets[{b_idx}] ({hc_issue.kind}): {hc_issue.reason}"
                )

    return errors


def validate_subtitles_for_burn_in(
    subtitles_path: str | Path | None,
    captions_srt_path: str | Path | None = None,
) -> tuple[Path, int]:
    """Valida antes del render final que `.ass` (y `.srt` si se indica) existan y tengan >= 1 diálogo.

    Lanza `RuntimeError` explícito en lugar de permitir un render sin subtítulos cuando `burn_subtitles=True`.
    """
    if subtitles_path is None:
        raise RuntimeError(
            "SUBTITLES_MISSING_OR_EMPTY: `burn_subtitles=True` pero no se especificó la ruta de `04_subtitles.ass`."
        )
    ass_file = Path(subtitles_path)
    if not ass_file.is_file() or ass_file.stat().st_size == 0:
        raise RuntimeError(
            f"SUBTITLES_MISSING_OR_EMPTY: `burn_subtitles=True` pero `{ass_file}` no existe o está vacío. "
            "Ejecutá la etapa `audio` (Whisper) o regenerá subtítulos antes de renderizar el video."
        )
    dialogue_count = count_ass_dialogue_lines(ass_file)
    if dialogue_count <= 0:
        raise RuntimeError(
            f"SUBTITLES_MISSING_OR_EMPTY: `burn_subtitles=True` pero `{ass_file}` tiene 0 líneas de diálogo."
        )
    ass_md_hits = check_subtitles_file_for_markdown(ass_file)
    if ass_md_hits:
        raise RuntimeError(
            f"MARKDOWN_SYNTAX_ERROR: `{ass_file}` contiene sintaxis Markdown prohibida ({', '.join(ass_md_hits[:6])})."
        )

    if captions_srt_path is not None:
        srt_file = Path(captions_srt_path)
        if not srt_file.is_file() or srt_file.stat().st_size == 0:
            raise RuntimeError(
                f"SUBTITLES_MISSING_OR_EMPTY: `burn_subtitles=True` pero `{srt_file}` no existe o está vacío."
            )
        srt_count = count_srt_cue_blocks(srt_file)
        if srt_count <= 0:
            raise RuntimeError(
                f"SUBTITLES_MISSING_OR_EMPTY: `burn_subtitles=True` pero `{srt_file}` tiene 0 bloques de diálogo."
            )
        srt_md_hits = check_subtitles_file_for_markdown(srt_file)
        if srt_md_hits:
            raise RuntimeError(
                f"MARKDOWN_SYNTAX_ERROR: `{srt_file}` contiene sintaxis Markdown prohibida ({', '.join(srt_md_hits[:6])})."
            )

    return ass_file, dialogue_count


def assemble_final_video(
    base_video: str | Path,
    audio_path: str | Path,
    output_video: str | Path,
    *,
    subtitles_path: str | Path | None = None,
    enable_subtitles: bool = True,
    encoder: str = "libx264",
    fps: int = 30,
    logger: Any = None,
) -> tuple[Path, bool]:
    """Une el video base sin audio con `audio_path` (AAC 192k, 48kHz) en `output_video`.

    Si `enable_subtitles=True`, valida que `subtitles_path` exista y contenga líneas de diálogo
    y quema los subtítulos ASS como último filtro de video justo antes del encode (`h264_nvenc`/`libx264`).
    En caso contrario realiza remux `-c:v copy`.
    Devuelve `(ruta_final, subtitles_burned)`.
    """
    log = logger or get_logger(__name__)
    video_in = Path(base_video)
    audio_in = Path(audio_path)
    dst = Path(output_video)
    if not video_in.is_file():
        raise FileNotFoundError(f"Video base no encontrado: {video_in}")
    if not audio_in.is_file():
        raise FileNotFoundError(f"Audio master no encontrado: {audio_in}")

    subs_file: Path | None = None
    if enable_subtitles:
        subs_file, dialogue_count = validate_subtitles_for_burn_in(subtitles_path)
        log.info(
            "Quemando %d línea(s) de subtítulos desde `%s` como último paso antes del encode (%s)...",
            dialogue_count,
            subs_file.name,
            encoder,
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex}.tmp.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_in),
        "-i",
        str(audio_in),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
    ]

    if subs_file is not None:
        escaped_subs = escape_ffmpeg_filter_path(subs_file)
        cmd.extend(
            [
                "-vf",
                f"ass=filename={escaped_subs},format=yuv420p",
                "-r",
                str(fps),
                "-video_track_timescale",
                str(fps * 1000),
                *get_encoder_args(encoder),
            ]
        )
        subtitles_burned = True
    else:
        cmd.extend(["-c:v", "copy"])
        subtitles_burned = False

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            FINAL_AUDIO_BITRATE,
            "-ar",
            str(FINAL_AUDIO_SAMPLE_RATE),
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp_dst),
        ]
    )

    try:
        run_cmd(cmd, logger=log)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)

    return dst, subtitles_burned


def _resolve_master_audio_path(run_dir: Path, audio_manifest: AudioManifest) -> Path:
    manifest_audio = Path(audio_manifest.master_audio_path)
    if manifest_audio.is_file():
        return manifest_audio
    fallback = run_dir / "03_master.wav"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Audio master no encontrado ni en `{manifest_audio}` ni en `{fallback}`. "
        "Ejecutá primero la etapa `audio`."
    )


def _try_load_existing_outputs(
    *,
    job_id: str,
    output_path: Path,
    manifest_path: Path,
    logger: Any,
) -> VideoStageResult | None:
    if not (manifest_path.is_file() and _is_valid_video_file(output_path, logger=logger)):
        return None
    try:
        manifest = load_json_model(VideoManifest, manifest_path)
    except ValidationError:
        return None
    return VideoStageResult(
        job_id=job_id,
        manifest=manifest,
        manifest_path=manifest_path,
        output_path=output_path,
        subtitles_burned=False,
        duration_delta_ms=0.0,
        image_cost_usd=0.0,
        skipped=True,
    )


def run_video_stage(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    test_mode: bool = False,
    force: bool = False,
    clean_tmp: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    db_path: str | Path | None = None,
    image_provider: ImageProvider | None = None,
    encoder: str | None = None,
    enable_waveform: bool = False,
) -> VideoStageResult:
    """Ejecuta la etapa 03 para `job_id` produciendo `05_final.mp4` y `05_video_manifest.json`."""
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
    audio_manifest = load_json_model(AudioManifest, audio_manifest_path)

    resolved_channel = channel_cfg
    if resolved_channel is None:
        resolved_channel, _ = load_effective_channel_config(
            run_dir,
            script.channel_id,
            channels_dir=channels_dir,
        )

    final_video_path = run_dir / FINAL_VIDEO_FILENAME
    video_manifest_path = run_dir / VIDEO_MANIFEST_FILENAME
    subtitles_path = run_dir / SUBTITLES_FILENAME
    captions_srt_path = run_dir / CAPTIONS_SRT_FILENAME
    timestamps_path = run_dir / TIMESTAMPS_FILENAME
    blueprint_path = run_dir / BLUEPRINT_FILENAME
    historical_card_path = run_dir / HISTORICAL_CARD_FILENAME
    fact_sheet_path = run_dir / FACT_SHEET_FILENAME
    story_bible_path = run_dir / STORY_BIBLE_FILENAME
    tmp_clips_dir = run_dir / TMP_CLIPS_DIRNAME
    base_video_path = tmp_clips_dir / BASE_VIDEO_FILENAME

    blueprint: ScriptBlueprint | None = None
    if blueprint_path.is_file():
        try:
            blueprint = load_json_model(ScriptBlueprint, blueprint_path)
        except ValidationError as exc:
            logger.warning("Job %s: `02a_blueprint.json` inválido (%s); se continuará sin blueprint.", job_id, exc)

    historical_card: HistoricalCard | None = None
    if historical_card_path.is_file():
        try:
            historical_card = load_json_model(HistoricalCard, historical_card_path)
        except ValidationError as exc:
            logger.warning(
                "Job %s: `02a_historical_card.json` inválido (%s); se continuará sin ficha histórica.",
                job_id,
                exc,
            )

    fact_sheet: FactSheet | None = None
    if fact_sheet_path.is_file():
        try:
            fact_sheet = load_json_model(FactSheet, fact_sheet_path)
        except ValidationError as exc:
            logger.warning(
                "Job %s: `02a_fact_sheet.json` inválido (%s); se continuará sin fact sheet.",
                job_id,
                exc,
            )

    story_bible: StoryBible | None = None
    if story_bible_path.is_file():
        try:
            story_bible = load_json_model(StoryBible, story_bible_path)
        except ValidationError as exc:
            logger.warning(
                "Job %s: `02a_story_bible.json` inválido (%s); se continuará sin story bible.",
                job_id,
                exc,
            )
    if story_bible is None and blueprint is not None and blueprint.story_bible is not None:
        story_bible = blueprint.story_bible

    # Exportar siempre `05_captions.srt` limpio alineado contra `02_script.json` si hay timestamps
    # (y regenerar `04_subtitles.ass` si falta o si se fuerza regeneración).
    if timestamps_path.is_file():
        need_srt = force or not captions_srt_path.is_file() or captions_srt_path.stat().st_size == 0
        need_ass = (
            resolved_channel.visual.should_burn_subtitles
            and (force or not subtitles_path.is_file() or count_ass_dialogue_lines(subtitles_path) == 0)
        )
        if need_srt or need_ass:
            try:
                ts_doc = load_json_model(TimestampsDocument, timestamps_path)
                aligned_ts = align_timestamps_with_script(ts_doc, script)
                if need_srt:
                    compile_srt_captions(aligned_ts, captions_srt_path)
                    logger.info("Job %s: subtítulos limpios exportados en %s.", job_id, captions_srt_path.name)
                if need_ass:
                    doc_style = resolve_subtitle_style(
                        resolved_channel.visual.subtitle_style,
                        resolved_channel.channel_mode,
                    )
                    compile_ass_subtitles(aligned_ts, doc_style, subtitles_path)
                    logger.info("Job %s: subtítulos ASS compilados en %s.", job_id, subtitles_path.name)
            except Exception as exc:
                logger.warning("Job %s: no se pudieron preparar subtítulos desde timestamps: %s", job_id, exc)
    elif (
        subtitles_path.is_file()
        and count_ass_dialogue_lines(subtitles_path) > 0
        and (force or not captions_srt_path.is_file() or captions_srt_path.stat().st_size == 0)
    ):
        export_srt_from_ass(subtitles_path, captions_srt_path)
        logger.info("Job %s: subtítulos SRT derivados desde %s en %s.", job_id, subtitles_path.name, captions_srt_path.name)

    if not force:
        existing = _try_load_existing_outputs(
            job_id=job_id,
            output_path=final_video_path,
            manifest_path=video_manifest_path,
            logger=logger,
        )
        if existing is not None:
            logger.info(
                "Etapa 03 omitida (idempotencia): `05_final.mp4` y `05_video_manifest.json` ya existen y son válidos (%s).",
                run_dir,
            )
            if clean_tmp and tmp_clips_dir.is_dir():
                shutil.rmtree(tmp_clips_dir)
                logger.info("Directorio temporal eliminado: %s", tmp_clips_dir)
            return existing

    master_audio_path = _resolve_master_audio_path(run_dir, audio_manifest)

    existing_job = get_job(job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            job_id,
            resolved_channel.channel_id,
            status="running",
            current_stage="03_video",
            test_mode=test_mode,
            db_path=db_path,
        )
    else:
        update_job_stage(
            job_id,
            status="running",
            current_stage="03_video",
            clear_error=True,
            db_path=db_path,
        )

    visual = resolved_channel.visual
    width, height = parse_resolution(visual.resolution)
    selected_encoder = encoder or detect_video_encoder(logger=logger)
    image_cost_usd = 0.0

    try:
        job_cfg = load_job_run_config(run_dir)
        requested_topic = (
            job_cfg.custom_topic
            if job_cfg is not None and job_cfg.source_mode != "reddit" and job_cfg.custom_topic
            else None
        )
        fact_pack: FactPack | None = None
        fact_pack_path = run_dir / "02a_fact_pack.json"
        if fact_pack_path.is_file():
            try:
                fact_pack = load_json_model(FactPack, fact_pack_path)
            except (ValidationError, ValueError, OSError):
                fact_pack = None

        qa_report = run_script_console_qa_gate(
            script,
            channel_cfg=resolved_channel,
            blueprint=blueprint,
            historical_card=historical_card,
            fact_pack=fact_pack,
            requested_topic=requested_topic,
            test_mode=test_mode,
        )
        log_script_console_qa_report(job_id, qa_report, stage_label="PRE-RENDER", logger=logger)
        enforce_script_qa_gate(job_id, qa_report, stage_label="PRE-RENDER")

        brief_corpus = collect_verified_brief_corpus(
            fact_pack=fact_pack,
            blueprint=blueprint,
            historical_card=historical_card,
            story_bible=story_bible,
        )
        timeline_years = collect_verified_brief_timeline_years(
            fact_pack=fact_pack,
            blueprint=blueprint,
            historical_card=historical_card,
            story_bible=story_bible,
        )
        visual_payload_errors = validate_scenes_visual_payload(
            script,
            channel_mode=resolved_channel.channel_mode,
            brief_corpus=brief_corpus,
            timeline_years=timeline_years,
        )
        if visual_payload_errors:
            raise RuntimeError(
                "VISUAL_PAYLOAD_VALIDATION_ERROR: " + " | ".join(visual_payload_errors[:8])
            )

        # Higiene de VRAM: liberar modelos LLM de Ollama (`keep_alive: 0`) antes de cargar imágenes GPU / FFmpeg NVENC
        unload_ollama_models_for_vram_hygiene(
            [
                resolved_channel.llm.prose_model,
                resolved_channel.llm.structured_model,
                resolved_channel.llm.model,
            ],
            include_env_defaults=True,
        )

        burn_subs = visual.should_burn_subtitles
        if burn_subs:
            _, validated_dialogue_count = validate_subtitles_for_burn_in(
                subtitles_path,
                captions_srt_path,
            )
            logger.info(
                "Job %s: QA de subtítulos OK (%d líneas en %s, SRT presente en %s).",
                job_id,
                validated_dialogue_count,
                subtitles_path.name,
                captions_srt_path.name,
            )

        if visual.mode == "scenes":
            provider = image_provider or build_image_provider(resolved_channel, fallback_to_mock=test_mode)
            logger.info(
                "Job %s: generando/validando %d imagen(es) de escena (%dx%d)...",
                job_id,
                len(script.scenes),
                width,
                height,
            )
            img_results = generate_scenes_images(
                provider,
                script.scenes,
                run_dir,
                width=width,
                height=height,
                force=force,
                logger=logger,
            )
            image_cost_usd = sum(r.cost_usd for r in img_results)

            logger.info(
                "Job %s: renderizando video base en modo `scenes` (%s @ %dfps, encoder=%s)...",
                job_id,
                visual.resolution,
                visual.fps,
                selected_encoder,
            )
            render_scenes_video(
                audio_manifest,
                run_dir,
                base_video_path,
                include_audio=False,
                resolution=visual.resolution,
                fps=visual.fps,
                encoder=selected_encoder,
                force=force,
                logger=logger,
            )
        else:
            scenes_dir = run_dir / "scenes"
            extra_visual_assets = (
                sorted(
                    p
                    for p in scenes_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_LOOP_IMAGE_EXTENSIONS
                )
                if scenes_dir.is_dir() and resolved_channel.channel_mode == "archive_documentary"
                else None
            )
            logger.info(
                "Job %s: renderizando video base en modo `atmosphere` (%s @ %dfps, encoder=%s, mode=%s, loop=%s)...",
                job_id,
                visual.resolution,
                visual.fps,
                selected_encoder,
                resolved_channel.channel_mode,
                visual.loop_asset or "auto",
            )
            render_atmosphere_video(
                master_audio_path,
                base_video_path,
                loops_dir=loops_dir,
                loop_asset=visual.loop_asset,
                fallback_loop_asset=visual.fallback_loop_asset,
                blueprint=blueprint,
                historical_card=historical_card,
                fact_sheet=fact_sheet,
                story_bible=story_bible,
                script=script,
                audio_manifest=audio_manifest,
                channel_mode=resolved_channel.channel_mode,
                rotation_clip_count=visual.rotation_clip_count,
                crossfade_sec=visual.crossfade_sec,
                doc_segment_min_sec=visual.doc_segment_min_sec,
                doc_segment_max_sec=visual.doc_segment_max_sec,
                enable_doc_overlays=visual.enable_doc_overlays,
                sleep_dim_start_sec=visual.sleep_dim_start_sec,
                sleep_dim_end_sec=visual.sleep_dim_end_sec,
                sleep_dim_max_opacity=visual.sleep_dim_max_opacity,
                extra_visual_assets=extra_visual_assets,
                include_audio=False,
                resolution=visual.resolution,
                fps=visual.fps,
                encoder=selected_encoder,
                enable_waveform=enable_waveform,
                test_mode=test_mode,
                logger=logger,
            )

        burn_subs = visual.should_burn_subtitles
        logger.info(
            "Job %s: ensamblando %s (burn_subtitles=%s)...",
            job_id,
            final_video_path.name,
            burn_subs,
        )
        final_path, subtitles_burned = assemble_final_video(
            base_video_path,
            master_audio_path,
            final_video_path,
            subtitles_path=subtitles_path,
            enable_subtitles=burn_subs,
            encoder=selected_encoder,
            fps=visual.fps,
            logger=logger,
        )

        audio_duration = get_media_duration_sec(master_audio_path, logger=logger)
        video_duration = get_media_duration_sec(final_path, logger=logger)
        delta_ms = (video_duration - audio_duration) * 1000.0
        logger.info(
            "Job %s: verificación de duración — video=%.3fs, audio=%.3fs, delta=%+.1fms",
            job_id,
            video_duration,
            audio_duration,
            delta_ms,
        )

        manifest = VideoManifest(
            output_path=str(final_path),
            resolution=f"{width}x{height}",
            fps=visual.fps,
            duration_sec=video_duration,
            encoder_used=selected_encoder,
            visual_mode=visual.mode,
        )
        save_json_model(manifest, video_manifest_path)

        if clean_tmp and tmp_clips_dir.is_dir():
            shutil.rmtree(tmp_clips_dir)
            logger.info("Job %s: directorio temporal eliminado (%s).", job_id, tmp_clips_dir)

        update_job_stage(
            job_id,
            status="completed",
            current_stage="03_video",
            db_path=db_path,
        )

        logger.info(
            "Etapa 03 completada: job=%s, modo=%s, duracion=%.2fs, encoder=%s, subtítulos=%s",
            job_id,
            visual.mode,
            video_duration,
            selected_encoder,
            subtitles_burned,
        )

        return VideoStageResult(
            job_id=job_id,
            manifest=manifest,
            manifest_path=video_manifest_path,
            output_path=final_path,
            subtitles_burned=subtitles_burned,
            duration_delta_ms=delta_ms,
            image_cost_usd=image_cost_usd,
            skipped=False,
        )
    except Exception as exc:
        update_job_stage(
            job_id,
            status="failed",
            current_stage="03_video",
            error_message=str(exc),
            db_path=db_path,
        )
        raise
