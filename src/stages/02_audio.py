"""Etapa 02 — Narración, masterización y subtítulos (`02_script.json` -> `03_audio_manifest.json`).

Orquesta de forma idempotente:
1. Síntesis TTS por escena -> `03_voice_clean.wav`
2. Normalización y mezcla ambiente -> `03_master.wav`
3. Alineación palabra por palabra con faster-whisper -> `04_timestamps.json`
4. Compilación de subtítulos ASS estilo karaoke -> `04_subtitles.ass`
5. Persistencia de `03_audio_manifest.json` y actualización de estado en SQLite.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.audio_master import (
    CONFESIONES_MAX_SILENCE_SEC,
    DEFAULT_AMBIENT_DIR,
    MASTER_AUDIO_FILENAME,
    RELATOS_MAX_INTRA_SCENE_SILENCE_SEC,
    SLEEP_CONTINUOUS_BED_TARGET_LUFS,
    VOICE_CLEAN_FILENAME,
    concat_scene_clips,
    master_audio,
    resolve_flatten_music_dynamics,
    resolve_pacing_profile,
    resolve_scene_ambient_bed,
    resolve_voice_postprocess_profile,
    synthesize_script_scenes,
    trim_dead_silences_wav,
)
from src.checkpoints import (
    compute_stage_input_components,
    diff_stage_input_components,
    format_stale_checkpoint_message,
    hash_input_components,
    is_stage_checkpoint_valid,
    load_stage_status,
    record_stage_status,
)
from src.db import create_job, get_job, init_db, update_job_stage
from src.media_qa_gate import (
    DEFAULT_SAFE_PEAK_CEILING_DBFS,
    normalize_wav_peak_ceiling,
    run_audio_clips_qa_gate,
    run_subtitles_qa_gate,
)
from src.models import (
    AudioManifest,
    ChannelConfig,
    HistoricalCard,
    ScriptBlueprint,
    ScriptDocument,
    TimestampsDocument,
    load_json_model,
    save_json_model,
)
from src.providers.llm import unload_ollama_models_for_vram_hygiene
from src.providers.tts import (
    TTSProvider,
    build_tts_provider,
)
from src.script_guards import (
    PerspectiveViolationError,
    enforce_script_qa_gate,
    log_script_console_qa_report,
    run_script_console_qa_gate,
    validate_script_for_audio,
)
from src.subtitles import (
    CAPTIONS_SRT_FILENAME,
    SUBTITLES_FILENAME,
    TIMESTAMPS_FILENAME,
    SubtitleCoverageError,
    align_audio_with_whisper,
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    resolve_subtitle_style,
    validate_subtitle_token_coverage,
)
from src.topic_guard import (
    TopicMismatchError,
    collect_zocalo_texts,
    format_topic_mismatch_message,
    validate_topic_alignment,
)
from src.utils import get_logger, load_effective_channel_config, load_job_run_config

SCRIPT_FILENAME = "02_script.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
CLIPS_DIRNAME = "clips"


@dataclass(slots=True)
class AudioStageResult:
    """Resultado de ejecutar la etapa 02."""

    job_id: str
    manifest: AudioManifest
    manifest_path: Path
    voice_clean_path: Path
    master_audio_path: Path
    timestamps_path: Path
    subtitles_path: Path
    skipped: bool
    captions_srt_path: Path | None = None


def _build_tts_provider(
    provider_name: str,
    *,
    language: str = "en",
    pronunciation_overrides: dict[str, str] | None = None,
    job_dir: str | Path | None = None,
    pitch: str | None = None,
) -> TTSProvider:
    return build_tts_provider(
        provider_name,
        language=language,
        pronunciation_overrides=pronunciation_overrides,
        job_dir=job_dir,
        pitch=pitch,
    )


def _try_load_existing_outputs(
    *,
    job_id: str,
    voice_clean_path: Path,
    master_path: Path,
    manifest_path: Path,
    timestamps_path: Path,
    subtitles_path: Path,
    captions_srt_path: Path,
) -> AudioStageResult | None:
    if not (
        master_path.is_file()
        and master_path.stat().st_size > 0
        and manifest_path.is_file()
        and timestamps_path.is_file()
        and subtitles_path.is_file()
        and subtitles_path.stat().st_size > 0
        and captions_srt_path.is_file()
        and captions_srt_path.stat().st_size > 0
    ):
        return None

    try:
        manifest = load_json_model(AudioManifest, manifest_path)
        load_json_model(TimestampsDocument, timestamps_path)
    except ValidationError:
        return None

    return AudioStageResult(
        job_id=job_id,
        manifest=manifest,
        manifest_path=manifest_path,
        voice_clean_path=voice_clean_path,
        master_audio_path=master_path,
        timestamps_path=timestamps_path,
        subtitles_path=subtitles_path,
        captions_srt_path=captions_srt_path,
        skipped=True,
    )


def _enforce_topic_guard(
    job_id: str,
    run_dir: Path,
    script: ScriptDocument,
    channel: ChannelConfig,
    logger: Any,
) -> None:
    """Aborta antes del TTS si el guion/zócalos no corresponden al tema solicitado."""
    job_cfg = load_job_run_config(run_dir)
    if job_cfg is not None and job_cfg.source_mode == "reddit":
        return
    requested_topic = job_cfg.custom_topic if job_cfg is not None and job_cfg.custom_topic else None

    blueprint: ScriptBlueprint | None = None
    blueprint_path = run_dir / BLUEPRINT_FILENAME
    if blueprint_path.is_file():
        try:
            blueprint = load_json_model(ScriptBlueprint, blueprint_path)
        except ValidationError:
            blueprint = None
    card: HistoricalCard | None = None
    card_path = run_dir / HISTORICAL_CARD_FILENAME
    if card_path.is_file():
        try:
            card = load_json_model(HistoricalCard, card_path)
        except ValidationError:
            card = None

    if requested_topic is None and blueprint is None:
        logger.info("Job %s: sin tema de referencia (ni custom_topic ni blueprint); se omite el blindaje de tema.", job_id)
        return

    narrations = [scene.narration_text for scene in script.scenes]
    zocalos = (
        collect_zocalo_texts(
            narrations,
            historical_card=card,
            blueprint=blueprint,
            language=channel.language,
        )
        if channel.channel_mode == "archive_documentary" and channel.visual.enable_doc_overlays
        else None
    )
    result = validate_topic_alignment(
        topic=requested_topic,
        title=script.title,
        narrations=narrations,
        entities=[e.name for e in blueprint.fact_sheet.entities] if blueprint is not None else [],
        zocalo_texts=zocalos,
    )
    if not result.ok:
        raise TopicMismatchError(format_topic_mismatch_message(job_id, result, requested_topic or script.title))
    logger.info(
        "Job %s: blindaje de tema OK antes del TTS (entidades: %s).",
        job_id,
        ", ".join(result.matched_entities) or "n/d",
    )


def _enforce_perspective_guard(
    job_id: str,
    script: ScriptDocument,
    channel: ChannelConfig,
    logger: Any,
) -> None:
    """Aborta antes del TTS si el guion viola la perspectiva o mezcla modos de canal."""
    narrations = [scene.narration_text for scene in script.scenes]
    violations = validate_script_for_audio(narrations, channel_mode=channel.channel_mode)
    if violations:
        detail = " | ".join(violations)
        raise PerspectiveViolationError(
            f"Job {job_id}: PERSPECTIVE_VIOLATION en modo '{channel.channel_mode}' antes del TTS: {detail}"
        )
    logger.info("Job %s: blindaje de perspectiva OK antes del TTS (modo=%s).", job_id, channel.channel_mode)


def run_audio_stage(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    test_mode: bool = False,
    smoke: bool = False,
    force: bool = False,
    subtitles_only: bool = False,
    ignore_stale_checkpoint: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    prompts_dir: str | Path = "prompts",
    ambient_dir: str | Path = DEFAULT_AMBIENT_DIR,
    db_path: str | Path | None = None,
    tts: TTSProvider | None = None,
    aligner: Callable[..., TimestampsDocument] | None = None,
    style_cfg: dict[str, Any] | None = None,
) -> AudioStageResult:
    """Ejecuta la etapa 02 para `job_id` leyendo `runs/{job_id}/02_script.json`.

    Si `subtitles_only=True`, reutiliza `03_voice_clean.wav`, `03_master.wav` y `03_audio_manifest.json`
    existentes sin invocar TTS ni masterización, y regenera únicamente `04_timestamps.json`,
    `04_subtitles.ass` y `05_captions.srt`.
    """
    logger = get_logger(__name__)
    init_db(db_path)

    run_dir = Path(runs_dir) / job_id
    prior_status = load_stage_status(run_dir)
    if prior_status is not None:
        script_entry = prior_status.stages.get("script")
        if script_entry is not None and (script_entry.status != "completed" or script_entry.error):
            raise RuntimeError(
                f"La etapa `script` no está completada en `stage_status.json` "
                f"(status={script_entry.status}, error={script_entry.error!r}). "
                "Re-ejecutá la etapa `script` antes de pasar a `audio`."
            )
    script_path = run_dir / SCRIPT_FILENAME
    if not script_path.is_file():
        raise FileNotFoundError(f"Guion no encontrado: {script_path}. Ejecutá primero la etapa `script`.")

    script = load_json_model(ScriptDocument, script_path)
    resolved_channel = channel_cfg
    job_run_cfg = None
    if resolved_channel is None:
        resolved_channel, job_run_cfg = load_effective_channel_config(
            run_dir,
            script.channel_id,
            channels_dir=channels_dir,
        )
    else:
        job_run_cfg = load_job_run_config(run_dir)

    effective_test_mode = bool(
        smoke or test_mode or (job_run_cfg.test_mode if job_run_cfg is not None else False)
    )
    test_mode = effective_test_mode

    if prior_status is not None:
        script_entry_hash = prior_status.stages.get("script")
        if script_entry_hash is not None:
            expected_script_components = compute_stage_input_components(
                "script",
                run_dir,
                resolved_channel,
                test_mode=test_mode,
                smoke=smoke,
                prompts_dir=prompts_dir,
                channels_dir=channels_dir,
            )
            expected_script_hash = hash_input_components(expected_script_components)
            if script_entry_hash.input_hash != expected_script_hash:
                diff = diff_stage_input_components(
                    "script",
                    stored_hash=script_entry_hash.input_hash,
                    stored_components=script_entry_hash.input_components,
                    current_hash=expected_script_hash,
                    current_components=expected_script_components,
                )
                stale_msg = format_stale_checkpoint_message(diff, next_stage="audio")
                if ignore_stale_checkpoint:
                    logger.warning(
                        "Job %s: continuando con `--ignore-stale-checkpoint`.\n%s",
                        job_id,
                        stale_msg,
                    )
                else:
                    raise RuntimeError(stale_msg)

    voice_clean_path = run_dir / VOICE_CLEAN_FILENAME
    master_path = run_dir / MASTER_AUDIO_FILENAME
    manifest_path = run_dir / AUDIO_MANIFEST_FILENAME
    timestamps_path = run_dir / TIMESTAMPS_FILENAME
    subtitles_path = run_dir / SUBTITLES_FILENAME
    captions_srt_path = run_dir / CAPTIONS_SRT_FILENAME

    tts_input_components = compute_stage_input_components(
        "tts",
        run_dir,
        resolved_channel,
        test_mode=test_mode,
        smoke=smoke,
    )
    tts_input_hash = hash_input_components(tts_input_components)

    if subtitles_only:
        if not (voice_clean_path.is_file() and master_path.is_file() and manifest_path.is_file()):
            raise FileNotFoundError(
                f"Para `--resume-from subtitles` deben existir `{voice_clean_path.name}`, "
                f"`{master_path.name}` y `{manifest_path.name}` en `{run_dir}`."
            )
        existing_manifest = load_json_model(AudioManifest, manifest_path)
        subs_input_components = compute_stage_input_components(
            "subtitles",
            run_dir,
            resolved_channel,
            test_mode=test_mode,
            smoke=smoke,
        )
        subs_input_hash = hash_input_components(subs_input_components)
        align_fn = aligner or align_audio_with_whisper
        try:
            whisper_language = (resolved_channel.language or script.language or "en").strip()
            logger.info(
                "Job %s (--resume-from subtitles): alineando palabras con Whisper sobre %s (language=%s)...",
                job_id,
                voice_clean_path.name,
                whisper_language,
            )
            raw_timestamps = align_fn(
                voice_clean_path,
                whisper_language,
                test_mode=test_mode,
                output_json=timestamps_path,
            )
            timestamps = align_timestamps_with_script(raw_timestamps, script)
            save_json_model(timestamps, timestamps_path)

            effective_style_cfg = (
                style_cfg
                if style_cfg is not None
                else resolve_subtitle_style(
                    resolved_channel.visual.subtitle_style,
                    resolved_channel.channel_mode,
                )
            )
            compile_ass_subtitles(
                timestamps,
                effective_style_cfg,
                subtitles_path,
                channel_mode=resolved_channel.channel_mode,
            )
            compile_srt_captions(
                timestamps,
                captions_srt_path,
                channel_mode=resolved_channel.channel_mode,
            )
            validate_subtitle_token_coverage(script, subtitles_path, raise_on_error=True)
            validate_subtitle_token_coverage(script, captions_srt_path, raise_on_error=True)
            if resolved_channel.visual.should_burn_subtitles:
                run_subtitles_qa_gate(
                    subtitles_path,
                    captions_srt_path,
                    audio_path=voice_clean_path,
                    check_audio_gaps=not test_mode,
                    logger=logger,
                )

            record_stage_status(
                run_dir,
                job_id=job_id,
                channel_id=resolved_channel.channel_id,
                stage="subtitles",
                status="completed",
                input_hash=subs_input_hash,
                input_components=subs_input_components,
                output_files=[TIMESTAMPS_FILENAME, SUBTITLES_FILENAME, CAPTIONS_SRT_FILENAME],
            )
            return AudioStageResult(
                job_id=job_id,
                manifest=existing_manifest,
                manifest_path=manifest_path,
                voice_clean_path=voice_clean_path,
                master_audio_path=master_path,
                timestamps_path=timestamps_path,
                subtitles_path=subtitles_path,
                captions_srt_path=captions_srt_path,
                skipped=False,
            )
        except Exception as exc:
            record_stage_status(
                run_dir,
                job_id=job_id,
                channel_id=resolved_channel.channel_id,
                stage="subtitles",
                status="failed",
                input_hash=subs_input_hash,
                input_components=subs_input_components,
                output_files=[],
                error=str(exc)[:1000],
            )
            raise

    if not force and is_stage_checkpoint_valid(run_dir, "tts", tts_input_hash):
        subs_input_hash_check = hash_input_components(
            compute_stage_input_components(
                "subtitles",
                run_dir,
                resolved_channel,
                test_mode=test_mode,
                smoke=smoke,
            )
        )
        if is_stage_checkpoint_valid(run_dir, "subtitles", subs_input_hash_check):
            existing = _try_load_existing_outputs(
                job_id=job_id,
                voice_clean_path=voice_clean_path,
                master_path=master_path,
                manifest_path=manifest_path,
                timestamps_path=timestamps_path,
                subtitles_path=subtitles_path,
                captions_srt_path=captions_srt_path,
            )
            if existing is not None:
                logger.info(
                    "Etapa 02 omitida (idempotencia verificada vía stage_status.json): "
                    "artefactos de audio y subtítulos ya existen y son válidos (%s).",
                    run_dir,
                )
                return existing

    existing_job = get_job(job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            job_id,
            resolved_channel.channel_id,
            status="running",
            current_stage="02_audio",
            test_mode=test_mode,
            db_path=db_path,
        )
    else:
        update_job_stage(
            job_id,
            status="running",
            current_stage="02_audio",
            clear_error=True,
            db_path=db_path,
        )

    provider = tts or _build_tts_provider(
        resolved_channel.tts.provider,
        language=resolved_channel.language,
        pronunciation_overrides=resolved_channel.tts.pronunciation_overrides or None,
        job_dir=run_dir,
        pitch=resolved_channel.tts.pitch,
    )
    align_fn = aligner or align_audio_with_whisper
    active_substage = "tts"

    try:
        job_cfg = load_job_run_config(run_dir)
        requested_topic = (
            job_cfg.custom_topic
            if job_cfg is not None and job_cfg.source_mode != "reddit" and job_cfg.custom_topic
            else None
        )
        qa_blueprint: ScriptBlueprint | None = None
        qa_bp_path = run_dir / BLUEPRINT_FILENAME
        if qa_bp_path.is_file():
            try:
                qa_blueprint = load_json_model(ScriptBlueprint, qa_bp_path)
            except ValidationError:
                qa_blueprint = None
        qa_card: HistoricalCard | None = None
        qa_card_path = run_dir / HISTORICAL_CARD_FILENAME
        if qa_card_path.is_file():
            try:
                qa_card = load_json_model(HistoricalCard, qa_card_path)
            except ValidationError:
                qa_card = None
        qa_report = run_script_console_qa_gate(
            script,
            channel_cfg=resolved_channel,
            blueprint=qa_blueprint,
            historical_card=qa_card,
            requested_topic=requested_topic,
            test_mode=test_mode,
        )
        log_script_console_qa_report(job_id, qa_report, stage_label="PRE-TTS", logger=logger)
        enforce_script_qa_gate(job_id, qa_report, stage_label="PRE-TTS")

        _enforce_topic_guard(job_id, run_dir, script, resolved_channel, logger)
        _enforce_perspective_guard(job_id, script, resolved_channel, logger)

        # Higiene de VRAM: liberar modelos LLM de Ollama (`keep_alive: 0`) antes de cargar Kokoro / faster-whisper
        unload_ollama_models_for_vram_hygiene(
            [
                resolved_channel.llm.prose_model,
                resolved_channel.llm.structured_model,
                resolved_channel.llm.model,
            ],
            include_env_defaults=True,
        )

        effective_pacing = resolve_pacing_profile(
            resolved_channel.tts.pacing_profile,
            resolved_channel.channel_mode,
        )
        effective_voice_post = resolve_voice_postprocess_profile(
            resolved_channel.audio.voice_postprocess_profile,
            resolved_channel.channel_mode,
        )
        effective_flatten_music = resolve_flatten_music_dynamics(
            resolved_channel.audio.flatten_music_dynamics,
            resolved_channel.channel_mode,
        )

        scene_env: str | None = None
        era_hint = ""
        lock_weather: str | None = None
        lock_ambient_profile: str | None = None
        blueprint_path = run_dir / BLUEPRINT_FILENAME
        if blueprint_path.is_file():
            try:
                bp = load_json_model(ScriptBlueprint, blueprint_path)
                scene_env = bp.environment
                era_hint = bp.era_and_setting
                if bp.environment_lock is not None:
                    lock_weather = bp.environment_lock.weather
                    lock_ambient_profile = bp.environment_lock.ambient_sound_profile
            except ValidationError:
                pass
        if scene_env is None:
            for sc in script.scenes:
                if sc.environment:
                    scene_env = sc.environment
                    break
        sample_scenes = script.scenes[:2]
        scene_hint = " ".join(
            [script.title, era_hint]
            + [f"{sc.visual_prompt} {sc.narration_text[:240]}" for sc in sample_scenes]
        )
        effective_ambient_bed = resolve_scene_ambient_bed(
            resolved_channel.audio.ambient_bed_track,
            environment=scene_env,
            text_hint=scene_hint,
            channel_mode=resolved_channel.channel_mode,
            weather_hint=lock_weather,
            ambient_sound_profile=lock_ambient_profile,
        )

        logger.info(
            "Job %s: sintetizando %d escena(s) con voz=%s (speed=%.2f, pacing=%s)...",
            job_id,
            len(script.scenes),
            resolved_channel.tts.voice,
            resolved_channel.tts.speed,
            effective_pacing,
        )
        clips = synthesize_script_scenes(
            script.scenes,
            provider,
            resolved_channel.tts.voice,
            run_dir / CLIPS_DIRNAME,
            speed=resolved_channel.tts.speed,
            force=force,
            pacing_profile=effective_pacing,
            sentence_pause_ms_range=resolved_channel.tts.sentence_pause_ms_range,
            paragraph_pause_ms_range=resolved_channel.tts.paragraph_pause_ms_range,
            scene_pause_ms_range=resolved_channel.tts.scene_pause_ms_range,
            logger=logger,
        )

        # Auto-limitación / normalización segura (-1.5 dBFS, limit=0.841:level=disabled) de TODOS los
        # `scene_XXX.wav` (EdgeTTS, Kokoro o caché previa en disco) ANTES del Audio QA Gate.
        # Solo omite clips con distorsión severa (>= 25 muestras consecutivas o > 0.5% saturadas)
        # para que el Audio QA Gate los reporte como HARD_FAIL.
        for clip in clips:
            normalize_wav_peak_ceiling(
                clip.wav_path,
                target_ceiling_dbfs=DEFAULT_SAFE_PEAK_CEILING_DBFS,
                skip_if_consecutive_clipped=True,
                logger=logger,
            )

        # Audio QA Gate post-TTS: verifica integridad, clipping real, recorta silencios > 1.8s y valida WPM
        run_audio_clips_qa_gate(
            script.scenes,
            {clip.scene_id: clip.wav_path for clip in clips},
            channel_cfg=resolved_channel,
            auto_trim_silences=True,
            test_mode=test_mode,
            logger=logger,
        )

        # En `relatos_nocturnos`, acotar silencios muertos intra-escena (> 0.85s) antes de
        # concatenar escenas para evitar pausas robóticas de 1.5–2.0s tras cada oración
        # (conservando íntegras las pausas largas de 0.9–1.25s entre escenas).
        if resolved_channel.channel_mode == "relatos_nocturnos":
            for clip in clips:
                trim_dead_silences_wav(
                    clip.wav_path,
                    clip.wav_path,
                    max_silence_sec=RELATOS_MAX_INTRA_SCENE_SILENCE_SEC,
                    logger=logger,
                )

        logger.info("Job %s: concatenando voz limpia en %s...", job_id, voice_clean_path.name)
        scene_timings, _voice_dur = concat_scene_clips(clips, voice_clean_path, logger=logger)

        if resolved_channel.channel_mode == "confesiones_venganza":
            logger.info(
                "Job %s: recortando silencios muertos > %.1fs en %s (modo confesiones_venganza)...",
                job_id,
                CONFESIONES_MAX_SILENCE_SEC,
                voice_clean_path.name,
            )
            trim_dead_silences_wav(
                voice_clean_path,
                voice_clean_path,
                max_silence_sec=CONFESIONES_MAX_SILENCE_SEC,
                logger=logger,
            )

        logger.info(
            "Job %s: masterizando audio en %s (voice_lufs=%.1f, voice_post=%s, music_db=%.1f, ducking=%s, flatten=%s, bed=%s, bed_db=%.1f, two_pass=%s)...",
            job_id,
            master_path.name,
            resolved_channel.audio.effective_voice_lufs,
            effective_voice_post,
            resolved_channel.audio.effective_music_gain_db,
            resolved_channel.audio.enable_ducking,
            effective_flatten_music,
            effective_ambient_bed,
            resolved_channel.audio.ambient_bed_db,
            not test_mode,
        )
        master_res = master_audio(
            voice_clean_path,
            master_path,
            target_lufs=resolved_channel.audio.target_lufs,
            target_voice_lufs=resolved_channel.audio.target_voice_lufs,
            ambient_track=resolved_channel.audio.ambient_track,
            ambient_db=resolved_channel.audio.ambient_db,
            music_gain_db_under_voice=resolved_channel.audio.music_gain_db_under_voice,
            enable_ducking=resolved_channel.audio.enable_ducking,
            voice_postprocess_profile=effective_voice_post,
            flatten_music_dynamics=effective_flatten_music,
            ambient_bed_track=effective_ambient_bed,
            ambient_bed_db=resolved_channel.audio.ambient_bed_db,
            ambient_bed_target_lufs=(
                SLEEP_CONTINUOUS_BED_TARGET_LUFS
                if resolved_channel.channel_mode == "sleep_history"
                else None
            ),
            ambient_dir=ambient_dir,
            two_pass=not test_mode,
            logger=logger,
        )

        manifest = AudioManifest(
            voice_clean_path=str(voice_clean_path),
            master_audio_path=str(master_path),
            duration_sec=master_res.duration_sec,
            lufs_measured=master_res.lufs_measured,
            scene_timings=scene_timings,
        )
        save_json_model(manifest, manifest_path)
        record_stage_status(
            run_dir,
            job_id=job_id,
            channel_id=resolved_channel.channel_id,
            stage="tts",
            status="completed",
            input_hash=tts_input_hash,
            input_components=tts_input_components,
            output_files=[VOICE_CLEAN_FILENAME, MASTER_AUDIO_FILENAME, AUDIO_MANIFEST_FILENAME],
        )

        active_substage = "subtitles"
        subs_input_components = compute_stage_input_components(
            "subtitles",
            run_dir,
            resolved_channel,
            test_mode=test_mode,
            smoke=smoke,
        )
        subs_input_hash = hash_input_components(subs_input_components)
        whisper_language = (resolved_channel.language or script.language or "en").strip()
        logger.info(
            "Job %s: alineando palabras con Whisper sobre %s (language=%s)...",
            job_id,
            voice_clean_path.name,
            whisper_language,
        )
        raw_timestamps = align_fn(
            voice_clean_path,
            whisper_language,
            test_mode=test_mode,
            output_json=timestamps_path,
        )
        timestamps = align_timestamps_with_script(raw_timestamps, script)
        save_json_model(timestamps, timestamps_path)

        logger.info("Job %s: compilando subtítulos ASS en %s y SRT en %s...", job_id, subtitles_path.name, captions_srt_path.name)
        effective_style_cfg = (
            style_cfg
            if style_cfg is not None
            else resolve_subtitle_style(
                resolved_channel.visual.subtitle_style,
                resolved_channel.channel_mode,
            )
        )
        compile_ass_subtitles(
            timestamps,
            effective_style_cfg,
            subtitles_path,
            channel_mode=resolved_channel.channel_mode,
        )
        compile_srt_captions(
            timestamps,
            captions_srt_path,
            channel_mode=resolved_channel.channel_mode,
        )

        ass_cov = validate_subtitle_token_coverage(script, subtitles_path, raise_on_error=True)
        srt_cov = validate_subtitle_token_coverage(script, captions_srt_path, raise_on_error=True)
        if resolved_channel.visual.should_burn_subtitles:
            run_subtitles_qa_gate(
                subtitles_path,
                captions_srt_path,
                audio_path=voice_clean_path,
                check_audio_gaps=not test_mode,
                logger=logger,
            )
        if ass_cov.overlong_cues:
            logger.warning(
                "Job %s: %d cue(s) ASS superan el máximo recomendado de duración (máx=%.2fs).",
                job_id,
                len(ass_cov.overlong_cues),
                ass_cov.max_cue_duration_ms / 1000.0,
            )
        logger.info(
            "Job %s: cobertura de subtítulos OK (ASS missing=%.2f%%, SRT missing=%.2f%%, max_cue=%.2fs).",
            job_id,
            ass_cov.missing_ratio * 100.0,
            srt_cov.missing_ratio * 100.0,
            ass_cov.max_cue_duration_ms / 1000.0,
        )

        record_stage_status(
            run_dir,
            job_id=job_id,
            channel_id=resolved_channel.channel_id,
            stage="subtitles",
            status="completed",
            input_hash=subs_input_hash,
            input_components=subs_input_components,
            output_files=[TIMESTAMPS_FILENAME, SUBTITLES_FILENAME, CAPTIONS_SRT_FILENAME],
        )

        update_job_stage(
            job_id,
            status="completed",
            current_stage="02_audio",
            db_path=db_path,
        )

        logger.info(
            "Etapa 02 completada: job=%s, duracion=%.2fs, lufs=%.2f, palabras=%d",
            job_id,
            manifest.duration_sec,
            manifest.lufs_measured,
            len(timestamps.words),
        )

        return AudioStageResult(
            job_id=job_id,
            manifest=manifest,
            manifest_path=manifest_path,
            voice_clean_path=voice_clean_path,
            master_audio_path=master_path,
            timestamps_path=timestamps_path,
            subtitles_path=subtitles_path,
            captions_srt_path=captions_srt_path,
            skipped=False,
        )
    except Exception as exc:
        fail_components = (
            compute_stage_input_components("subtitles", run_dir, resolved_channel, test_mode=test_mode, smoke=smoke)
            if active_substage == "subtitles"
            else tts_input_components
        )
        fail_hash = hash_input_components(fail_components)
        record_stage_status(
            run_dir,
            job_id=job_id,
            channel_id=resolved_channel.channel_id,
            stage="subtitles" if active_substage == "subtitles" else "tts",
            status="failed",
            input_hash=fail_hash,
            input_components=fail_components,
            output_files=[],
            error=str(exc)[:1000],
        )
        update_job_stage(
            job_id,
            status="failed",
            current_stage="02_audio",
            error_message=str(exc),
            db_path=db_path,
        )
        raise
