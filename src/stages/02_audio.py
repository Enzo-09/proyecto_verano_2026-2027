"""Etapa 02 — Narración, masterización y subtítulos (`02_script.json` -> `03_audio_manifest.json`).

Orquesta de forma idempotente:
1. Síntesis TTS por escena -> `03_voice_clean.wav`
2. Normalización y mezcla ambiente -> `03_master.wav`
3. Alineación palabra por palabra con faster-whisper -> `04_timestamps.json`
4. Compilación de subtítulos ASS estilo karaoke -> `04_subtitles.ass`
5. Persistencia de `03_audio_manifest.json` y actualización de estado en SQLite.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.audio_master import (
    AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS,
    AUDIOBOOK_UPDATE_PAUSE_MS,
    AUDIOBOOK_UPDATE_SFX_MS,
    CARD_SFX_LEAD_IN_MS,
    CONFESIONES_CTA_PAUSE_MS,
    CONFESIONES_MAX_SILENCE_SEC,
    CONFESIONES_TITLE_PAUSE_MS,
    DEFAULT_AMBIENT_DIR,
    DEFAULT_DUCKING_ATTACK_MS,
    DEFAULT_DUCKING_RATIO,
    DEFAULT_DUCKING_RELEASE_MS,
    DEFAULT_DUCKING_THRESHOLD,
    DEFAULT_LIMITER_CEILING,
    DEFAULT_INTRO_CTA_TEXT,
    LOFI_DUCKING_ATTACK_MS,
    LOFI_DUCKING_RATIO,
    LOFI_DUCKING_RELEASE_MS,
    LOFI_DUCKING_THRESHOLD,
    LOFI_LIMITER_CEILING,
    MASTER_AUDIO_FILENAME,
    RELATOS_MAX_INTRA_SCENE_SILENCE_SEC,
    SLEEP_CONTINUOUS_BED_TARGET_LUFS,
    VOICE_CLEAN_FILENAME,
    _AUDIOBOOK_UPDATE_START_RE,
    concat_scene_clips,
    generate_silence_wav,
    get_audio_duration_sec,
    master_audio,
    resolve_channel_ambient_track,
    resolve_flatten_music_dynamics,
    resolve_pacing_profile,
    resolve_scene_ambient_bed,
    resolve_voice_postprocess_profile,
    synthesize_script_scenes,
    resolve_audiobook_sentence_pause_ms,
    scene_opens_with_update,
    tighten_speech_silences_wav,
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
from src.confession_coherence import resolve_protagonist_gender
from src.db import create_job, get_job, init_db, update_job_stage
from src.dialogue_voices import (
    DialogueCue,
    assign_dialogue_voices,
    build_voice_fallbacks,
    resolve_gendered_tts,
)
from src.display_text import build_display_script, build_display_timestamps
from src.media_qa_gate import (
    DEFAULT_SAFE_PEAK_CEILING_DBFS,
    normalize_wav_peak_ceiling,
    run_audio_clips_qa_gate,
    run_subtitles_qa_gate,
)
from src.models import (
    AudioManifest,
    CastBible,
    ChannelConfig,
    HistoricalCard,
    ScriptBlueprint,
    SceneTiming,
    ScriptDocument,
    TTSConfig,
    TimestampsDocument,
    WordTimestamp,
    load_json_model,
    save_json_model,
)
from src.providers.llm import unload_ollama_models_for_vram_hygiene
from src.providers.tts import (
    KokoroNarratorSettings,
    TTSProvider,
    VoiceFallback,
    build_tts_provider,
    resolve_secondary_voice_for_provider,
    resolve_voice_gender,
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
    recover_active_audio_subtitle_gaps,
    resolve_intro_suppression_ms,
    resolve_subtitle_style,
    resolve_title_intro_range_sec,
    validate_subtitle_token_coverage,
)
from src.topic_guard import (
    TopicMismatchError,
    collect_zocalo_texts,
    format_topic_mismatch_message,
    validate_topic_alignment,
)
from src.tts_text_normalizer import (
    DIALOGUE_VOICE_TAG_RE,
    build_spoken_script,
    strip_script_dialogue_voice_tags,
)
from src.utils import (
    JOB_CONFIG_FILENAME,
    get_logger,
    load_channel_config,
    load_effective_channel_config,
    load_job_run_config,
)

SCRIPT_FILENAME = "02_script.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
CAST_BIBLE_FILENAME = "02a_cast_bible.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
CLIPS_DIRNAME = "clips"
PREVIOUS_AUDIO_DIRNAME = "audio_anterior"
UPDATE_CARD_DURATION_SEC = 1.6
# La tarjeta inicial dura lo que el gancho hablado: mínimo legible y tope previo a la muestra de QA visual en t=15s
INTRO_CARD_MIN_SEC = 3.0
INTRO_CARD_MAX_SEC = 12.0
_SENTENCE_END_RE = re.compile(r"[.!?…][\"”’'»)\]]*$")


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
    narrator: KokoroNarratorSettings | None = None,
    voice_fallbacks: dict[str, VoiceFallback] | None = None,
) -> TTSProvider:
    return build_tts_provider(
        provider_name,
        language=language,
        pronunciation_overrides=pronunciation_overrides,
        job_dir=job_dir,
        pitch=pitch,
        narrator=narrator,
        voice_fallbacks=voice_fallbacks,
    )


def _resolve_kokoro_narrator(tts_cfg: TTSConfig) -> KokoroNarratorSettings | None:
    """Narrador local del canal (`tts.kokoro`), como motor principal o como reserva de Edge sin red."""
    if tts_cfg.kokoro is None:
        return None
    return KokoroNarratorSettings(
        voice=tts_cfg.kokoro.voice_spec,
        pitch_semitones=tts_cfg.kokoro.pitch_semitones,
        lang_variant=tts_cfg.kokoro.lang_variant,
        pronunciation_overrides=dict(tts_cfg.kokoro.pronunciation_overrides),
        replaces_edge_voice=tts_cfg.voice,
    )


def _load_cast_bible(run_dir: Path) -> CastBible | None:
    """Ficha de elenco del job: su archivo propio o la copia del blueprint."""
    try:
        if (run_dir / CAST_BIBLE_FILENAME).is_file():
            return load_json_model(CastBible, run_dir / CAST_BIBLE_FILENAME)
        if (run_dir / BLUEPRINT_FILENAME).is_file():
            return load_json_model(ScriptBlueprint, run_dir / BLUEPRINT_FILENAME).cast_bible
    except ValidationError:
        pass
    return None


def _resolve_subtitle_text(
    run_dir: Path,
    script_path: Path,
    spoken_script: ScriptDocument,
    timestamps: TimestampsDocument,
    channel_cfg: ChannelConfig,
) -> tuple[ScriptDocument, TimestampsDocument]:
    """Guion y palabras que se muestran. En `confesiones_venganza` es el texto original con cifras, no el que lee la voz."""
    if channel_cfg.channel_mode != "confesiones_venganza":
        return spoken_script, timestamps
    written = load_json_model(ScriptDocument, script_path)
    return build_display_script(written), build_display_timestamps(
        timestamps, written, cast_bible=_load_cast_bible(run_dir), tts_cfg=channel_cfg.tts
    )


def resolve_update_card_ranges_sec(
    script: ScriptDocument,
    scene_timings: Sequence[SceneTiming],
    words: Sequence[WordTimestamp],
) -> list[tuple[float, float]]:
    """Calcula `[inicio, fin]` de cada placa `ACTUALIZACIÓN` a partir de la voz ya alineada.

    La placa entra con el SFX, dentro del hueco entre la última palabra previa y el anuncio hablado
    (también a mitad de escena). Si la escena solo lo indica en su título, entra en la transición de escena.
    """
    timing_by_id = {t.scene_id: t for t in scene_timings}
    starts_ms: list[int] = []

    def _add(anchor_ms: int) -> None:
        prev_end_ms = max((w.end_ms for w in words if w.end_ms <= anchor_ms), default=0)
        starts_ms.append(max(prev_end_ms, anchor_ms - AUDIOBOOK_UPDATE_SFX_MS))

    for scene in script.scenes:
        timing = timing_by_id.get(scene.scene_id)
        if timing is None:
            continue
        scene_words = [w for w in words if timing.start_ms <= w.start_ms < timing.end_ms]
        spoken = [
            w.start_ms
            for idx, w in enumerate(scene_words)
            if (idx == 0 or _SENTENCE_END_RE.search(scene_words[idx - 1].word))
            and _AUDIOBOOK_UPDATE_START_RE.search(" ".join(x.word for x in scene_words[idx : idx + 3]))
        ]
        for anchor_ms in spoken:
            _add(anchor_ms)
        if not spoken and scene_opens_with_update(scene):
            _add(timing.start_ms)
    return [
        (round(ms / 1000.0, 3), round(ms / 1000.0 + UPDATE_CARD_DURATION_SEC, 3)) for ms in sorted(starts_ms)
    ]


def resolve_opening_hook_end_sec(
    script: ScriptDocument,
    scene_timings: Sequence[SceneTiming],
    words: Sequence[WordTimestamp],
) -> float | None:
    """Fin hablado de la primera oración de la Escena 1: hasta ahí queda en pantalla la tarjeta con el título."""
    if not script.scenes:
        return None
    timing = next((t for t in scene_timings if t.scene_id == script.scenes[0].scene_id), None)
    if timing is None:
        return None
    scene_words = [w for w in words if timing.start_ms <= w.start_ms < timing.end_ms]
    end_ms = next((w.end_ms for w in scene_words if _SENTENCE_END_RE.search(w.word)), None)
    if end_ms is None:
        return None
    hook_end_sec = min(max(end_ms / 1000.0, INTRO_CARD_MIN_SEC), INTRO_CARD_MAX_SEC)
    return round(min(hook_end_sec, timing.end_ms / 1000.0), 3)


def _complete_manifest_from_alignment(
    manifest: AudioManifest,
    script: ScriptDocument,
    channel_cfg: ChannelConfig,
    words: Sequence[WordTimestamp],
) -> AudioManifest:
    """Completa los tiempos del manifiesto que dependen de la voz alineada (placas y tarjeta inicial)."""
    updates: dict[str, Any] = {}
    if channel_cfg.audio.enable_update_sfx:
        updates["update_timestamps"] = resolve_update_card_ranges_sec(script, manifest.scene_timings, words)
    if (
        channel_cfg.channel_mode == "confesiones_venganza"
        and channel_cfg.visual.intro_card_enabled
        and manifest.title_intro_end_ms is None
    ):
        updates["hook_end_sec"] = resolve_opening_hook_end_sec(script, manifest.scene_timings, words)
    return manifest.model_copy(update=updates) if updates else manifest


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
    regenerate_existing: bool = False,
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

    Con `regenerate_existing=True` rehace el audio de un job ya narrado sin tocar su guion: equivale a `force` +
    `ignore_stale_checkpoint`, y los errores del QA de guion pre-TTS quedan como advertencia.
    """
    logger = get_logger(__name__)
    if regenerate_existing:
        force = ignore_stale_checkpoint = True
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

    # Las etiquetas de segunda voz solo llegan al TTS: QA, alineación y subtítulos usan `script`, ya sin etiquetas.
    voiced_script = load_json_model(ScriptDocument, script_path)
    script = strip_script_dialogue_voice_tags(voiced_script)
    spoken_script = script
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

    if resolved_channel.channel_mode == "confesiones_venganza":
        # Voz, alineación, subtítulos y tarjeta salen del mismo texto ya normalizado; el QA sigue sobre `script`.
        voiced_script = build_spoken_script(voiced_script)
        spoken_script = strip_script_dialogue_voice_tags(voiced_script)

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
            timestamps = align_timestamps_with_script(
                raw_timestamps,
                spoken_script,
                scene_timings=existing_manifest.scene_timings,
                audio_path=voice_clean_path,
                logger=logger,
            )
            if not test_mode and voice_clean_path.is_file():
                timestamps = recover_active_audio_subtitle_gaps(
                    timestamps,
                    spoken_script,
                    voice_clean_path,
                    whisper_language,
                    raw_timestamps=raw_timestamps,
                    scene_timings=existing_manifest.scene_timings,
                    test_mode=test_mode,
                    logger=logger,
                )
            save_json_model(timestamps, timestamps_path)
            completed_manifest = _complete_manifest_from_alignment(
                existing_manifest, spoken_script, resolved_channel, timestamps.words
            )
            if completed_manifest is not existing_manifest:
                existing_manifest = completed_manifest
                save_json_model(existing_manifest, manifest_path)

            effective_style_cfg = (
                style_cfg
                if style_cfg is not None
                else resolve_subtitle_style(
                    resolved_channel.visual.subtitle_style,
                    resolved_channel.channel_mode,
                )
            )
            suppress_before_ms = resolve_intro_suppression_ms(
                existing_manifest,
                intro_card_enabled=resolved_channel.visual.intro_card_enabled,
            )
            display_script, subtitle_words = _resolve_subtitle_text(
                run_dir, script_path, spoken_script, timestamps, resolved_channel
            )
            compile_ass_subtitles(
                subtitle_words,
                effective_style_cfg,
                subtitles_path,
                channel_mode=resolved_channel.channel_mode,
                suppress_before_ms=suppress_before_ms,
            )
            compile_srt_captions(
                subtitle_words,
                captions_srt_path,
                channel_mode=resolved_channel.channel_mode,
                suppress_before_ms=suppress_before_ms,
            )
            validate_subtitle_token_coverage(display_script, subtitles_path, raise_on_error=True)
            validate_subtitle_token_coverage(display_script, captions_srt_path, raise_on_error=True)
            if resolved_channel.visual.should_burn_subtitles:
                run_subtitles_qa_gate(
                    subtitles_path,
                    captions_srt_path,
                    audio_path=voice_clean_path,
                    check_audio_gaps=not test_mode,
                    uncaptioned_range_sec=resolve_title_intro_range_sec(existing_manifest),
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

    tts_cfg = resolved_channel.tts
    cast_bible: CastBible | None = None
    if resolved_channel.channel_mode == "confesiones_venganza":
        cast_bible = _load_cast_bible(run_dir)
        narrator_gender = resolve_protagonist_gender(cast_bible)
        tts_cfg = resolve_gendered_tts(tts_cfg, narrator_gender)
        if narrator_gender is None:
            logger.warning(
                "Job %s: la ficha de elenco no indica el género del protagonista; se usa la voz del canal (%s).",
                job_id,
                tts_cfg.effective_voice,
            )
        elif resolve_voice_gender(tts_cfg.effective_voice) not in (None, narrator_gender):
            logger.warning(
                "Job %s: el protagonista es %s pero la voz %s no lo es y el job no define `tts.voices_by_gender`; "
                "usá `audio --job %s --regenerate` para aplicar la configuración actual del canal.",
                job_id,
                narrator_gender,
                tts_cfg.effective_voice,
                job_id,
            )
        else:
            logger.info("Job %s: protagonista %s -> voz %s.", job_id, narrator_gender, tts_cfg.effective_voice)

    provider = tts or _build_tts_provider(
        tts_cfg.provider,
        language=resolved_channel.language,
        pronunciation_overrides=tts_cfg.pronunciation_overrides or None,
        job_dir=run_dir,
        pitch=tts_cfg.pitch,
        narrator=_resolve_kokoro_narrator(tts_cfg),
        voice_fallbacks=build_voice_fallbacks(tts_cfg) or None,
    )
    narrator_voice = tts_cfg.effective_voice
    narrator_speed = tts_cfg.effective_speed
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
        try:
            enforce_script_qa_gate(job_id, qa_report, stage_label="PRE-TTS")
        except RuntimeError as exc:
            if not regenerate_existing:
                raise
            logger.warning("Job %s: se regenera el audio de un guion que hoy no pasaría el QA: %s", job_id, exc)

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
            narrator_voice,
            narrator_speed,
            effective_pacing,
        )
        effective_secondary_voice = (
            resolve_secondary_voice_for_provider(
                resolved_channel.audio.secondary_voice, resolved_channel.tts.provider
            )
            if resolved_channel.audio.dialogue_voice_shift
            else None
        )
        tts_scenes = voiced_script.scenes if resolved_channel.audio.dialogue_voice_shift else spoken_script.scenes
        dialogue_cues: dict[str, DialogueCue] = {}
        if resolved_channel.audio.dialogue_voice_shift and tts_cfg.voices_by_gender:
            tts_scenes, dialogue_cues = assign_dialogue_voices(voiced_script.scenes, cast_bible, tts_cfg)
            for tag, cue in dialogue_cues.items():
                logger.info("Job %s: %s = %s", job_id, tag, cue)
        elif resolved_channel.audio.dialogue_voice_shift:
            logger.info(
                "Job %s: segunda voz=%s para %d réplica(s) etiquetada(s).",
                job_id,
                effective_secondary_voice or "variación de tono",
                sum(len(DIALOGUE_VOICE_TAG_RE.findall(sc.narration_text)) for sc in voiced_script.scenes),
            )
        clips = synthesize_script_scenes(
            tts_scenes,
            provider,
            narrator_voice,
            run_dir / CLIPS_DIRNAME,
            speed=narrator_speed,
            secondary_voice=effective_secondary_voice,
            dialogue_voice_shift=resolved_channel.audio.dialogue_voice_shift,
            enable_update_sfx=(
                resolved_channel.audio.enable_update_sfx and effective_pacing == "audiobook"
            ),
            force=force,
            pacing_profile=effective_pacing,
            sentence_pause_ms_range=resolved_channel.tts.sentence_pause_ms_range,
            paragraph_pause_ms_range=resolved_channel.tts.paragraph_pause_ms_range,
            scene_pause_ms_range=resolved_channel.tts.scene_pause_ms_range,
            emphasis_pause_ms_range=resolved_channel.tts.emphasis_pause_ms_range,
            update_pause_ms_range=resolved_channel.tts.update_pause_ms_range,
            chunk_words_range=resolved_channel.tts.chunk_words_range,
            dialogue_speed_factor=resolved_channel.tts.dialogue_speed_factor,
            punchline_pause_ms_range=resolved_channel.tts.punchline_pause_ms_range,
            dialogue_cues=dialogue_cues,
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

        if resolved_channel.channel_mode == "confesiones_venganza":
            if effective_pacing == "audiobook":
                # Las pausas de frase (250ms) y párrafo (500ms) ya salen exactas de la síntesis segmentada.
                # Acá se corrigen clips en caché generados con el silencio de borde de Edge TTS, con un tope
                # que deja intacta la pausa dramática previa a una Actualización a mitad de escena.
                target_ms = resolve_audiobook_sentence_pause_ms(resolved_channel.tts.sentence_pause_ms_range)
                logger.info(
                    "Job %s: ajustando silencios intra-escena a %d ms en %d clip(s)...",
                    job_id,
                    target_ms,
                    len(clips),
                )
                for clip in clips:
                    tighten_speech_silences_wav(
                        clip.wav_path,
                        max_silence_ms=AUDIOBOOK_UPDATE_PAUSE_MS + 100,
                        target_silence_ms=target_ms,
                        logger=logger,
                    )
            else:
                logger.info(
                    "Job %s: recortando silencios muertos intra-escena > %.2fs en %d clip(s) (pacing=%s)...",
                    job_id,
                    CONFESIONES_MAX_SILENCE_SEC,
                    len(clips),
                    effective_pacing,
                )
                for clip in clips:
                    trim_dead_silences_wav(
                        clip.wav_path,
                        clip.wav_path,
                        max_silence_sec=CONFESIONES_MAX_SILENCE_SEC,
                        logger=logger,
                    )

        # Intro sincronizada con el título (opcional, ej. `confesiones_venganza`)
        clips_dir = run_dir / CLIPS_DIRNAME
        intro_prefix_parts: list[Path] = []
        title_intro_end_ms: int | None = None

        def _tighten_intro(path: Path) -> None:
            if effective_pacing == "audiobook":
                tighten_speech_silences_wav(
                    path,
                    max_silence_ms=AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS,
                    target_silence_ms=resolve_audiobook_sentence_pause_ms(
                        resolved_channel.tts.sentence_pause_ms_range
                    ),
                    logger=logger,
                )

        title_text = spoken_script.title.strip()
        card_sfx = (
            resolved_channel.audio.enable_card_sfx
            and resolved_channel.audio.enable_title_intro
            and resolved_channel.visual.intro_card_enabled
            and bool(title_text)
        )
        if resolved_channel.audio.enable_title_intro and title_text:
            if card_sfx:
                lead_in_wav = clips_dir / "title_intro_lead_in.wav"
                generate_silence_wav(CARD_SFX_LEAD_IN_MS, lead_in_wav, logger=logger)
                intro_prefix_parts.append(lead_in_wav)
            title_wav = clips_dir / "title_intro.wav"
            # El texto leído se guarda junto al clip: si el título cambió, el clip en caché ya no sirve.
            title_txt = title_wav.with_suffix(".txt")
            cached_title = title_txt.read_text(encoding="utf-8") if title_txt.is_file() else None
            if force or cached_title != title_text or not (title_wav.is_file() and title_wav.stat().st_size > 0):
                provider.synthesize(
                    title_text,
                    narrator_voice,
                    title_wav,
                    speed=narrator_speed,
                )
                title_txt.write_text(title_text, encoding="utf-8")
            _tighten_intro(title_wav)
            normalize_wav_peak_ceiling(
                title_wav,
                target_ceiling_dbfs=DEFAULT_SAFE_PEAK_CEILING_DBFS,
                skip_if_consecutive_clipped=True,
                logger=logger,
            )
            title_dur_sec = get_audio_duration_sec(title_wav, logger=logger)
            title_intro_end_ms = max(1, round(title_dur_sec * 1000)) + (CARD_SFX_LEAD_IN_MS if card_sfx else 0)
            intro_prefix_parts.append(title_wav)

            title_pause_wav = clips_dir / "title_intro_pause.wav"
            generate_silence_wav(CONFESIONES_TITLE_PAUSE_MS, title_pause_wav, logger=logger)
            intro_prefix_parts.append(title_pause_wav)

            if resolved_channel.audio.enable_intro_cta:
                cta_text = (resolved_channel.audio.intro_cta_text or DEFAULT_INTRO_CTA_TEXT).strip()
                cta_wav = clips_dir / "title_intro_cta.wav"
                if force or not (cta_wav.is_file() and cta_wav.stat().st_size > 0):
                    provider.synthesize(
                        cta_text,
                        narrator_voice,
                        cta_wav,
                        speed=narrator_speed,
                    )
                _tighten_intro(cta_wav)
                normalize_wav_peak_ceiling(
                    cta_wav,
                    target_ceiling_dbfs=DEFAULT_SAFE_PEAK_CEILING_DBFS,
                    skip_if_consecutive_clipped=True,
                    logger=logger,
                )
                intro_prefix_parts.append(cta_wav)
                cta_pause_wav = clips_dir / "title_intro_cta_pause.wav"
                generate_silence_wav(CONFESIONES_CTA_PAUSE_MS, cta_pause_wav, logger=logger)
                intro_prefix_parts.append(cta_pause_wav)

            logger.info(
                "Job %s: intro de título sintetizada (title_intro_end_ms=%d ms, cta=%s).",
                job_id,
                title_intro_end_ms,
                resolved_channel.audio.enable_intro_cta,
            )

        update_scene_ids: set[int] = set()
        if resolved_channel.audio.enable_update_sfx:
            update_scene_ids = {sc.scene_id for sc in script.scenes if scene_opens_with_update(sc)}

        logger.info("Job %s: concatenando voz limpia en %s...", job_id, voice_clean_path.name)
        scene_timings, _voice_dur = concat_scene_clips(
            clips,
            voice_clean_path,
            prefix_parts=intro_prefix_parts or None,
            update_scene_ids=update_scene_ids or None,
            enable_update_sfx=resolved_channel.audio.enable_update_sfx,
            min_update_pause_ms=(resolved_channel.tts.update_pause_ms_range or (AUDIOBOOK_UPDATE_PAUSE_MS,))[0],
            logger=logger,
        )

        if resolved_channel.audio.music_mode == "none":
            effective_ambient_track, used_music_dir = None, False
            logger.info("Job %s: music_mode='none' activo; se omite cama musical de fondo.", job_id)
        else:
            effective_music_dir = resolved_channel.audio.music_dir
            if effective_music_dir:
                lofi_sub = Path(effective_music_dir) / "lofi_chill"
                if lofi_sub.is_dir() and any(lofi_sub.iterdir()):
                    effective_music_dir = str(lofi_sub)
            effective_ambient_track, used_music_dir = resolve_channel_ambient_track(
                resolved_channel.audio.ambient_track,
                music_dir=effective_music_dir,
                seed=job_id,
            )
            if resolved_channel.audio.music_dir:
                if used_music_dir:
                    logger.info(
                        "Job %s: usando pista Lo-Fi de music_dir (%s): %s",
                        job_id,
                        resolved_channel.audio.music_dir,
                        effective_ambient_track,
                    )
                else:
                    logger.warning(
                        "Job %s: carpeta de música del canal '%s' está vacía; usando fallback ambient_track=%s.",
                        job_id,
                        resolved_channel.audio.music_dir,
                        effective_ambient_track,
                    )

        effective_music_xfade = (
            resolved_channel.audio.music_loop_crossfade_sec
            if (resolved_channel.audio.music_mode == "lofi" or used_music_dir)
            else 0.0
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
        use_lofi_soft_ducking = (
            resolved_channel.audio.music_mode == "lofi"
            or resolved_channel.channel_mode == "confesiones_venganza"
        )
        master_res = master_audio(
            voice_clean_path,
            master_path,
            target_lufs=resolved_channel.audio.target_lufs,
            target_voice_lufs=resolved_channel.audio.target_voice_lufs,
            ambient_track=effective_ambient_track,
            ambient_db=resolved_channel.audio.ambient_db,
            music_gain_db_under_voice=resolved_channel.audio.music_gain_db_under_voice,
            enable_ducking=resolved_channel.audio.enable_ducking,
            ducking_attack_ms=(
                LOFI_DUCKING_ATTACK_MS if use_lofi_soft_ducking else DEFAULT_DUCKING_ATTACK_MS
            ),
            ducking_release_ms=(
                LOFI_DUCKING_RELEASE_MS if use_lofi_soft_ducking else DEFAULT_DUCKING_RELEASE_MS
            ),
            ducking_threshold=(
                LOFI_DUCKING_THRESHOLD if use_lofi_soft_ducking else DEFAULT_DUCKING_THRESHOLD
            ),
            ducking_ratio=(
                LOFI_DUCKING_RATIO if use_lofi_soft_ducking else DEFAULT_DUCKING_RATIO
            ),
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
            music_loop_crossfade_sec=effective_music_xfade,
            match_music_to_voice_lufs=use_lofi_soft_ducking,
            limiter_ceiling=LOFI_LIMITER_CEILING if use_lofi_soft_ducking else DEFAULT_LIMITER_CEILING,
            # Suena mientras la tarjeta se desvanece, en la pausa que sigue al título
            card_sfx_out_ms=title_intro_end_ms if card_sfx else None,
            two_pass=not test_mode,
            logger=logger,
        )

        # La tarjeta se desvanece en la pausa posterior al título: al terminar de irse arranca la Escena 1.
        computed_hook_end_sec = (
            round((title_intro_end_ms + CONFESIONES_TITLE_PAUSE_MS) / 1000.0, 3)
            if title_intro_end_ms is not None
            else None
        )
        manifest = AudioManifest(
            voice_clean_path=str(voice_clean_path),
            master_audio_path=str(master_path),
            duration_sec=master_res.duration_sec,
            lufs_measured=master_res.lufs_measured,
            selected_music_file=(
                Path(effective_ambient_track).name
                if used_music_dir and effective_ambient_track
                else None
            ),
            title_intro_end_ms=title_intro_end_ms,
            hook_end_sec=computed_hook_end_sec,
            # `update_timestamps` (y `hook_end_sec` si no se lee el título) se completan tras alinear la voz (sub-etapa `subtitles`)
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
        timestamps = align_timestamps_with_script(
            raw_timestamps,
            spoken_script,
            scene_timings=scene_timings,
            audio_path=voice_clean_path,
            logger=logger,
        )
        if not test_mode and voice_clean_path.is_file():
            timestamps = recover_active_audio_subtitle_gaps(
                timestamps,
                spoken_script,
                voice_clean_path,
                whisper_language,
                raw_timestamps=raw_timestamps,
                scene_timings=scene_timings,
                test_mode=test_mode,
                logger=logger,
            )
        save_json_model(timestamps, timestamps_path)
        completed_manifest = _complete_manifest_from_alignment(manifest, spoken_script, resolved_channel, timestamps.words)
        if completed_manifest is not manifest:
            manifest = completed_manifest
            save_json_model(manifest, manifest_path)

        logger.info("Job %s: compilando subtítulos ASS en %s y SRT en %s...", job_id, subtitles_path.name, captions_srt_path.name)
        effective_style_cfg = (
            style_cfg
            if style_cfg is not None
            else resolve_subtitle_style(
                resolved_channel.visual.subtitle_style,
                resolved_channel.channel_mode,
            )
        )
        suppress_before_ms = resolve_intro_suppression_ms(
            manifest,
            intro_card_enabled=resolved_channel.visual.intro_card_enabled,
        )

        display_script, subtitle_words = _resolve_subtitle_text(
            run_dir, script_path, spoken_script, timestamps, resolved_channel
        )
        compile_ass_subtitles(
            subtitle_words,
            effective_style_cfg,
            subtitles_path,
            channel_mode=resolved_channel.channel_mode,
            suppress_before_ms=suppress_before_ms,
        )
        compile_srt_captions(
            subtitle_words,
            captions_srt_path,
            channel_mode=resolved_channel.channel_mode,
            suppress_before_ms=suppress_before_ms,
        )

        ass_cov = validate_subtitle_token_coverage(display_script, subtitles_path, raise_on_error=True)
        srt_cov = validate_subtitle_token_coverage(display_script, captions_srt_path, raise_on_error=True)
        if resolved_channel.visual.should_burn_subtitles:
            run_subtitles_qa_gate(
                subtitles_path,
                captions_srt_path,
                audio_path=voice_clean_path,
                check_audio_gaps=not test_mode,
                uncaptioned_range_sec=resolve_title_intro_range_sec(manifest),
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


def regenerate_job_audio(
    job_id: str,
    *,
    channel_id: str | None = None,
    test_mode: bool = False,
    smoke: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    **stage_kwargs: Any,
) -> AudioStageResult:
    """Rehace solo el audio de un job ya narrado con las secciones `tts` y `audio` actuales de su canal.

    `00_job_config.json` congela la configuración al crear el job, así que los cambios del YAML no le llegan. Acá se
    aplican esas dos secciones y, si la etapa termina bien, se guardan en el job para que el video use la misma. El
    proveedor elegido para el job se respeta; los demás ajustes de audio propios del job se reemplazan por los del canal.
    La primera vez, el audio original se copia a `audio_anterior/`; las siguientes no lo pisan.
    """
    logger = get_logger(__name__)
    run_dir = Path(runs_dir) / job_id
    audio_files = (
        VOICE_CLEAN_FILENAME,
        MASTER_AUDIO_FILENAME,
        AUDIO_MANIFEST_FILENAME,
        TIMESTAMPS_FILENAME,
        SUBTITLES_FILENAME,
        CAPTIONS_SRT_FILENAME,
        JOB_CONFIG_FILENAME,
    )
    missing = [name for name in (MASTER_AUDIO_FILENAME, AUDIO_MANIFEST_FILENAME) if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"`--regenerate` es para jobs ya narrados y en `{run_dir}` falta {', '.join(missing)}. "
            "Ejecutá la etapa `audio` sin ese flag."
        )
    script = load_json_model(ScriptDocument, run_dir / SCRIPT_FILENAME)
    job_channel, job_cfg = load_effective_channel_config(
        run_dir, channel_id or script.channel_id, channels_dir=channels_dir
    )
    current, _ = load_channel_config(channel_id or job_channel.channel_id, channels_dir=channels_dir)
    channel_cfg = job_channel.model_copy(
        update={
            "tts": current.tts.model_copy(update={"provider": job_channel.tts.provider}),
            "tts_provider": job_channel.tts_provider,
            "audio": current.audio,
        }
    )

    backup_dir = run_dir / PREVIOUS_AUDIO_DIRNAME
    if not backup_dir.exists():
        partial = backup_dir.with_name(f"{PREVIOUS_AUDIO_DIRNAME}.tmp")
        partial.mkdir(exist_ok=True)
        for name in audio_files:
            if (run_dir / name).is_file():
                shutil.copy2(run_dir / name, partial / name)
        partial.rename(backup_dir)
        logger.info("Job %s: audio anterior guardado en %s.", job_id, backup_dir)

    result = run_audio_stage(
        job_id,
        channel_cfg=channel_cfg,
        test_mode=test_mode,
        smoke=smoke,
        regenerate_existing=True,
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        **stage_kwargs,
    )
    if job_cfg is not None:
        save_json_model(
            job_cfg.model_copy(update={"resolved_channel_config": channel_cfg}), run_dir / JOB_CONFIG_FILENAME
        )
    return result
