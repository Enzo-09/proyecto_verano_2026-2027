"""Tests de localización i18n, fechas/entidades en español, WPM, TTS, subtítulos y metadatos ES."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.fact_pack import _extract_date_from_sentence
from src.i18n import (
    estimate_effective_wpm,
    format_localized_date,
    load_locale,
    normalize_bcp47_language,
    normalize_language_code,
    t,
)
from src.metadata_gen import (
    _ensure_sleep_history_suffix,
    build_description_with_chapters,
    compute_chapters,
)
from src.models import (
    AudioManifest,
    Chapter,
    MetadataDocument,
    Scene,
    SceneTiming,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    TimestampsDocument,
    VisualConfig,
    WordTimestamp,
)
from src.providers.tts import (
    EDGE_TO_KOKORO_FALLBACK_MAP,
    KOKORO_VOICE_PRESETS,
    get_curated_tts_voices,
)
from src.script_guards import (
    detect_truncated_block_ending,
    detect_unbalanced_spanish_punctuation,
    extract_chronological_years,
)
from src.subtitles import (
    DOCUMENTARY_SUBTITLE_STYLE,
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    validate_subtitle_token_coverage,
)
from src.tts_text_normalizer import normalize_text_for_tts
from src.utils import load_channel_config
from src.visual_scenes import (
    build_evidence_card_data,
    extract_documentary_overlay,
    render_evidence_card_html,
    resolve_scene_date_truth,
    sanitize_archival_date,
)
from src.youtube_uploader import build_upload_payload

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
stage_script = importlib.import_module("src.stages.01_script")


def test_i18n_locale_dictionaries_and_language_variants() -> None:
    en_loc = load_locale("en")
    es_loc = load_locale("es")
    assert set(en_loc["labels"].keys()) == set(es_loc["labels"].keys())

    for variant in ("es", "es-419", "es-AR", "es_MX"):
        assert normalize_language_code(variant) == "es"
        assert t("labels.archive_log", variant) == "REGISTRO DE ARCHIVO"
        assert t("labels.evidence_file_prefix", variant) == "EXPEDIENTE #"
        assert t("labels.key_evidence", variant) == "EVIDENCIA CLAVE"
        assert t("labels.date", variant) == "FECHA"
        assert t("labels.location", variant) == "UBICACIÓN"
        assert t("labels.period", variant) == "PERÍODO"
        assert t("labels.subject", variant) == "SUJETO"
        assert t("labels.subjects", variant) == "SUJETOS"
        assert t("labels.status", variant) == "ESTADO"
        assert t("labels.record", variant) == "REGISTRO"
        assert t("labels.unresolved", variant) == "SIN RESOLVER"
        assert t("labels.open_dossier", variant) == "EXPEDIENTE ABIERTO"

    assert format_localized_date(1948, 12, 1, language="es-AR") == "1 de diciembre de 1948"
    assert format_localized_date(1948, 12, 10, language="es-419", uppercase=True) == "10 DE DICIEMBRE DE 1948"
    assert format_localized_date(1948, 12, 1, language="en") == "December 1, 1948"


def test_evidence_card_and_hud_localize_completely_to_spanish() -> None:
    sb = StoryBible(
        canonical_subject="El Hombre de Somerton",
        canonical_location="Playa de Somerton Park, Adelaida",
        canonical_timeframe="1948-1978",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1948-12-01", event="Hallazgo en la playa."),
            StoryBibleTimelineEntry(date="1948-12-10", event="Embalsamamiento en Adelaida."),
            StoryBibleTimelineEntry(date="1949-01-14", event="Investigación oficial."),
        ],
        canonical_entities=["Hombre de Somerton", "Adelaida"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="El Hallazgo en la Playa",
                narrative_focus="1 de diciembre de 1948",
                primary_milestone_date="1948-12-01",
                primary_milestone="Hallazgo en Somerton Park.",
            ),
        ],
    )
    scene = Scene(
        scene_id=1,
        chapter_title="El Hallazgo en la Playa",
        narration_text=(
            "El 1 de diciembre de 1948 apareció un hombre sin identificar en la playa con marcas 1171/7."
        ),
        visual_prompt="Playa de Somerton Park",
        mood="mysterious",
        evidence_bullets=[
            "Un hombre sin identificar apareció en Somerton Park el 1 de diciembre de 1948.",
        ],
    )

    card = build_evidence_card_data(file_number=1, scene=scene, story_bible=sb, language="es-419")
    html_out = render_evidence_card_html(card, language="es-419")

    assert '<html lang="es">' in html_out
    assert "EXPEDIENTE #01" in html_out
    assert "EVIDENCIA CLAVE" in html_out
    assert "FECHA" in html_out
    assert "UBICACIÓN" in html_out
    assert "SUJETOS" in html_out
    assert "ESTADO" in html_out
    assert "1 DE DICIEMBRE DE 1948" in html_out
    for forbidden in ("EVIDENCE FILE", "KEY EVIDENCE", "ARCHIVE LOG", "OPEN DOSSIER", "UNRESOLVED", "DECEMBER"):
        assert forbidden not in html_out

    hud = extract_documentary_overlay(
        scene.narration_text,
        scene=scene,
        story_bible=sb,
        chapter_title=scene.chapter_title,
        chapter_changed=True,
        language="es-AR",
    )
    assert hud is not None
    assert "REGISTRO DE ARCHIVO" in hud.secondary_text
    assert "ARCHIVE LOG" not in hud.secondary_text


def test_spanish_date_parser_ranges_and_false_year_exclusions() -> None:
    assert _extract_date_from_sentence("El 1 de diciembre de 1948 hallaron el cuerpo.") == "1948-12-01"
    assert _extract_date_from_sentence("El 10 de diciembre de 1948 se completó la autopsia.") == "1948-12-10"
    assert sanitize_archival_date("December 1, 1948", language="es") == "1 DE DICIEMBRE DE 1948"
    assert sanitize_archival_date("1948-12-10", language="es-419") == "10 DE DICIEMBRE DE 1948"

    yr_rng, lbl_rng = resolve_scene_date_truth(
        scene_text="Las pesquisas realizadas entre 1948 y 1950 analizaron la maleta.",
        language="es",
    )
    assert yr_rng == "1948–1950"
    assert lbl_rng == "1948–1950"

    # Códigos con barra, etiquetas y referencias bibliográficas nunca se extraen como años
    noisy_es = (
        "El 1 de diciembre de 1948 registraron las marcas 1171/7 y 4393/7, la habitación 1902, "
        "la traducción de 1859 y un ejemplar con sello fechado en 1941, nacido en 1905."
    )
    years = extract_chronological_years(noisy_es, exclude_contextual_mentions=True)
    assert years == [1948]


def test_spanish_wpm_heuristic_differs_from_english_and_scales_targets() -> None:
    relatos, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")
    confesiones, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    misterio, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")

    wpm_en = estimate_effective_wpm("en", tts_speed=1.0, channel_mode="archive_documentary")
    wpm_relatos = estimate_effective_wpm(
        relatos.language, tts_speed=relatos.tts.speed, channel_mode=relatos.channel_mode, voice=relatos.tts.voice
    )
    wpm_confesiones = estimate_effective_wpm(
        confesiones.language, tts_speed=confesiones.tts.speed, channel_mode=confesiones.channel_mode, voice=confesiones.tts.voice
    )
    wpm_misterio = estimate_effective_wpm(
        misterio.language, tts_speed=misterio.tts.speed, channel_mode=misterio.channel_mode, voice=misterio.tts.voice
    )

    assert wpm_en == 150.0
    assert wpm_relatos < wpm_misterio < wpm_confesiones < wpm_en
    # Test-mode target words para español se escalan al WPM real (menores que el EN fijo de 105)
    tw_es, _, _ = stage_script._compute_original_targets(relatos, test_mode=True)
    assert 70 <= tw_es < 105


def test_spanish_channels_subtitles_enabled_distinct_voices_and_kokoro_presets() -> None:
    relatos, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")
    confesiones, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    misterio, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")

    # Confesiones comparte `es-MX-JorgeNeural` con Relatos Nocturnos; los separan el ritmo y el tono
    assert relatos.tts.voice == confesiones.tts.voice == "es-MX-JorgeNeural"
    assert relatos.tts.speed < confesiones.tts.speed
    assert relatos.tts.pitch != confesiones.tts.pitch
    assert misterio.tts.voice != relatos.tts.voice
    # `subtitles_enabled` controla burn-in desde el YAML sin tocar código
    assert relatos.visual.subtitles_enabled is False
    assert relatos.visual.should_burn_subtitles is False
    assert confesiones.visual.subtitles_enabled is True
    assert confesiones.visual.should_burn_subtitles is True
    assert misterio.visual.subtitles_enabled is True
    assert misterio.visual.should_burn_subtitles is True

    # Precedencia de `subtitles_enabled` en VisualConfig
    vc_off = VisualConfig(mode="atmosphere", resolution="1920x1080", subtitles_enabled=False, burn_subtitles=True)
    assert vc_off.should_burn_subtitles is False
    vc_on = VisualConfig(mode="atmosphere", resolution="1920x1080", subtitles_enabled=True, burn_subtitles=False)
    assert vc_on.should_burn_subtitles is True

    # Kokoro presets y catálogo ES
    assert "es_nocturno_grave" in KOKORO_VOICE_PRESETS
    assert EDGE_TO_KOKORO_FALLBACK_MAP["es-mx-jorgeneural"][0] == "es_nocturno_grave"
    kokoro_es_ids = {v["id"] for v in get_curated_tts_voices(provider="kokoro", language="es")}
    assert {"es_nocturno_grave", "em_santa", "em_alex", "ef_dora"}.issubset(kokoro_es_ids)


def test_spanish_subtitles_utf8_emdash_and_inverted_punctuation(tmp_path: Path) -> None:
    text = (
        "¿Qué ocurrió el 1 de diciembre de 1948 en Ñuñoa? "
        "¡Nadie encontró explicación alguna —aunque revisaron cada archivo!"
    )
    script = ScriptDocument(
        job_id="es_utf8_sub",
        channel_id="misterio_es",
        title="Expediente Ñuñoa",
        language="es-419",
        target_duration_sec=12,
        scenes=[Scene(scene_id=1, narration_text=text, visual_prompt="Archivo", mood="mysterious")],
    )
    words = text.split()
    ts_words = [
        WordTimestamp(word=w, start_ms=i * 350, end_ms=(i + 1) * 350, probability=0.98)
        for i, w in enumerate(words)
    ]
    aligned = align_timestamps_with_script(TimestampsDocument(language="es-419", words=ts_words), script)
    ass_path = compile_ass_subtitles(aligned, DOCUMENTARY_SUBTITLE_STYLE, tmp_path / "es.ass")
    srt_path = compile_srt_captions(aligned, tmp_path / "es.srt")

    for sub in (ass_path, srt_path):
        raw = sub.read_text(encoding="utf-8")
        assert "¿Qué" in raw
        assert "¡Nadie" in raw
        assert "Ñuñoa?" in raw
        cov = validate_subtitle_token_coverage(script, sub, raise_on_error=True)
        assert cov.ok and cov.missing_ratio == 0.0


def test_spanish_tts_normalizer_and_closing_validation() -> None:
    tts_out = normalize_text_for_tts(
        "El Dr. Pérez recorrió 15 km hasta la Av. Central (bloque 2 (piso 3)) —nro. 40— sin pausa.",
        language="es",
    )
    assert "Doctor Pérez" in tts_out
    assert "15 kilómetros" in tts_out
    assert "Avenida Central" in tts_out
    assert "número 40" in tts_out
    assert "((" not in tts_out

    assert detect_unbalanced_spanish_punctuation("¿Dónde estaba la maleta?") is None
    assert detect_unbalanced_spanish_punctuation("Dónde estaba la maleta?") is not None
    assert detect_truncated_block_ending("¿Dónde estaba la maleta?", language="es") is None
    assert detect_truncated_block_ending("Dónde estaba la maleta?", language="es") is not None


def test_spanish_prompt_resolution_and_youtube_metadata_language() -> None:
    assert (
        stage_script._resolve_mode_prompt(
            PROMPTS_DIR, stage_script.PROMPT_OUTLINE, "archive_documentary", language="es-AR"
        )
        == "es/01a_outline_archive.md"
    )
    assert (
        stage_script._resolve_mode_prompt(
            PROMPTS_DIR, stage_script.PROMPT_BLOCK_WRITER, "sleep_history", language="es-419"
        )
        == "es/01b_block_writer_sleep.md"
    )
    assert (
        stage_script._resolve_mode_prompt(
            PROMPTS_DIR, stage_script.PROMPT_OUTLINE, "archive_documentary", language="en"
        )
        == "01a_outline_archive.md"
    )

    assert _ensure_sleep_history_suffix("Noche en Florencia", language="es") == "Noche en Florencia | Historia para Dormir"
    assert _ensure_sleep_history_suffix("Night in Florence", language="en") == "Night in Florence | Sleep History"

    desc = build_description_with_chapters("Resumen del caso.", [Chapter(start_sec=0, title="Inicio")], language="es-AR")
    assert "Capítulos:\n00:00 Inicio" in desc

    meta = MetadataDocument(
        title_options=["T1", "T2", "T3", "T4", "T5"],
        selected_title_index=0,
        description=desc,
        chapters=[Chapter(start_sec=0, title="Inicio")],
        tags=["misterio"],
        thumbnail_path="thumb.png",
    )
    payload = build_upload_payload(meta, language="es")
    assert payload["snippet"]["defaultLanguage"] == "es"
    assert payload["snippet"]["defaultAudioLanguage"] == "es"
    assert normalize_bcp47_language("es_ar") == "es-AR"
