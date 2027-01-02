"""Tests de regresión para los 6 bugs detectados en videos renderizados (documental y sleep)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from src.audio_master import (
    AMBIENT_BED_PRESETS,
    build_master_mix_filter,
    build_voice_postprocess_filter,
    resolve_scene_ambient_bed,
    segment_narration_for_pauses,
)
from src.models import (
    BlueprintBlock,
    EnvironmentLock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
)
from src.providers.tts import split_text_for_tts
from src.subtitles import align_timestamps_with_script
from src.tts_text_normalizer import (
    apply_tts_phonetic_lexicon,
    normalize_text_for_tts,
    normalize_tts_abbreviations,
    split_sentences_safe,
)
from src.video_render import (
    SLEEP_MIN_LOOP_RECYCLE_SEC,
    LoopAssetMetadata,
    is_loop_compatible_with_environment,
    plan_sleep_segments,
)
from src.visual_scenes import (
    CHANNEL_VISUAL_REGISTRY,
    SLEEP_VARIANT_COUNT,
    _wrap_text_lines,
    classify_documentary_shot,
    extract_distinct_timeline_entries,
    render_documentary_plate,
    render_sleep_atmosphere_plate,
    validate_visual_template_for_channel,
)


# ---------------------------------------------------------------------------
# Bug 1: Aislamiento estricto de plantillas visuales por `channel_mode`
# ---------------------------------------------------------------------------


def test_channel_visual_registry_strictly_isolates_templates_and_loops() -> None:
    assert "archive_documentary" in CHANNEL_VISUAL_REGISTRY
    assert "sleep_history" in CHANNEL_VISUAL_REGISTRY

    # Documental nunca puede validar composiciones de sleep y viceversa
    validate_visual_template_for_channel("archive_documentary", "archival_landscape")
    validate_visual_template_for_channel("sleep_history", "warm_hearth_lantern")

    with pytest.raises(ValueError, match="archive_documentary"):
        validate_visual_template_for_channel("archive_documentary", "warm_hearth_lantern")
    with pytest.raises(ValueError, match="sleep_history"):
        validate_visual_template_for_channel("sleep_history", "evidence_dossier")

    # Loops exclusivos de sleep (`cozy_rain` / `channel_modes={'sleep_history'}`) bloqueados en documental
    sleep_rain_loop = LoopAssetMetadata(
        path=Path("/tmp/rain.mp4"),
        rel_path="rain.mp4",
        tags={"cozy_rain", "night_rain", "rain"},
        channel_modes={"sleep_history"},
    )
    assert is_loop_compatible_with_environment(sleep_rain_loop, "generic_archive", channel_mode="archive_documentary") is False
    assert is_loop_compatible_with_environment(sleep_rain_loop, "generic_archive", channel_mode="sleep_history") is True

    # Loops documentales bloqueados en sleep
    doc_ocean_loop = LoopAssetMetadata(
        path=Path("/tmp/ocean.mp4"),
        rel_path="ocean.mp4",
        tags={"dark_ocean", "maritime"},
        environments={"open_water"},
        channel_modes={"archive_documentary"},
    )
    assert is_loop_compatible_with_environment(doc_ocean_loop, "open_water", channel_mode="sleep_history") is False
    assert is_loop_compatible_with_environment(doc_ocean_loop, "open_water", channel_mode="archive_documentary") is True


def test_documentary_forest_plate_never_draws_sleep_lantern(tmp_path: Path) -> None:
    # En documental con tema `forest`, `_draw_silhouette_for_theme` no debe dibujar el farol redondeado de sleep
    rounded_calls: list[object] = []
    orig_rounded = ImageDraw.ImageDraw.rounded_rectangle

    def _spy_rounded(self: object, *args: object, **kwargs: object) -> None:
        rounded_calls.append(args)
        orig_rounded(self, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(ImageDraw.ImageDraw, "rounded_rectangle", _spy_rounded):
        out = render_documentary_plate(
            tmp_path / "doc_forest.png",
            shot_type="archival_landscape",
            theme="forest",
            segment_index=0,
            width=640,
            height=360,
        )
    assert out.is_file()
    assert rounded_calls == []


# ---------------------------------------------------------------------------
# Bug 2: Cero headers hardcodeados, cero truncamiento "..." y timeline >= 3 fechas
# ---------------------------------------------------------------------------


def test_documentary_cards_use_json_headers_no_ellipsis_and_require_3_dates_for_timeline(tmp_path: Path) -> None:
    bp_one_date = ScriptBlueprint(
        working_topic="The Lead Masks Case",
        era_and_setting="Niteroi, Brazil, August 1966",
        environment="forest",
        core_angle="Two technicians found on Vintem Hill wearing handmade lead masks.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            exact_location="Morro do Vintem, Niteroi, Brazil",
            entities=[
                FactSheetEntity(name="Manoel Pereira da Cruz", type="person", verified_role_or_detail="Electronics technician"),
            ],
            key_dates=[
                FactSheetDate(date="August 20, 1966", event="Bodies discovered on Vintem Hill"),
            ],
            confirmed_facts=[
                "Investigators recovered two handmade lead masks alongside a notebook with concise instructions and no sign of violence."
            ],
            disputed_or_unknown=["Cause of death remained inconclusive."],
        ),
        visual_anchors=["Vintem Hill", "handmade lead masks"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Discovery on Vintem Hill",
                target_words=150,
                purpose="hook_paradox",
                beats=["Discovery"],
            )
        ],
    )

    assert len(extract_distinct_timeline_entries(bp_one_date, None)) == 1

    # Con < 3 fechas distintas, `classify_documentary_shot` nunca debe elegir `timeline_card`
    for idx in range(15):
        shot = classify_documentary_shot(
            "On August 20, 1966, the chronology and timeline of the case began.",
            segment_index=idx,
            theme="forest",
            distinct_date_count=1,
        )
        assert shot != "timeline_card"

    # Ningún header hardcodeado de clima ni truncamiento con "..." en tarjetas
    drawn_texts: list[str] = []
    orig_draw_text = ImageDraw.ImageDraw.text

    def _capture(self: object, xy: object, text: str, *args: object, **kwargs: object) -> None:
        drawn_texts.append(str(text))
        orig_draw_text(self, xy, text, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(ImageDraw.ImageDraw, "text", _capture):
        for shot_type in ("atmospheric_chart", "evidence_dossier", "archival_ledger", "timeline_card"):
            render_documentary_plate(
                tmp_path / f"case_{shot_type}.png",
                shot_type=shot_type,  # type: ignore[arg-type]
                theme="volcanic_climate",
                segment_index=0,
                width=960,
                height=540,
                blueprint=bp_one_date,
                chapter_title="Discovery on Vintem Hill",
            )

    assert not any("CLIMATE & GEOPHYSICAL LOG" in t for t in drawn_texts)
    assert not any("CHRONOLOGY  ·  KEY DATES" in t for t in drawn_texts)
    assert not any("..." in t for t in drawn_texts)
    assert any("THE LEAD MASKS CASE" in t.upper() for t in drawn_texts)

    # _wrap_text_lines nunca debe truncar con "..."
    long_line = "This is a very long investigative note about forensic evidence recovered from Vintem Hill in August 1966 without any ellipsis truncation."
    wrapped = _wrap_text_lines(long_line, max_chars=30, max_lines=3)
    assert not any("..." in ln for ln in wrapped)
    assert "truncation." in " ".join(wrapped)


# ---------------------------------------------------------------------------
# Bug 3: Sentence splitter seguro para TTS + diccionario fonético
# ---------------------------------------------------------------------------


def test_safe_sentence_splitter_ignores_abbreviations_and_normalizes_homographs() -> None:
    text = (
        "Dr. Aris Thorne met Mr. Silva near St. Helena in the U.S. on August 20, 1966. "
        "Prof. Carter inspected the mask made of lead before they could lead the search."
    )
    sentences = split_sentences_safe(text)
    assert len(sentences) == 2
    assert sentences[0].startswith("Dr. Aris Thorne met Mr. Silva near St. Helena in the U.S.")
    assert sentences[1].startswith("Prof. Carter inspected")

    # split_text_for_tts y segment_narration_for_pauses tampoco parten en Dr. / Mr. / U.S.
    chunks = split_text_for_tts(text, max_chars=120)
    assert len(chunks) == 2
    assert "Dr. Aris" in chunks[0] and "Mr. Silva" in chunks[0]

    segs = segment_narration_for_pauses(text, pacing_profile="archive_documentary")
    assert len(segs) == 2
    assert segs[0][0].startswith("Dr. Aris")

    # Expansión hablada de abreviaturas
    expanded = normalize_tts_abbreviations("Dr. Smith and Mr. Jones visited St. Paul in the U.S.", language="en")
    assert "Doctor Smith" in expanded
    assert "Mister Jones" in expanded
    assert "Saint Paul" in expanded
    assert "the U S" in expanded  # se deletrea para la voz

    # Homógrafo `lead` metal (/lɛd/ -> `led`) vs verbo (`lead` -> sin tocar)
    phonetic = apply_tts_phonetic_lexicon(
        "The masks were made of lead and heavy lead weights, yet they failed to lead investigators anywhere.",
        language="en",
    )
    assert "made of led" in phonetic
    assert "heavy led weights" in phonetic
    assert "to lead investigators" in phonetic

    # Diccionario fonético personalizado
    custom = normalize_text_for_tts(
        "Dr. Vega examined the mask made of lead in Niteroi.",
        language="en",
        phonetic_lexicon={"Niteroi": "Nee-teh-roy"},
    )
    assert "Doctor Vega" in custom
    assert "made of led" in custom
    assert "Nee-teh-roy" in custom


# ---------------------------------------------------------------------------
# Bug 4: Subtítulos alineados forzosamente al guion (no ASR crudo)
# ---------------------------------------------------------------------------


def test_forced_subtitle_alignment_replaces_low_similarity_asr_errors_with_script() -> None:
    script = ScriptDocument(
        job_id="20261222_001",
        channel_id="horror_nosleep_en",
        title="The Lead Masks Case",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="Both masks were made of lead and cut by hand.",
                visual_prompt="Lead masks on desk",
                mood="mysterious",
            )
        ],
    )
    whisper_raw = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word="Both", start_ms=0, end_ms=200, probability=0.98),
            WordTimestamp(word="masks", start_ms=210, end_ms=480, probability=0.95),
            WordTimestamp(word="were", start_ms=490, end_ms=650, probability=0.97),
            WordTimestamp(word="made", start_ms=660, end_ms=890, probability=0.96),
            WordTimestamp(word="of", start_ms=900, end_ms=1020, probability=0.99),
            WordTimestamp(word="light", start_ms=1030, end_ms=1380, probability=0.81),
            WordTimestamp(word="and", start_ms=1390, end_ms=1520, probability=0.98),
            WordTimestamp(word="cut", start_ms=1530, end_ms=1750, probability=0.95),
            WordTimestamp(word="by", start_ms=1760, end_ms=1900, probability=0.99),
            WordTimestamp(word="hand.", start_ms=1910, end_ms=2200, probability=0.97),
        ],
    )

    aligned = align_timestamps_with_script(whisper_raw, script)
    words = [w.word for w in aligned.words]
    assert words == ["Both", "masks", "were", "made", "of", "lead", "and", "cut", "by", "hand."]
    assert "light" not in words
    lead_tok = aligned.words[5]
    assert lead_tok.start_ms == 1030
    assert lead_tok.end_ms == 1380


# ---------------------------------------------------------------------------
# Bug 5: Coherencia climática (lluvia/nublado sin estrellas ni luna), árboles sin stroke y ciclo 4-5 min
# ---------------------------------------------------------------------------


def test_sleep_rain_environment_lock_suppresses_stars_and_moon_and_recycles_after_4_5_min(tmp_path: Path) -> None:
    rain_lock = EnvironmentLock(
        time_of_day="night",
        weather="steady_rain",
        sky_visible=False,
        ambient_sound_profile="rain_on_roof",
    )

    with (
        patch("src.visual_scenes._draw_single_crescent_moon") as mock_moon,
        patch("src.visual_scenes._draw_stars_and_particles") as mock_stars,
        patch("src.visual_scenes._draw_overcast_and_rain_atmosphere") as mock_rain,
    ):
        for idx in range(SLEEP_VARIANT_COUNT):
            out = render_sleep_atmosphere_plate(
                tmp_path / f"sleep_rain_{idx}.png",
                theme="forest",
                scene_index=idx,
                width=640,
                height=360,
                environment_lock=rain_lock,
            )
            assert out.is_file()

        assert mock_moon.call_count == 0
        # Solo la composición interior `warm_hearth_lantern` usa partículas cálidas de brasas, nunca estrellas celestes
        assert mock_stars.call_count <= 1
        assert mock_rain.call_count == SLEEP_VARIANT_COUNT

    # Ciclo mínimo >= 4 minutos (240s–300s) en videos largos
    assert 240.0 <= SLEEP_MIN_LOOP_RECYCLE_SEC <= 300.0
    seg_count, seg_dur, fade_d = plan_sleep_segments(900.0, crossfade_sec=5.0)
    assert SLEEP_VARIANT_COUNT * (seg_dur - fade_d) >= 240.0


def test_sleep_forest_trunk_has_no_white_outline(tmp_path: Path) -> None:
    outline_polygons: list[object] = []
    orig_polygon = ImageDraw.ImageDraw.polygon

    def _spy_polygon(self: object, xy: object, fill: object = None, outline: object = None, *args: object, **kwargs: object) -> None:
        if outline is not None:
            outline_polygons.append(outline)
        orig_polygon(self, xy, fill=fill, outline=outline, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(ImageDraw.ImageDraw, "polygon", _spy_polygon):
        out = render_sleep_atmosphere_plate(
            tmp_path / "sleep_forest.png",
            theme="forest",
            scene_index=0,
            width=640,
            height=360,
        )
    assert out.is_file()
    assert outline_polygons == []


# ---------------------------------------------------------------------------
# Bug 6: Mastering nocturno de audio sleep y filtro pasa-bajos en lluvia
# ---------------------------------------------------------------------------


def test_sleep_audio_mastering_preset_and_muffled_rain_lowpass() -> None:
    sleep_eq = build_voice_postprocess_filter("sleep_warm")
    assert sleep_eq is not None
    assert "equalizer=f=180" in sleep_eq
    assert "equalizer=f=5800" in sleep_eq
    assert "highshelf=f=6500" in sleep_eq
    assert "lowpass=f=6500" in sleep_eq

    # Preset procedural de lluvia amortiguada (<= 2000 Hz, menos metálica)
    assert "lowpass=f=1800" in AMBIENT_BED_PRESETS["rain"]

    # Archivo de ambiente de lluvia en modo sleep también recibe lowpass suave
    mix_filter = build_master_mix_filter(
        voice_duration=30.0,
        music_gain_db=-28.0,
        fade_sec=2.0,
        enable_ducking=False,
        has_music=True,
        has_ambient_bed_file=True,
        ambient_bed_db=-28.0,
        soften_ambient_bed=True,
    )
    assert "lowpass=f=1800" in mix_filter

    # `resolve_scene_ambient_bed` prioriza `environment_lock` (weather / ambient_sound_profile)
    assert (
        resolve_scene_ambient_bed(
            "auto",
            environment="forest",
            channel_mode="sleep_history",
            weather_hint="steady_rain",
            ambient_sound_profile="rain_on_leaves",
        )
        == "rain"
    )
