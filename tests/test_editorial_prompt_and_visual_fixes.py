"""Tests de regresión para reglas editoriales de prompts, guardias de guion, limpieza TTS y visuales documentales."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch

from PIL import ImageDraw

from src.models import (
    BlueprintBlock,
    EnvironmentLock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    ScriptBlueprint,
)
from src.script_guards import (
    detect_generic_documentary_opening,
    detect_sleep_environment_contradictions,
    detect_sleep_past_tense_shift,
    detect_sleep_sensory_adjective_overuse,
)
from src.tts_text_normalizer import (
    clean_stuttered_word_repetitions,
    normalize_text_for_tts,
    sanitize_text_for_tts,
)
from src.visual_scenes import (
    classify_documentary_shot,
    extract_documentary_overlay,
    has_real_numeric_data,
    render_documentary_plate,
)

stage_script = importlib.import_module("src.stages.01_script")
detect_banned_cliches = stage_script.detect_banned_cliches
run_deterministic_qa = stage_script.run_deterministic_qa

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def test_sleep_prompts_enforce_present_tense_transitions_coherence_and_cliche_blacklist() -> None:
    outline = (PROMPTS_DIR / "01a_outline_sleep.md").read_text(encoding="utf-8")
    writer = (PROMPTS_DIR / "01b_block_writer_sleep.md").read_text(encoding="utf-8")
    qa = (PROMPTS_DIR / "01c_script_qa_sleep.md").read_text(encoding="utf-8")
    preflight = (PROMPTS_DIR / "01f_script_preflight_qa.md").read_text(encoding="utf-8")

    for text in (outline, writer, qa):
        assert "SEGUNDA PERSONA PRESENTE" in text
        assert "2 o 3 oraciones de transición física" in text
        assert "pájaros diurnos" in text
        for cliche in ("soothing", "comforting", "gentle", "lullaby for the mind", "balm to the soul"):
            assert cliche in text

    assert "PRESENT tense" in preflight
    assert "lullaby for the mind" in preflight
    assert "balm to the soul" in preflight


def test_archive_prompts_enforce_direct_hook_fact_sheet_dates_anti_recycling_and_tts_cleanliness() -> None:
    fact_sheet = (PROMPTS_DIR / "01_fact_sheet_archive.md").read_text(encoding="utf-8")
    outline = (PROMPTS_DIR / "01a_outline_archive.md").read_text(encoding="utf-8")
    writer = (PROMPTS_DIR / "01b_block_writer_archive.md").read_text(encoding="utf-8")
    qa = (PROMPTS_DIR / "01c_script_qa_archive.md").read_text(encoding="utf-8")
    preflight = (PROMPTS_DIR / "01f_script_preflight_qa.md").read_text(encoding="utf-8")

    assert "ARCHIVE LOG" in fact_sheet and "EVIDENCE FILE" in fact_sheet
    assert "cifras verificadas" in fact_sheet

    for text in (outline, writer, qa):
        assert "In the heart of X" in text
        assert "network of tunnels" in text
        assert "intricate patterns" in text
        assert "ARCHIVE LOG" in text and "EVIDENCE FILE" in text

    # Hook *in media res*: outline y writer fijan la misma ventana de apertura
    for text in (outline, writer):
        assert "25 a 40 segundos" in text
    for text in (writer, qa):
        assert "primeros 10 segundos" in text

    assert "The record... The records" in writer
    assert "The record... The records" in qa
    assert "The record... The records" in preflight
    assert "curvas genéricas sin ejes" in outline


def test_sleep_guards_detect_past_tense_diurnal_birdsong_and_new_cliches() -> None:
    past_text = "You stepped across the threshold and you noticed the warm cedar beams."
    assert detect_sleep_past_tense_shift(past_text) == ["You stepped", "you noticed"]

    present_text = "You step across the threshold and you notice the warm cedar beams."
    assert detect_sleep_past_tense_shift(present_text) == []

    winter_birds = "Outside the frosted window, chirping birds greet the snowy midnight."
    env_hits = detect_sleep_environment_contradictions(
        winter_birds,
        sky_visible=False,
        weather="snow",
        time_of_day="night",
    )
    assert env_hits == ["chirping birds"]

    cliche_text = "The quiet hearth becomes a lullaby for the mind and a balm to the soul."
    found_cliches = [c.lower() for c in detect_banned_cliches(cliche_text)]
    assert "lullaby for the mind" in found_cliches
    assert "balm to the soul" in found_cliches

    overuse = "A soothing breeze brushes the window. Two steps later a soothing kettle hums softly."
    assert any(adj == "soothing" for adj, _ in detect_sleep_sensory_adjective_overuse(overuse))


def test_archive_generic_opening_guard_and_deterministic_qa() -> None:
    generic = "In the heart of Paris, beneath the bustling streets, lies a dark subterranean maze."
    hits = detect_generic_documentary_opening(generic)
    assert len(hits) >= 2

    direct_hook = "In 1780, a basement wall collapsed under the weight of rotting graves in central Paris."
    assert detect_generic_documentary_opening(direct_hook) == []

    blk = GeneratedBlockRecord(
        block_index=1,
        title="The Collapse of 1780",
        purpose="hook_paradox",
        narration_text=generic,
        updated_rolling_summary="Opening.",
        updated_active_props_and_setting="Paris, 1780.",
    )
    issues = run_deterministic_qa([blk], channel_mode="archive_documentary")
    assert any(i.type == "tone_mismatch" and "heart of" in i.quote.lower() for i in issues)

    sleep_blk = GeneratedBlockRecord(
        block_index=1,
        title="Entering the Cabin",
        purpose="setting_scene",
        narration_text="You stepped onto the porch as chirping birds filled the snowy winter night.",
        updated_rolling_summary="Porch.",
        updated_active_props_and_setting="Cabin porch, winter night.",
    )
    env_lock = EnvironmentLock(
        time_of_day="night",
        weather="snow",
        sky_visible=False,
        ambient_sound_profile="quiet_snowfall",
    )
    sleep_issues = run_deterministic_qa(
        [sleep_blk],
        channel_mode="sleep_history",
        environment_lock=env_lock,
    )
    assert any("You stepped" in i.quote for i in sleep_issues)
    assert any("chirping birds" in i.quote.lower() for i in sleep_issues)


def test_tts_normalizer_cleans_stuttered_and_cutoff_word_repetitions() -> None:
    assert clean_stuttered_word_repetitions("The catacomb... The catacombs stretch below Paris.") == (
        "The catacombs stretch below Paris."
    )
    assert clean_stuttered_word_repetitions("Workers sealed the tunnel—the tunnels in 1786.") == (
        "Workers sealed the tunnels in 1786."
    )
    assert clean_stuttered_word_repetitions("catacomb... catacombs remained closed.") == (
        "catacombs remained closed."
    )
    assert clean_stuttered_word_repetitions("Inside the the chamber lay stacked femurs.") == (
        "Inside the chamber lay stacked femurs."
    )
    assert sanitize_text_for_tts("The catacomb... The catacombs held six million remains.") == (
        "The catacombs held six million remains."
    )
    assert "catacomb..." not in normalize_text_for_tts("The catacomb... The catacombs opened in 1786.", language="en")


def test_documentary_charts_require_real_numeric_data_and_draw_labeled_axes(tmp_path: Path) -> None:
    qualitative_text = (
        "Inspectors walked through damp limestone corridors examining carved inscriptions "
        "and stacked ossuary walls beneath the former quarry."
    )
    assert has_real_numeric_data(qualitative_text) is False

    for idx in range(12):
        shot = classify_documentary_shot(
            qualitative_text,
            segment_index=idx,
            theme="volcanic_climate",
            distinct_date_count=3,
        )
        assert shot != "atmospheric_chart"

    quantitative_text = (
        "Between 1786 and 1814, workers transferred 6 million skeletons into 20 meters deep quarries "
        "spanning 300 kilometers of limestone passages."
    )
    assert has_real_numeric_data(quantitative_text) is True

    card = HistoricalCard(
        exact_period="1786",
        thumbnail_date_label="1786",
        specific_location="Paris, France",
        verifiable_facts=[
            "Over 6 million skeletons were relocated into the former quarries.",
            "The limestone galleries sit roughly 20 meters below street level.",
        ],
        period_material_vocabulary=["limestone", "oil lamp", "iron gate"],
        key_dates=[
            FactSheetDate(date="1780", event="Holy Innocents cemetery wall collapses"),
            FactSheetDate(date="1786", event="First nocturnal bone transfers begin"),
            FactSheetDate(date="1809", event="Catacombs open to public inspection"),
        ],
    )
    bp = ScriptBlueprint(
        working_topic="The Paris Catacombs",
        era_and_setting="1786, Paris, France",
        core_angle="How collapsing cemeteries created a subterranean ossuary.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            exact_location="Paris, France",
            entities=[
                FactSheetEntity(name="Paris Catacombs", type="place", verified_role_or_detail="Municipal ossuary"),
                FactSheetEntity(name="Charles-Axel Guillaumot", type="person", verified_role_or_detail="Chief quarry inspector"),
            ],
            key_dates=card.key_dates,
            confirmed_facts=card.verifiable_facts,
        ),
        visual_anchors=["Limestone quarry map of Paris"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Collapse of 1780",
                target_words=300,
                purpose="hook_paradox",
                beats=["Wall collapse at Holy Innocents"],
            )
        ],
    )

    # ARCHIVE LOG overlay must enforce Fact Sheet dates and never emit a contradictory stray year
    contradictory_ov = extract_documentary_overlay(
        "Some later legends claimed the site opened in 1922 without official permits.",
        historical_card=card,
        blueprint=bp,
    )
    assert contradictory_ov is None

    verified_ov = extract_documentary_overlay(
        "In April 1786, consecrated carts began moving remains by lantern light.",
        historical_card=card,
        blueprint=bp,
    )
    assert verified_ov is not None
    assert "1786" in verified_ov.primary_text

    # When atmospheric_chart IS rendered with real numeric data, it must draw labeled axis units/ticks
    drawn_texts: list[str] = []
    orig_draw_text = ImageDraw.ImageDraw.text

    def _capture(self: object, xy: object, text: str, *args: object, **kwargs: object) -> None:
        drawn_texts.append(str(text))
        orig_draw_text(self, xy, text, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(ImageDraw.ImageDraw, "text", _capture):
        render_documentary_plate(
            tmp_path / "catacombs_chart.png",
            shot_type="atmospheric_chart",
            theme="volcanic_climate",
            segment_index=0,
            width=960,
            height=540,
            historical_card=card,
            blueprint=bp,
            scene_text=quantitative_text,
            chapter_title="Quarry Measurements",
        )

    assert any("6 million" in t.lower() or "20 meters" in t.lower() for t in drawn_texts)
    assert any(t in {"COUNT", "METERS", "KILOMETERS"} for t in drawn_texts)
