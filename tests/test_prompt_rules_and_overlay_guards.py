"""Tests de regresión para guardias de overlays visuales, prosa documental y reglas de sleep stories."""

from __future__ import annotations

import importlib

from src.models import (
    FactSheet,
    FactSheetEntity,
    GeneratedBlockRecord,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.script_guards import (
    detect_documentary_prop_list_dump,
    detect_repeated_stock_phrase_overuse,
    detect_script_meta_commentary,
    detect_sleep_cliche_ai_names,
    detect_sleep_the_noun_opener_monotony,
)
from src.visual_scenes import (
    build_evidence_card_data,
    extract_distinct_timeline_entries,
    extract_documentary_overlay,
    extract_map_place_labels,
    sanitize_card_subject,
    validate_map_route_waypoints,
)

stage_script = importlib.import_module("src.stages.01_script")


def test_sanitize_card_subject_caps_at_six_words_and_strips_youtube_subtitles_and_tags() -> None:
    assert sanitize_card_subject("The Roanoke Colony: Unexplained Disappearance in 1587 | Documentary") == "THE ROANOKE COLONY"
    assert sanitize_card_subject("Roanoke Colony, 1587, Lost Settlers, North Carolina") == "ROANOKE COLONY"
    assert sanitize_card_subject("The Mysterious Lost Settlement of Roanoke Island in North Carolina") == "THE MYSTERIOUS LOST SETTLEMENT OF ROANOKE"
    assert len(sanitize_card_subject("One Two Three Four Five Six Seven Eight").split()) <= 6


def test_build_evidence_card_data_sanitizes_subject_and_accepts_up_to_14_word_bullets() -> None:
    sb = StoryBible(
        canonical_subject="The Lost Colony of Roanoke: Mystery, Settlers, 1587",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1587-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1587", event="John White leads 115 settlers onto Roanoke Island."),
            StoryBibleTimelineEntry(date="1590", event="Rescue expedition discovers CROATOAN carved into a timber palisade post."),
        ],
        canonical_entities=["Roanoke Island", "John White"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival at Roanoke",
                narrative_focus="Landing in 1587",
                primary_milestone_date="1587",
                primary_milestone="John White leads 115 settlers onto Roanoke Island.",
            )
        ],
    )
    card = build_evidence_card_data(
        file_number=1,
        scene_text="John White arrived on Roanoke Island in 1587 with 115 English colonists.",
        chapter_title="Arrival at Roanoke",
        evidence_bullets=[
            "Governor John White sailed back to England for emergency supplies in August 1587.",
            "Searchers later discovered the single word CROATOAN carved cleanly into a wooden post.",
        ],
        story_bible=sb,
    )
    assert card.subject_header == "THE LOST COLONY OF ROANOKE"
    assert len(card.subject_header.split()) <= 6
    assert 2 <= len(card.key_evidence) <= 3
    assert "Governor John White sailed back to England for emergency supplies in August 1587." in card.key_evidence
    assert "Searchers later discovered the single word CROATOAN carved cleanly into a wooden post." in card.key_evidence


def test_map_route_forbids_administrative_parent_child_waypoints_and_allows_real_travel() -> None:
    # Caso prohibido: solo Roanoke Island, North Carolina y The Roanoke Colony (sin viaje real a otro lugar)
    sb_single = StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1587-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1587", event="Settlers land on Roanoke Island."),
        ],
        canonical_entities=["Roanoke Island", "North Carolina", "The Roanoke Colony", "John White"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Empty Palisade",
                narrative_focus="Inspection of Roanoke Island.",
                primary_milestone_date="1590",
                primary_milestone="Settlers land on Roanoke Island.",
            )
        ],
    )
    fs_single = FactSheet(
        canonical_subject="The Roanoke Colony",
        real_location="Roanoke Island, North Carolina",
        entities=[
            FactSheetEntity(name="Roanoke Island", type="place", verified_role_or_detail="Colony island"),
            FactSheetEntity(name="North Carolina", type="place", verified_role_or_detail="Parent state"),
            FactSheetEntity(name="The Roanoke Colony", type="place", verified_role_or_detail="Settlement"),
        ],
    )
    assert (
        extract_map_place_labels(
            "Searchers inspected the dismantled houses of The Roanoke Colony on Roanoke Island in North Carolina.",
            story_bible=sb_single,
            fact_sheet=fs_single,
        )
        == []
    )
    # También colisionan directamente Roanoke Island vs The Roanoke Colony
    assert validate_map_route_waypoints(["ROANOKE ISLAND", "THE ROANOKE COLONY"]) == []

    # Caso válido: viaje físico real entre Plymouth, England -> Roanoke Island, North Carolina
    fs_voyage = FactSheet(
        canonical_subject="The Roanoke Colony",
        real_location="Roanoke Island, North Carolina",
        entities=[
            FactSheetEntity(name="Plymouth, England", type="place", verified_role_or_detail="Departure port"),
            FactSheetEntity(name="Roanoke Island, North Carolina", type="place", verified_role_or_detail="Destination"),
            FactSheetEntity(name="North Carolina", type="place", verified_role_or_detail="Parent state"),
        ],
    )
    labels = extract_map_place_labels(
        "The expedition sailed from Plymouth, England across the Atlantic to Roanoke Island.",
        story_bible=sb_single,
        fact_sheet=fs_voyage,
    )
    assert labels == ["PLYMOUTH", "ROANOKE ISLAND"]
    assert "NORTH CAROLINA" not in labels
    assert "ENGLAND" not in labels


def test_archive_log_overlay_uses_current_chapter_date_not_scene_1_date() -> None:
    sb = StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1584-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1584", event="First scouting voyage reaches the barrier islands."),
            StoryBibleTimelineEntry(date="1587", event="John White leads 115 settlers to Roanoke Island."),
            StoryBibleTimelineEntry(date="1590", event="John White returns to an empty palisade."),
        ],
        canonical_entities=["Roanoke Island", "John White"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="First Scouting Voyage",
                narrative_focus="1584 reconnaissance",
                primary_milestone_date="1584",
                primary_milestone="First scouting voyage reaches the barrier islands.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="The Empty Palisade",
                narrative_focus="1590 return",
                primary_milestone_date="1590",
                primary_milestone="John White returns to an empty palisade.",
            ),
        ],
    )
    overlay = extract_documentary_overlay(
        "Searchers stepped past the silent timber fence looking for any trace of the families.",
        story_bible=sb,
        chapter_title="The Empty Palisade",
        chapter_changed=True,
        segment_index=4,
    )
    assert overlay is not None
    assert "1590" in overlay.secondary_text
    assert "1584" not in overlay.secondary_text


def test_timeline_captions_are_capped_to_12_words_without_duplicates() -> None:
    sb = StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1584-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(
                date="1587",
                event=(
                    "Governor John White leads 115 English colonists across the Atlantic Ocean "
                    "to establish a permanent settlement on Roanoke Island despite dwindling summer provisions."
                ),
            ),
            StoryBibleTimelineEntry(date="1590", event="White returns to an abandoned fort."),
        ],
        canonical_entities=["Roanoke Island", "John White"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival",
                narrative_focus="1587 landing",
                primary_milestone_date="1587",
                primary_milestone="Arrival",
            )
        ],
    )
    entries = extract_distinct_timeline_entries(story_bible=sb)
    assert len(entries) == 2
    for _, caption in entries:
        assert len(caption.split()) <= 12
        assert not caption.endswith("...")


def test_documentary_guards_catch_prop_dumps_new_cliches_and_repeated_unexplained_disappearance() -> None:
    prop_sentence = "The settlers built wooden planks and iron tools and wore European clothing near the shore."
    assert detect_documentary_prop_list_dump(prop_sentence) == [prop_sentence]
    assert detect_documentary_prop_list_dump("Carpenters cut pine timber to reinforce the palisade before winter.") == []

    b1 = GeneratedBlockRecord(
        block_index=1,
        title="The Carving",
        purpose="hook_paradox",
        narration_text=(
            "Searchers found only a carved post after the unexplained disappearance of the settlement. "
            "It became a riddle wrapped in a mystery and a haunting reminder fraught with danger."
        ),
        updated_rolling_summary="Opening.",
        updated_active_props_and_setting="Roanoke, 1590",
    )
    b2 = GeneratedBlockRecord(
        block_index=2,
        title="The Aftermath",
        purpose="turning_point",
        narration_text=(
            "The unexplained disappearance continues to intrigue scholars and enthusiasts alike. "
            "The fort stood as a testament to their resolve. "
            "They built wooden planks and iron tools and wore European clothing."
        ),
        updated_rolling_summary="Aftermath.",
        updated_active_props_and_setting="Roanoke, 1590",
    )

    assert detect_repeated_stock_phrase_overuse([b1.narration_text, b2.narration_text]) == [
        (2, "unexplained disappearance")
    ]

    issues = stage_script.run_deterministic_qa([b1, b2], channel_mode="archive_documentary")
    quotes_lower = [iss.quote.lower() for iss in issues]
    assert any("riddle wrapped in a mystery" in q for q in quotes_lower)
    assert any("haunting reminder" in q for q in quotes_lower)
    assert any("fraught with danger" in q for q in quotes_lower)
    assert any("continues to intrigue scholars and enthusiasts alike" in q for q in quotes_lower)
    assert any("stood as a testament" in q for q in quotes_lower)
    assert any(iss.block_index == 2 and "unexplained disappearance" in iss.quote.lower() for iss in issues)
    assert any(iss.block_index == 2 and "built wooden planks" in iss.quote.lower() for iss in issues)


def test_sleep_guards_catch_meta_stage_directions_ai_names_the_noun_monotony_and_stock_phrases() -> None:
    meta_text = (
        "The narrator is seated by the window. The time is late evening. The weather is mild. "
        "Warm rain rests against the glass."
    )
    meta_hits = detect_script_meta_commentary(meta_text)
    assert len(meta_hits) == 3

    assert detect_sleep_cliche_ai_names("Elena Vasquez and Marcus Vance walk past Aria, Kael, and Elias.") == [
        "Elena Vasquez",
        "Marcus Vance",
        "Aria",
        "Kael",
        "Elias",
    ]
    assert detect_sleep_cliche_ai_names("Clara listens to a soft aria drifting from the courtyard.") == []

    bad_para = (
        "The wind moves across the cedar roof. "
        "The candle flickers beside the cup. "
        "The blanket settles over tired shoulders."
    )
    assert len(detect_sleep_the_noun_opener_monotony(bad_para, max_per_paragraph=2)) == 1
    good_para = (
        "The wind moves across the cedar roof. "
        "Soft amber light flickers beside the cup. "
        "The blanket settles over tired shoulders."
    )
    assert detect_sleep_the_noun_opener_monotony(good_para, max_per_paragraph=2) == []

    sleep_block = GeneratedBlockRecord(
        block_index=1,
        title="Quiet Room",
        purpose="setting_scene",
        narration_text=(
            "The narrator is seated beside the hearth while Elias rests near the door. "
            "The silence is comforting and stands as a testament to nature's majesty. "
            "The rain taps the glass. The lamp glows softly. The kettle hums gently."
        ),
        updated_rolling_summary="Quiet room.",
        updated_active_props_and_setting="Room at night",
    )
    issues = stage_script.run_deterministic_qa([sleep_block], channel_mode="sleep_history")
    quotes_lower = [iss.quote.lower() for iss in issues]
    assert any("the narrator is seated" in q for q in quotes_lower)
    assert any("elias" in q for q in quotes_lower)
    assert any("the silence is comforting" in q for q in quotes_lower)
    assert any("a testament to nature's majesty" in q for q in quotes_lower)
    assert any("starts 5 sentences with 'the [noun]...'" in q for q in quotes_lower)
