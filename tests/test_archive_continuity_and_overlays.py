"""Tests de validación para continuidad cronológica de guion y sanitización de overlays documentales."""

from __future__ import annotations

import importlib
from pathlib import Path

from src.models import (
    BlueprintBlock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    ScriptBlueprint,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.script_guards import (
    detect_chronological_regression,
    detect_premature_wrapup_cliches,
)
from src.visual_scenes import (
    _build_dynamic_card_header,
    build_evidence_card_data,
    extract_distinct_timeline_entries,
    extract_map_place_labels,
    extract_primary_quote,
    is_valid_archival_quote,
    render_documentary_plate,
    sanitize_evidence_bullet,
    validate_evidence_bullets,
    validate_map_route_waypoints,
)

stage_script = importlib.import_module("src.stages.01_script")


def _roanoke_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, Virginia",
        canonical_timeframe="1584-1590",
        verified_timeline=[
            # Deliberately unsorted + overlapping ranges to test sorting & dedup
            StoryBibleTimelineEntry(date="1587-1590", event="Three-year supply delay during Anglo-Spanish War."),
            StoryBibleTimelineEntry(date="1584-1587", event="Early scouting and settlement period."),
            StoryBibleTimelineEntry(date="1590", event="John White returns to find the settlement deserted."),
            StoryBibleTimelineEntry(date="1584", event="Philip Amadas and Arthur Barlowe scout Roanoke Island."),
            StoryBibleTimelineEntry(date="1585", event="Ralph Lane establishes the first military outpost."),
            StoryBibleTimelineEntry(date="1587", event="John White leads 115 settlers to Roanoke Island."),
        ],
        canonical_entities=[
            "Roanoke Island",
            "Roanoke Island, Virginia",
            "Virginia",
            "Plymouth, England",
            "John White",
            "Sir Walter Raleigh",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival on Roanoke Island",
                narrative_focus="Initial landing of the 1587 expedition",
                primary_milestone_date="1587",
                primary_milestone="John White leads 115 settlers to Roanoke Island.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="The Empty Palisade",
                narrative_focus="John White returns in 1590 to find CROATOAN carved into a post",
                primary_milestone_date="1590",
                primary_milestone="John White returns to find the settlement deserted.",
            ),
        ],
    )


def _roanoke_fact_sheet(*, verified_quotes: list[str] | None = None) -> FactSheet:
    return FactSheet(
        canonical_subject="The Roanoke Colony",
        real_year="1587",
        real_location="Roanoke Island, Virginia",
        setting_type="coastal_hill",
        exact_location="Roanoke Island, Virginia",
        key_people=["John White", "Sir Walter Raleigh"],
        entities=[
            FactSheetEntity(name="Roanoke Island, Virginia", type="place", verified_role_or_detail="Colony site"),
            FactSheetEntity(name="Virginia", type="place", verified_role_or_detail="Colonial region"),
            FactSheetEntity(name="Plymouth, England", type="place", verified_role_or_detail="Departure port"),
        ],
        confirmed_facts=[
            "John White sailed back to England for emergency supplies in August 1587.",
            "Searchers found CROATOAN carved cleanly into a palisade post in 1590.",
        ],
        verified_quotes=verified_quotes or [],
        disputed_or_unknown=["Final destination of the 115 Roanoke settlers after 1587."],
    )


def test_premature_wrapup_cliches_blocked_in_non_final_scenes_only() -> None:
    text = (
        "John White examined the abandoned palisade. The Roanoke Colony vanished without a trace "
        "and remains a mystery, a lasting enigma in the annals of history."
    )
    hits_non_final = detect_premature_wrapup_cliches(text, is_final_scene=False)
    assert len(hits_non_final) >= 3
    assert detect_premature_wrapup_cliches(text, is_final_scene=True) == []


def test_chronological_regression_detected_unless_flashback_framed() -> None:
    regressed_blocks = [
        "Hook opening introducing the 1590 discovery of an empty palisade.",
        "In 1590, John White landed on Roanoke Island and inspected the empty houses.",
        "In 1587, Governor White arrived with 115 colonists to build the fort.",
    ]
    regs = detect_chronological_regression(regressed_blocks)
    assert regs == [(3, 1587, 1590)]

    flashback_blocks = [
        "Hook opening introducing the 1590 discovery of an empty palisade.",
        "In 1590, John White landed on Roanoke Island and inspected the empty houses.",
        "Three years earlier, in 1587, Governor White had arrived with 115 colonists.",
    ]
    assert detect_chronological_regression(flashback_blocks) == []


def test_already_covered_beats_and_deterministic_qa_enforce_continuity() -> None:
    plan_blocks = [
        BlueprintBlock(
            block_index=1,
            title="Scouting the Coast",
            target_words=220,
            purpose="hook_paradox",
            beats=["1584 reconnaissance voyage", "Initial contact with coastal tribes"],
        ),
        BlueprintBlock(
            block_index=2,
            title="The 1590 Return",
            target_words=220,
            purpose="turning_point",
            beats=["John White returns in 1590", "CROATOAN carving discovered"],
        ),
        BlueprintBlock(
            block_index=3,
            title="Legacy of the Colony",
            target_words=220,
            purpose="reflection_outro",
            beats=["Modern archaeological excavations"],
        ),
    ]
    blocks = [
        GeneratedBlockRecord(
            block_index=1,
            title="Scouting the Coast",
            purpose="hook_paradox",
            narration_text="In 1584, explorers charted Roanoke Island. Yet the settlement vanished without a trace.",
            updated_rolling_summary="Explorers charted Roanoke Island in 1584.",
            updated_active_props_and_setting="Roanoke Island, 1584",
        ),
        GeneratedBlockRecord(
            block_index=2,
            title="The 1590 Return",
            purpose="turning_point",
            narration_text="In 1590, John White returned to find the fort dismantled.",
            updated_rolling_summary="John White returned in 1590.",
            updated_active_props_and_setting="Roanoke Island, 1590",
        ),
        GeneratedBlockRecord(
            block_index=3,
            title="Legacy of the Colony",
            purpose="reflection_outro",
            narration_text="In 1587, the colonists first unpacked timber and iron tools on the shore.",
            updated_rolling_summary="Colonists unpacked tools in 1587.",
            updated_active_props_and_setting="Roanoke Island, 1587",
        ),
    ]

    covered = stage_script.build_already_covered_beats(blocks[:2], plan_blocks)
    assert "Scene 1 (Scouting the Coast) [years: 1584]" in covered
    assert "1584 reconnaissance voyage" in covered
    assert "Scene 2 (The 1590 Return) [years: 1590]" in covered

    qa_issues = stage_script.run_deterministic_qa(
        blocks,
        channel_mode="archive_documentary",
        plan_blocks=plan_blocks,
    )
    assert any(iss.block_index == 1 and "vanished without a trace" in iss.quote.lower() for iss in qa_issues)
    assert any(iss.block_index == 3 and iss.type == "continuity_reset" and "1587 after 1590" in iss.quote for iss in qa_issues)


def test_evidence_bullets_reject_dangling_endings_and_hard_slices() -> None:
    assert sanitize_evidence_bullet("English settlers sought a foothold in the New.") is None
    assert sanitize_evidence_bullet("John White wrote that the journal mentions the.") is None
    assert sanitize_evidence_bullet("Supplies delayed by war with Spain and.") is None

    clean = validate_evidence_bullets(
        [
            "English settlers sought a foothold in the New.",
            "John White left 115 settlers on Roanoke Island in 1587.",
            "Searchers found CROATOAN carved into a timber palisade post.",
            "The journal mentions the.",
        ]
    )
    assert len(clean) == 2
    assert clean[0] == "John White left 115 settlers on Roanoke Island in 1587."
    assert clean[1] == "Searchers found CROATOAN carved into a timber palisade post."

    card = build_evidence_card_data(
        file_number=1,
        scene_text="English settlers sought a foothold in the New World under harsh coastal storms.",
        chapter_title="Arrival on Roanoke Island",
        evidence_bullets=[
            "English settlers sought a foothold in the New.",
            "John White led 115 settlers onto Roanoke Island in 1587.",
        ],
        fact_sheet=_roanoke_fact_sheet(),
        story_bible=_roanoke_story_bible(),
    )
    assert card.key_evidence
    dangling = {"the", "a", "an", "in", "of", "and", "but", "to", "new"}
    for bullet in card.key_evidence:
        last_word = bullet.rstrip(".!?").split()[-1].lower()
        assert last_word not in dangling


def test_timeline_entries_sorted_ascending_and_deduplicated_ranges() -> None:
    entries = extract_distinct_timeline_entries(story_bible=_roanoke_story_bible())
    dates = [dt for dt, _ in entries]
    # Overlapping ranges 1584-1587 and 1587-1590 must be removed in favor of specific milestones
    assert "1584-1587" not in dates
    assert "1587-1590" not in dates
    # Strictly ascending chronological order
    assert dates == ["1584", "1585", "1587", "1590"]


def test_map_route_waypoints_reject_same_origin_and_destination() -> None:
    bad_route = ["ROANOKE ISLAND", "VIRGINIA", "ROANOKE ISLAND, VIRGINIA"]
    cleaned = validate_map_route_waypoints(bad_route)
    assert cleaned == ["ROANOKE ISLAND", "VIRGINIA"]
    assert cleaned[0] != cleaned[-1]

    # Single-location collision must return empty list (cannot draw self-loop route)
    assert validate_map_route_waypoints(["ROANOKE ISLAND", "ROANOKE ISLAND, VIRGINIA"]) == []

    labels = extract_map_place_labels(
        "John White sailed from Plymouth, England to Roanoke Island, Virginia.",
        story_bible=_roanoke_story_bible(),
        fact_sheet=_roanoke_fact_sheet(),
    )
    assert len(labels) >= 2
    assert labels[0] != labels[-1]
    assert not (labels[0] in labels[-1] or labels[-1] in labels[0])


def test_quote_card_restricts_to_verified_quotes_and_uses_scene_year(tmp_path: Path) -> None:
    # Unverified in-scene quote MUST NOT become a quote card when verified_quotes is empty
    unverified_scene = 'John White allegedly cried "We shall return before autumn falls!" on the deck.'
    assert extract_primary_quote(unverified_scene, fact_sheet=_roanoke_fact_sheet(verified_quotes=[])) is None

    # Sanity check rejects garbled/repeated/dangling quotes
    assert not is_valid_archival_quote("The the settlers vanished into the")
    assert not is_valid_archival_quote("EstMasks found in the")
    assert is_valid_archival_quote("We found the letters CROATOAN carved in fair Roman letters.")

    # Verified quote is accepted
    verified = "We found the letters CROATOAN carved in fair Roman letters."
    fs_verified = _roanoke_fact_sheet(verified_quotes=[verified])
    assert extract_primary_quote(unverified_scene, fact_sheet=fs_verified) == verified

    # Header year uses the scene's actual year (1590), not the episode's initial year (1584)
    card = HistoricalCard(
        exact_period="1584",
        thumbnail_date_label="1584",
        specific_location="Roanoke Island, Virginia",
        verifiable_facts=["John White returned in 1590."],
        period_material_vocabulary=["timber palisade", "parchment ledger"],
        verified_quotes=[verified],
    )
    header_1590 = _build_dynamic_card_header(
        historical_card=card,
        chapter_title="The Empty Palisade",
        scene_date_override="1590",
    )
    assert "1590" in header_1590
    assert "1584" not in header_1590

    # Rendering a quote card with verified quote succeeds and produces a PNG
    out_png = tmp_path / "quote_1590.png"
    render_documentary_plate(
        out_png,
        shot_type="transmission_excerpt",
        theme="coastal_hill",
        segment_index=0,
        width=640,
        height=360,
        historical_card=card,
        fact_sheet=fs_verified,
        story_bible=_roanoke_story_bible(),
        scene_text="In 1590, John White discovered the carving on the palisade post.",
        chapter_title="The Empty Palisade",
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000
