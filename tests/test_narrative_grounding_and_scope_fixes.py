"""Tests para contratos de alcance Hook/Escenas, grounding histórico/temporal y eliminación de relleno enciclopédico."""

from __future__ import annotations

import importlib
from pathlib import Path

from src.models import (
    FactPack,
    FactSheetDate,
    GeneratedBlockRecord,
    Scene,
    ScriptDocument,
)
from src.script_guards import (
    check_historical_temporal_consistency,
    collect_verified_brief_corpus,
    collect_verified_brief_timeline_years,
    detect_canned_restart_opening,
    detect_canned_restart_openings,
    detect_encyclopedic_filler,
    run_script_console_qa_gate,
)
from src.visual_scenes import EvidenceCardData, validate_evidence_card

stage_script = importlib.import_module("src.stages.01_script")
stage_video = importlib.import_module("src.stages.03_video")

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _make_sample_fact_pack() -> FactPack:
    return FactPack(
        topic="The SS Ourang Medan Mystery",
        source_title="Ourang Medan",
        source_url="https://en.wikipedia.org/wiki/Ourang_Medan",
        verified_summary=(
            "The SS Ourang Medan is a ghost ship legend linked to 1940 newspaper reports in Trieste "
            "and 1948 Dutch-Indonesian articles describing a distress call in the Strait of Malacca."
        ),
        verified_timeline=[
            FactSheetDate(date="1940", event="Silvio Scherli publishes early report in Il Piccolo in Trieste"),
            FactSheetDate(date="1948-02", event="De Locomotief prints three-part series in Semarang"),
            FactSheetDate(date="1952-05", event="United States Coast Guard Proceedings republishes the account"),
        ],
        verified_entities=[
            "SS Ourang Medan",
            "Silvio Scherli",
            "Il Piccolo",
            "Trieste",
            "De Locomotief",
            "Strait of Malacca",
            "Silver Star",
            "United States Coast Guard",
        ],
        key_facts=[
            "In 1940, Silvio Scherli wrote about a distress signal in Trieste newspaper Il Piccolo.",
            "In February 1948, Dutch-language newspaper De Locomotief published three articles on the ship.",
            "No official Lloyd's Register entry has ever been found for a vessel named Ourang Medan.",
        ],
        verified_quotes=[],
    )


def test_archive_prompts_include_scope_contract_grounding_and_no_filler() -> None:
    outline_txt = (PROMPTS_DIR / "01a_outline_archive.md").read_text(encoding="utf-8")
    writer_txt = (PROMPTS_DIR / "01b_block_writer_archive.md").read_text(encoding="utf-8")
    qa_txt = (PROMPTS_DIR / "01c_script_qa_archive.md").read_text(encoding="utf-8")
    preflight_txt = (PROMPTS_DIR / "01f_script_preflight_qa.md").read_text(encoding="utf-8")
    regen_txt = (PROMPTS_DIR / "01h_regenerate_scene_archive.md").read_text(encoding="utf-8")

    # 1) Hook vs Scene 2+ scope contract & no canned reset openings
    assert "0:00–0:40" in outline_txt
    assert "SIN dedicar los primeros 2 minutos a construcción, botadura o registros administrativos" in outline_txt
    assert "The year was <YEAR>." in outline_txt
    assert "0:00–0:40" in writer_txt
    assert "The year was <YEAR>." in writer_txt
    assert "The year was <YEAR>." in qa_txt
    assert "The year was <YEAR>." in preflight_txt
    assert "The year was <YEAR>." in regen_txt

    # 2) Strict brief grounding for narration & evidence_bullets
    assert "evidence_bullets" in writer_txt
    assert "GROUNDING ESTRICTO" in writer_txt
    assert "anacronismo" in qa_txt.lower()
    assert "evidence_bullets" in preflight_txt

    # 3) No generic encyclopedic filler
    assert "Radio transmissions were critical for maritime safety" in writer_txt
    assert "Radio transmissions were critical for maritime safety" in qa_txt
    assert "Radio transmissions were critical for maritime safety" in preflight_txt
    assert "Radio transmissions were critical for maritime safety" in regen_txt


def test_detect_canned_restart_openings_flags_scene2_plus_resets() -> None:
    assert detect_canned_restart_opening("The year was 1948. Shipping lanes across the strait remained busy.") is not None
    assert detect_canned_restart_opening("It was the year 1948 when the articles appeared.") is not None
    assert detect_canned_restart_opening("El año era 1948 y el puerto seguía en silencio.") is not None
    assert detect_canned_restart_opening("Eight years after the Trieste notice, Dutch editors printed a new lead.") is None

    hits = detect_canned_restart_openings(
        [
            "A faint Morse distress call crackled across the Strait of Malacca.",
            "The year was 1948. Three articles in Semarang revived the vessel's name.",
            "By May 1952, the Coast Guard bulletin repeated the sequence without citing a ship registry.",
        ]
    )
    assert len(hits) == 1
    assert hits[0][0] == 2
    assert "The year was 1948" in hits[0][1]


def test_detect_encyclopedic_filler_flags_obvious_textbook_platitudes() -> None:
    filler_text = (
        "Radio transmissions were critical for maritime safety across commercial shipping lanes. "
        "The timing is significant, Europe was embroiled in World War II."
    )
    hits = detect_encyclopedic_filler(filler_text)
    assert len(hits) >= 2

    concrete_text = (
        "Lloyd's Register contains no entry for a Dutch freighter named Ourang Medan between 1940 and 1952, "
        "raising the question of whether the vessel ever existed."
    )
    assert detect_encyclopedic_filler(concrete_text) == []


def test_historical_temporal_consistency_catches_deutsche_bundespost_1940_and_wwii_1948() -> None:
    fact_pack = _make_sample_fact_pack()
    brief_corpus = collect_verified_brief_corpus(fact_pack=fact_pack)
    timeline_years = collect_verified_brief_timeline_years(fact_pack=fact_pack)

    # Anachronism 1: Deutsche Bundespost (founded 1950) attributed in 1940
    issues_1940 = check_historical_temporal_consistency(
        "In 1940, Silvio Scherli worked for the Deutsche Bundespost in Trieste.",
        scene_id=2,
        source="narration",
        reference_years=[1940],
        brief_corpus=brief_corpus,
        timeline_years=timeline_years,
    )
    kinds_1940 = {i.kind for i in issues_1940}
    assert "historical_anachronism" in kinds_1940
    assert any("Deutsche Bundespost" in i.quote for i in issues_1940)

    # Anachronism 2: February 1948 card claiming Allies patrolled to intercept Japanese ships
    issues_1948 = check_historical_temporal_consistency(
        "In February 1948, Allied forces were patrolling the strait to intercept Japanese ships.",
        scene_id=3,
        source="evidence_bullet",
        reference_years=[1948],
        brief_corpus=brief_corpus,
        timeline_years=timeline_years,
    )
    kinds_1948 = {i.kind for i in issues_1948}
    assert "historical_anachronism" in kinds_1948
    assert "ungrounded_actor" in kinds_1948

    # Clean brief-grounded text passes cleanly
    clean_issues = check_historical_temporal_consistency(
        "In February 1948, De Locomotief published three articles describing the distress call in the Strait of Malacca.",
        scene_id=3,
        source="evidence_bullet",
        reference_years=[1948],
        brief_corpus=brief_corpus,
        timeline_years=timeline_years,
    )
    assert clean_issues == []


def test_run_deterministic_qa_flags_canned_restart_filler_and_anachronisms() -> None:
    fact_pack = _make_sample_fact_pack()
    blocks = [
        GeneratedBlockRecord(
            block_index=1,
            title="Distress Call Anomaly",
            purpose="hook_paradox",
            narration_text=(
                "A broken Morse signal allegedly claimed every officer aboard a freighter lay dead on the bridge. "
                "Yet no maritime registry ever recorded the SS Ourang Medan sailing the Strait of Malacca."
            ),
            updated_rolling_summary="Introduces the distress call anomaly.",
            updated_active_props_and_setting="Strait of Malacca",
            new_facts_or_names_introduced=["SS Ourang Medan"],
            evidence_bullets=[
                "No Lloyd's Register entry exists for a vessel named SS Ourang Medan."
            ],
        ),
        GeneratedBlockRecord(
            block_index=2,
            title="Trieste Print Trail",
            purpose="setting_scene",
            narration_text=(
                "The year was 1940. Silvio Scherli worked for the Deutsche Bundespost when Il Piccolo printed the story. "
                "Radio transmissions were critical for maritime safety across commercial routes."
            ),
            updated_rolling_summary="Covers the 1940 Trieste article.",
            updated_active_props_and_setting="Trieste, 1940",
            new_facts_or_names_introduced=["Silvio Scherli", "Il Piccolo", "1940"],
            evidence_bullets=[
                "In February 1948, Allied patrols were intercepting Japanese ships in the strait."
            ],
        ),
    ]

    qa_issues = stage_script.run_deterministic_qa(
        blocks,
        channel_mode="archive_documentary",
        fact_pack=fact_pack,
    )
    issue_types = {i.type for i in qa_issues}
    quotes_joined = " ".join(i.quote for i in qa_issues)

    assert "continuity_reset" in issue_types
    assert "prop_contradiction" in issue_types
    assert "tone_mismatch" in issue_types
    assert "The year was 1940" in quotes_joined
    assert "Deutsche Bundespost" in quotes_joined
    assert "Radio transmissions were critical for maritime safety" in quotes_joined


def test_evidence_card_and_visual_payload_reject_historical_anachronisms() -> None:
    fact_pack = _make_sample_fact_pack()
    brief_corpus = collect_verified_brief_corpus(fact_pack=fact_pack)
    timeline_years = collect_verified_brief_timeline_years(fact_pack=fact_pack)

    bad_card = EvidenceCardData(
        file_number=1,
        subject_header="SS OURANG MEDAN",
        title="Strait Patrol Reports",
        date="FEBRUARY 1948",
        location="Strait of Malacca",
        subjects="De Locomotief",
        status="DISPUTED",
        key_evidence=[
            "Allied patrols were intercepting Japanese ships near the Strait of Malacca in 1948.",
        ],
        excerpt_label="",
        excerpt_text="",
    )
    ok, reasons = validate_evidence_card(
        bad_card,
        brief_corpus=brief_corpus,
        timeline_years=timeline_years,
    )
    assert not ok
    assert any("historical_anachronism" in r or "ungrounded_actor" in r for r in reasons)

    script = ScriptDocument(
        job_id="20261227_test_grounding",
        channel_id="horror_nosleep_en",
        title="The SS Ourang Medan Mystery",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Distress Call Anomaly",
                narration_text=(
                    "A broken Morse signal claimed every officer aboard the SS Ourang Medan lay dead on the bridge. "
                    "No registry entry has ever verified the vessel's existence in Trieste or Semarang."
                ),
                visual_prompt="Archival maritime dossier on dark wooden desk",
                mood="mysterious",
                primary_year="1948",
                date_label="FEBRUARY 1948",
                evidence_bullets=[
                    "Allied forces were patrolling the strait to intercept Japanese ships in 1948.",
                ],
            )
        ],
    )

    payload_errors = stage_video.validate_scenes_visual_payload(
        script,
        channel_mode="archive_documentary",
        brief_corpus=brief_corpus,
        timeline_years=timeline_years,
    )
    assert payload_errors
    assert any("historical_anachronism" in e for e in payload_errors)

    console_report = run_script_console_qa_gate(
        script,
        fact_pack=fact_pack,
    )
    assert any(f.category == "historical_consistency" and f.severity == "error" for f in console_report.findings)
