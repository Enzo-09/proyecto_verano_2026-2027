"""Tests de regresión para la auditoría de tarjetas visuales documentales.

Verifica:
1. Ausencia total de strings placeholder hardcodeados ("catacombs", "missing horse", "unmade bed", etc.)
   en plantillas HTML y en `build_evidence_card_data`.
2. Dos tarjetas `EVIDENCE FILE` consecutivas nunca duplican `key_evidence`; si una escena no tiene
   evidencia nueva válida, `render_documentary_plate` cambia de template en vez de inventar texto.
3. Las tarjetas de cita (`extract_primary_quote`) no muestran citas del declive mientras se narra
   el auge del imperio (ni citas con años contradictorios).
4. La línea de tiempo normaliza años (`"1431 AD"` -> `"1431"`) y deduplica nodos redundantes del
   mismo año en orden cronológico ascendente.
"""

from __future__ import annotations

from pathlib import Path

from src.models import (
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.visual_scenes import (
    build_evidence_card_data,
    contains_hardcoded_evidence_placeholder,
    extract_distinct_timeline_entries,
    extract_primary_quote,
    normalize_timeline_date_label,
    render_documentary_plate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _angkor_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="Angkor and the Khmer Empire",
        canonical_location="Angkor, Cambodia",
        canonical_timeframe="1113-1431",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1431 AD", event="Ayutthaya forces sack Angkor"),
            StoryBibleTimelineEntry(date="1113", event="Construction of Angkor Wat begins"),
            StoryBibleTimelineEntry(date="1431", event="Royal court abandons Angkor capital"),
            StoryBibleTimelineEntry(date="1181 CE", event="Jayavarman VII expands stone temples"),
        ],
        canonical_entities=["Angkor", "Khmer Empire", "Angkor Wat", "Jayavarman VII", "Ayutthaya"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Rise of Angkor",
                narrative_focus="Golden age and construction of Angkor Wat",
                primary_milestone_date="1113",
                primary_milestone="Construction of Angkor Wat begins",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Collapse of the Canals",
                narrative_focus="Droughts and the 1431 sack of Angkor",
                primary_milestone_date="1431",
                primary_milestone="Ayutthaya forces sack Angkor",
            ),
        ],
    )


def _angkor_fact_sheet(verified_quotes: list[str] | None = None) -> FactSheet:
    return FactSheet(
        canonical_subject="Angkor and the Khmer Empire",
        real_year="1113-1431",
        real_location="Angkor, Cambodia",
        setting_type="urban_archive",
        key_people=["Suryavarman II", "Jayavarman VII"],
        entities=[
            FactSheetEntity(name="Angkor", type="place", verified_role_or_detail="Capital of the Khmer Empire"),
            FactSheetEntity(name="Angkor Wat", type="place", verified_role_or_detail="Monumental temple complex"),
        ],
        verified_timeline=[
            FactSheetDate(date="1113", event="Construction of Angkor Wat begins"),
            FactSheetDate(date="1181", event="Jayavarman VII expands stone temples"),
            FactSheetDate(date="1431", event="Ayutthaya forces sack Angkor"),
        ],
        confirmed_facts=[
            "Stone reservoirs and canals irrigated lowland rice fields across Angkor.",
            "Severe fourteenth-century megadroughts fractured the northern hydraulic spillways.",
        ],
        verified_quotes=verified_quotes or [],
    )


def test_no_hardcoded_disappearance_placeholders_in_templates_or_cards(tmp_path: Path) -> None:
    html_template = (REPO_ROOT / "templates" / "cards" / "evidence_card.html").read_text(encoding="utf-8").lower()
    for forbidden in ("catacombs", "missing horse", "unmade bed", "last confirmed sighting"):
        assert forbidden not in html_template

    assert contains_hardcoded_evidence_placeholder("Last confirmed sighting near the catacombs.", "Angkor Wat stood tall.")
    assert contains_hardcoded_evidence_placeholder("Unmade bed and missing horse in the morning.", "Angkor Wat stood tall.")

    # Even if polluted bullets are injected, build_evidence_card_data strips them and NEVER emits hardcoded filler
    card = build_evidence_card_data(
        file_number=1,
        scene_text="",
        chapter_title="Rise of Angkor",
        evidence_bullets=[
            "Last confirmed sighting near the catacombs.",
            "Unmade bed and missing horse in the morning.",
        ],
        fact_sheet=_angkor_fact_sheet(),
        story_bible=_angkor_story_bible(),
    )
    assert card.key_evidence == []
    for bullet in card.key_evidence:
        assert "catacombs" not in bullet.lower()
        assert "missing horse" not in bullet.lower()
        assert "unmade bed" not in bullet.lower()
        assert "verified archival record logged at" not in bullet.lower()

    # render_documentary_plate cleanly falls back to archival_landscape instead of crashing or inventing filler
    out_png = render_documentary_plate(
        tmp_path / "fallback_no_evidence.png",
        shot_type="evidence_dossier",
        theme="ancient_city",
        segment_index=0,
        width=960,
        height=540,
        scene_text="",
        evidence_bullets=["Unmade bed and missing horse in the morning."],
        fact_sheet=_angkor_fact_sheet(),
        story_bible=_angkor_story_bible(),
    )
    assert out_png.is_file() and out_png.stat().st_size > 0


def test_consecutive_evidence_cards_never_duplicate_key_evidence() -> None:
    sb = _angkor_story_bible()
    fs = _angkor_fact_sheet()
    used_bullets: set[str] = set()
    used_excerpts: set[str] = set()

    scene_1 = (
        "In 1113, builders at Angkor carved sandstone blocks for Angkor Wat. "
        "Stone reservoirs and canals irrigated lowland rice fields across Angkor."
    )
    bullets_1 = [
        "Builders carved sandstone blocks for Angkor Wat.",
        "Stone reservoirs irrigated lowland rice fields across Angkor.",
    ]
    card_1 = build_evidence_card_data(
        file_number=1,
        scene_text=scene_1,
        chapter_title="Rise of Angkor",
        evidence_bullets=bullets_1,
        fact_sheet=fs,
        story_bible=sb,
        used_excerpts=used_excerpts,
        used_evidence_bullets=used_bullets,
        segment_index=0,
    )
    assert len(card_1.key_evidence) == 2

    # Same scene / same bullets repeated for a second card MUST yield zero duplicated bullets
    card_dup_attempt = build_evidence_card_data(
        file_number=2,
        scene_text=scene_1,
        chapter_title="Rise of Angkor",
        evidence_bullets=bullets_1,
        fact_sheet=fs,
        story_bible=sb,
        used_excerpts=used_excerpts,
        used_evidence_bullets=used_bullets,
        segment_index=1,
    )
    assert not (set(b.casefold() for b in card_1.key_evidence) & set(b.casefold() for b in card_dup_attempt.key_evidence))
    assert card_dup_attempt.key_evidence == []

    # Distinct Scene 2 produces completely distinct bullets
    scene_2 = (
        "By 1431, severe megadroughts fractured the northern hydraulic spillways. "
        "Ayutthaya forces breached the outer walls and sacked the capital."
    )
    bullets_2 = [
        "Megadroughts fractured the northern hydraulic spillways at Angkor.",
        "Ayutthaya forces breached outer walls in 1431.",
    ]
    card_2 = build_evidence_card_data(
        file_number=2,
        scene_text=scene_2,
        chapter_title="Collapse of the Canals",
        evidence_bullets=bullets_2,
        fact_sheet=fs,
        story_bible=sb,
        used_excerpts=used_excerpts,
        used_evidence_bullets=used_bullets,
        segment_index=2,
    )
    assert len(card_2.key_evidence) == 2
    assert not (set(b.casefold() for b in card_1.key_evidence) & set(b.casefold() for b in card_2.key_evidence))


def test_quote_card_blocks_decline_quote_during_rise_scene() -> None:
    decline_quote = "After the 1431 sack, the ruined capital fell into complete abandonment."
    rise_quote = "In 1113, the golden towers of Angkor Wat rose above the shimmering moat."
    fs = _angkor_fact_sheet(verified_quotes=[decline_quote, rise_quote])

    rise_scene = (
        "During the golden age of 1113, the Khmer Empire flourished and expanded across Cambodia "
        "as artisans built the towering shrines of Angkor Wat."
    )
    # Only the rise quote can be selected during the rise scene — never the decline quote
    chosen = extract_primary_quote(rise_scene, fact_sheet=fs, require_scene_match=True)
    assert chosen == rise_quote

    # When ONLY a decline quote exists, a rise scene MUST return None instead of showing a mismatched quote
    fs_decline_only = _angkor_fact_sheet(verified_quotes=[decline_quote])
    assert extract_primary_quote(rise_scene, fact_sheet=fs_decline_only, require_scene_match=True) is None

    # During the decline scene, the decline quote IS valid
    decline_scene = "By 1431, prolonged droughts and the Ayutthaya sack left the capital in ruin."
    assert extract_primary_quote(decline_scene, fact_sheet=fs_decline_only, require_scene_match=True) == decline_quote


def test_timeline_normalizes_ad_years_and_deduplicates_redundant_year_nodes() -> None:
    assert normalize_timeline_date_label("1431 AD") == "1431"
    assert normalize_timeline_date_label("A.D. 1431") == "1431"
    assert normalize_timeline_date_label("1181 CE") == "1181"
    assert normalize_timeline_date_label("48 B.C.") == "48 BC"

    entries = extract_distinct_timeline_entries(story_bible=_angkor_story_bible())
    dates = [dt for dt, _ in entries]
    # "1431 AD" and "1431" MUST deduplicate to a single "1431" node, sorted ascending
    assert dates == ["1113", "1181", "1431"]
    assert all("AD" not in dt and "CE" not in dt for dt in dates)
