"""Tests de regresión para sincronización de tarjetas de archivo, anti-repetición y transiciones limpias."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.models import (
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.video_render import _HEADERED_DOC_PLATES, _render_segment_for_rotation
from src.visual_scenes import (
    build_evidence_card_data,
    extract_distinct_timeline_entries,
    extract_map_place_labels,
    render_documentary_plate,
    render_evidence_card_html,
    resolve_active_timeline_index,
)


def _kaspar_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="Kaspar Hauser",
        canonical_location="Nuremberg / Ansbach, Bavaria, Germany",
        canonical_timeframe="1828-1833",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1828-05-26", event="Kaspar Hauser appears in Nuremberg carrying two letters."),
            StoryBibleTimelineEntry(date="1828-07-18", event="Georg Friedrich Daumer takes custody of Kaspar Hauser."),
            StoryBibleTimelineEntry(date="1829-10-17", event="Kaspar Hauser survives a cellar attack in Nuremberg."),
            StoryBibleTimelineEntry(date="1833-12-14", event="Kaspar Hauser is stabbed in the Ansbach court garden."),
            StoryBibleTimelineEntry(date="1833-12-17", event="Kaspar Hauser dies of his chest wound in Ansbach."),
        ],
        canonical_entities=[
            "Kaspar Hauser",
            "Nuremberg",
            "Ansbach",
            "Bavaria",
            "Germany",
            "Georg Friedrich Daumer",
            "Anselm von Feuerbach",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival in Nuremberg",
                narrative_focus="Appearance in Nuremberg with two letters.",
                primary_milestone_date="1828-05-26",
                primary_milestone="Kaspar Hauser appears in Nuremberg carrying two letters.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Cellar Attack",
                narrative_focus="The October 17, 1829 attack in Daumer's cellar.",
                primary_milestone_date="1829-10-17",
                primary_milestone="Kaspar Hauser survives a cellar attack in Nuremberg.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Fatal Wound in Ansbach",
                narrative_focus="The stabbing in Ansbach court garden.",
                primary_milestone_date="1833-12-14",
                primary_milestone="Kaspar Hauser is stabbed in the Ansbach court garden.",
            ),
        ],
    )


def _kaspar_fact_sheet() -> FactSheet:
    return FactSheet(
        canonical_subject="Kaspar Hauser",
        real_year="1828",
        real_location="Nuremberg / Ansbach, Bavaria, Germany",
        setting_type="urban_archive",
        exact_location="Nuremberg / Ansbach, Bavaria, Germany",
        key_people=["Kaspar Hauser", "Georg Friedrich Daumer"],
        entities=[
            FactSheetEntity(name="Kaspar Hauser", type="person", verified_role_or_detail="Foundling in Nuremberg"),
            FactSheetEntity(name="Nuremberg", type="place", verified_role_or_detail="Bavarian city"),
            FactSheetEntity(name="Ansbach", type="place", verified_role_or_detail="Bavarian town"),
        ],
        verified_timeline=[
            FactSheetDate(date="1828-05-26", event="Kaspar Hauser appears in Nuremberg"),
            FactSheetDate(date="1829-10-17", event="Cellar attack in Nuremberg"),
            FactSheetDate(date="1833-12-14", event="Stabbed in Ansbach court garden"),
        ],
        key_dates=[
            FactSheetDate(date="1828-05-26", event="Kaspar Hauser appears in Nuremberg"),
            FactSheetDate(date="1833-12-14", event="Stabbed in Ansbach court garden"),
        ],
        confirmed_facts=[
            "On May 26, 1828, Kaspar Hauser arrived in Nuremberg holding two letters.",
            "Police officers logged his limited vocabulary and unsteady walk at the guardhouse.",
            "On December 14, 1833, Kaspar Hauser suffered a fatal chest wound in Ansbach.",
        ],
        verified_quotes=["I want to be a cavalryman, as my father was."],
    )


def test_evidence_card_dates_are_consistent_and_bullets_are_distinct_without_verbatim_first_sentence() -> None:
    sb = _kaspar_story_bible()
    fs = _kaspar_fact_sheet()
    scene_text = (
        "On May 26, 1828, Kaspar Hauser stumbled into a square in Nuremberg carrying two sealed letters "
        "addressed to a local cavalry captain. "
        "Watchmen escorted the bewildered teenager to the municipal guardhouse where clerks recorded his halting speech. "
        "Officials inspected his worn boots and noticed he could write only his own name with ink."
    )

    card = build_evidence_card_data(
        file_number=1,
        scene_text=scene_text,
        chapter_title="Arrival in Nuremberg",
        fact_sheet=fs,
        story_bible=sb,
        used_excerpts=set(),
        segment_index=0,
    )

    # DATE y título usan la misma fecha canónica (sin contradicciones con 1829 o 1833)
    assert card.date == "MAY 26, 1828"
    assert "MAY 26, 1828" in card.title
    assert "1833" not in card.title
    assert "1829" not in card.title

    # KEY EVIDENCE: 2–3 bullets breves, sin pegar literalmente la 1.ª oración ni fechas contradictorias
    assert 2 <= len(card.key_evidence) <= 3
    first_sentence = scene_text.split(".")[0].strip() + "."
    for bullet in card.key_evidence:
        assert bullet.casefold() != first_sentence.casefold()
        assert "1833" not in bullet
        assert "1829" not in bullet
    assert len({b.casefold() for b in card.key_evidence}) == len(card.key_evidence)


def test_used_excerpts_prevents_quote_repetition_and_hides_excerpt_box_when_exhausted(tmp_path: Path) -> None:
    sb = _kaspar_story_bible()
    fs = _kaspar_fact_sheet()
    used_excerpts: set[str] = set()

    # Primera ficha consume la única cita verificada
    card1 = build_evidence_card_data(
        file_number=1,
        scene_text="Kaspar Hauser appeared in Nuremberg on May 26, 1828 holding two letters.",
        chapter_title="Arrival in Nuremberg",
        fact_sheet=fs,
        story_bible=sb,
        used_excerpts=used_excerpts,
        segment_index=0,
    )
    assert card1.excerpt_label == "ARCHIVE EXCERPT"
    assert "cavalryman" in card1.excerpt_text.lower()
    assert len(used_excerpts) == 1

    # Segunda ficha NO recicla la cita vieja; oculta el bloque ARCHIVE EXCERPT
    card2 = build_evidence_card_data(
        file_number=2,
        scene_text="On October 17, 1829, Kaspar Hauser survived an assault in Georg Friedrich Daumer's cellar.",
        chapter_title="Cellar Attack",
        fact_sheet=fs,
        story_bible=sb,
        used_excerpts=used_excerpts,
        segment_index=1,
    )
    assert card2.excerpt_text == ""
    assert card2.excerpt_label == ""

    html_no_excerpt = render_evidence_card_html(card2)
    assert '<footer class="excerpt-box">' not in html_no_excerpt
    assert "ARCHIVE EXCERPT" not in html_no_excerpt

    # También renderiza correctamente en Pillow sin fallar cuando no hay excerpt
    out_png = render_documentary_plate(
        tmp_path / "dossier_no_excerpt.png",
        shot_type="evidence_dossier",
        theme="urban_archive",
        segment_index=1,
        width=960,
        height=540,
        fact_sheet=fs,
        story_bible=sb,
        scene_text="On October 17, 1829, Kaspar Hauser survived an assault in Daumer's cellar.",
        chapter_title="Cellar Attack",
        evidence_card_number=2,
        used_excerpts=used_excerpts,
    )
    assert out_png.is_file()
    with Image.open(out_png) as img:
        assert img.size == (960, 540)


def test_timeline_node_advances_monotonically_across_scenes() -> None:
    sb = _kaspar_story_bible()
    entries = extract_distinct_timeline_entries(story_bible=sb)
    assert len(entries) == 5

    idx1 = resolve_active_timeline_index(
        entries,
        scene_text="On May 26, 1828, Kaspar Hauser arrived in Nuremberg.",
        chapter_title="Arrival in Nuremberg",
        story_bible=sb,
        segment_index=0,
        total_segments=6,
        min_index=0,
    )
    assert idx1 == 0

    # Al volver a mostrar el timeline, DEBE avanzar al menos a idx1 + 1
    idx2 = resolve_active_timeline_index(
        entries,
        scene_text="Kaspar Hauser lived in Nuremberg under supervision.",
        chapter_title="Arrival in Nuremberg",
        story_bible=sb,
        segment_index=2,
        total_segments=6,
        min_index=idx1 + 1,
    )
    assert idx2 > idx1

    idx3 = resolve_active_timeline_index(
        entries,
        scene_text="On December 14, 1833, Kaspar Hauser was stabbed in the Ansbach court garden.",
        chapter_title="Fatal Wound in Ansbach",
        story_bible=sb,
        segment_index=4,
        total_segments=6,
        min_index=idx2 + 1,
    )
    assert idx3 == 3


def test_map_route_extracts_real_place_labels_and_renders_cleanly(tmp_path: Path) -> None:
    sb = _kaspar_story_bible()
    fs = _kaspar_fact_sheet()

    labels = extract_map_place_labels(
        "Investigators traced Kaspar Hauser's final days in Ansbach before returning to Nuremberg files.",
        story_bible=sb,
        fact_sheet=fs,
        max_labels=3,
    )
    assert 2 <= len(labels) <= 3
    assert "ANSBACH" in labels
    assert "NUREMBERG" in labels

    out_png = render_documentary_plate(
        tmp_path / "map_labeled.png",
        shot_type="map_route",
        theme="urban_archive",
        segment_index=0,
        width=960,
        height=540,
        fact_sheet=fs,
        story_bible=sb,
        scene_text="Kaspar Hauser moved between Nuremberg and Ansbach in Bavaria.",
    )
    assert out_png.is_file()
    with Image.open(out_png) as img:
        assert img.size == (960, 540)


def test_archive_log_overlay_never_overlaps_evidence_file_or_crossfade(tmp_path: Path) -> None:
    assert "evidence_dossier" in _HEADERED_DOC_PLATES
    assert "timeline_card" in _HEADERED_DOC_PLATES

    src_img = tmp_path / "bg.png"
    ov_img = tmp_path / "ov.png"
    out_mp4 = tmp_path / "seg.mp4"
    Image.new("RGB", (320, 180), (12, 16, 22)).save(src_img)
    Image.new("RGBA", (320, 180), (0, 0, 0, 0)).save(ov_img)

    captured_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd: list[str], **_kwargs: object) -> None:
        captured_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"fake-mp4")

    with patch("src.video_render.run_cmd", side_effect=_fake_run_cmd):
        _render_segment_for_rotation(
            src_img,
            out_mp4,
            segment_index=0,
            duration_sec=12.0,
            width=320,
            height=180,
            fps=24,
            encoder="libx264",
            overlay_png=ov_img,
            crossfade_sec=0.8,
            logger=None,
        )

    assert len(captured_cmds) == 1
    fc_idx = captured_cmds[0].index("-filter_complex")
    fc = captured_cmds[0][fc_idx + 1]
    # ov_in >= 0.8 + 0.15 = 0.950; ov_out <= 12.0 - 0.8 - 0.35 - 0.15 = 10.700
    assert "fade=t=in:st=0.950:d=0.350:alpha=1" in fc
    assert "fade=t=out:st=10.700:d=0.350:alpha=1" in fc
