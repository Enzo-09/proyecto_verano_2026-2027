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
    Scene,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.video_render import _HEADERED_DOC_PLATES, _render_segment_for_rotation
from src.visual_scenes import (
    BROLL_PROCEDURAL_SHOT_TYPES,
    DATA_CARD_SHOT_TYPES,
    MAX_BROLL_SCENE_SHARE,
    MAX_CARD_LOCATION_CHARS,
    MAX_CARD_RECORD_CHARS,
    build_archival_ledger_data,
    build_evidence_card_data,
    clean_timeline_caption_style,
    ensure_scene_card_coherence,
    extract_distinct_timeline_entries,
    extract_documentary_overlay,
    extract_map_place_labels,
    extract_quote_highlight_phrase,
    render_documentary_plate,
    render_evidence_card_html,
    resolve_active_timeline_index,
    resolve_scene_location,
    select_next_documentary_shot,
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


def _bronze_age_episode_context() -> tuple[StoryBible, FactSheet, HistoricalCard]:
    macro_location = (
        "Eastern Mediterranean, Aegean Sea, Anatolia, Levant, Cyprus, Egypt, Mesopotamia"
    )
    sb = StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location=macro_location,
        canonical_timeframe="1250-1150 BC",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 BC", event="A major earthquake strikes Mycenae in the Peloponnese."),
            StoryBibleTimelineEntry(date="1237 BC", event="Hittite king Tudhaliya IV targets Cyprus to secure copper trade."),
            StoryBibleTimelineEntry(date="1209 BC", event="Suppiluliuma II fights naval battles off the coast of Cyprus."),
        ],
        canonical_entities=[
            "Middle Assyrian Empire",
            "Phoenicia",
            "Mycenae",
            "Hittites",
            "Cyprus",
            "Tudhaliya IV",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Mycenae Earthquake",
                narrative_focus="Seismic destruction at Mycenae around 1250 BC.",
                time_window="1250 BC",
                events_covered=["A severe earthquake fractured the cyclopean citadel walls of Mycenae in 1250 BC."],
                primary_milestone_date="1250 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Hittites Target Cyprus",
                narrative_focus="Hittite campaigns against Cyprus between 1237 BC and 1209 BC.",
                time_window="1237 BC-1209 BC",
                events_covered=["Hittite rulers launched naval campaigns against Cyprus between 1237 BC and 1209 BC."],
                primary_milestone_date="1237 BC-1209 BC",
            ),
        ],
    )
    fs = FactSheet(
        canonical_subject="Late Bronze Age Collapse",
        real_year="1250 BC",
        real_location=macro_location,
        setting_type="urban_archive",
        exact_location=macro_location,
        key_people=["Tudhaliya IV", "Suppiluliuma II"],
        entities=[
            FactSheetEntity(name="Middle Assyrian Empire", type="institution", verified_role_or_detail="Mesopotamian rival power"),
            FactSheetEntity(name="Phoenicia", type="place", verified_role_or_detail="Levantine maritime cities"),
            FactSheetEntity(name="Mycenae", type="place", verified_role_or_detail="Fortified Peloponnesian citadel"),
            FactSheetEntity(name="Hittites", type="institution", verified_role_or_detail="Anatolian Bronze Age kingdom"),
        ],
        confirmed_facts=[
            "The Middle Assyrian Empire expanded across upper Mesopotamia during the thirteenth century BC.",
            "Phoenician ports maintained coastal shipping lanes along the Levant.",
            "Mycenae suffered severe earthquake damage around 1250 BC.",
        ],
    )
    hc = HistoricalCard(
        exact_period="1250 BC - 1150 BC",
        thumbnail_date_label="1250 BC",
        specific_location=macro_location,
        verifiable_facts=[
            "The Middle Assyrian Empire rivaled Hittite power in northern Syria.",
            "Phoenicia survived the collapse as a network of independent coastal cities.",
        ],
        period_material_vocabulary=["bronze weapons", "clay tablets"],
    )
    return sb, fs, hc


def test_record_and_evidence_cards_strict_scene_binding_and_location_limit(tmp_path: Path) -> None:
    """RECORD y EVIDENCE FILE nunca heredan entidades/hechos globales ajenos ni listas macro de LOCATION."""
    sb, fs, hc = _bronze_age_episode_context()

    scene_mycenae = Scene(
        scene_id=1,
        chapter_title="Mycenae Earthquake",
        narration_text=(
            "Around 1250 BC, a violent earthquake shattered the palace workshops of Mycenae in the Peloponnese. "
            "Archaeologists uncovered crushed skeletons beneath collapsed mudbrick walls inside the citadel."
        ),
        visual_prompt="Ruined Bronze Age citadel of Mycenae",
        mood="tense",
        primary_year="1250 BC",
        date_label="1250 BC",
        evidence_bullets=[
            "A violent earthquake fractured the citadel workshops of Mycenae around 1250 BC.",
            "Excavations revealed crushed remains beneath collapsed mudbrick palace walls in Mycenae.",
        ],
    )

    # segment_index=0 y 1 antes habrían elegido "Middle Assyrian Empire" / "Phoenicia" por módulo global
    ledger = build_archival_ledger_data(
        scene=scene_mycenae,
        fact_sheet=fs,
        historical_card=hc,
        story_bible=sb,
        segment_index=0,
    )
    assert "assyrian" not in ledger.subject.lower()
    assert "phoenicia" not in ledger.subject.lower()
    assert "assyrian" not in ledger.record.lower()
    assert "phoenicia" not in ledger.record.lower()
    assert "mycenae" in ledger.subject.lower() or "mycenae" in ledger.record.lower()
    assert ledger.location == "Mycenae, Peloponnese"
    assert len(ledger.location) <= MAX_CARD_LOCATION_CHARS
    assert ledger.date == "1250 BC"

    # Render real de `archival_ledger` en Pillow
    out_png = render_documentary_plate(
        tmp_path / "ledger_mycenae.png",
        shot_type="archival_ledger",
        theme="urban_archive",
        segment_index=0,
        width=960,
        height=540,
        scene=scene_mycenae,
        fact_sheet=fs,
        historical_card=hc,
        story_bible=sb,
    )
    assert out_png.is_file()


def test_date_consistency_across_evidence_file_record_and_archive_log_and_cyprus_location() -> None:
    """EVIDENCE FILE, RECORD y ARCHIVE LOG usan exactamente el mismo `scene.date_label` y LOCATION <= 38 chars."""
    sb, fs, hc = _bronze_age_episode_context()

    scene_cyprus = Scene(
        scene_id=2,
        chapter_title="Hittites Target Cyprus",
        narration_text=(
            "Between 1237 BC and 1209 BC, Hittite kings targeted Cyprus to control vital copper supplies. "
            "Clay tablets record naval engagements off the island as trade routes destabilized."
        ),
        visual_prompt="Bronze Age ships off the coast of Cyprus",
        mood="investigative",
        primary_year="1237 BC–1209 BC",
        date_label="1237 BC–1209 BC",
        evidence_bullets=[
            "Hittite kings launched naval campaigns targeting Cyprus between 1237 BC and 1209 BC.",
            "Cuneiform tablets from Hattusa document sea battles fought off the coast of Cyprus.",
        ],
    )

    ev_card = build_evidence_card_data(
        file_number=2,
        scene=scene_cyprus,
        fact_sheet=fs,
        historical_card=hc,
        story_bible=sb,
        segment_index=1,
    )
    ledger = build_archival_ledger_data(
        scene=scene_cyprus,
        fact_sheet=fs,
        historical_card=hc,
        story_bible=sb,
        segment_index=1,
    )
    overlay = extract_documentary_overlay(
        scene_cyprus.narration_text,
        scene=scene_cyprus,
        historical_card=hc,
        story_bible=sb,
        chapter_title=scene_cyprus.chapter_title,
        chapter_changed=True,
        segment_index=1,
    )

    # Misma fecha exacta en las 3 tarjetas (nunca 1237 BC–1209 BC en una y 1209 BC en otra)
    assert ev_card.date == "1237 BC–1209 BC"
    assert ledger.date == "1237 BC–1209 BC"
    assert overlay is not None
    assert "1237 BC–1209 BC" in overlay.secondary_text

    # LOCATION acotado a 1 ubicación concreta <= 38 chars (sin lista macro del episodio)
    assert ev_card.location == "Cyprus, Eastern Mediterranean"
    assert ledger.location == "Cyprus, Eastern Mediterranean"
    assert len(ev_card.location) <= MAX_CARD_LOCATION_CHARS
    assert len(ledger.location) <= MAX_CARD_LOCATION_CHARS
    assert "Anatolia" not in ev_card.location
    assert "Mesopotamia" not in ledger.location

    # Sin entidades ajenas globales en SUBJECT/RECORD
    assert "phoenicia" not in ev_card.subjects.lower()
    assert "assyrian" not in ledger.subject.lower()


def test_scene_card_coherence_check_recovers_record_from_first_factual_sentence() -> None:
    """Si subject/record no mencionan ninguna entidad de la escena, deriva `record` de la 1.ª oración factual <= 140 chars."""
    narration = (
        "Around 1250 BC, a devastating earthquake fractured the massive stone walls of Mycenae, "
        "forcing residents to rebuild fortifications across the Peloponnese before trade collapsed completely."
    )
    fixed_subject, fixed_record, was_coherent = ensure_scene_card_coherence(
        subject="Middle Assyrian Empire",
        record="Phoenician merchants expanded purple dye trade across coastal ports.",
        chapter_title="Mycenae Earthquake",
        narration_text=narration,
    )
    assert was_coherent is False
    assert "mycenae" in fixed_subject.lower()
    assert "mycenae" in fixed_record.lower()
    assert len(fixed_record) <= MAX_CARD_RECORD_CHARS
    assert fixed_record.endswith(".")


def test_resolve_scene_location_clamps_long_macro_list_to_38_chars() -> None:
    loc = resolve_scene_location(
        scene_text="Merchants sailed along coastal waters during the crisis.",
        historical_card=HistoricalCard(
            exact_period="1200 BC",
            thumbnail_date_label="1200 BC",
            specific_location="Eastern Mediterranean, Aegean Sea, Anatolia, Levant, Cyprus, Egypt, Mesopotamia",
            verifiable_facts=["Coastal trade declined."],
            period_material_vocabulary=["bronze"],
        ),
    )
    assert len(loc) <= MAX_CARD_LOCATION_CHARS
    assert "Anatolia" not in loc
    assert "Mesopotamia" not in loc


def test_clean_timeline_caption_style_fixes_obvious_plurals_and_typos() -> None:
    assert clean_timeline_caption_style("a cities was destroyed in the the Aegean") == "Cities were destroyed in the Aegean"
    assert clean_timeline_caption_style("a earthquake damaged Mycenae") == "An earthquake damaged Mycenae"
    assert clean_timeline_caption_style("an bronze palace collapsed 1 years later") == "A bronze palace collapsed 1 year later"


def test_three_new_procedural_broll_templates_render_and_extract_highlight(tmp_path: Path) -> None:
    """Los 3 nuevos templates procedurales (`network_nodes`, `seismic_wave`, `quote_highlight`) renderizan limpiamente."""
    sb, fs, hc = _bronze_age_episode_context()
    scene = Scene(
        scene_id=1,
        chapter_title="Mycenae Earthquake",
        narration_text=(
            "Around 1250 BC, a massive earthquake shattered Mycenae and severed copper trade networks across Cyprus. "
            "Over 40 fortified palaces burned within fifty years."
        ),
        visual_prompt="Bronze Age citadel",
        mood="tense",
        primary_year="1250 BC",
        date_label="1250 BC",
    )

    phrase = extract_quote_highlight_phrase(scene.narration_text, chapter_title=scene.chapter_title)
    assert 4 <= len(phrase.split()) <= 12
    assert any(ch.isdigit() for ch in phrase)

    rendered_bytes: list[bytes] = []
    for idx, shot in enumerate(("network_nodes", "seismic_wave", "quote_highlight")):
        out = render_documentary_plate(
            tmp_path / f"{shot}.png",
            shot_type=shot,  # type: ignore[arg-type]
            theme="urban_archive",
            segment_index=idx,
            width=960,
            height=540,
            scene=scene,
            fact_sheet=fs,
            historical_card=hc,
            story_bible=sb,
        )
        assert out.is_file()
        with Image.open(out) as img:
            assert img.size == (960, 540)
        rendered_bytes.append(out.read_bytes())

    # Los 3 templates deben producir imágenes visualmente distintas
    assert len(set(rendered_bytes)) == 3


def test_visual_director_enforces_no_consecutive_repeat_30pct_cap_and_card_alternation() -> None:
    """Ningún B-roll se repite consecutivamente ni supera 30% de clips de la escena; alterna tarjetas y B-rolls."""
    texts = [
        "Trade networks and copper alliances collapsed across Aegean kingdoms.",
        "Official archive evidence and investigation records document the citadel.",
        "A massive earthquake and seismic tremor shattered Mycenae walls.",
        "Chronology and decades of crisis reshaped the timeline of Anatolia.",
        "Cuneiform tablets recorded 40 ships lost in a single storm.",
        "Municipal ledger and palace register entries fell silent after 1200 BC.",
        "Diplomatic trade routes and merchant networks were completely severed.",
        "Witness reports and archival evidence point to rapid abandonment.",
        "Another seismic shockwave struck the fault line near Tiryns.",
        "Clay tablets inscribed with urgent numbers warned of impending famine.",
    ]
    total_clips = len(texts)
    scene_counts: dict[str, int] = {}
    chosen_sequence: list[str] = []
    prev_shot = None

    for idx, text in enumerate(texts):
        shot = select_next_documentary_shot(
            text,
            segment_index=idx,
            prev_shot=prev_shot,
            recent_shots=chosen_sequence[-4:],  # type: ignore[arg-type]
            scene_shot_counts=scene_counts,
            scene_total_clips=total_clips,
            theme_category="urban_historical",
            has_primary_quote=False,
            distinct_date_count=4,
            has_numeric_data=False,
        )
        assert shot != prev_shot, f"Repetición consecutiva en índice {idx}: {shot}"
        chosen_sequence.append(shot)
        scene_counts[shot] = scene_counts.get(shot, 0) + 1
        prev_shot = shot

    # Ningún template de B-roll puede superar el 30% del total de clips de la escena
    for shot_name, count in scene_counts.items():
        if shot_name in BROLL_PROCEDURAL_SHOT_TYPES:
            assert count / total_clips <= MAX_BROLL_SCENE_SHARE, (
                f"B-roll {shot_name!r} superó el 30% ({count}/{total_clips})"
            )

    # Debe alternar tarjetas de datos y B-rolls procedurales e incluir los nuevos templates semánticos
    assert any(s in DATA_CARD_SHOT_TYPES for s in chosen_sequence)
    assert any(s in BROLL_PROCEDURAL_SHOT_TYPES for s in chosen_sequence)
    assert "network_nodes" in chosen_sequence
    assert "seismic_wave" in chosen_sequence
    assert "quote_highlight" in chosen_sequence


def test_archive_script_prompts_include_non_repetitive_scene_closing_rule() -> None:
    """Los prompts de guion documental incluyen la regla de cierre sin repetir consecuencias."""
    expected = "No cierres una escena resumiendo ni repitiendo consecuencias"
    for rel_path in (
        "prompts/01b_block_writer_archive.md",
        "prompts/es/01b_block_writer_archive.md",
        "prompts/01h_regenerate_scene_archive.md",
        "prompts/es/01h_regenerate_scene_archive.md",
    ):
        text = Path(rel_path).read_text(encoding="utf-8")
        assert expected in text, f"Falta la regla de cierre en {rel_path}"
