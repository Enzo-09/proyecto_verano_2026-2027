"""Tests de regresión para los 5 bugs del render de Flannan Isles en Uncharted Archive."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.metadata_gen import (
    PackageMetadataLLMOutput,
    _sanitize_package_output_after_retry,
    compute_chapters,
    sanitize_documentary_title_suffix,
    validate_documentary_titles,
    validate_titles_individually,
)
from src.models import (
    AudioManifest,
    BlueprintBlock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    Scene,
    SceneTiming,
    ScriptBlueprint,
    ScriptDocument,
)
from src.script_guards import (
    _BLOCKING_QA_GATE_CATEGORIES,
    detect_unverified_fact_sheet_person_names,
    is_unnatural_or_ungrammatical_chapter_title,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config
from src.visual_scenes import (
    SHOT_CYCLE,
    EvidenceCardData,
    evidence_card_content_signature,
    extract_network_topology_node_labels,
    extract_quote_highlight_phrase,
    render_documentary_plate,
    resolve_scene_date_truth,
    sanitize_evidence_bullet,
    validate_archival_date_range,
    validate_evidence_card,
    validate_unique_quote_highlight,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"


def _make_flannan_fact_sheet() -> FactSheet:
    return FactSheet(
        canonical_subject="Flannan Isles Lighthouse Disappearance",
        real_year="1900",
        real_location="Eilean Mòr, Outer Hebrides, Scotland",
        key_people=[
            "James Ducat",
            "Thomas Marshall",
            "Donald MacArthur",
            "Joseph Moore",
            "Robert Muirhead",
        ],
        entities=[
            FactSheetEntity(name="Northern Lighthouse Board", type="institution", verified_role_or_detail="Authority"),
            FactSheetEntity(name="Scotland's Outer Hebrides", type="place", verified_role_or_detail="Archipelago"),
            FactSheetEntity(name="Eilean Mòr", type="place", verified_role_or_detail="Island"),
            FactSheetEntity(name="Hesperus", type="ship", verified_role_or_detail="Relief tender"),
            FactSheetEntity(name="Archtor", type="ship", verified_role_or_detail="Passing steamer"),
        ],
        verified_timeline=[
            FactSheetDate(date="December 15, 1900", event="Steamer Archtor reports lighthouse lamp extinguished."),
            FactSheetDate(date="December 26, 1900", event="Relief tender Hesperus lands Joseph Moore on Eilean Mòr."),
            FactSheetDate(date="December 29, 1900", event="Superintendent Robert Muirhead inspects the empty tower."),
        ],
        confirmed_facts=[
            "Three lighthouse keepers vanished without trace from Eilean Mòr in December 1900.",
            "Two sets of oilskins were missing while one coat remained inside the station.",
        ],
    )


def _make_flannan_blueprint(fact_sheet: FactSheet | None = None) -> ScriptBlueprint:
    fs = fact_sheet or _make_flannan_fact_sheet()
    return ScriptBlueprint(
        working_topic="The Flannan Isles Lighthouse Disappearance of 1900",
        era_and_setting="December 1900, Eilean Mòr, Outer Hebrides, Scotland",
        core_angle="Investigation of the three missing keepers on Eilean Mòr",
        tone_profile="investigative_documentary",
        fact_sheet=fs,
        visual_anchors=["Eilean Mòr lighthouse", "Northern Lighthouse Board ledger", "Hesperus steamer"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Extinguished Light",
                target_words=200,
                purpose="hook_paradox",
                beats=["Steamer Archtor reports dark tower on December 15, 1900."],
            )
        ],
    )


# ---------------------------------------------------------------------------
# 1. Quote card: sin atasco en "The year is 1900" y deduplicación estricta
# ---------------------------------------------------------------------------


def test_quote_highlight_rejects_intro_framing_and_blocks_duplicates_across_cards(tmp_path: Path) -> None:
    scene_1_text = (
        "The year is 1900. On December 15, the passing steamer Archtor spotted the dark lighthouse tower. "
        "No distress rockets rose from the cliffs of Eilean Mòr."
    )
    scene_2_text = (
        "The year is 1900. Relief keeper Joseph Moore climbed the stone stairs on December 26. "
        "Inside the kitchen, the clocks had stopped and a single chair lay overturned."
    )

    used_quotes: set[str] = set()
    q1 = extract_quote_highlight_phrase(
        scene_1_text,
        segment_index=0,
        exclude_phrases=used_quotes,
        strict_unique=True,
    )
    assert q1
    assert "the year is 1900" not in q1.lower()
    used_quotes.add(q1)

    # Validar que un duplicado exacto o muy similar queda bloqueado determinísticamente
    assert validate_unique_quote_highlight(q1, used_quotes) is False

    # La segunda escena debe extraer una frase única distinta
    q2 = extract_quote_highlight_phrase(
        scene_2_text,
        segment_index=1,
        exclude_phrases=used_quotes,
        strict_unique=True,
    )
    assert q2
    assert "the year is 1900" not in q2.lower()
    assert q2.casefold() != q1.casefold()
    assert validate_unique_quote_highlight(q2, used_quotes) is True

    # Si todas las frases de una escena ya fueron usadas, strict_unique=True devuelve ""
    exhausted_used = {q1, "On December 15, the passing steamer Archtor spotted the dark lighthouse tower", "No distress rockets rose from the cliffs of Eilean Mòr"}
    q_dup = extract_quote_highlight_phrase(
        scene_1_text,
        segment_index=2,
        exclude_phrases=exhausted_used,
        strict_unique=True,
    )
    assert q_dup == ""

    # render_documentary_plate registra la cita en used_quote_highlights
    plate_used: set[str] = set()
    out_png = render_documentary_plate(
        tmp_path / "quote.png",
        shot_type="quote_highlight",
        theme="maritime",
        segment_index=1,
        width=1280,
        height=720,
        scene_text=scene_2_text,
        chapter_title="The Empty Tower",
        used_quote_highlights=plate_used,
    )
    assert out_png.is_file()
    assert len(plate_used) == 1
    assert all("the year is 1900" not in p.lower() for p in plate_used)


# ---------------------------------------------------------------------------
# 2. Network Topology sin truncamiento, Evidence File y 2 nuevos templates
# ---------------------------------------------------------------------------


def test_network_topology_preserves_full_entity_labels_without_truncation(tmp_path: Path) -> None:
    fs = _make_flannan_fact_sheet()
    scene_text = (
        "The Northern Lighthouse Board maintained the beacon on Scotland's Outer Hebrides. "
        "Relief tender Hesperus departed for Eilean Mòr."
    )
    labels = extract_network_topology_node_labels(
        chapter_title="The Extinguished Light",
        scene_text=scene_text,
        fact_sheet=fs,
        max_nodes=5,
    )
    assert "Northern Lighthouse Board" in labels
    assert "Scotland's Outer Hebrides" in labels

    out_png = render_documentary_plate(
        tmp_path / "network.png",
        shot_type="network_nodes",
        theme="maritime",
        segment_index=0,
        width=1280,
        height=720,
        scene_text=scene_text,
        fact_sheet=fs,
    )
    assert out_png.is_file()
    with Image.open(out_png) as img:
        assert img.size == (1280, 720)


def test_evidence_file_blocks_intro_bullets_duplicates_and_hallucinated_date_ranges() -> None:
    # 1) Intro narrative sentences prohibidas como bullets de KEY EVIDENCE
    assert sanitize_evidence_bullet("The year is 1900 and winter storms strike the Scottish coast.") is None
    assert sanitize_evidence_bullet("The story begins on a cold December night in the Hebrides.") is None
    assert sanitize_evidence_bullet(
        "Steamer Archtor logged that the Eilean Mòr beacon remained dark on December 15."
    ) is not None

    # 2) Validación de rangos de fechas en encabezado (bloquear 1895–2025 y años futuros)
    assert validate_archival_date_range("1895–2025") is not None
    assert validate_archival_date_range("1900–2099") is not None
    assert validate_archival_date_range("DECEMBER 1900") is None
    assert validate_archival_date_range("1899–1901") is None

    bad_card = EvidenceCardData(
        file_number=1,
        subject_header="FLANNAN ISLES",
        title="The Empty Lighthouse",
        date="1895–2025",
        location="Eilean Mòr, Scotland",
        subjects="James Ducat, Thomas Marshall",
        status="UNRESOLVED",
        key_evidence=[
            "The year is 1900 and winter storms surround the remote Scottish lighthouse.",
        ],
        excerpt_label="",
        excerpt_text="",
    )
    ok, reasons = validate_evidence_card(bad_card)
    assert ok is False
    assert any("narrative intro" in r for r in reasons)
    assert any("1895–2025" in r or "hallucinated modern-end" in r for r in reasons)

    # 3) Deduplicación determinística de Evidence File con contenido idéntico
    valid_card = EvidenceCardData(
        file_number=1,
        subject_header="FLANNAN ISLES",
        title="Stopped Clocks Inside",
        date="DECEMBER 26, 1900",
        location="Eilean Mòr, Scotland",
        subjects="Joseph Moore",
        status="UNRESOLVED",
        key_evidence=[
            "Joseph Moore found the entrance gate and main door closed on December 26.",
            "Two sets of oilskins were missing while one coat hung inside the kitchen.",
        ],
        excerpt_label="",
        excerpt_text="",
    )
    seen_sigs: set[str] = set()
    ok1, reasons1 = validate_evidence_card(valid_card, seen_signatures=seen_sigs)
    assert ok1 is True, reasons1
    seen_sigs.add(evidence_card_content_signature(valid_card))

    dup_card = valid_card.model_copy(update={"file_number": 2}) if hasattr(valid_card, "model_copy") else EvidenceCardData(
        file_number=2,
        subject_header=valid_card.subject_header,
        title=valid_card.title,
        date=valid_card.date,
        location=valid_card.location,
        subjects=valid_card.subjects,
        status=valid_card.status,
        key_evidence=list(valid_card.key_evidence),
        excerpt_label="",
        excerpt_text="",
    )
    ok2, reasons2 = validate_evidence_card(dup_card, seen_signatures=seen_sigs)
    assert ok2 is False
    assert any("duplicate evidence_card content" in r for r in reasons2)

    # 4) resolve_scene_date_truth descarta date_label alucinado "1895–2025" y usa el año real del bloque
    scene_bad_date = Scene(
        scene_id=1,
        chapter_title="The Dark Beacon",
        narration_text="On December 15, 1900, the steamer Archtor passed the Flannan Isles and saw no light.",
        visual_prompt="Dark lighthouse on stormy island",
        mood="mysterious",
        date_label="1895–2025",
        primary_year="1895–2025",
    )
    yr, dt = resolve_scene_date_truth(scene=scene_bad_date)
    assert "2025" not in yr
    assert "2025" not in dt
    assert "1900" in yr or "1900" in dt


def test_two_new_visual_templates_registered_and_render_cleanly(tmp_path: Path) -> None:
    assert "chronology_strip" in SHOT_CYCLE
    assert "telegram_transcript" in SHOT_CYCLE

    bp = _make_flannan_blueprint()
    used_quotes: set[str] = set()
    for shot in ("chronology_strip", "telegram_transcript"):
        out_path = render_documentary_plate(
            tmp_path / f"{shot}.png",
            shot_type=shot,
            theme="maritime",
            segment_index=2,
            width=1280,
            height=720,
            blueprint=bp,
            fact_sheet=bp.fact_sheet,
            scene_text="On December 26, 1900, Captain Holman sent an urgent telegram to the Northern Lighthouse Board.",
            chapter_title="The Telegram from Stornoway",
            used_quote_highlights=used_quotes,
        )
        assert out_path.is_file()
        with Image.open(out_path) as img:
            assert img.size == (1280, 720)


# ---------------------------------------------------------------------------
# 3. Verificación estricta de nombres históricos contra fact_sheet en QA
# ---------------------------------------------------------------------------


def test_fact_sheet_person_verification_blocks_invented_keeper_names() -> None:
    assert "unverified_historical_person" in _BLOCKING_QA_GATE_CATEGORIES
    channel_cfg, _ = load_channel_config("horror_nosleep_en", channels_dir=CHANNELS_DIR)
    bp = _make_flannan_blueprint()

    # Guion con nombres reales del fact_sheet -> 0 errores de persona no verificada
    verified_script = ScriptDocument(
        job_id="20261231_001",
        channel_id="horror_nosleep_en",
        title="The Flannan Isles Lighthouse Disappearance of 1900",
        language="en",
        target_duration_sec=720,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Extinguished Light",
                narration_text=(
                    "In December 1900, James Ducat, Thomas Marshall, and Donald MacArthur manned the lighthouse "
                    "on Eilean Mòr for the Northern Lighthouse Board."
                ),
                visual_prompt="Stormy Scottish lighthouse at dusk",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Arrival of the Hesperus",
                narration_text=(
                    "On December 26, 1900, relief keeper Joseph Moore landed from the Hesperus and found "
                    "the tower deserted before Robert Muirhead arrived to investigate."
                ),
                visual_prompt="Empty lighthouse kitchen",
                mood="tense",
            ),
        ],
    )
    assert (
        detect_unverified_fact_sheet_person_names(
            verified_script.scenes,
            fact_sheet=bp.fact_sheet,
            channel_mode="archive_documentary",
        )
        == []
    )

    # Guion que inventa nombres falsos de fareros ("John MacLeod", "William Grant") incluso en Escena 1 -> ERROR bloqueante
    hallucinated_script = verified_script.model_copy(
        update={
            "scenes": [
                Scene(
                    scene_id=1,
                    chapter_title="The Extinguished Light",
                    narration_text=(
                        "In December 1900, keepers John MacLeod and William Grant vanished from Eilean Mòr "
                        "without leaving a single entry in the logbook."
                    ),
                    visual_prompt="Stormy Scottish lighthouse",
                    mood="mysterious",
                )
            ]
        }
    )
    unv_hits = detect_unverified_fact_sheet_person_names(
        hallucinated_script.scenes,
        fact_sheet=bp.fact_sheet,
        channel_mode="archive_documentary",
    )
    flagged_names = {name for _, name, _ in unv_hits}
    assert "John MacLeod" in flagged_names
    assert "William Grant" in flagged_names

    qa_report = run_script_console_qa_gate(
        hallucinated_script,
        channel_cfg=channel_cfg,
        blueprint=bp,
        requested_topic="Flannan Isles Lighthouse Disappearance",
    )
    assert any(f.category == "unverified_historical_person" for f in qa_report.errors)


# ---------------------------------------------------------------------------
# 4. Limpieza de capítulos ("Compound Record N", años) y sufijos de títulos
# ---------------------------------------------------------------------------


def test_chapter_qa_and_packaging_block_compound_record_and_inconsistent_years() -> None:
    assert is_unnatural_or_ungrammatical_chapter_title("Compound Record 1") is not None
    assert is_unnatural_or_ungrammatical_chapter_title("Compound Record 4") is not None
    assert is_unnatural_or_ungrammatical_chapter_title("1900: Compound Record 2") is not None
    assert (
        is_unnatural_or_ungrammatical_chapter_title("2025: The Final Log", event_years=[1900])
        is not None
    )
    assert (
        is_unnatural_or_ungrammatical_chapter_title("1810: Early Storm", event_years=[1900])
        is not None
    )
    assert (
        is_unnatural_or_ungrammatical_chapter_title("The Extinguished Light", event_years=[1900])
        is None
    )

    script = ScriptDocument(
        job_id="20261231_002",
        channel_id="horror_nosleep_en",
        title="The Flannan Isles Disappearance of 1900",
        language="en",
        target_duration_sec=600,
        scenes=[
            Scene(scene_id=1, chapter_title="The Extinguished Light", narration_text="Text 1.", visual_prompt="P1", mood="mysterious"),
            Scene(scene_id=2, chapter_title="Compound Record 1", narration_text="Text 2.", visual_prompt="P2", mood="mysterious"),
            Scene(scene_id=3, chapter_title="2025: Modern Echoes", narration_text="Text 3.", visual_prompt="P3", mood="mysterious"),
            Scene(scene_id=4, chapter_title="Robert Muirhead's Inspection", narration_text="Text 4.", visual_prompt="P4", mood="tense"),
        ],
    )
    manifest = AudioManifest(
        voice_clean_path="runs/x/03_voice_clean.wav",
        master_audio_path="runs/x/03_master.wav",
        duration_sec=600.0,
        lufs_measured=-16.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=150000),
            SceneTiming(scene_id=2, start_ms=150000, end_ms=300000),
            SceneTiming(scene_id=3, start_ms=300000, end_ms=450000),
            SceneTiming(scene_id=4, start_ms=450000, end_ms=600000),
        ],
    )
    chapters = compute_chapters(script, manifest)
    titles = [ch.title for ch in chapters]
    assert "The Extinguished Light" in titles
    assert "Robert Muirhead's Inspection" in titles
    assert all("Compound Record" not in t for t in titles)
    assert all("2025" not in t for t in titles)


def test_uncharted_archive_rejects_sleep_history_suffix_and_replaces_with_documentary_suffix() -> None:
    channel_cfg, _ = load_channel_config("horror_nosleep_en", channels_dir=CHANNELS_DIR)
    bp = _make_flannan_blueprint()

    bad_titles = [
        "The Flannan Isles Disappearance | Sleep History",
        "What Happened on Eilean Mòr? | Bedtime History",
    ]
    doc_errors = validate_documentary_titles(bad_titles, channel_cfg)
    assert len(doc_errors) == 2

    indiv_errors = validate_titles_individually(bad_titles, channel_cfg, blueprint=bp)
    assert 0 in indiv_errors and 1 in indiv_errors

    assert sanitize_documentary_title_suffix(bad_titles[0], index=0) == "The Flannan Isles Disappearance | Dark History"
    assert sanitize_documentary_title_suffix(bad_titles[1], index=1) == "What Happened on Eilean Mòr? | Unexplained Mystery"
    assert sanitize_documentary_title_suffix(bad_titles[0], index=2) == "The Flannan Isles Disappearance | Historical Archive"

    raw_output = PackageMetadataLLMOutput(
        title="The Flannan Isles Mystery | Sleep History",
        title_variants=[
            "What Happened to the Flannan Isles Keepers? | Bedtime History",
            "The 1900 Eilean Mòr Lighthouse Vanishing | Sleep History",
            "Inside the Empty Flannan Isles Tower",
            "1900 Flannan Isles Case | Dark History",
        ],
        thumbnail_eyebrow="1900 · OUTER HEBRIDES",
        thumbnail_hook="THREE KEEPERS VANISHED",
        thumbnail_anchor_entities=["Flannan Isles", "Eilean Mòr"],
        thumbnail_bg_prompt="Stormy Scottish lighthouse at dusk on a rocky island",
        description="In December 1900, three lighthouse keepers vanished from Eilean Mòr.",
        tags=["flannan isles", "dark history", "unexplained mystery"],
    )
    sanitized = _sanitize_package_output_after_retry(
        raw_output,
        channel_cfg=channel_cfg,
        blueprint=bp,
        script_title="The Flannan Isles Disappearance of 1900",
    )
    all_final_titles = [sanitized.title, *sanitized.title_variants]
    for title in all_final_titles:
        assert "sleep history" not in title.lower()
        assert "bedtime history" not in title.lower()
    assert sanitized.title.endswith("| Dark History")
    assert sanitized.title_variants[0].endswith("| Unexplained Mystery")
    assert sanitized.title_variants[1].endswith("| Historical Archive")
