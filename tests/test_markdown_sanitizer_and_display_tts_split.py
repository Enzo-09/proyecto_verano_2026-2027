"""Tests unitarios para sanitización Markdown post-LLM, separación display_text/tts_text,
diccionario fonético extensible e higiene de cues de subtítulos.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.models import Scene, ScriptDocument, TimestampsDocument, WordTimestamp
from src.script_guards import (
    DeterministicQAGateError,
    enforce_no_markdown_in_text,
    enforce_script_qa_gate,
    run_script_console_qa_gate,
)
from src.subtitles import (
    align_timestamps_with_script,
    check_subtitles_file_for_markdown,
    compile_ass_subtitles,
    compile_srt_captions,
    group_words_for_documentary_ass,
    group_words_for_srt,
    resolve_subtitle_style,
)
from src.tts_text_normalizer import (
    build_tts_text,
    clear_tts_phonetic_hooks,
    detect_markdown_syntax,
    load_pronunciation_lexicon,
    normalize_spelled_english_dates_to_digits,
    register_tts_phonetic_hook,
    sanitize_display_text,
    strip_markdown_formatting,
)
from src.visual_scenes import (
    EvidenceCardData,
    build_evidence_card_data,
    extract_documentary_overlay,
    sanitize_evidence_bullet,
    validate_evidence_card,
    validate_timeline_entries,
)

stage_script = importlib.import_module("src.stages.01_script")
stage_video = importlib.import_module("src.stages.03_video")

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Sanitizador determinístico post-LLM (Markdown + posesivos)
# ---------------------------------------------------------------------------


def test_strip_markdown_handles_italics_bold_possessives_code_quotes_and_links() -> None:
    raw = (
        "# Chapter Heading\n"
        "> Quoted from [*Il Piccolo*](https://example.org/archive) in 1940.\n\n"
        "Investigators cited *Il Piccolo*'s report alongside **Ourang Medan**'s distress call, "
        "_De locomotief_'s archive, __Silver Star__, and `City of Baltimore`."
    )
    cleaned = strip_markdown_formatting(raw)

    assert "*" not in cleaned
    assert "`" not in cleaned
    assert "#" not in cleaned
    assert ">" not in cleaned
    assert "](" not in cleaned
    assert "_De locomotief_" not in cleaned
    assert "__Silver Star__" not in cleaned
    assert "Il Piccolo's report" in cleaned
    assert "Ourang Medan's distress call" in cleaned
    assert "De locomotief's archive" in cleaned
    assert "Silver Star" in cleaned
    assert "City of Baltimore" in cleaned
    assert "Quoted from Il Piccolo in 1940." in cleaned
    assert detect_markdown_syntax(cleaned) == []


def test_sanitize_script_document_cleans_all_visible_fields_and_keeps_digits() -> None:
    dirty_script = ScriptDocument(
        job_id="20261227_md_test",
        channel_id="horror_nosleep_en",
        title="The Mystery of *Ourang Medan*",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="**June fifth, nineteen forty-seven** — *Il Piccolo*",
                narration_text=(
                    "On June fifth, nineteen forty-seven, two merchant vessels—the *City of Baltimore* "
                    "and the *Silver Star*—received a distress signal. "
                    "Initial reports surfaced in Italy as early as nineteen forty through *Il Piccolo*'s "
                    "coverage, later echoed by _De locomotief_ and [archival logs](https://example.com)."
                ),
                visual_prompt="Dark maritime archive",
                mood="mysterious",
                evidence_bullets=[
                    "Initial reports emerged via *Il Piccolo*'s coverage as early as nineteen forty.",
                    "The **City of Baltimore** received a fragmented distress call on June fifth, nineteen forty-seven.",
                ],
            )
        ],
    )

    clean_script = stage_script.sanitize_script_document(dirty_script)
    scene = clean_script.scenes[0]

    # Cero asteriscos ni Markdown en ningún campo del script final
    assert "*" not in clean_script.title
    assert clean_script.title == "The Mystery of Ourang Medan"
    assert scene.chapter_title is not None
    assert "*" not in scene.chapter_title
    assert "June 5, 1947" in scene.chapter_title
    assert "*" not in scene.narration_text
    assert "_" not in scene.narration_text
    assert "](" not in scene.narration_text
    assert "Il Piccolo's" in scene.narration_text
    assert "De locomotief" in scene.narration_text
    assert "City of Baltimore" in scene.narration_text

    # Dígitos normales en display_text (nunca deletreados en palabras)
    assert "June 5, 1947" in scene.narration_text
    assert "1940" in scene.narration_text
    assert "nineteen forty" not in scene.narration_text.lower()
    assert "june fifth" not in scene.narration_text.lower()

    for bullet in scene.evidence_bullets:
        assert "*" not in bullet
        assert "nineteen forty" not in bullet.lower()
        assert detect_markdown_syntax(bullet) == []
    assert any("1940" in b for b in scene.evidence_bullets)
    assert any("June 5, 1947" in b for b in scene.evidence_bullets)


# ---------------------------------------------------------------------------
# 2. QA gate determinístico rechaza cualquier Markdown remanente
# ---------------------------------------------------------------------------


def test_qa_gate_rejects_markdown_in_script_subtitles_and_graphic_cards(tmp_path: Path) -> None:
    # A) Script con asteriscos en narration_text y evidence_bullets
    bad_script = ScriptDocument(
        job_id="20261227_qa_md",
        channel_id="horror_nosleep_en",
        title="Ourang Medan Investigation",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Early Reports",
                narration_text=(
                    "Reports from *Il Piccolo* in 1940 described a ship adrift in the Malacca Strait. "
                    "Officials examined maritime logs and coastal dispatches across Southeast Asia."
                ),
                visual_prompt="Archive desk",
                mood="mysterious",
                evidence_bullets=["Coverage appeared in _De locomotief_ during 1948."],
            )
        ],
    )
    report = run_script_console_qa_gate(bad_script, test_mode=True)
    assert any(err.category == "markdown_syntax" for err in report.errors)
    with pytest.raises(DeterministicQAGateError, match="markdown_syntax"):
        enforce_script_qa_gate("20261227_qa_md", report, stage_label="PRE-TTS")

    # Helper genérico
    with pytest.raises(DeterministicQAGateError, match="MARKDOWN_SYNTAX_ERROR"):
        enforce_no_markdown_in_text("Read _De locomotief_ archive", context="subtitle")

    # B) Evidence Card con Markdown
    bad_card = EvidenceCardData(
        file_number=1,
        subject_header="OURANG MEDAN",
        title="1940 — *Il Piccolo* Report",
        date="1940",
        location="TRIESTE",
        subjects="Silvio Scherli",
        status="DISPUTED",
        key_evidence=["Initial coverage appeared in *Il Piccolo* during 1940."],
        excerpt_label="",
        excerpt_text="",
    )
    ok_card, card_reasons = validate_evidence_card(bad_card)
    assert not ok_card
    assert any("Markdown" in r for r in card_reasons)

    # C) Timeline con Markdown
    ok_tl, tl_reasons = validate_timeline_entries(
        [
            ("1940", "Initial report in *Il Piccolo*"),
            ("1948", "Article published in _De locomotief_"),
        ]
    )
    assert not ok_tl
    assert any("Markdown" in r for r in tl_reasons)

    # D) Subtítulos `.ass` y `.srt` con Markdown rechazados antes del burn-in
    ass_path = tmp_path / "04_subtitles.ass"
    ass_path.write_text(
        "[Events]\nDialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,Reports in *Il Piccolo* surfaced.\n",
        encoding="utf-8",
    )
    srt_path = tmp_path / "05_captions.srt"
    srt_path.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nReports in *Il Piccolo* surfaced.\n",
        encoding="utf-8",
    )
    assert check_subtitles_file_for_markdown(ass_path)
    assert check_subtitles_file_for_markdown(srt_path)
    with pytest.raises(RuntimeError, match="MARKDOWN_SYNTAX_ERROR"):
        stage_video.validate_subtitles_for_burn_in(ass_path, srt_path)


# ---------------------------------------------------------------------------
# 3. Separación estricta display_text vs tts_text + diccionario fonético
# ---------------------------------------------------------------------------


def test_display_text_preserves_digits_while_ephemeral_tts_text_expands_and_applies_phonetics() -> None:
    raw_llm = (
        "On June fifth, nineteen forty-seven, *Il Piccolo*'s editor reviewed "
        "1940 dispatches about the *Ourang Medan* and *De locomotief*."
    )
    display_text = sanitize_display_text(raw_llm, language="en")

    # display_text: dígitos normales, cero asteriscos, posesivo limpio, sin mutar a fonética
    assert display_text == (
        "On June 5, 1947, Il Piccolo's editor reviewed 1940 dispatches about the Ourang Medan and De locomotief."
    )
    assert "*" not in display_text
    assert "June 5, 1947" in display_text
    assert "1940" in display_text
    assert "Eel Pee-koh-loh" not in display_text

    # tts_text: copia efímera con expansión de fechas/años y diccionario fonético + hook extensible
    lexicon = load_pronunciation_lexicon("en", lexicon_path=REPO_ROOT / "config" / "pronunciation_lexicon.json")
    try:
        register_tts_phonetic_hook(
            lambda txt, lang: txt.replace("editor", "eh-dih-tor") if lang.startswith("en") else txt
        )
        tts_text = build_tts_text(display_text, language="en", phonetic_lexicon=lexicon)
    finally:
        clear_tts_phonetic_hooks()

    assert "June fifth, nineteen forty-seven" in tts_text
    assert "nineteen forty" in tts_text
    assert "Eel Pee-koh-loh's" in tts_text
    assert "Oo-rahng Meh-dahn" in tts_text
    assert "Duh loh-koh-moh-teef" in tts_text
    assert "eh-dih-tor" in tts_text
    assert "*" not in tts_text

    # display_text jamás fue mutado
    assert "June 5, 1947" in display_text
    assert "1940" in display_text
    assert "Il Piccolo's" in display_text


def test_normalize_spelled_english_dates_to_digits_preserves_non_year_quantities() -> None:
    text = "In nineteen forty, two thousand soldiers marched, and in two thousand four records opened."
    converted = normalize_spelled_english_dates_to_digits(text)
    assert "In 1940," in converted
    assert "two thousand soldiers" in converted
    assert "in 2004 records" in converted


def test_evidence_card_and_hud_use_display_text_with_digits_and_zero_markdown() -> None:
    bullet = sanitize_evidence_bullet(
        "Initial reports emerged via *Il Piccolo*'s coverage as early as nineteen forty."
    )
    assert bullet is not None
    assert "*" not in bullet
    assert "Il Piccolo's" in bullet
    assert "1940" in bullet
    assert "nineteen forty" not in bullet.lower()

    card = build_evidence_card_data(
        file_number=1,
        scene_text="On June fifth, nineteen forty-seven, *City of Baltimore* logged a distress call.",
        chapter_title="June 5, 1947 — *City of Baltimore*",
        evidence_bullets=[
            "The *City of Baltimore* received a distress signal on June fifth, nineteen forty-seven.",
            "Reports in *Il Piccolo*'s archive dated back to nineteen forty.",
        ],
    )
    ok_card, reasons = validate_evidence_card(card)
    assert ok_card, reasons
    assert "*" not in card.title
    assert all("*" not in b for b in card.key_evidence)
    assert all("nineteen forty" not in b.lower() for b in card.key_evidence)

    hud = extract_documentary_overlay(
        'In nineteen forty, *Il Piccolo* printed "SOS from the Straits of Malacca".'
    )
    assert hud is not None
    assert "*" not in hud.primary_text
    assert "*" not in hud.secondary_text


# ---------------------------------------------------------------------------
# 4. Higiene de subtítulos (sin artículos/preposiciones huérfanos y cero `*`)
# ---------------------------------------------------------------------------


def test_subtitle_cue_hygiene_avoids_orphan_articles_prepositions_and_asterisks(tmp_path: Path) -> None:
    # Simula el caso real: Whisper escuchó "June fifth, nineteen forty-seven" mientras display_text tiene "June 5, 1947"
    display_script = (
        "On June 5, 1947, two merchant vessels—the *City of Baltimore* and the *Silver Star*—received "
        "a distress signal for help through *Il Piccolo*'s archive."
    )
    whisper_words = [
        WordTimestamp(word=w, start_ms=i * 250, end_ms=(i + 1) * 250, probability=0.95)
        for i, w in enumerate(
            [
                "On", "June", "fifth,", "nineteen", "forty-seven,",
                "two", "merchant", "vessels", "the", "City", "of", "Baltimore",
                "and", "the", "Silver", "Star", "received", "a", "distress",
                "signal", "for", "help", "through", "Il", "Piccolo's", "archive.",
            ]
        )
    ]
    raw_ts = TimestampsDocument(language="en", words=whisper_words)
    aligned = align_timestamps_with_script(raw_ts, display_script)

    aligned_text = " ".join(w.word for w in aligned.words)
    assert "*" not in aligned_text
    assert "June 5, 1947" in aligned_text
    assert "nineteen forty-seven" not in aligned_text.lower()
    assert "Il Piccolo's" in aligned_text

    # Rebalanceo de cues en SRT: ningún cue termina en "vessels—the", "the", "for", "through", "a", "of"
    srt_groups = group_words_for_srt(aligned.words, max_words=6, max_chars=30, pause_break_ms=500)
    for group in srt_groups[:-1]:
        cue_text = " ".join(w.word for w in group).strip()
        assert not cue_text.lower().endswith("—the"), f"Cue dejó '—the' huérfano: {cue_text!r}"
        last_word = cue_text.split()[-1].strip(",;:—–").lower()
        assert last_word not in {"the", "a", "an", "for", "through", "of", "and"}, (
            f"Cue terminó con palabra huérfana '{last_word}': {cue_text!r}"
        )

    # También en ASS documental
    ass_groups = group_words_for_documentary_ass(aligned.words, max_chars_per_line=26, max_lines=1, max_words=6)
    for group in ass_groups[:-1]:
        cue_text = " ".join(w.word for w in group).strip()
        assert not cue_text.lower().endswith("—the"), f"ASS cue dejó '—the' huérfano: {cue_text!r}"
        last_word = cue_text.split()[-1].strip(",;:—–").lower()
        assert last_word not in {"the", "a", "an", "for", "through", "of", "and"}, (
            f"ASS cue terminó con palabra huérfana '{last_word}': {cue_text!r}"
        )

    # Compilación final SRT y ASS: cero asteriscos y pasa validate_subtitles_for_burn_in
    srt_out = tmp_path / "05_captions.srt"
    ass_out = tmp_path / "04_subtitles.ass"
    compile_srt_captions(aligned, srt_out, max_words=6, max_chars=30)
    compile_ass_subtitles(aligned, resolve_subtitle_style(channel_mode="archive_documentary"), ass_out)

    srt_content = srt_out.read_text(encoding="utf-8")
    ass_content = ass_out.read_text(encoding="utf-8")
    assert "*" not in srt_content
    assert "*" not in ass_content
    assert "June 5, 1947" in srt_content
    assert "June 5, 1947" in ass_content
    assert "Il Piccolo's" in srt_content
    assert check_subtitles_file_for_markdown(srt_out) == []
    assert check_subtitles_file_for_markdown(ass_out) == []
    stage_video.validate_subtitles_for_burn_in(ass_out, srt_out)
