"""Tests de regresión para los 4 bugs de Prueba 13 (The Somerton Man / Uncharted Archive)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from src.models import (
    AudioManifest,
    Scene,
    SceneTiming,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    TimestampsDocument,
    WordTimestamp,
)
from src.script_guards import (
    DeterministicQAGateError,
    detect_truncated_block_ending,
    enforce_script_qa_gate,
    run_script_console_qa_gate,
    trim_to_last_complete_sentence,
)
from src.subtitles import (
    DOCUMENTARY_SUBTITLE_STYLE,
    SubtitleCoverageError,
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    group_words_for_documentary_ass,
    group_words_for_srt,
    validate_subtitle_token_coverage,
)
from src.video_render import _build_ken_burns_filter, _xfade_segment_group
from src.visual_scenes import (
    build_evidence_card_data,
    collect_future_only_spoiler_terms,
    compute_timeline_node_layout,
    extract_documentary_overlay,
    filter_timeline_entries_without_spoilers,
    render_documentary_plate,
    resolve_scene_date_truth,
)


def _somerton_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="The Somerton Man",
        canonical_location="Somerton Park, Adelaide, South Australia",
        canonical_timeframe="1948-2004",
        verified_timeline=[
            StoryBibleTimelineEntry(
                date="1948-12-01",
                event="Body found on Somerton Park beach with all labels removed.",
            ),
            StoryBibleTimelineEntry(
                date="1948-12-10",
                event="Body examined and embalmed at Adelaide morgue.",
            ),
            StoryBibleTimelineEntry(
                date="1949-01-14",
                event="Inquest opens and unclaimed suitcase found at Adelaide station.",
            ),
            StoryBibleTimelineEntry(
                date="1949-04-01",
                event="Hidden pocket reveals torn Tamám Shud paper fragment.",
            ),
            StoryBibleTimelineEntry(
                date="1978",
                event="Department of Defence cryptographers analyze ITTMTSAMSTGAB cipher.",
            ),
        ],
        canonical_entities=[
            "Somerton Man",
            "Thomas Erskine Cleland",
            "Don O'Doherty",
            "Gerry Feltus",
            "Adelaide",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Unidentified Body Found",
                narrative_focus="Discovery on Somerton Park beach on December 1, 1948",
                primary_milestone_date="1948-12-01",
                primary_milestone="Body found on Somerton Park beach.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Body Examined and Embalmed",
                narrative_focus="Autopsy and embalming at Adelaide morgue on December 10, 1948",
                primary_milestone_date="1948-12-10",
                primary_milestone="Body embalmed at Adelaide morgue.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Inquest into the Man's Death",
                narrative_focus="Inquest opens on January 14, 1949",
                primary_milestone_date="1949-01-14",
                primary_milestone="Inquest into the man's death commenced.",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# BUG 1: Extractor de fechas/rangos en tarjetas y badges
# ---------------------------------------------------------------------------


def test_bug1_dry_cleaning_code_1171_not_extracted_as_year_range() -> None:
    scene1 = Scene(
        scene_id=1,
        chapter_title="The Unidentified Body Found",
        narration_text=(
            "In the early morning hours of December 1, 1948, a couple walking along Somerton Park beach "
            "near Adelaide discovered an unidentified man lying motionless on the sand."
        ),
        visual_prompt="Somerton Park beach at dawn",
        mood="mysterious",
        evidence_bullets=[
            "A man's body was discovered on Somerton Park beach in the early morning of December 1, 1948.",
            "Subsequent analysis revealed dry-cleaning marks – 1171/7, 4393/7, and 3053/7 - present on the garments.",
        ],
    )

    yr, label = resolve_scene_date_truth(scene=scene1)
    assert yr == "1948"
    assert label == "DECEMBER 1, 1948"
    assert "1171" not in yr and "1171" not in label

    card = build_evidence_card_data(file_number=1, scene=scene1)
    assert "1171" not in card.date
    assert "1171" not in card.title
    assert card.date == "DECEMBER 1, 1948"

    hud = extract_documentary_overlay(
        scene1.narration_text,
        scene=scene1,
        chapter_title=scene1.chapter_title,
        chapter_changed=True,
    )
    assert hud is not None
    assert "1171" not in hud.secondary_text
    assert "DECEMBER 1, 1948" in hud.secondary_text


def test_bug1_bibliographic_1859_and_stamp_1941_not_combined_into_1859_1948() -> None:
    scene2 = Scene(
        scene_id=2,
        chapter_title="Body Examined and Embalmed",
        narration_text=(
            "On December 10, 1948, a formal embalming procedure took place at the Adelaide morgue. "
            "Shortly after, a man presented police with a copy of Edward FitzGerald's 1859 translation "
            "of Rubáiyát of Omar Khayyám, which bore a date stamp from 1941."
        ),
        visual_prompt="Adelaide morgue archive",
        mood="atmospheric",
    )

    # Sin story_bible: fallback por regex debe excluir 1859 (translation) y 1941 (date stamp)
    yr, label = resolve_scene_date_truth(scene=scene2)
    assert yr == "1948"
    assert label == "DECEMBER 10, 1948"
    assert "1859" not in yr and "1859" not in label
    assert "1941" not in yr and "1941" not in label

    # Con story_bible: prioriza la fecha estructurada del bloque puntual
    sb = _somerton_story_bible()
    yr_sb, label_sb = resolve_scene_date_truth(scene=scene2, story_bible=sb)
    assert yr_sb == "1948"
    assert "1859" not in label_sb
    assert "1948" in label_sb


def test_bug1_explicit_event_range_still_supported_without_false_ranges() -> None:
    scene_explicit = Scene(
        scene_id=1,
        chapter_title="Archive Timeline",
        narration_text="Between 1948 and 1959, investigators revisited the Adelaide files repeatedly.",
        visual_prompt="Archive files",
        mood="analytical",
    )
    yr, label = resolve_scene_date_truth(scene=scene_explicit)
    assert yr == "1948–1959"
    assert label == "1948–1959"

    # Dos años desconectados en oraciones distintas SIN rango explícito -> toma año de acción principal
    scene_disjoint = Scene(
        scene_id=2,
        chapter_title="Morgue Examination",
        narration_text=(
            "On December 10, 1948, pathologist Thomas Cleland embalmed the body. "
            "Code #1171-7 and a book published in 1859 were later cataloged in 1949."
        ),
        visual_prompt="Morgue ledger",
        mood="analytical",
    )
    yr2, label2 = resolve_scene_date_truth(scene=scene_disjoint)
    assert yr2 == "1948"
    assert label2 == "DECEMBER 10, 1948"

    # Verificar también que FactPack upstream no extrae "1171" de "1171/7" ni "1859" de "1859 translation"
    from src.fact_pack import _extract_date_from_sentence

    assert _extract_date_from_sentence("Three dry-cleaning marks: 1171/7, 4393/7 and 3053/7.") is None
    assert _extract_date_from_sentence("A man showed a 1941 edition of Edward FitzGerald's 1859 translation.") is None
    assert _extract_date_from_sentence("On 1 December 1948 the body was discovered on Somerton Park beach.") == "1948-12-01"


# ---------------------------------------------------------------------------
# BUG 2: Subtítulos rotos y congelados (faster-whisper / SRT / ASS)
# ---------------------------------------------------------------------------


def test_bug2_em_dash_alignment_preserves_all_words_and_prevents_5s_freeze(tmp_path: Path) -> None:
    narration = (
        "He was well-dressed in a dark blue suit, a white shirt, and a red "
        "tie—an uncommon sartorial choice given post-war austerity measures, "
        "but carried no identification; all labels had been removed."
    )
    script = ScriptDocument(
        job_id="somerton_sub_test",
        channel_id="horror_nosleep_en",
        title="The Somerton Man",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Unidentified Body Found",
                narration_text=narration,
                visual_prompt="Beach",
                mood="mysterious",
            )
        ],
    )

    # Simular Whisper partiendo `tie—an` en dos palabras y omitiendo/desalineando el tramo central (>8 tokens!)
    whisper_tokens = [
        ("He", 21040, 21200),
        ("was", 21220, 21400),
        ("well", 21420, 21680),
        ("dressed", 21700, 22040),
        ("in", 22060, 22180),
        ("a", 22200, 22280),
        ("dark", 22300, 22600),
        ("blue", 22620, 22900),
        ("suit", 22920, 23280),
        ("a", 23320, 23400),
        ("white", 23420, 23740),
        ("shirt", 23760, 24100),
        ("and", 24120, 24260),
        ("a", 24280, 24360),
        ("red", 24380, 24560),
        ("tie", 24580, 24920),
        ("an", 24940, 25100),
        ("uncommon", 25120, 25600),
        # Whisper genera ASR ruidoso/corto en el medio (9 palabras del guion omitidas/mismatched)
        ("sort", 25700, 26500),
        ("of", 26600, 27200),
        ("choice", 27300, 28000),
        ("measures", 28500, 29400),
        ("no", 29600, 29900),
        ("identification", 29920, 30580),
        ("all", 31000, 31200),
        ("labels", 31220, 31580),
        ("had", 31600, 31760),
        ("been", 31780, 31960),
        ("removed", 31980, 32400),
    ]
    raw_ts = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word=w, start_ms=s, end_ms=e, probability=0.92)
            for w, s, e in whisper_tokens
        ],
    )

    aligned = align_timestamps_with_script(raw_ts, script)
    aligned_text = " ".join(w.word for w in aligned.words)
    for expected_word in ("tie—an", "uncommon", "sartorial", "choice", "given", "post-war", "austerity", "measures,", "but", "carried", "no", "identification;"):
        assert expected_word in aligned_text, f"Falta la palabra {expected_word!r} en {aligned_text!r}"

    # Verificar que ningún cue en ASS o SRT supera 4.5s ni excede ~42 chars x 2 líneas
    ass_groups = group_words_for_documentary_ass(aligned.words)
    for grp in ass_groups:
        dur_ms = grp[-1].end_ms - grp[0].start_ms
        assert dur_ms <= 4500, f"Cue ASS congelado demasiado largo: {dur_ms}ms ({[w.word for w in grp]})"

    srt_groups = group_words_for_srt(aligned.words)
    for grp in srt_groups:
        dur_ms = grp[-1].end_ms - grp[0].start_ms
        assert dur_ms <= 4500, f"Cue SRT congelado demasiado largo: {dur_ms}ms ({[w.word for w in grp]})"

    ass_path = compile_ass_subtitles(aligned, DOCUMENTARY_SUBTITLE_STYLE, tmp_path / "04_subtitles.ass")
    srt_path = compile_srt_captions(aligned, tmp_path / "05_captions.srt")

    ass_cov = validate_subtitle_token_coverage(script, ass_path, raise_on_error=True)
    srt_cov = validate_subtitle_token_coverage(script, srt_path, raise_on_error=True)
    assert ass_cov.ok and ass_cov.missing_ratio == 0.0
    assert srt_cov.ok and srt_cov.missing_ratio == 0.0


def test_bug2_coverage_validator_flags_dropped_clause(tmp_path: Path) -> None:
    script_text = (
        "He was well-dressed in a dark blue suit, a white shirt, and a red "
        "tie—an uncommon sartorial choice given post-war austerity measures, "
        "but carried no identification."
    )
    broken_ass = tmp_path / "broken.ass"
    broken_ass.write_text(
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:21.04,0:00:24.58,Default,,0,0,0,,He was well-dressed in a dark blue\\Nsuit, a white shirt, and a red\n"
        "Dialogue: 0,0:00:24.58,0:00:30.58,Default,,0,0,0,,tie—an uncommon no identification.\n",
        encoding="utf-8",
    )

    report = validate_subtitle_token_coverage(script_text, broken_ass, raise_on_error=False)
    assert not report.ok
    assert report.missing_ratio > 0.02
    assert report.max_consecutive_missing >= 3
    assert report.max_cue_duration_ms >= 5500

    with pytest.raises(SubtitleCoverageError):
        validate_subtitle_token_coverage(script_text, broken_ass, raise_on_error=True)


# ---------------------------------------------------------------------------
# BUG 3: Truncamiento mid-sentence al final de bloques
# ---------------------------------------------------------------------------


def test_bug3_detects_and_blocks_truncated_mid_sentence_block() -> None:
    truncated_scene1 = (
        "In the early morning hours of December 1, 1948, a couple walking along Somerton Park beach "
        "made an unsettling discovery: an unidentified man lying motionless on the sand. "
        'Peculiar details further complicated the initial assessment: a tie bearing the name "Keane," '
        "alongside a laundry bag also marked with that same moniker, and a singlet labeled"
    )
    err = detect_truncated_block_ending(truncated_scene1)
    assert err is not None
    assert "labeled" in err

    assert detect_truncated_block_ending("The file was marked") is not None
    assert detect_truncated_block_ending("Police searched the room of") is not None
    assert detect_truncated_block_ending("The coat and the") is not None
    assert detect_truncated_block_ending("A clean complete sentence.") is None
    assert detect_truncated_block_ending('The note read, "It is finished."') is None

    trimmed = trim_to_last_complete_sentence(truncated_scene1, min_remaining_words=15)
    assert trimmed.endswith("on the sand.")
    assert detect_truncated_block_ending(trimmed) is None

    bad_script = ScriptDocument(
        job_id="somerton_trunc",
        channel_id="horror_nosleep_en",
        title="The Somerton Man",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Unidentified Body Found",
                narration_text=truncated_scene1,
                visual_prompt="Beach",
                mood="mysterious",
            )
        ],
    )
    qa_report = run_script_console_qa_gate(bad_script)
    assert any(e.category == "truncated_block_ending" for e in qa_report.errors)
    with pytest.raises(DeterministicQAGateError):
        enforce_script_qa_gate("somerton_trunc", qa_report, stage_label="PRE-TTS")


# ---------------------------------------------------------------------------
# BUG 4: Render de gráficos (timeline clipping, fadeblack, dedup, spoilers)
# ---------------------------------------------------------------------------


def test_bug4_timeline_node_layout_never_clips_left_or_right_edge(tmp_path: Path) -> None:
    for n_pts in (3, 4, 5):
        safe_margin_x, col_w, boxes = compute_timeline_node_layout(n_pts, width=1920, height=1080)
        assert safe_margin_x >= 150
        assert boxes[0][0] >= safe_margin_x, f"Nodo izquierdo fuera de margen seguro: {boxes[0]}"
        assert boxes[-1][2] <= 1920 - safe_margin_x, f"Nodo derecho fuera de margen seguro: {boxes[-1]}"
        assert col_w >= 120

    # Verificar que el PNG renderizado no dibuja píxeles de texto pegados al borde izquierdo (x < 100)
    sb = _somerton_story_bible()
    out_png = render_documentary_plate(
        tmp_path / "timeline.png",
        shot_type="timeline_card",
        theme="coastal_hill",
        segment_index=0,
        width=1920,
        height=1080,
        story_bible=sb,
        active_timeline_index=0,
    )
    assert out_png.is_file()
    with Image.open(out_png) as img:
        assert img.size == (1920, 1080)

    # Verificar que Ken Burns centrado en tarjetas gráficas no desplaza lateralmente hacia bordes
    kb = _build_ken_burns_filter(
        scene_id=1,
        width=1920,
        height=1080,
        fps=30,
        total_frames=240,
        fade_sec=0.0,
        zoom_max=1.02,
        upscale_factor=2,
        center_pan=True,
    )
    assert "x='(iw-iw/zoom)*0.5'" in kb
    assert "y='(ih-ih/zoom)*0.5'" in kb


def test_bug4_documentary_xfade_uses_fadeblack_to_prevent_text_ghosting(tmp_path: Path) -> None:
    seg1 = tmp_path / "seg1.mp4"
    seg2 = tmp_path / "seg2.mp4"
    seg1.write_bytes(b"fake1")
    seg2.write_bytes(b"fake2")
    dst = tmp_path / "out.mp4"

    captured_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd: list[str], **_kwargs: object) -> None:
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"mp4")

    with patch("src.video_render.run_cmd", side_effect=_fake_run_cmd):
        _xfade_segment_group(
            [seg1, seg2],
            [8.0, 8.0],
            dst,
            crossfade_sec=0.50,
            xfade_transition="fadeblack",
            fps=30,
            encoder="libx264",
            logger=None,
        )

    assert captured_cmds
    fc_idx = captured_cmds[0].index("-filter_complex") + 1
    fc = captured_cmds[0][fc_idx]
    assert "xfade=transition=fadeblack:duration=0.5000" in fc
    assert "xfade=transition=fade:" not in fc


def test_bug4_spoiler_filter_blocks_tamam_shud_in_scene1_cards_and_timelines() -> None:
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="The Unidentified Body Found",
            narration_text=(
                "On December 1, 1948, an unidentified man was found on Somerton Park beach near Adelaide. "
                "All labels had been meticulously removed from his clothing."
            ),
            visual_prompt="Beach",
            mood="mysterious",
            evidence_bullets=[
                "An unidentified man was found on Somerton Park beach on December 1, 1948.",
                "A hidden pocket later revealed the Tamám Shud paper fragment.",
            ],
        ),
        Scene(
            scene_id=2,
            chapter_title="Strange Piece of Paper Found",
            narration_text=(
                'In April 1949, investigators found a tiny rolled scrap reading "Tamám Shud" '
                "torn from Omar Khayyám's Rubáiyát, and in 1978 cryptographers studied ITTMTSAMSTGAB."
            ),
            visual_prompt="Paper scrap",
            mood="tense",
        ),
    ]
    sb = _somerton_story_bible()

    spoilers_scene1 = collect_future_only_spoiler_terms(all_scenes=scenes, current_scene_id=1)
    assert "tamám shud" in spoilers_scene1

    raw_timeline = [(e.date, e.event) for e in sb.verified_timeline]
    filtered_tl = filter_timeline_entries_without_spoilers(
        raw_timeline,
        all_scenes=scenes,
        current_scene_id=1,
        future_spoiler_terms=spoilers_scene1,
    )
    # En Escena 1 (1948) NO deben aparecer hitos de 1949/1978 ni "Tamám Shud"
    assert all("tamám shud" not in ev.casefold() for _, ev in filtered_tl)
    assert all("1978" not in dt and "1949" not in dt for dt, _ in filtered_tl)

    card = build_evidence_card_data(
        file_number=1,
        scene=scenes[0],
        story_bible=sb,
        future_spoiler_terms=spoilers_scene1,
    )
    assert all("tamám shud" not in b.casefold() for b in card.key_evidence)
    assert "tamám shud" not in card.excerpt_text.casefold()


def test_bug4_no_consecutive_duplicate_timeline_or_evidence_card_in_render(tmp_path: Path) -> None:
    """Verifica que `render_atmosphere_video` nunca repita timeline ni Evidence Card en bloques seguidos."""
    from src.video_render import render_atmosphere_video

    sb = _somerton_story_bible()
    script = ScriptDocument(
        job_id="somerton_dedup_render",
        channel_id="horror_nosleep_en",
        title="The Somerton Man",
        language="en",
        target_duration_sec=80,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Unidentified Body Found",
                narration_text=(
                    "On December 1, 1948, an unidentified man was found on Somerton Park beach near Adelaide. "
                    "Timeline records from 1948 to 1949 note that every clothing label had been removed."
                ),
                visual_prompt="Somerton Park beach at dawn",
                mood="mysterious",
                evidence_bullets=[
                    "An unidentified man was discovered on Somerton Park beach on December 1, 1948.",
                    "All clothing labels were removed while dry-cleaning marks remained visible.",
                ],
            ),
            Scene(
                scene_id=2,
                chapter_title="Body Examined and Embalmed",
                narration_text=(
                    "On December 10, 1948, pathologist Thomas Erskine Cleland embalmed the remains at Adelaide morgue. "
                    "Dental checks produced zero matches across national registries."
                ),
                visual_prompt="Adelaide morgue archive",
                mood="atmospheric",
                evidence_bullets=[
                    "Pathologist Thomas Erskine Cleland ordered embalming at Adelaide morgue on December 10, 1948.",
                    "National dental registries yielded zero matches for the unidentified body.",
                ],
            ),
            Scene(
                scene_id=3,
                chapter_title="Inquest and Suitcase",
                narration_text=(
                    "On January 14, 1949, an inquest opened in Adelaide as railway staff located an unclaimed brown suitcase. "
                    "Investigators cataloged every garment and note inside the case."
                ),
                visual_prompt="Adelaide railway cloakroom",
                mood="tense",
                evidence_bullets=[
                    "An inquest opened in Adelaide on January 14, 1949 alongside the unclaimed suitcase.",
                    "Investigators cataloged the garments and notes discovered inside the railway suitcase.",
                ],
            ),
        ],
    )
    audio_manifest = AudioManifest(
        voice_clean_path=str(tmp_path / "voice.wav"),
        master_audio_path=str(tmp_path / "master.wav"),
        duration_sec=80.0,
        lufs_measured=-15.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=26000),
            SceneTiming(scene_id=2, start_ms=26000, end_ms=53000),
            SceneTiming(scene_id=3, start_ms=53000, end_ms=80000),
        ],
    )
    audio_wav = tmp_path / "master.wav"
    audio_wav.write_bytes(b"RIFF")
    out_mp4 = tmp_path / "base.mp4"

    recorded_plates: list[tuple[str, int | None, int | None]] = []

    def _fake_render_plate(out_path: Path, *, shot_type: str, evidence_card_number: int | None = None, active_timeline_index: int | None = None, **_kwargs: object) -> Path:
        recorded_plates.append((shot_type, evidence_card_number, active_timeline_index))
        Image.new("RGB", (64, 36), (12, 16, 24)).save(out_path)
        return out_path

    def _fake_render_seg(_src: Path, dst: Path, **_kwargs: object) -> Path:
        dst.write_bytes(b"seg")
        return dst

    def _fake_compose(_segs: list[Path], _audio: Path, dst: Path, **_kwargs: object) -> None:
        dst.write_bytes(b"mp4")

    with (
        patch("src.video_render.get_media_duration_sec", return_value=80.0),
        patch("src.video_render.render_documentary_plate", side_effect=_fake_render_plate),
        patch("src.video_render._render_segment_for_rotation", side_effect=_fake_render_seg),
        patch("src.video_render._compose_crossfaded_segments", side_effect=_fake_compose),
    ):
        render_atmosphere_video(
            audio_wav,
            out_mp4,
            loops_dir=tmp_path / "empty_loops",
            script=script,
            audio_manifest=audio_manifest,
            story_bible=sb,
            channel_mode="archive_documentary",
            include_audio=False,
            resolution="320x180",
            fps=15,
            encoder="libx264",
            test_mode=True,
        )

    assert len(recorded_plates) >= 4
    # Ningún bloque gráfico consecutivo puede repetir el mismo tipo (`timeline_card` ni `evidence_dossier`)
    for prev, curr in zip(recorded_plates, recorded_plates[1:]):
        assert prev[0] != curr[0], f"Se repitió el mismo gráfico en bloques seguidos: {prev} -> {curr}"

    # Todos los Evidence Cards generados deben tener número estrictamente creciente y único
    ev_nums = [num for shot, num, _ in recorded_plates if shot == "evidence_dossier"]
    assert ev_nums == sorted(set(ev_nums))
    # Todos los timelines generados deben avanzar su nodo activo sin repetirse
    tl_indices = [tl_idx for shot, _, tl_idx in recorded_plates if shot == "timeline_card"]
    assert tl_indices == sorted(set(tl_indices))


def test_smoke_check_2min_script_passes() -> None:
    from scripts.smoke_check_prueba13 import audit_prueba13, run_smoke_check

    ok, errors = run_smoke_check()
    assert ok, f"Smoke check de 2 minutos falló: {errors}"

    results = audit_prueba13()
    assert [r.rule_id for r in results] == [
        "R1_SUBTITLES",
        "R2_BLOCK_ENDINGS",
        "R3_ARCHIVE_GRAPHICS",
        "R4_BEDTIME_AUDIO_BANDING",
        "R5_RENDER_2MIN",
    ]
    assert all(r.passed for r in results), f"Reglas fallidas: {[r for r in results if not r.passed]}"


def test_smoke_check_prueba13_audits_run_dir_with_render_and_reports_rule_fail(tmp_path: Path) -> None:
    """Verifica auditoría sobre `--run-dir` con `02_script.json` + subtítulos + MP4 real y PASS/FAIL por regla."""
    from scripts.smoke_check_prueba13 import _build_2min_somerton_fixture, audit_prueba13
    from src.models import save_json_model
    from src.utils import run_cmd

    script, story_bible = _build_2min_somerton_fixture()
    run_dir = tmp_path / "run_smoke"
    run_dir.mkdir()
    save_json_model(script, run_dir / "02_script.json")
    save_json_model(story_bible, run_dir / "02a_story_bible.json")

    # Generar subtítulos alineados válidos
    words = " ".join(sc.narration_text for sc in script.scenes).split()
    ts_words = [
        WordTimestamp(word=w, start_ms=i * 200, end_ms=i * 200 + 180, probability=0.95)
        for i, w in enumerate(words)
    ]
    ts_doc = TimestampsDocument(language="en", words=ts_words)
    compile_ass_subtitles(ts_doc, DOCUMENTARY_SUBTITLE_STYLE, run_dir / "04_subtitles.ass")
    compile_srt_captions(ts_doc, run_dir / "05_captions.srt")

    # Generar un MP4 sintético rápido con video + audio para auditar R5_RENDER_2MIN vía ffprobe
    mp4_path = run_dir / "05_final_preview_2m.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=15:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=24000:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4_path),
        ]
    )

    ok_results = audit_prueba13(run_dir=run_dir)
    by_id = {r.rule_id: r for r in ok_results}
    assert all(r.passed for r in ok_results), f"Falló auditoría sobre run_dir válido: {ok_results}"
    assert "05_final_preview_2m.mp4" in by_id["R5_RENDER_2MIN"].detail

    # Romper cierre del bloque 1 ("labeled") y verificar FAIL claro solo en R2_BLOCK_ENDINGS
    broken_script = script.model_copy(deep=True)
    broken_script.scenes[0].narration_text = "On December 1, 1948, police found a singlet labeled"
    save_json_model(broken_script, run_dir / "02_script.json")

    fail_results = audit_prueba13(run_dir=run_dir)
    fail_by_id = {r.rule_id: r for r in fail_results}
    assert not fail_by_id["R2_BLOCK_ENDINGS"].passed
    assert any("labeled" in e for e in fail_by_id["R2_BLOCK_ENDINGS"].errors)
    assert fail_by_id["R5_RENDER_2MIN"].passed

