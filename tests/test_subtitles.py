"""Tests unitarios para `src/subtitles.py` (Whisper mockeado y compilación ASS)."""

from __future__ import annotations

import math
import re
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.models import TimestampsDocument, WordTimestamp, load_json_model
from src.subtitles import (
    _load_audio_16k_mono,
    align_audio_with_whisper,
    compile_ass_subtitles,
    format_ass_timestamp,
    group_words_for_subtitles,
)

ASS_TS_RE = re.compile(r"^\d:\d{2}:\d{2}\.\d{2}$")
DIALOGUE_RE = re.compile(r"^Dialogue: 0,([^,]+),([^,]+),([^,]+),,0,0,0,,(.*)$")
KF_RE = re.compile(r"\{\\kf(\d+)\}")


def _ts_to_cs(ts: str) -> int:
    h, m, rest = ts.split(":")
    s, cs = rest.split(".")
    return int(h) * 360000 + int(m) * 6000 + int(s) * 100 + int(cs)


def _w(word: str, start_ms: int, end_ms: int, prob: float = 0.95) -> WordTimestamp:
    return WordTimestamp(word=word, start_ms=start_ms, end_ms=end_ms, probability=prob)


def test_format_ass_timestamp_and_rounding() -> None:
    assert format_ass_timestamp(0) == "0:00:00.00"
    assert format_ass_timestamp(1234) == "0:00:01.23"
    assert format_ass_timestamp(59999) == "0:01:00.00"
    assert format_ass_timestamp(3661550) == "1:01:01.55"
    for val in (0, 5, 999, 60000, 3600000, 7322040):
        assert ASS_TS_RE.match(format_ass_timestamp(val))


def test_group_words_splits_on_count_chars_and_pause() -> None:
    words = [
        _w("Uno", 0, 200),
        _w("dos", 220, 400),
        # Pausa de 500ms (> 400ms)
        _w("tres", 900, 1100),
        _w("cuatro", 1120, 1300),
        _w("cinco", 1320, 1500),
        _w("seis", 1520, 1700),
        _w("siete", 1720, 1900),
        _w("ocho", 1920, 2100),
    ]
    groups = group_words_for_subtitles(words, max_words=4, max_chars=32, pause_break_ms=400)
    assert [[w.word for w in g] for g in groups] == [
        ["Uno", "dos"],
        ["tres", "cuatro", "cinco", "seis"],
        ["siete", "ocho"],
    ]

    # Corte por longitud de caracteres
    long_words = [
        _w("extraordinario", 0, 300),
        _w("maravilloso", 320, 600),
        _w("espectacular", 620, 900),
    ]
    groups_len = group_words_for_subtitles(long_words, max_words=6, max_chars=26, pause_break_ms=400)
    assert [[w.word for w in g] for g in groups_len] == [
        ["extraordinario", "maravilloso"],
        ["espectacular"],
    ]


def test_compile_ass_subtitles_structure_timestamps_and_karaoke_sync(tmp_path: Path) -> None:
    doc = TimestampsDocument(
        language="es",
        words=[
            _w("Hola", 100, 350),
            _w("mundo", 400, 750),
            _w("cruel", 1300, 1700),  # pausa > 400ms -> nueva línea
            _w("hoy.", 1750, 2100),
        ],
    )
    out_ass = tmp_path / "04_subtitles.ass"
    compile_ass_subtitles(
        doc,
        {"font_name": "Montserrat", "font_size": 72, "outline": 5, "shadow": 3},
        out_ass,
    )

    content = out_ass.read_text(encoding="utf-8")
    assert "[Script Info]" in content
    assert "PlayResX: 1920" in content
    assert "PlayResY: 1080" in content
    assert "[V4+ Styles]" in content
    assert "Style: Default,Montserrat,72," in content
    assert "[Events]" in content

    dialogue_lines = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogue_lines) == 2

    for line in dialogue_lines:
        match = DIALOGUE_RE.match(line)
        assert match is not None, f"Línea Dialogue mal formada: {line}"
        start_ts, end_ts, style_name, text = match.groups()
        assert style_name == "Default"
        assert ASS_TS_RE.match(start_ts), f"Timestamp inicio inválido: {start_ts}"
        assert ASS_TS_RE.match(end_ts), f"Timestamp fin inválido: {end_ts}"

        kf_values = [int(v) for v in KF_RE.findall(text)]
        assert len(kf_values) >= 2
        # La suma exacta de \kf debe coincidir con (end - start) en centisegundos
        assert sum(kf_values) == _ts_to_cs(end_ts) - _ts_to_cs(start_ts)


def _write_test_wav(path: Path, *, duration_sec: float = 0.5, sample_rate: int = 24000) -> Path:
    frames = bytearray()
    for i in range(int(sample_rate * duration_sec)):
        val = int(10000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


def test_load_audio_16k_mono_converts_with_ffmpeg(tmp_path: Path) -> None:
    wav_24k = _write_test_wav(tmp_path / "voice_24k.wav", duration_sec=0.5, sample_rate=24000)
    audio = _load_audio_16k_mono(wav_24k)
    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert len(audio) == pytest.approx(8000, abs=100)


def test_align_audio_with_whisper_cpu_fallback_during_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WHISPER_DEVICE", raising=False)
    monkeypatch.delenv("WHISPER_TEST_MODEL", raising=False)
    voice_wav = _write_test_wav(tmp_path / "03_voice_clean.wav", duration_sec=0.5, sample_rate=24000)

    init_calls: list[tuple[str, str, str]] = []

    class FakeWhisperModel:
        def __init__(self, model_size: str, *, device: str, compute_type: str) -> None:
            self.device = device
            init_calls.append((model_size, device, compute_type))

        def transcribe(self, audio, *, language: str, word_timestamps: bool, vad_filter: bool):
            assert isinstance(audio, np.ndarray)
            assert audio.ndim == 1
            assert audio.dtype == np.float32
            assert language == "es"
            assert word_timestamps is True

            def _gen():
                if self.device == "cuda":
                    raise RuntimeError("Library libcudnn_ops.so is not found")
                yield SimpleNamespace(
                    words=[
                        SimpleNamespace(word=" Hola", start=0.1, end=0.4, probability=0.98),
                        SimpleNamespace(word=" mundo ", start=0.45, end=0.8, probability=0.92),
                    ]
                )

            return _gen(), SimpleNamespace(language="es")

    fake_ct2 = SimpleNamespace(get_cuda_device_count=lambda: 1)
    fake_fw = SimpleNamespace(WhisperModel=FakeWhisperModel)

    with patch.dict(sys.modules, {"ctranslate2": fake_ct2, "faster_whisper": fake_fw}):
        doc = align_audio_with_whisper(voice_wav, "es-AR", test_mode=True)

    assert init_calls == [("tiny", "cuda", "float16"), ("tiny", "cpu", "int8")]
    assert doc.language == "es-AR"
    assert [w.word for w in doc.words] == ["Hola", "mundo"]
    json_path = tmp_path / "04_timestamps.json"
    assert json_path.is_file()
    assert load_json_model(TimestampsDocument, json_path) == doc


def test_align_timestamps_with_script_restores_proper_nouns_and_compiles_srt(tmp_path: Path) -> None:
    from src.models import Scene, ScriptDocument
    from src.subtitles import align_timestamps_with_script, compile_srt_captions, format_srt_timestamp

    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(3_661_250) == "01:01:01,250"

    script = ScriptDocument(
        job_id="20261220_001",
        channel_id="horror_nosleep_en",
        title="Franklin Expedition",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Commander James Fitzjames spoke with the Inuit guides near HMS Erebus."
                ),
                visual_prompt="Arctic sea",
                mood="mysterious",
            )
        ],
    )
    whisper_doc = TimestampsDocument(
        language="en",
        words=[
            _w("Dr.", 0, 200),
            _w("James", 210, 450),
            _w("Fitz", 460, 700),
            _w("James", 710, 950),
            _w("spoke", 960, 1200),
            _w("with", 1210, 1350),
            _w("the", 1360, 1480),
            _w("Inuits", 1490, 1800),
            _w("guides", 1810, 2100),
            _w("near", 2110, 2300),
            _w("HMS", 2310, 2550),
            _w("Eribus", 2560, 2900),
        ],
    )

    aligned = align_timestamps_with_script(whisper_doc, script)
    words_out = [w.word for w in aligned.words]
    assert "Fitzjames" in words_out
    assert "Inuit" in words_out
    assert "Inuits" not in words_out
    assert "Erebus." in words_out
    # El timestamp combinado de Fitz + James se preserva en Fitzjames
    fitz_word = next(w for w in aligned.words if w.word == "Fitzjames")
    assert fitz_word.start_ms == 460
    assert fitz_word.end_ms == 950

    out_srt = tmp_path / "05_captions.srt"
    compile_srt_captions(aligned, out_srt)
    srt_text = out_srt.read_text(encoding="utf-8")
    assert "1\n00:00:00,000 --> " in srt_text
    assert "Fitzjames" in srt_text
    assert "Inuit" in srt_text
    assert r"\kf" not in srt_text


def test_documentary_subtitle_style_warm_white_outline_and_two_line_wrap(tmp_path: Path) -> None:
    from src.subtitles import (
        count_ass_dialogue_lines,
        count_srt_cue_blocks,
        export_srt_from_ass,
        resolve_subtitle_style,
    )

    style = resolve_subtitle_style("clean_bottom", "archive_documentary")
    assert style["primary_color"] == "&H00F5F5F5"
    assert style["outline"] == 2
    assert style["alignment"] == 2
    assert style["margin_v"] >= 80
    assert style["karaoke"] is False

    words = [
        _w("In", 0, 150),
        _w("November", 160, 480),
        _w("1975,", 500, 820),
        _w("a", 840, 920),
        _w("massive", 940, 1250),
        _w("freighter", 1270, 1620),
        _w("crossed", 1640, 1950),
        _w("Lake", 1970, 2180),
        _w("Superior", 2200, 2580),
        _w("during", 2600, 2860),
        _w("a", 2880, 2960),
        _w("violent", 2980, 3300),
        _w("winter", 3320, 3620),
        _w("storm.", 3640, 4050),
    ]
    doc = TimestampsDocument(language="en", words=words)
    out_ass = tmp_path / "doc_subs.ass"
    compile_ass_subtitles(doc, style, out_ass)

    content = out_ass.read_text(encoding="utf-8")
    assert "&H00F5F5F5" in content
    assert r"\kf" not in content
    assert count_ass_dialogue_lines(out_ass) >= 1

    for line in content.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        text_part = line.split(",,", 2)[-1]
        sub_lines = text_part.split(r"\N")
        assert 1 <= len(sub_lines) <= 2
        for sl in sub_lines:
            assert len(sl) <= 40

    derived_srt = tmp_path / "derived.srt"
    export_srt_from_ass(out_ass, derived_srt)
    assert count_srt_cue_blocks(derived_srt) == count_ass_dialogue_lines(out_ass)


REAL_FAILING_CUES_20261230_002 = [
    "According to the Dei Gratia's helmsman, James Winchester Morehouse's",
    "distant, this ship was observed heading unsteadily before disappearing",
    "adding a layer of intrigue and prompting speculation regarding potential",
    "his tenure passed without significant incident beyond routine voyages.",
    "He then registered her as an American brigantine under that designation",
    "from her previous identity, though operational practices largely continued",
    "David Morehouse of the Dei Gratia deliberately wrecked the Mary Celeste.",
    "about a calculated plot for financial gain through fraudulent insurance",
]


def test_balanced_splitter_handles_all_real_failing_cues_within_limit(tmp_path: Path) -> None:
    from src.media_qa_gate import parse_subtitle_cues
    from src.subtitles import (
        compile_srt_captions,
        resolve_subtitle_style,
        split_text_into_balanced_cues,
        wrap_text_balanced_lines,
    )

    # 1. Balanceo parejo de 2 líneas (ej. ~30 + ~28 en vez de 41 + 17)
    balanced_sample = "The abandoned merchant brigantine drifted across calm seas"
    lines = wrap_text_balanced_lines(balanced_sample, max_chars_per_line=42)
    assert len(lines) == 2
    assert all(len(ln) <= 42 for ln in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 12

    # 2. Todas las cadenas reales que fallaron con 43-47 chars en línea 2
    for text in REAL_FAILING_CUES_20261230_002:
        cues_42 = split_text_into_balanced_cues(text, max_chars_per_line=42, max_lines=2)
        assert cues_42
        for cue_lines in cues_42:
            assert 1 <= len(cue_lines) <= 2
            for ln in cue_lines:
                assert len(ln) <= 42, f"Excedió 42 chars: {ln!r} ({len(ln)})"
        assert " ".join(" ".join(c) for c in cues_42) == text

        # Con límite documental 36 chars/línea: debe dividir automáticamente en 2+ cues secuenciales
        cues_36 = split_text_into_balanced_cues(text, max_chars_per_line=36, max_lines=2)
        assert len(cues_36) >= 2
        for cue_lines in cues_36:
            assert 1 <= len(cue_lines) <= 2
            for ln in cue_lines:
                assert len(ln) <= 36, f"Excedió 36 chars: {ln!r} ({len(ln)})"
        assert " ".join(" ".join(c) for c in cues_36) == text

    # 3. Compilación ASS y SRT con word-level alignment real de Whisper
    words: list[WordTimestamp] = []
    cursor_ms = 0
    for sentence in REAL_FAILING_CUES_20261230_002:
        for tok in sentence.split():
            words.append(_w(tok, cursor_ms, cursor_ms + 240))
            cursor_ms += 260
        cursor_ms += 600  # pausa entre bloques

    ts_doc = TimestampsDocument(language="en", words=words)
    style = resolve_subtitle_style("clean_bottom", "archive_documentary")
    ass_path = compile_ass_subtitles(ts_doc, style, tmp_path / "04_subtitles.ass", channel_mode="archive_documentary")
    srt_path = compile_srt_captions(ts_doc, tmp_path / "05_captions.srt", channel_mode="archive_documentary")

    for sub_file in (ass_path, srt_path):
        parsed = parse_subtitle_cues(sub_file)
        assert len(parsed) >= len(REAL_FAILING_CUES_20261230_002)
        prev_end = -1
        for cue in parsed:
            assert cue.end_ms > cue.start_ms
            assert cue.start_ms >= prev_end
            prev_end = cue.end_ms
            assert 1 <= len(cue.lines) <= 2
            for ln in cue.lines:
                assert len(ln) <= 42, f"{sub_file.name} cue #{cue.index} excede 42 chars: {ln!r}"


def test_split_words_preserves_real_whisper_word_timestamps() -> None:
    from src.subtitles import split_words_into_balanced_cue_chunks

    # "According to the Dei Gratia's helmsman, James Winchester Morehouse's"
    tokens = "According to the Dei Gratia's helmsman, James Winchester Morehouse's".split()
    words = [_w(tok, idx * 400, idx * 400 + 350) for idx, tok in enumerate(tokens)]

    chunks = split_words_into_balanced_cue_chunks(words, max_chars_per_line=36, max_lines=2)
    assert len(chunks) == 2
    assert [w.word for c in chunks for w in c] == tokens
    # Los timestamps de cada sub-cue son los timestamps reales de la primera/última palabra del chunk
    assert chunks[0][0].start_ms == words[0].start_ms
    assert chunks[1][0].start_ms == words[len(chunks[0])].start_ms
    assert chunks[0][-1].end_ms <= chunks[1][0].start_ms


def test_normalize_subtitle_file_repairs_existing_ass_and_srt_with_proportional_timestamps(tmp_path: Path) -> None:
    from src.media_qa_gate import parse_subtitle_cues
    from src.subtitles import normalize_subtitle_file

    ass_path = tmp_path / "04_subtitles.ass"
    ass_path.write_text(
        "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:06:30.96,0:06:34.48,Default,,0,0,0,,According to the Dei\\NGratia's helmsman, James Winchester Morehouse's\n"
        "Dialogue: 0,0:06:42.58,0:06:46.16,Default,,0,0,0,,distant, this ship was\\Nobserved heading unsteadily before disappearing\n"
        "Dialogue: 0,0:06:47.26,0:06:51.26,Default,,0,0,0,,from her previous identity, though operational practices largely continued without any sudden disruption\n",
        encoding="utf-8",
    )

    repaired, count = normalize_subtitle_file(ass_path, max_chars_per_line=42, max_lines=2)
    assert repaired is True
    assert count == 3

    cues = parse_subtitle_cues(ass_path)
    assert len(cues) >= 4  # El 3er cue (104 chars) debe dividirse en >= 2 cues secuenciales
    prev_end = -1
    for cue in cues:
        assert cue.end_ms > cue.start_ms
        assert cue.start_ms >= prev_end
        prev_end = cue.end_ms
        assert 1 <= len(cue.lines) <= 2
        for ln in cue.lines:
            assert len(ln) <= 42

    # Verificar que en .srt también funciona y re-numera secuencialmente
    srt_path = tmp_path / "05_captions.srt"
    srt_path.write_text(
        "1\n"
        "00:06:30,960 --> 00:06:34,480\n"
        "According to the Dei\n"
        "Gratia's helmsman, James Winchester Morehouse's\n\n"
        "2\n"
        "00:06:47,260 --> 00:06:51,260\n"
        "from her previous identity,\n"
        "though operational practices largely continued without any sudden disruption\n",
        encoding="utf-8",
    )
    repaired_srt, count_srt = normalize_subtitle_file(srt_path, max_chars_per_line=42, max_lines=2)
    assert repaired_srt is True
    assert count_srt == 2
    srt_cues = parse_subtitle_cues(srt_path)
    assert len(srt_cues) >= 3
    prev_end = -1
    for cue in srt_cues:
        assert cue.end_ms > cue.start_ms
        assert cue.start_ms >= prev_end
        prev_end = cue.end_ms
        assert 1 <= len(cue.lines) <= 2
        for ln in cue.lines:
            assert len(ln) <= 42

