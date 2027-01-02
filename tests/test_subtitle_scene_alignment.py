"""Tests de cobertura total del guion en subtítulos: palabras omitidas por Whisper, alineación anclada
por escena y recuperación local de huecos activos."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest

from src.media_qa_gate import SubtitlesQAGateError, parse_subtitle_cues, run_subtitles_qa_gate
from src.models import AudioManifest, Scene, SceneTiming, ScriptDocument, TimestampsDocument, WordTimestamp
from src.subtitles import (
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    find_active_audio_subtitle_gaps,
    recover_active_audio_subtitle_gaps,
    resolve_subtitle_style,
    resolve_title_intro_range_sec,
    validate_subtitle_token_coverage,
)


def _write_wav(path: Path, duration_sec: float, silences: list[tuple[float, float]] = ()) -> Path:  # type: ignore[assignment]
    """Tono a ~-19 dBFS con silencio absoluto en los rangos indicados."""
    rate = 16000
    t = np.arange(int(duration_sec * rate)) / rate
    signal = 0.15 * np.sin(2.0 * math.pi * 220.0 * t)
    for s, e in silences:
        signal[int(s * rate) : int(e * rate)] = 0.0
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes((signal * 32767).astype("<i2").tobytes())
    return path


def _script(*texts: str) -> ScriptDocument:
    return ScriptDocument(
        job_id="20261231_align",
        channel_id="confesiones_venganza_es",
        title="Mandé los chats",
        language="es",
        target_duration_sec=30,
        scenes=[
            Scene(scene_id=i, narration_text=text, visual_prompt="oficina", mood="tense")
            for i, text in enumerate(texts, start=1)
        ],
    )


def _heard(text: str, start_ms: int, step_ms: int = 300) -> list[WordTimestamp]:
    return [
        WordTimestamp(word=tok, start_ms=start_ms + i * step_ms, end_ms=start_ms + (i + 1) * step_ms, probability=0.95)
        for i, tok in enumerate(text.split())
    ]


def _doc(*chunks: list[WordTimestamp]) -> TimestampsDocument:
    return TimestampsDocument(language="es", words=[w for chunk in chunks for w in chunk])


def _assert_words_ok(ts: TimestampsDocument, script: ScriptDocument) -> None:
    assert [w.word for w in ts.words] == " ".join(s.narration_text for s in script.scenes).split()
    assert all(w.start_ms < w.end_ms for w in ts.words)
    assert all(a.end_ms <= b.start_ms for a, b in zip(ts.words, ts.words[1:]))


def _assert_gates_ok(tmp_path: Path, ts: TimestampsDocument, script: ScriptDocument, wav: Path) -> None:
    ass, srt = tmp_path / "04_subtitles.ass", tmp_path / "05_captions.srt"
    style = resolve_subtitle_style("dastories_clean", "confesiones_venganza")
    compile_ass_subtitles(ts, style, ass, channel_mode="confesiones_venganza")
    compile_srt_captions(ts, srt, channel_mode="confesiones_venganza")
    for path, max_chars in ((ass, style["max_chars"]), (srt, 42)):
        report = validate_subtitle_token_coverage(script, path, language="es", raise_on_error=True)
        assert report.missing_token_count == 0
        cues = parse_subtitle_cues(path)
        assert all(c.end_ms - c.start_ms >= 80 for c in cues)
        assert all(a.end_ms <= b.start_ms for a, b in zip(cues, cues[1:]))
        assert all(len(line) <= max_chars for c in cues for line in c.lines)
    assert run_subtitles_qa_gate(ass, srt, audio_path=wav, check_audio_gaps=True).ok


_BEFORE = "El lunes por la mañana revisé cada mensaje del teléfono y encontré"
_LOST = "la prueba que ella había borrado esa noche"  # 8 palabras
_AFTER = "antes de salir corriendo hacia la casa de sus padres sin decirme nada."


@pytest.mark.parametrize("with_scene", [True, False])
def test_block_lost_mid_sentence_is_interpolated_between_anchors(tmp_path: Path, with_scene: bool) -> None:
    script = _script(f"{_BEFORE} {_LOST} {_AFTER}")
    before, after = _heard(_BEFORE, 0), _heard(_AFTER, 6400)
    wav = _write_wav(tmp_path / "voz.wav", 10.4)
    timings = [SceneTiming(scene_id=1, start_ms=0, end_ms=10400)] if with_scene else None

    ts = align_timestamps_with_script(_doc(before, after), script, scene_timings=timings, audio_path=wav)

    _assert_words_ok(ts, script)
    n_before, n_lost = len(before), len(_LOST.split())
    lost = ts.words[n_before : n_before + n_lost]
    assert lost[0].start_ms == before[-1].end_ms
    assert lost[-1].end_ms == after[0].start_ms
    durations = {w.word: w.end_ms - w.start_ms for w in lost}
    assert durations["borrado"] > durations["que"] > durations["la"] >= 60
    # Las anclas de Whisper no se mueven.
    assert [w.start_ms for w in ts.words[:n_before]] == [w.start_ms for w in before]
    assert [w.start_ms for w in ts.words[n_before + n_lost :]] == [w.start_ms for w in after]
    _assert_gates_ok(tmp_path, ts, script, wav)


def test_block_lost_without_room_borrows_time_from_neighbors() -> None:
    script = _script(f"{_BEFORE} {_LOST} {_AFTER}")
    before = _heard(_BEFORE, 0)
    after = _heard(_AFTER, before[-1].end_ms + 40)  # 40 ms para 8 palabras
    timings = [SceneTiming(scene_id=1, start_ms=0, end_ms=after[-1].end_ms)]

    ts = align_timestamps_with_script(_doc(before, after), script, scene_timings=timings)

    _assert_words_ok(ts, script)
    lost = ts.words[len(before) : len(before) + 8]
    assert all(w.end_ms - w.start_ms >= 59 for w in lost)
    # Solo ceden tiempo los vecinos inmediatos.
    assert [w.start_ms for w in ts.words[:8]] == [w.start_ms for w in before[:8]]
    assert ts.words[-1] == after[-1]


def test_words_lost_at_scene_edges_use_real_scene_bounds() -> None:
    script = _script(f"Aquella tarde {_BEFORE} {_AFTER} Fin total.")
    heard = _heard(f"{_BEFORE} {_AFTER}", 2000)
    timings = [SceneTiming(scene_id=1, start_ms=1000, end_ms=heard[-1].end_ms + 900)]
    ts = align_timestamps_with_script(_doc(heard), script, scene_timings=timings)
    _assert_words_ok(ts, script)
    assert ts.words[0].start_ms == 1000
    assert ts.words[1].end_ms == 2000
    assert ts.words[-1].end_ms == heard[-1].end_ms + 900


def test_scene_with_over_25_percent_lost_falls_back_to_voice_activity(tmp_path: Path) -> None:
    script = _script(_BEFORE, _AFTER)
    first = _heard(_BEFORE, 0)
    # Escena 2 (5.0–10.0s) casi sin anclas y con un silencio real en 7.0–8.0s.
    timings = [
        SceneTiming(scene_id=1, start_ms=0, end_ms=first[-1].end_ms),
        SceneTiming(scene_id=2, start_ms=5000, end_ms=10000),
    ]
    wav = _write_wav(tmp_path / "voz.wav", 10.0, silences=[(3.6, 5.0), (7.0, 8.0)])
    ts = align_timestamps_with_script(
        _doc(first, _heard("antes de salir", 5000)), script, scene_timings=timings, audio_path=wav
    )
    _assert_words_ok(ts, script)
    assert list(ts.words[: len(first)]) == first  # la escena sana conserva sus anclas
    second = ts.words[len(first) :]
    assert second[0].start_ms == 5000 and second[-1].end_ms == 10000
    assert not [w for w in second if w.start_ms < 7950 and w.end_ms > 7050]
    _assert_gates_ok(tmp_path, ts, script, wav)


def test_spoken_title_is_not_matched_against_first_scene() -> None:
    script = _script(f"Mandé los chats y {_BEFORE}")
    title = _heard("Mandé los chats", 0)
    body = _heard(script.scenes[0].narration_text, 2000)
    timings = [SceneTiming(scene_id=1, start_ms=2000, end_ms=body[-1].end_ms)]
    ts = align_timestamps_with_script(_doc(title, body), script, scene_timings=timings)
    assert list(ts.words) == body
    # Re-alinear un documento ya alineado no lo modifica.
    assert align_timestamps_with_script(ts, script, scene_timings=timings) == ts


def test_gap_recovery_keeps_right_anchor_and_far_words(tmp_path: Path) -> None:
    """Bloque de 8 palabras perdido al borde de un hueco activo: la palabra que abre justo al final del
    hueco no se pierde y las palabras lejanas conservan su timestamp."""
    script = _script(f"{_BEFORE} {_LOST} {_AFTER}")
    before, after = _heard(_BEFORE, 0), _heard(_AFTER, 7200)
    raw = _doc(before, after)
    collapsed = _doc(
        before, [WordTimestamp(word=t, start_ms=7200, end_ms=7200, probability=0.8) for t in _LOST.split()], after
    )
    wav = _write_wav(tmp_path / "voz.wav", 11.1)
    timings = [SceneTiming(scene_id=1, start_ms=0, end_ms=11100)]
    assert find_active_audio_subtitle_gaps(collapsed.words, wav, scene_timings=timings)

    for slice_words in ([], [WordTimestamp(word="antes", start_ms=7150, end_ms=7450, probability=0.9)]):
        ts = recover_active_audio_subtitle_gaps(
            collapsed,
            script,
            wav,
            "es",
            raw_timestamps=raw,
            scene_timings=timings,
            retranscribe_slice_fn=lambda *_a, _w=slice_words: _w,
        )
        _assert_words_ok(ts, script)
        assert find_active_audio_subtitle_gaps(ts.words, wav, scene_timings=timings) == []
        assert [w.start_ms for w in ts.words[:8]] == [w.start_ms for w in before[:8]]
        assert list(ts.words[-8:]) == after[-8:]
        _assert_gates_ok(tmp_path, ts, script, wav)


def test_gap_without_collapsed_words_only_stretches_near_neighbors(tmp_path: Path) -> None:
    script = _script(f"{_BEFORE} {_AFTER}")
    before, after = _heard(_BEFORE, 0), _heard(_AFTER, 6200)
    wav = _write_wav(tmp_path / "voz.wav", 10.1)
    timings = [SceneTiming(scene_id=1, start_ms=0, end_ms=10100)]
    ts = recover_active_audio_subtitle_gaps(
        _doc(before, after), script, wav, "es", scene_timings=timings, retranscribe_slice_fn=lambda *_a: []
    )
    _assert_words_ok(ts, script)
    assert find_active_audio_subtitle_gaps(ts.words, wav, scene_timings=timings) == []
    assert list(ts.words[:4]) == before[:4]
    assert list(ts.words[-4:]) == after[-4:]


def test_title_intro_is_exempt_from_gap_gate_but_scene_gaps_are_not(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "voz.wav", 12.0)
    manifest = AudioManifest(
        voice_clean_path=str(wav),
        master_audio_path=str(wav),
        duration_sec=12.0,
        lufs_measured=-16.0,
        title_intro_end_ms=3984,
        scene_timings=[SceneTiming(scene_id=1, start_ms=4434, end_ms=12000)],
    )
    intro = resolve_title_intro_range_sec(manifest)
    assert intro == (0.0, 4.434)
    assert resolve_title_intro_range_sec(manifest.model_copy(update={"title_intro_end_ms": None})) is None

    srt = tmp_path / "c.srt"
    compile_srt_captions(_doc(_heard(" ".join(["palabra"] * 25), 4434)), srt)
    assert run_subtitles_qa_gate(srt, audio_path=wav, uncaptioned_range_sec=intro).ok
    with pytest.raises(SubtitlesQAGateError):
        run_subtitles_qa_gate(srt, audio_path=wav)

    compile_srt_captions(_doc(_heard(" ".join(["palabra"] * 15), 7400)), srt)
    with pytest.raises(SubtitlesQAGateError, match="hueco sin subtítulos"):
        run_subtitles_qa_gate(srt, audio_path=wav, uncaptioned_range_sec=intro)
