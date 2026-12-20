"""Tests para `src/audio_master.py` (silencios, fades, concatenación, ambiente y masterización)."""

from __future__ import annotations

import logging
import math
import struct
import wave
from pathlib import Path

import pytest

from src.audio_master import (
    MASTER_AUDIO_FILENAME,
    VOICE_CLEAN_FILENAME,
    SceneAudioClip,
    apply_edge_fades,
    concat_scene_clips,
    ensure_demo_ambient,
    generate_silence_wav,
    master_audio,
    synthesize_script_scenes,
)
from src.models import AudioManifest, Scene
from src.providers.tts import TTS_CHANNELS, TTS_SAMPLE_RATE, TTSProvider, get_audio_duration_sec


def _write_tone_wav(
    path: Path,
    *,
    duration_sec: float = 0.5,
    freq_hz: float = 440.0,
    amplitude: float = 0.3,
    sample_rate: int = TTS_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(sample_rate * duration_sec))
    peak = int(32767 * amplitude)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            val = int(peak * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val) * channels)
        wf.writeframes(bytes(frames))
    return path


def _assert_standard_wav(path: Path) -> None:
    assert path.is_file()
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == TTS_CHANNELS
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == TTS_SAMPLE_RATE
        assert wf.getnframes() > 0


class _FakeTTS(TTSProvider):
    def __init__(self, duration_sec: float = 0.4) -> None:
        self.duration_sec = duration_sec
        self.calls: list[str] = []

    def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
        self.calls.append(text)
        _write_tone_wav(Path(output_wav), duration_sec=self.duration_sec, freq_hz=330.0)
        return self.duration_sec


@pytest.fixture()
def demo_ambient_dir(tmp_path: Path) -> Path:
    music_dir = tmp_path / "music"
    generated = ensure_demo_ambient(music_dir, duration_sec=0.8, color="pink")
    assert generated is not None
    assert generated.is_file()
    return music_dir


def test_generate_silence_and_edge_fades(tmp_path: Path) -> None:
    silence = generate_silence_wav(350, tmp_path / "sil.wav")
    _assert_standard_wav(silence)
    assert get_audio_duration_sec(silence) == pytest.approx(0.35, abs=0.02)

    tone = _write_tone_wav(tmp_path / "tone.wav", duration_sec=0.2)
    faded = apply_edge_fades(tone, tmp_path / "faded.wav", fade_ms=8)
    _assert_standard_wav(faded)
    assert get_audio_duration_sec(faded) == pytest.approx(0.2, abs=0.02)

    # Clip más corto que 2 * fade_ms no debe fallar
    tiny = _write_tone_wav(tmp_path / "tiny.wav", duration_sec=0.01)
    tiny_faded = apply_edge_fades(tiny, tmp_path / "tiny_faded.wav", fade_ms=10)
    _assert_standard_wav(tiny_faded)


def test_concat_scene_clips_and_timings(tmp_path: Path) -> None:
    c1 = _write_tone_wav(tmp_path / "s1.wav", duration_sec=0.4, freq_hz=300.0)
    c2 = _write_tone_wav(tmp_path / "s2.wav", duration_sec=0.6, freq_hz=500.0)
    voice_clean = tmp_path / VOICE_CLEAN_FILENAME

    timings, total_dur = concat_scene_clips(
        [
            SceneAudioClip(scene_id=1, wav_path=c1, pause_after_ms=300),
            SceneAudioClip(scene_id=2, wav_path=c2, pause_after_ms=200),
        ],
        voice_clean,
        fade_ms=8,
    )

    _assert_standard_wav(voice_clean)
    assert total_dur == pytest.approx(1.5, abs=0.05)
    assert len(timings) == 2
    assert timings[0].scene_id == 1
    assert timings[0].start_ms == 0
    assert timings[0].end_ms == pytest.approx(400, abs=15)
    assert timings[1].scene_id == 2
    assert timings[1].start_ms == pytest.approx(700, abs=20)
    assert timings[1].end_ms == pytest.approx(1300, abs=25)
    assert timings[1].start_ms >= timings[0].end_ms


def test_synthesize_script_scenes_helper(tmp_path: Path) -> None:
    scenes = [
        Scene(scene_id=1, narration_text="First.", visual_prompt="img 1", mood="calm", pause_after_ms=250),
        Scene(scene_id=2, narration_text="Second.", visual_prompt="img 2", mood="tense", pause_after_ms=0),
    ]
    clips_dir = tmp_path / "clips"
    # Pre-crear escena 1 válida y escena 2 vacía para probar resume
    _write_tone_wav(clips_dir / "scene_001.wav", duration_sec=0.3)
    (clips_dir / "scene_002.wav").write_bytes(b"")

    tts = _FakeTTS(0.3)
    clips = synthesize_script_scenes(scenes, tts, "voice", clips_dir)
    assert len(clips) == 2
    assert all(c.wav_path.is_file() for c in clips)
    assert tts.calls == ["Second."]
    assert clips[0].pause_after_ms == 250
    assert clips[1].pause_after_ms == 0

    # Con force=True regenera todas
    tts_force = _FakeTTS(0.3)
    synthesize_script_scenes(scenes, tts_force, "voice", clips_dir, force=True)
    assert tts_force.calls == ["First.", "Second."]


def test_ensure_demo_ambient_skips_when_non_empty(tmp_path: Path) -> None:
    music_dir = tmp_path / "music"
    first = ensure_demo_ambient(music_dir, duration_sec=0.5, color="brown")
    assert first is not None and first.name == "demo_ambient.wav"
    assert ensure_demo_ambient(music_dir, duration_sec=0.5) is None


@pytest.mark.parametrize("two_pass", [True, False])
def test_master_audio_with_looped_ambient(tmp_path: Path, demo_ambient_dir: Path, two_pass: bool) -> None:
    # Voz más larga (1.6s) que la pista ambiente (0.8s) para probar el loop
    voice_clean = _write_tone_wav(tmp_path / VOICE_CLEAN_FILENAME, duration_sec=1.6, amplitude=0.25)
    master_wav = tmp_path / MASTER_AUDIO_FILENAME

    result = master_audio(
        voice_clean,
        master_wav,
        target_lufs=-14.0,
        ambient_track="demo_ambient.wav",
        ambient_db=-24.0,
        ambient_dir=demo_ambient_dir,
        ambient_fade_sec=2.0,  # se acota automáticamente a duration/2
        two_pass=two_pass,
    )

    _assert_standard_wav(master_wav)
    assert result.ambient_used == demo_ambient_dir / "demo_ambient.wav"
    assert result.duration_sec == pytest.approx(1.6, abs=0.05)
    assert result.lufs_measured <= 0.0


def test_master_audio_without_ambient_warns_and_validates_manifest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    c1 = _write_tone_wav(tmp_path / "s1.wav", duration_sec=0.5)
    voice_clean = tmp_path / VOICE_CLEAN_FILENAME
    timings, _ = concat_scene_clips([SceneAudioClip(scene_id=1, wav_path=c1, pause_after_ms=100)], voice_clean)

    master_wav = tmp_path / MASTER_AUDIO_FILENAME
    logger = logging.getLogger("test_audio_master_no_amb")
    logger.propagate = True

    with caplog.at_level(logging.WARNING, logger="test_audio_master_no_amb"):
        result = master_audio(
            voice_clean,
            master_wav,
            ambient_track="no_existe.wav",
            ambient_dir=tmp_path / "empty_music",
            two_pass=False,
            logger=logger,
        )

    _assert_standard_wav(master_wav)
    assert result.ambient_used is None
    assert any("no encontrada" in rec.message for rec in caplog.records)

    manifest = AudioManifest(
        voice_clean_path=str(voice_clean),
        master_audio_path=str(master_wav),
        duration_sec=result.duration_sec,
        lufs_measured=result.lufs_measured,
        scene_timings=timings,
    )
    assert manifest.duration_sec == pytest.approx(0.6, abs=0.05)


def test_master_mix_filter_includes_sidechaincompress_and_limiter() -> None:
    from src.audio_master import build_master_mix_filter

    with_duck = build_master_mix_filter(
        voice_duration=30.0,
        music_gain_db=-30.0,
        fade_sec=1.5,
        enable_ducking=True,
    )
    assert "sidechaincompress=" in with_duck
    assert "attack=30.0" in with_duck
    assert "release=500.0" in with_duck
    assert "volume=-30.0dB" in with_duck
    assert "alimiter=" in with_duck

    without_duck = build_master_mix_filter(
        voice_duration=30.0,
        music_gain_db=-26.0,
        fade_sec=1.5,
        enable_ducking=False,
    )
    assert "sidechaincompress=" not in without_duck
    assert "alimiter=" in without_duck


def test_master_audio_ducking_and_ebur128_no_clipping(tmp_path: Path, demo_ambient_dir: Path) -> None:
    from src.audio_master import measure_ebur128

    voice_clean = _write_tone_wav(tmp_path / VOICE_CLEAN_FILENAME, duration_sec=2.0, amplitude=0.35)
    master_wav = tmp_path / MASTER_AUDIO_FILENAME

    res = master_audio(
        voice_clean,
        master_wav,
        target_voice_lufs=-15.0,
        ambient_track="demo_ambient.wav",
        music_gain_db_under_voice=-30.0,
        enable_ducking=True,
        ambient_dir=demo_ambient_dir,
        two_pass=False,
    )
    _assert_standard_wav(master_wav)
    integrated, true_peak = measure_ebur128(master_wav)
    assert integrated is not None
    assert -18.0 <= integrated <= -12.0
    assert true_peak is not None
    assert true_peak <= -0.5
    assert res.lufs_measured <= 0.0
