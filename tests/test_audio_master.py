"""Tests para `src/audio_master.py` (silencios, fades, concatenación, ambiente y masterización)."""

from __future__ import annotations

import logging
import math
import struct
import wave
from pathlib import Path

import pytest

from src.audio_master import (
    MASTER_SAMPLE_RATE,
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


def _assert_standard_wav(path: Path, *, sample_rate: int = TTS_SAMPLE_RATE) -> None:
    assert path.is_file()
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == TTS_CHANNELS
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sample_rate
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

    _assert_standard_wav(master_wav, sample_rate=MASTER_SAMPLE_RATE)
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

    _assert_standard_wav(master_wav, sample_rate=MASTER_SAMPLE_RATE)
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
    _assert_standard_wav(master_wav, sample_rate=MASTER_SAMPLE_RATE)
    integrated, true_peak = measure_ebur128(master_wav)
    assert integrated is not None
    assert -18.0 <= integrated <= -12.0
    assert true_peak is not None
    assert true_peak <= -0.5
    assert res.lufs_measured <= 0.0


def test_segment_narration_for_pauses_sleep_vs_documentary() -> None:
    from src.audio_master import (
        DOC_PARAGRAPH_PAUSE_MS,
        DOC_QUOTE_PAUSE_MS,
        DOC_SHORT_SENTENCE_PAUSE_MS,
        SLEEP_PARAGRAPH_PAUSE_MS,
        SLEEP_SENTENCE_PAUSE_MS,
        segment_narration_for_pauses,
    )

    sleep_text = (
        "Rain tapped gently on the stone\nroof. The harbor lanterns dimmed in the mist.\n\n"
        "Far across the bay, the watchman closed his ledger."
    )
    sleep_segs = segment_narration_for_pauses(sleep_text, pacing_profile="sleep_history", seed_key="s1")
    assert len(sleep_segs) == 3
    assert sleep_segs[0][0] == "Rain tapped gently on the stone roof."
    assert SLEEP_SENTENCE_PAUSE_MS[0] <= sleep_segs[0][1] <= SLEEP_SENTENCE_PAUSE_MS[1]
    assert SLEEP_PARAGRAPH_PAUSE_MS[0] <= sleep_segs[1][1] <= SLEEP_PARAGRAPH_PAUSE_MS[1]
    assert sleep_segs[2][1] == 0

    doc_text = (
        "Nobody answered. "
        'The logbook read simply: "All hands abandoned ship at dawn." '
        "Although the compass needle spun wildly for hours, the officers kept marching north along the frozen ridge, hoping to reach shelter before dark.\n\n"
        "Why did they leave the boats behind?"
    )
    doc_segs = segment_narration_for_pauses(doc_text, pacing_profile="archive_documentary", seed_key="d1")
    assert len(doc_segs) == 4
    # Frase corta ("Nobody answered.") -> pausa corta
    assert DOC_SHORT_SENTENCE_PAUSE_MS[0] <= doc_segs[0][1] <= DOC_SHORT_SENTENCE_PAUSE_MS[1]
    # Cita ("...at dawn.\"") -> pausa más larga que frase corta
    assert DOC_QUOTE_PAUSE_MS[0] <= doc_segs[1][1] <= DOC_QUOTE_PAUSE_MS[1]
    assert doc_segs[1][1] > doc_segs[0][1]
    # Oración larga con comas se mantiene entera (nunca corta a mitad de cláusula)
    assert doc_segs[2][0].startswith("Although the compass needle")
    assert doc_segs[2][0].endswith("before dark.")
    # Salto de párrafo -> pausa de párrafo
    assert DOC_PARAGRAPH_PAUSE_MS[0] <= doc_segs[2][1] <= DOC_PARAGRAPH_PAUSE_MS[1]
    assert doc_segs[3][1] == 0

    # Modo uniform: sin segmentación interna
    uniform_segs = segment_narration_for_pauses(sleep_text, pacing_profile="uniform")
    assert len(uniform_segs) == 1
    assert uniform_segs[0][1] == 0


def test_resolve_scene_pause_ms_profiles() -> None:
    from src.audio_master import (
        DOC_CHAPTER_SCENE_PAUSE_MS,
        DOC_SCENE_PAUSE_MS,
        SLEEP_SCENE_PAUSE_MS,
        resolve_scene_pause_ms,
    )

    s1 = Scene(scene_id=1, narration_text="First scene ends calmly.", visual_prompt="v1", mood="calm", pause_after_ms=600)
    s2 = Scene(
        scene_id=2,
        chapter_title="Chapter II",
        narration_text="Second scene begins.",
        visual_prompt="v2",
        mood="tense",
        pause_after_ms=0,
    )
    s3 = Scene(
        scene_id=3,
        narration_text="Third scene continues.",
        visual_prompt="v3",
        mood="tense",
        pause_after_ms=0,
    )

    sleep_p1 = resolve_scene_pause_ms(s1, is_last=False, next_scene=s2, pacing_profile="sleep_history")
    assert SLEEP_SCENE_PAUSE_MS[0] <= sleep_p1 <= SLEEP_SCENE_PAUSE_MS[1]
    assert resolve_scene_pause_ms(s2, is_last=True, pacing_profile="sleep_history") == 0

    doc_chapter_p = resolve_scene_pause_ms(s1, is_last=False, next_scene=s2, pacing_profile="archive_documentary")
    assert DOC_CHAPTER_SCENE_PAUSE_MS[0] <= doc_chapter_p <= DOC_CHAPTER_SCENE_PAUSE_MS[1]
    assert 600 <= doc_chapter_p <= 900

    doc_scene_p = resolve_scene_pause_ms(s2, is_last=False, next_scene=s3, pacing_profile="archive_documentary")
    assert DOC_SCENE_PAUSE_MS[0] <= doc_scene_p <= DOC_SCENE_PAUSE_MS[1]
    assert 600 <= doc_scene_p <= 900


def test_synthesize_script_scenes_with_sleep_pauses(tmp_path: Path) -> None:
    scenes = [
        Scene(
            scene_id=1,
            narration_text="First quiet sentence. Second quiet sentence.",
            visual_prompt="v1",
            mood="calm",
            pause_after_ms=600,
        ),
        Scene(
            scene_id=2,
            narration_text="Final line.",
            visual_prompt="v2",
            mood="calm",
            pause_after_ms=0,
        ),
    ]
    tts = _FakeTTS(duration_sec=0.25)
    clips = synthesize_script_scenes(
        scenes,
        tts,
        "en-US-AndrewMultilingualNeural",
        tmp_path / "clips",
        speed=0.88,
        pacing_profile="sleep_history",
    )
    assert len(clips) == 2
    assert len(tts.calls) == 3  # 2 oraciones en escena 1 + 1 en escena 2
    # Escena 1 = 0.25s + (0.85s..1.2s) + 0.25s => >= 1.30s
    dur_scene_1 = get_audio_duration_sec(clips[0].wav_path)
    assert 1.30 <= dur_scene_1 <= 1.75
    # Pausa entre escena 1 y 2 en rango sleep (1800..2500ms)
    assert 1800 <= clips[0].pause_after_ms <= 2500
    assert clips[1].pause_after_ms == 0


def test_voice_postprocess_filter_and_sleep_vs_doc_master_mix(tmp_path: Path, demo_ambient_dir: Path) -> None:
    from src.audio_master import (
        apply_voice_postprocess,
        build_master_mix_filter,
        build_voice_postprocess_filter,
        measure_ebur128,
    )

    sleep_filter = build_voice_postprocess_filter("sleep_warm")
    assert sleep_filter is not None
    assert "equalizer=f=4200" in sleep_filter
    assert "highshelf=f=6500" in sleep_filter
    assert "lowpass=f=6500" in sleep_filter
    assert "acompressor=" in sleep_filter

    doc_filter = build_voice_postprocess_filter("documentary_clear")
    assert doc_filter is not None
    assert "highshelf" not in doc_filter
    assert build_voice_postprocess_filter("none") is None

    # Verificar grafo de mezcla Sleep History (sin ducking, aplanamiento de música + lecho ambiental)
    sleep_mix = build_master_mix_filter(
        voice_duration=20.0,
        music_gain_db=-28.0,
        fade_sec=2.0,
        enable_ducking=False,
        flatten_music_dynamics=True,
        ambient_bed_preset="night",
        ambient_bed_db=-34.0,
    )
    assert "acompressor=" in sleep_mix
    assert "alimiter=limit=0.35" in sleep_mix
    assert "volume=-28.0dB" in sleep_mix
    assert "anoisesrc=" in sleep_mix
    assert "volume=-34.0dB" in sleep_mix
    assert "amix=inputs=3" in sleep_mix
    assert "sidechaincompress" not in sleep_mix

    # Ejecución real de FFmpeg para Sleep History (voz cálida + música aplanada + lecho nocturno)
    voice_clean = _write_tone_wav(tmp_path / VOICE_CLEAN_FILENAME, duration_sec=1.5, amplitude=0.3)
    processed = apply_voice_postprocess(voice_clean, tmp_path / "voice_warm.wav", profile="sleep_warm")
    _assert_standard_wav(processed)

    sleep_master = tmp_path / "sleep_master.wav"
    res_sleep = master_audio(
        voice_clean,
        sleep_master,
        target_voice_lufs=-16.0,
        ambient_track="demo_ambient.wav",
        music_gain_db_under_voice=-28.0,
        enable_ducking=False,
        voice_postprocess_profile="sleep_warm",
        flatten_music_dynamics=True,
        ambient_bed_track="night",
        ambient_bed_db=-34.0,
        ambient_dir=demo_ambient_dir,
        two_pass=False,
    )
    _assert_standard_wav(sleep_master, sample_rate=MASTER_SAMPLE_RATE)
    integrated_s, peak_s = measure_ebur128(sleep_master)
    assert integrated_s is not None and -20.0 <= integrated_s <= -12.0
    assert peak_s is not None and peak_s <= -0.5
    assert res_sleep.lufs_measured <= 0.0

    # Ejecución real de FFmpeg para Documental (ducking -20 dB + voz clara)
    doc_master = tmp_path / "doc_master.wav"
    res_doc = master_audio(
        voice_clean,
        doc_master,
        target_voice_lufs=-15.0,
        ambient_track="demo_ambient.wav",
        music_gain_db_under_voice=-20.0,
        enable_ducking=True,
        voice_postprocess_profile="documentary_clear",
        flatten_music_dynamics=False,
        ambient_bed_track=None,
        ambient_dir=demo_ambient_dir,
        two_pass=False,
    )
    _assert_standard_wav(doc_master, sample_rate=MASTER_SAMPLE_RATE)
    integrated_d, peak_d = measure_ebur128(doc_master)
    assert integrated_d is not None and -19.0 <= integrated_d <= -11.0
    assert peak_d is not None and peak_d <= -0.5
    assert res_doc.lufs_measured <= 0.0

    # Solo lecho ambiental (sin música) también funciona
    bed_only_master = tmp_path / "bed_only_master.wav"
    res_bed = master_audio(
        voice_clean,
        bed_only_master,
        target_voice_lufs=-16.0,
        ambient_track=None,
        ambient_bed_track="rain",
        ambient_bed_db=-36.0,
        ambient_dir=demo_ambient_dir,
        two_pass=False,
    )
    _assert_standard_wav(bed_only_master, sample_rate=MASTER_SAMPLE_RATE)
    assert res_bed.ambient_used is None
    assert res_bed.duration_sec == pytest.approx(1.5, abs=0.05)


def test_edge_broadcast_voice_postprocess_chain(tmp_path: Path) -> None:
    from src.audio_master import (
        EDGE_BROADCAST_VOICE_EQ_FILTER,
        apply_edge_broadcast_voice_chain,
        build_voice_postprocess_filter,
        resolve_voice_postprocess_profile,
    )

    assert resolve_voice_postprocess_profile("edge_broadcast", "sleep_history") == "edge_broadcast"
    edge_filter = build_voice_postprocess_filter("edge_broadcast")
    doc_filter = build_voice_postprocess_filter("documentary_clear")
    assert edge_filter == EDGE_BROADCAST_VOICE_EQ_FILTER
    assert doc_filter == EDGE_BROADCAST_VOICE_EQ_FILTER
    assert "highpass=f=80" in edge_filter
    assert "equalizer=f=180:t=q:w=1.2:g=2" in edge_filter
    assert "equalizer=f=3500:t=q:w=1.5:g=1.5" in edge_filter
    assert "acompressor=" in edge_filter

    raw_voice = _write_tone_wav(tmp_path / "voice_raw.wav", duration_sec=1.2, amplitude=0.25)
    processed_voice = tmp_path / "voice_eq.wav"
    apply_edge_broadcast_voice_chain(raw_voice, processed_voice, include_loudnorm=True)
    _assert_standard_wav(processed_voice)
    assert get_audio_duration_sec(processed_voice) == pytest.approx(1.2, abs=0.08)


def test_documentary_ducking_strength_and_sleep_ambient_bed_features(tmp_path: Path) -> None:
    from src.audio_master import (
        DEFAULT_DUCKING_RATIO,
        DEFAULT_DUCKING_THRESHOLD,
        build_crossfaded_loop_tile,
        build_master_mix_filter,
        measure_ebur128,
        resolve_scene_ambient_bed,
    )

    # 1. Ducking documental más marcado por defecto
    assert DEFAULT_DUCKING_THRESHOLD <= 0.015
    assert DEFAULT_DUCKING_RATIO >= 8.0
    doc_mix = build_master_mix_filter(
        voice_duration=25.0,
        music_gain_db=-24.0,
        fade_sec=2.0,
        enable_ducking=True,
    )
    assert "volume=-24.0dB" in doc_mix
    assert f"threshold={DEFAULT_DUCKING_THRESHOLD}" in doc_mix
    assert f"ratio={DEFAULT_DUCKING_RATIO}" in doc_mix

    # 2. Resolución coherente con la escena para ambient_bed_track="auto"
    assert resolve_scene_ambient_bed("auto", environment="cabin_woods", channel_mode="sleep_history") == "fireplace"
    assert resolve_scene_ambient_bed("auto", environment="great_lakes_storm", channel_mode="sleep_history") == "rain"
    assert resolve_scene_ambient_bed("auto", environment="snow_mountains", channel_mode="sleep_history") == "wind"
    assert resolve_scene_ambient_bed("auto", text_hint="A cozy cabin hearth in winter", channel_mode="sleep_history") == "fireplace"
    assert resolve_scene_ambient_bed("auto", text_hint="Gentle rain over old harbor", channel_mode="sleep_history") == "rain"
    assert resolve_scene_ambient_bed("auto", channel_mode="sleep_history") == "night"
    assert resolve_scene_ambient_bed("fireplace", environment="snow_mountains") == "fireplace"
    assert resolve_scene_ambient_bed(None, environment="cabin_woods") is None

    # 3. Preset procedural fireplace en filtro y ejecución real FFmpeg
    fire_filter = build_master_mix_filter(
        voice_duration=10.0,
        music_gain_db=-28.0,
        fade_sec=1.5,
        enable_ducking=False,
        has_music=False,
        ambient_bed_preset="fireplace",
        ambient_bed_db=-28.0,
    )
    assert "[bed_fire_low]" in fire_filter
    assert "[bed_fire_crackle]" in fire_filter
    assert "volume=-28.0dB" in fire_filter

    voice_clean = _write_tone_wav(tmp_path / "voice.wav", duration_sec=2.0, amplitude=0.3)
    fire_master = tmp_path / "fire_master.wav"
    res_fire = master_audio(
        voice_clean,
        fire_master,
        target_voice_lufs=-16.0,
        ambient_track=None,
        voice_postprocess_profile="sleep_warm",
        ambient_bed_track="fireplace",
        ambient_bed_db=-28.0,
        two_pass=False,
    )
    _assert_standard_wav(fire_master, sample_rate=MASTER_SAMPLE_RATE)
    integrated, peak = measure_ebur128(fire_master)
    assert integrated is not None and -20.0 <= integrated <= -12.0
    assert peak is not None and peak <= -0.5
    assert res_fire.duration_sec == pytest.approx(2.0, abs=0.05)

    # 4. Archivo de cama ambiental loopeado con crossfade (tile de duración D - xfade)
    short_bed = _write_tone_wav(tmp_path / "short_bed.wav", duration_sec=0.9, freq_hz=180.0, amplitude=0.15)
    tile = build_crossfaded_loop_tile(short_bed, tmp_path / "tile.wav", crossfade_sec=0.25)
    _assert_standard_wav(tile, sample_rate=MASTER_SAMPLE_RATE)
    tile_dur = get_audio_duration_sec(tile)
    assert tile_dur == pytest.approx(0.65, abs=0.05)

    file_bed_master = tmp_path / "file_bed_master.wav"
    res_file_bed = master_audio(
        voice_clean,
        file_bed_master,
        target_voice_lufs=-16.0,
        ambient_track=None,
        ambient_bed_track=short_bed,
        ambient_bed_db=-28.0,
        ambient_bed_crossfade_sec=0.25,
        two_pass=False,
    )
    _assert_standard_wav(file_bed_master, sample_rate=MASTER_SAMPLE_RATE)
    assert res_file_bed.duration_sec == pytest.approx(2.0, abs=0.05)
