"""Tests para sanitizador determinístico pre-TTS, Audio QA Gate post-TTS y Subtitles QA Gate pre-render."""

from __future__ import annotations

import importlib
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from src.media_qa_gate import (
    AudioQAGateError,
    SubtitlesQAGateError,
    measure_wav_stats,
    normalize_wav_peak_ceiling,
    resolve_critical_wpm_bounds,
    resolve_wpm_bounds,
    run_audio_clips_qa_gate,
    run_pre_render_audio_qa_gate,
    run_subtitles_qa_gate,
    trim_scene_clip_silences,
)
from src.models import (
    AudioManifest,
    Scene,
    SceneTiming,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
    save_json_model,
)
from src.subtitles import compile_ass_subtitles, compile_srt_captions
from src.tts_text_normalizer import (
    PreTTSSanitizationError,
    detect_duplicate_consecutive_words,
    normalize_text_for_tts,
    sanitize_pre_tts_text,
)
from src.utils import load_channel_config

video_stage = importlib.import_module("src.stages.03_video")


def _write_pcm_wav(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int = 24000,
) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return path


def _sine_wave(duration_sec: float, *, amplitude: float = 0.25, freq_hz: float = 220.0, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    return amplitude * np.sin(2.0 * math.pi * freq_hz * t)


# ---------------------------------------------------------------------------
# 1. Sanitizador determinístico pre-TTS (EN / ES)
# ---------------------------------------------------------------------------


def test_pre_tts_sanitizer_spanish_strips_markdown_labels_symbols_and_dups() -> None:
    raw = (
        "[Escena 1] Narrador: **El el** pago de $500 — con un 15% de interés; "
        "(pausa) dejó la cuenta en €100.... ★ `secreto` #nota en EE.UU."
    )
    cleaned = sanitize_pre_tts_text(raw, language="es", strict=True)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "#" not in cleaned
    assert "★" not in cleaned
    assert "[Escena 1]" not in cleaned
    assert "Narrador:" not in cleaned
    assert "(pausa)" not in cleaned
    assert "—" not in cleaned
    assert ";" not in cleaned
    assert "el el" not in cleaned.lower()
    assert "500 dólares" in cleaned
    assert "15 por ciento" in cleaned
    assert "100 euros" in cleaned
    assert "Estados Unidos" in cleaned


def test_pre_tts_sanitizer_english_normalizes_currency_percent_and_dups() -> None:
    raw = (
        "[Scene 2] Narrator: *The the* vault held $1.5M — nearly 40% of the reserve; "
        "(pause) plus £250 in U.S. notes...."
    )
    cleaned = sanitize_pre_tts_text(raw, language="en", strict=True)
    assert "[Scene 2]" not in cleaned
    assert "Narrator:" not in cleaned
    assert "(pause)" not in cleaned
    assert "—" not in cleaned
    assert ";" not in cleaned
    assert "the the" not in cleaned.lower()
    assert "1.5 million dollars" in cleaned
    assert "40 percent" in cleaned
    assert "250 pounds" in cleaned
    assert "United States" in cleaned

    # También funciona integrado en normalize_text_for_tts
    tts_ready = normalize_text_for_tts("The the cost was $500.", language="en")
    assert "the the" not in tts_ready.lower()
    assert "500 dollars" in tts_ready


def test_pre_tts_sanitizer_detects_duplicates_and_rejects_empty_phrases() -> None:
    assert detect_duplicate_consecutive_words("En el el pasillo the the door") == ["el el", "the the"]
    with pytest.raises(PreTTSSanitizationError):
        sanitize_pre_tts_text("[Escena 1] (pausa) ***", language="es", strict=True)


# ---------------------------------------------------------------------------
# 2. Audio QA Gate (post-TTS)
# ---------------------------------------------------------------------------


def test_audio_qa_gate_rejects_real_digital_clipping(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("horror_nosleep_en")
    # Amplitud 1.0 -> pico ~ 0.0 dBFS (>= -0.1 dBFS, saturación digital real)
    clip = _write_pcm_wav(tmp_path / "scene_001.wav", _sine_wave(3.0, amplitude=1.0))
    scene = Scene(
        scene_id=1,
        narration_text="One two three four five six seven eight.",
        visual_prompt="Room",
        mood="calm",
    )

    with pytest.raises(AudioQAGateError, match="Escena 1.*clipping"):
        run_audio_clips_qa_gate(
            [scene],
            {1: clip},
            channel_cfg=cfg,
            auto_trim_silences=False,
            test_mode=True,
        )


def test_audio_qa_gate_rejects_consecutive_clipped_samples(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("scifi_hfy_en")
    samples = _sine_wave(3.0, amplitude=0.25)
    # Inyectar racha severa de 30 muestras consecutivas en saturación digital real (1.0) (>= 25)
    samples[1000:1030] = 1.0
    clip = _write_pcm_wav(tmp_path / "scene_001.wav", samples)
    scene = Scene(
        scene_id=1,
        narration_text="One two three four five six seven eight.",
        visual_prompt="Night",
        mood="calm",
    )

    with pytest.raises(AudioQAGateError, match="Escena 1.*clipping digital real"):
        run_audio_clips_qa_gate(
            [scene],
            {1: clip},
            channel_cfg=cfg,
            auto_trim_silences=False,
            test_mode=True,
        )


def test_audio_qa_gate_auto_normalizes_4_micro_clipped_samples_with_level_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.media_qa_gate import measure_wav_clipping_details
    from src.utils import run_cmd as real_run_cmd

    cfg, _ = load_channel_config("horror_nosleep_en")
    samples = _sine_wave(3.0, amplitude=0.35)
    # Micro-pico típico de TTS: 4 muestras consecutivas en 0.00 dBFS (1.0)
    samples[1200:1204] = 1.0
    clip = _write_pcm_wav(tmp_path / "scene_005.wav", samples)
    scene = Scene(
        scene_id=5,
        narration_text="One two three four five six seven eight.",
        visual_prompt="Archive",
        mood="calm",
    )

    ffmpeg_af_filters: list[str] = []

    def _spy_run_cmd(cmd: list[str], **kwargs):
        if cmd and cmd[0] == "ffmpeg" and "-af" in cmd:
            ffmpeg_af_filters.append(cmd[cmd.index("-af") + 1])
        return real_run_cmd(cmd, **kwargs)

    monkeypatch.setattr("src.media_qa_gate.run_cmd", _spy_run_cmd)

    report = run_audio_clips_qa_gate(
        [scene],
        {5: clip},
        channel_cfg=cfg,
        auto_trim_silences=False,
        test_mode=True,
    )
    assert report.ok is True
    assert report.errors == []
    assert report.scenes[0].peak_normalized is True
    assert any("normalizado automáticamente" in w for w in report.warnings)
    assert any("level=disabled" in af and "alimiter=limit=0.841" in af for af in ffmpeg_af_filters)

    _, peak_after, _, max_consec_after, ratio_after = measure_wav_clipping_details(clip)
    assert peak_after <= -1.4
    assert max_consec_after == 0
    assert ratio_after == 0.0


def test_sleep_history_142_wpm_and_minus_0_88_dbfs_normalizes_and_passes(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("scifi_hfy_en")  # sleep_history: ideal 100-155 WPM, crítico 65-225 WPM
    assert resolve_wpm_bounds(cfg.channel_mode) == (100.0, 155.0)
    assert resolve_critical_wpm_bounds(cfg.channel_mode) == (65.0, 225.0)
    assert 0.88 <= cfg.tts.speed <= 0.92

    # 71 palabras en 30.0s = 142.0 WPM; amplitud 10^(-0.88/20) ~= 0.90365 -> pico -0.88 dBFS
    amp_minus_0_88 = 10.0 ** (-0.88 / 20.0)
    clip = _write_pcm_wav(tmp_path / "scene_010.wav", _sine_wave(30.0, amplitude=amp_minus_0_88))
    _, peak_before, _ = measure_wav_stats(clip)
    assert -0.92 <= peak_before <= -0.84

    scene = Scene(
        scene_id=10,
        narration_text=" ".join(["gentle"] * 71) + ".",
        visual_prompt="Quiet room at night",
        mood="calm",
    )

    report = run_audio_clips_qa_gate(
        [scene],
        {10: clip},
        channel_cfg=cfg,
        auto_trim_silences=False,
        enforce_wpm=True,
        test_mode=False,
    )
    assert report.ok is True
    assert report.errors == []
    assert len(report.scenes) == 1
    sc_res = report.scenes[0]
    assert 141.0 <= sc_res.wpm <= 143.0
    assert sc_res.peak_normalized is True
    assert sc_res.peak_dbfs <= -1.45
    # Solo warning por pico moderado, nunca warning de WPM (142 está dentro de 100-155)
    assert len(report.warnings) == 1
    assert "normalizado automáticamente" in report.warnings[0]

    _, peak_after, _ = measure_wav_stats(clip)
    assert peak_after <= -1.45


def test_audio_qa_gate_wpm_separates_ideal_warning_from_critical_hard_fail(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("scifi_hfy_en")  # sleep_history: ideal 100-155, crítico 65-225

    # 170 WPM (85 palabras en 30s): fuera de ideal (100-155) pero dentro de crítico (65-225) -> WARNING, pasa
    clip_170 = _write_pcm_wav(tmp_path / "scene_170.wav", _sine_wave(30.0, amplitude=0.25))
    scene_170 = Scene(scene_id=1, narration_text=" ".join(["word"] * 85) + ".", visual_prompt="Night", mood="calm")
    rep_170 = run_audio_clips_qa_gate(
        [scene_170],
        {1: clip_170},
        channel_cfg=cfg,
        auto_trim_silences=False,
        enforce_wpm=True,
        test_mode=False,
    )
    assert rep_170.ok is True
    assert any("rango ideal" in w for w in rep_170.warnings)

    # 80 WPM (40 palabras en 30s): fuera de ideal (100-155) pero dentro de crítico (65-225) -> WARNING, pasa
    clip_80 = _write_pcm_wav(tmp_path / "scene_080.wav", _sine_wave(30.0, amplitude=0.25))
    scene_80 = Scene(scene_id=2, narration_text=" ".join(["word"] * 40) + ".", visual_prompt="Night", mood="calm")
    rep_80 = run_audio_clips_qa_gate(
        [scene_80],
        {2: clip_80},
        channel_cfg=cfg,
        auto_trim_silences=False,
        enforce_wpm=True,
        test_mode=False,
    )
    assert rep_80.ok is True
    assert any("rango ideal" in w for w in rep_80.warnings)

    # 55 WPM (27 palabras en 29.45s): < 65 WPM -> HARD_FAIL
    clip_55 = _write_pcm_wav(tmp_path / "scene_055.wav", _sine_wave(29.45, amplitude=0.25))
    scene_55 = Scene(scene_id=3, narration_text=" ".join(["word"] * 27) + ".", visual_prompt="Night", mood="calm")
    with pytest.raises(AudioQAGateError, match="Escena 3.*WPM fuera de rango crítico"):
        run_audio_clips_qa_gate(
            [scene_55],
            {3: clip_55},
            channel_cfg=cfg,
            auto_trim_silences=False,
            enforce_wpm=True,
            test_mode=False,
        )


def test_normalize_wav_peak_ceiling_caps_minus_0_88_dbfs_to_minus_1_5_dbfs(tmp_path: Path) -> None:
    amp_minus_0_88 = 10.0 ** (-0.88 / 20.0)
    clip = _write_pcm_wav(tmp_path / "hot.wav", _sine_wave(2.0, amplitude=amp_minus_0_88))
    changed, peak_before, peak_after = normalize_wav_peak_ceiling(clip, target_ceiling_dbfs=-1.5)
    assert changed is True
    assert -0.92 <= peak_before <= -0.84
    assert peak_after <= -1.45

    # Idempotencia: segunda llamada no necesita modificar el WAV
    changed2, _, _ = normalize_wav_peak_ceiling(clip, target_ceiling_dbfs=-1.5)
    assert changed2 is False


def test_audio_qa_gate_rejects_out_of_range_wpm_for_channel_profile(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("scifi_hfy_en")  # sleep_history: 105-135 WPM
    # 30 palabras en 6.0 segundos = 300 WPM (muy por encima de 135 WPM)
    clip = _write_pcm_wav(tmp_path / "scene_001.wav", _sine_wave(6.0, amplitude=0.25))
    scene = Scene(
        scene_id=1,
        narration_text=" ".join(["word"] * 30) + ".",
        visual_prompt="Night",
        mood="calm",
    )

    with pytest.raises(AudioQAGateError, match="Escena 1.*WPM fuera de rango"):
        run_audio_clips_qa_gate(
            [scene],
            {1: clip},
            channel_cfg=cfg,
            auto_trim_silences=False,
            enforce_wpm=True,
            test_mode=False,
        )


def test_audio_qa_gate_trims_internal_dead_silence_over_1_8s(tmp_path: Path) -> None:
    sr = 24000
    lead_silence = np.zeros(int(1.2 * sr), dtype=np.float32)
    speech_a = _sine_wave(1.0, amplitude=0.25, sr=sr)
    dead_internal = np.zeros(int(2.6 * sr), dtype=np.float32)
    speech_b = _sine_wave(1.0, amplitude=0.25, sr=sr)
    trail_silence = np.zeros(int(1.2 * sr), dtype=np.float32)
    combined = np.concatenate([lead_silence, speech_a, dead_internal, speech_b, trail_silence])

    wav_path = _write_pcm_wav(tmp_path / "scene_001.wav", combined, sample_rate=sr)
    dur_before, _, _ = measure_wav_stats(wav_path)
    assert dur_before > 6.5

    trimmed = trim_scene_clip_silences(
        wav_path,
        channel_mode="confesiones_venganza",
        max_internal_silence_sec=1.8,
    )
    assert trimmed is True
    dur_after, peak_after, _ = measure_wav_stats(wav_path)
    assert dur_after < dur_before - 2.0
    assert peak_after <= -1.0


def test_audio_qa_gate_fails_fast_on_corrupt_or_missing_scene_clip(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("confesiones_venganza_es")
    corrupt = tmp_path / "scene_002.wav"
    corrupt.write_bytes(b"not-a-valid-wav-file-at-all-123456789012345678901234567890")
    scenes = [
        Scene(scene_id=1, narration_text="Hola mundo.", visual_prompt="Dark", mood="calm"),
        Scene(scene_id=2, narration_text="Segunda escena.", visual_prompt="Dark", mood="calm"),
    ]
    good = _write_pcm_wav(tmp_path / "scene_001.wav", _sine_wave(1.5, amplitude=0.2))

    with pytest.raises(AudioQAGateError, match="Escena 2"):
        run_audio_clips_qa_gate(
            scenes,
            {1: good, 2: corrupt},
            channel_cfg=cfg,
            auto_trim_silences=False,
            test_mode=True,
        )


# ---------------------------------------------------------------------------
# 3. Subtitles QA Gate (post-Whisper / pre-render)
# ---------------------------------------------------------------------------


def test_compile_subtitles_strips_music_tags_and_forbidden_punctuation(tmp_path: Path) -> None:
    ts = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word="[Music]", start_ms=0, end_ms=200, probability=0.9),
            WordTimestamp(word="Hello;", start_ms=250, end_ms=600, probability=0.98),
            WordTimestamp(word="darkness—my", start_ms=620, end_ms=1100, probability=0.97),
            WordTimestamp(word="friend.", start_ms=1120, end_ms=1600, probability=0.99),
        ],
    )
    ass_path = compile_ass_subtitles(ts, {"karaoke": False}, tmp_path / "04_subtitles.ass", channel_mode="archive_documentary")
    srt_path = compile_srt_captions(ts, tmp_path / "05_captions.srt", channel_mode="archive_documentary")

    ass_text = ass_path.read_text(encoding="utf-8")
    srt_text = srt_path.read_text(encoding="utf-8")
    for content in (ass_text, srt_text):
        assert "[Music]" not in content
        assert ";" not in content
        assert "—" not in content

    report = run_subtitles_qa_gate(ass_path, srt_path, check_audio_gaps=False)
    assert report.ok is True


def test_subtitles_qa_gate_catches_overlap_line_limit_chars_and_dirty_tokens(tmp_path: Path) -> None:
    bad_srt = tmp_path / "bad.srt"
    bad_srt.write_text(
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "First line is way too long because it clearly exceeds forty-two characters easily\n"
        "Second line\n"
        "Third line forbidden\n\n"
        "2\n"
        "00:00:02,500 --> 00:00:04,000\n"
        "[Music] hello; world — broken\n",
        encoding="utf-8",
    )

    with pytest.raises(SubtitlesQAGateError) as exc_info:
        run_subtitles_qa_gate(None, bad_srt, check_audio_gaps=False)

    msg = str(exc_info.value)
    assert "solapado" in msg
    assert "3 líneas" in msg
    assert "42 caracteres" in msg
    assert "[Music]" in msg
    assert "signo prohibido" in msg


def test_subtitles_qa_gate_detects_active_audio_gap_over_2_5s(tmp_path: Path) -> None:
    # Audio de 8 segundos con señal activa (-12 dBFS > -35 dBFS) en todo el archivo
    audio_path = _write_pcm_wav(tmp_path / "voice.wav", _sine_wave(8.0, amplitude=0.35))
    srt_path = tmp_path / "gap.srt"
    srt_path.write_text(
        "1\n"
        "00:00:00,100 --> 00:00:01,500\n"
        "First caption here.\n\n"
        "2\n"
        "00:00:05,500 --> 00:00:07,800\n"
        "Caption after a four second gap.\n",
        encoding="utf-8",
    )

    with pytest.raises(SubtitlesQAGateError, match="hueco sin subtítulos"):
        run_subtitles_qa_gate(None, srt_path, audio_path=audio_path, check_audio_gaps=True)


def test_video_stage_blocks_before_render_when_subtitles_qa_fails(tmp_path: Path) -> None:
    job_id = "20261229_qa_block"
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True)

    cfg, _ = load_channel_config("horror_nosleep_en")
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id=cfg.channel_id,
            title="QA Pre Render Test",
            language="en",
            target_duration_sec=22,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Opening",
                    narration_text="Hello world from the archive.",
                    visual_prompt="Archive",
                    mood="calm",
                )
            ],
        ),
        run_dir / "02_script.json",
    )
    master_wav = _write_pcm_wav(run_dir / "03_master.wav", _sine_wave(3.0, amplitude=0.2))
    voice_wav = _write_pcm_wav(run_dir / "03_voice_clean.wav", _sine_wave(3.0, amplitude=0.2))
    save_json_model(
        AudioManifest(
            voice_clean_path=str(voice_wav),
            master_audio_path=str(master_wav),
            duration_sec=3.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=3000)],
        ),
        run_dir / "03_audio_manifest.json",
    )
    # Subtítulo con [Music] y `;` que debe bloquear ANTES de renderizar video
    (run_dir / "04_subtitles.ass").write_text(
        "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:02.50,Default,,0,0,0,,[Music] Hello world; from the archive.\n",
        encoding="utf-8",
    )
    (run_dir / "05_captions.srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,500\n[Music] Hello world; from the archive.\n",
        encoding="utf-8",
    )

    with pytest.raises(SubtitlesQAGateError, match="SUBTITLES_QA_GATE_FAILED"):
        video_stage.run_video_stage(
            job_id,
            channel_cfg=cfg,
            test_mode=True,
            runs_dir=runs_dir,
            db_path=tmp_path / "test.db",
        )
    assert not (run_dir / "05_final.mp4").exists()


def test_subtitles_qa_gate_auto_repairs_43_to_47_char_cues_and_passes_with_warning(tmp_path: Path) -> None:
    ass_path = tmp_path / "04_subtitles.ass"
    ass_path.write_text(
        "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:06:30.96,0:06:34.48,Default,,0,0,0,,According to the Dei\\NGratia's helmsman, James Winchester Morehouse's\n"
        "Dialogue: 0,0:06:42.58,0:06:46.16,Default,,0,0,0,,distant, this ship was\\Nobserved heading unsteadily before disappearing\n"
        "Dialogue: 0,0:06:47.26,0:06:50.72,Default,,0,0,0,,adding a layer of intrigue\\Nand prompting speculation regarding potential\n"
        "Dialogue: 0,0:07:32.60,0:07:36.42,Default,,0,0,0,,his tenure passed without\\Nsignificant incident beyond routine voyages.\n",
        encoding="utf-8",
    )

    report = run_subtitles_qa_gate(ass_path, check_audio_gaps=False)
    assert report.ok is True
    assert report.errors == []
    assert any("auto-reparados 4 cue(s)" in w for w in report.warnings)


def test_subtitles_qa_gate_warns_on_mild_overflow_and_long_single_word_without_aborting(tmp_path: Path) -> None:
    srt_path = tmp_path / "mild.srt"
    srt_path.write_text(
        "1\n"
        "00:00:00,500 --> 00:00:03,000\n"
        "Gratia's helmsman, James Winchester Morehouse's\n\n"
        "2\n"
        "00:00:03,200 --> 00:00:05,500\n"
        "SupercalifragilisticexpialidociousExtraordinarily\n",
        encoding="utf-8",
    )

    # Incluso con auto_repair=False, 47 chars (43-54) y palabra suelta larga emiten solo WARNING, nunca HARD_FAIL
    report = run_subtitles_qa_gate(None, srt_path, check_audio_gaps=False, auto_repair=False)
    assert report.ok is True
    assert report.errors == []
    assert len(report.warnings) == 2
    assert all("desborde leve" in w for w in report.warnings)


def test_subtitles_qa_gate_hard_fails_on_structural_errors_and_broken_markup(tmp_path: Path) -> None:
    # 1. Línea sin envolver > 65 chars -> HARD_FAIL
    long_srt = tmp_path / "unwrapped.srt"
    long_srt.write_text(
        "1\n"
        "00:00:00,500 --> 00:00:04,000\n"
        "This single unwrapped line is definitely way longer than sixty-five characters in total\n",
        encoding="utf-8",
    )
    with pytest.raises(SubtitlesQAGateError, match="excede 65 caracteres"):
        run_subtitles_qa_gate(None, long_srt, check_audio_gaps=False)

    # 2. Markup roto (tag ASS crudo en SRT / llave sin cerrar en ASS) -> HARD_FAIL
    broken_srt = tmp_path / "broken_markup.srt"
    broken_srt.write_text(
        "1\n"
        "00:00:00,500 --> 00:00:02,000\n"
        "{\\kf25}Broken karaoke tag in srt\n",
        encoding="utf-8",
    )
    with pytest.raises(SubtitlesQAGateError, match="markup"):
        run_subtitles_qa_gate(None, broken_srt, check_audio_gaps=False)

    # 3. Timestamp invertido -> HARD_FAIL
    inv_srt = tmp_path / "inverted.srt"
    inv_srt.write_text(
        "1\n"
        "00:00:04,000 --> 00:00:02,000\n"
        "Inverted cue.\n",
        encoding="utf-8",
    )
    with pytest.raises(SubtitlesQAGateError, match="timestamp invertido"):
        run_subtitles_qa_gate(None, inv_srt, check_audio_gaps=False)

