"""Tests para `src/video_render.py` (encoder, modo scenes en 2 pasos, modo atmosphere y duración)."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from src.models import AudioManifest, SceneTiming
from src.providers.image import MockPlaceholderImageProvider, scene_image_path
from src.video_render import (
    CLIPS_LIST_FILENAME,
    SYNTHETIC_LOOP_FILENAME,
    TMP_CLIPS_DIRNAME,
    _select_varied_loop_sequence,
    detect_video_encoder,
    get_encoder_args,
    get_media_duration_sec,
    render_atmosphere_video,
    render_scenes_video,
    scene_clip_path,
)


def _write_silence_wav(path: Path, duration_sec: float = 10.0, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return path


def _probe_video_stream(path: Path) -> tuple[int, int, str, str]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    width_s, height_s, pix_fmt, r_fps = result.stdout.strip().splitlines()
    return int(width_s), int(height_s), pix_fmt, r_fps


# --- Encoder ---


def test_get_encoder_args_and_invalid() -> None:
    nvenc = get_encoder_args("h264_nvenc")
    assert nvenc == ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-pix_fmt", "yuv420p"]

    x264 = get_encoder_args("libx264")
    assert x264 == ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"]

    with pytest.raises(ValueError, match="no soportado"):
        get_encoder_args("vp9")


def test_detect_video_encoder_prefers_nvenc_and_falls_back() -> None:
    ok = subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout="", stderr="")
    fail = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr="no nvenc")

    with patch("src.video_render.run_cmd", return_value=ok):
        assert detect_video_encoder() == "h264_nvenc"

    with patch("src.video_render.run_cmd", return_value=fail):
        assert detect_video_encoder() == "libx264"


# --- Modo Escenas (10s, 2 pasos, idempotencia) ---


def test_render_scenes_video_10s_matches_audio_and_is_idempotent(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "20261218_001"
    audio_path = _write_silence_wav(run_dir / "03_master.wav", duration_sec=10.0)
    voice_path = _write_silence_wav(run_dir / "03_voice_clean.wav", duration_sec=10.0)

    provider = MockPlaceholderImageProvider()
    for scene_id, mood in [(1, "mysterious"), (2, "warm"), (3, "calm")]:
        provider.generate(
            f"Scene {scene_id}",
            scene_image_path(run_dir, scene_id),
            width=640,
            height=360,
            mood=mood,
            scene_id=scene_id,
        )

    manifest = AudioManifest(
        voice_clean_path=str(voice_path),
        master_audio_path=str(audio_path),
        duration_sec=10.0,
        lufs_measured=-16.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=3300),
            SceneTiming(scene_id=2, start_ms=3300, end_ms=6700),
            SceneTiming(scene_id=3, start_ms=6700, end_ms=10000),
        ],
    )
    output_video = run_dir / "final_scenes.mp4"

    first = render_scenes_video(
        manifest,
        run_dir,
        output_video,
        resolution="640x360",
        fps=24,
        encoder="libx264",
    )

    assert first.output_path == output_video
    assert output_video.is_file()
    assert first.visual_mode == "scenes"
    assert first.encoder_used == "libx264"
    assert first.clips_rendered == 3
    assert first.clips_skipped == 0
    assert (run_dir / TMP_CLIPS_DIRNAME / CLIPS_LIST_FILENAME).is_file()
    for sid in (1, 2, 3):
        assert scene_clip_path(run_dir, sid).is_file()

    w, h, pix_fmt, r_fps = _probe_video_stream(output_video)
    assert (w, h) == (640, 360)
    assert pix_fmt == "yuv420p"
    assert r_fps == "24/1"

    audio_dur = get_media_duration_sec(audio_path)
    video_dur = get_media_duration_sec(output_video)
    assert abs(video_dur - audio_dur) < 0.10

    frames_proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output_video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(frames_proc.stdout.strip()) == 240

    # Segunda ejecución sin force: saltea los 3 clips ya renderizados.
    mtimes_before = [scene_clip_path(run_dir, sid).stat().st_mtime_ns for sid in (1, 2, 3)]
    second = render_scenes_video(
        manifest,
        run_dir,
        output_video,
        resolution="640x360",
        fps=24,
        encoder="libx264",
        force=False,
    )
    mtimes_after = [scene_clip_path(run_dir, sid).stat().st_mtime_ns for sid in (1, 2, 3)]
    assert second.clips_skipped == 3
    assert second.clips_rendered == 0
    assert mtimes_after == mtimes_before


# --- Modo Atmósfera (10s, loop sintético y showwaves) ---


def test_render_atmosphere_requires_loops_when_not_test_mode(tmp_path: Path) -> None:
    audio_path = _write_silence_wav(tmp_path / "03_master.wav", duration_sec=2.0)
    empty_loops = tmp_path / "empty_loops"
    empty_loops.mkdir()

    with pytest.raises(FileNotFoundError, match="test-mode"):
        render_atmosphere_video(
            audio_path,
            tmp_path / "out.mp4",
            loops_dir=empty_loops,
            test_mode=False,
            encoder="libx264",
        )


def test_render_atmosphere_video_10s_with_synthetic_loop_and_waveform(tmp_path: Path) -> None:
    audio_path = _write_silence_wav(tmp_path / "03_master.wav", duration_sec=10.0)
    loops_dir = tmp_path / "loops"
    output_video = tmp_path / "final_atmosphere.mp4"

    result = render_atmosphere_video(
        audio_path,
        output_video,
        loops_dir=loops_dir,
        resolution="640x360",
        fps=24,
        encoder="libx264",
        enable_waveform=True,
        test_mode=True,
        seed=42,
    )

    assert (loops_dir / SYNTHETIC_LOOP_FILENAME).is_file()
    assert result.output_path == output_video
    assert output_video.is_file()
    assert result.visual_mode == "atmosphere"
    assert result.encoder_used == "libx264"

    w, h, pix_fmt, r_fps = _probe_video_stream(output_video)
    assert (w, h) == (640, 360)
    assert pix_fmt == "yuv420p"
    assert r_fps == "24/1"

    audio_dur = get_media_duration_sec(audio_path)
    video_dur = get_media_duration_sec(output_video)
    assert abs(video_dur - audio_dur) < 0.10

    frames_proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output_video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(frames_proc.stdout.strip()) == 240


def test_select_varied_loop_sequence_avoids_consecutive_repeats() -> None:
    loops = [(Path("a.mp4"), 3.0), (Path("b.mp4"), 3.0), (Path("c.mp4"), 3.0)]
    seq = _select_varied_loop_sequence(loops, target_duration_sec=25.0, seed=123)
    assert len(seq) == 9
    for prev, curr in zip(seq, seq[1:]):
        assert prev != curr
