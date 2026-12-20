"""Tests para `src/stages/03_video.py` y el subcomando CLI `video`."""

from __future__ import annotations

import importlib
import subprocess
import wave
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from src.cli import app
from src.db import get_job
from src.models import (
    AudioConfig,
    AudioManifest,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    SceneTiming,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    VideoManifest,
    VisualConfig,
    load_json_model,
    save_json_model,
)
from src.providers.image import MockPlaceholderImageProvider
from src.subtitles import SUBTITLES_FILENAME
from src.video_render import (
    TMP_CLIPS_DIRNAME,
    ensure_synthetic_loop,
    get_media_duration_sec,
    resolve_loop_asset_path,
)

import pytest

stage_video = importlib.import_module("src.stages.03_video")
runner = CliRunner()

SAMPLE_ASS = """[Script Info]
ScriptType: v4.00+
PlayResX: 640
PlayResY: 360

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Sans,22,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,24,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.20,0:00:01.80,Default,,0,0,0,,Hello world
Dialogue: 0,0:00:02.00,0:00:03.80,Default,,0,0,0,,Testing subtitles
"""


def _write_silence_wav(path: Path, duration_sec: float = 4.0, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return path


def _make_channel(
    *,
    mode: str = "scenes",
    enable_subtitles: bool = False,
    loop_asset: str | None = None,
) -> ChannelConfig:
    return ChannelConfig(
        channel_id="demo_video",
        name="Demo Video",
        language="en",
        niche="mystery",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(provider="edge", voice="en-US-AndrewNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(
            mode=mode,  # type: ignore[arg-type]
            resolution="320x180",
            fps=24,
            enable_subtitles=enable_subtitles,
            image_provider="mock" if mode == "scenes" else None,
            loop_asset=loop_asset,
        ),
        packaging=PackagingConfig(thumbnail_template="tpl.png", brand_colors=["#0F172A"]),
    )


def _seed_job(runs_dir: Path, job_id: str, *, with_subtitles: bool = False) -> Path:
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    voice = _write_silence_wav(run_dir / "03_voice_clean.wav", duration_sec=4.0)
    master = _write_silence_wav(run_dir / "03_master.wav", duration_sec=4.0)
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="demo_video",
            title="Test Video",
            language="en",
            target_duration_sec=4,
            scenes=[
                Scene(scene_id=1, narration_text="First.", visual_prompt="Dark sea", mood="mysterious"),
                Scene(scene_id=2, narration_text="Second.", visual_prompt="Warm lamp", mood="warm"),
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path=str(voice),
            master_audio_path=str(master),
            duration_sec=4.0,
            lufs_measured=-16.0,
            scene_timings=[
                SceneTiming(scene_id=1, start_ms=0, end_ms=2000),
                SceneTiming(scene_id=2, start_ms=2000, end_ms=4000),
            ],
        ),
        run_dir / "03_audio_manifest.json",
    )
    if with_subtitles:
        (run_dir / SUBTITLES_FILENAME).write_text(SAMPLE_ASS, encoding="utf-8")
    return run_dir


def _probe_audio_stream(path: Path) -> tuple[str, int]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    codec, sr = res.stdout.strip().splitlines()
    return codec, int(sr)


def test_stage_video_remux_idempotency_and_clean_tmp(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_101"
    run_dir = _seed_job(runs_dir, job_id, with_subtitles=False)
    channel = _make_channel(mode="scenes", enable_subtitles=False)

    res = stage_video.run_video_stage(
        job_id,
        channel_cfg=channel,
        test_mode=True,
        runs_dir=runs_dir,
        db_path=db_path,
        image_provider=MockPlaceholderImageProvider(),
        encoder="libx264",
    )

    assert res.skipped is False
    assert res.subtitles_burned is False
    assert res.output_path == run_dir / "05_final.mp4"
    assert res.output_path.is_file()
    assert res.manifest_path.is_file()
    assert (run_dir / TMP_CLIPS_DIRNAME).is_dir()

    codec, sr = _probe_audio_stream(res.output_path)
    assert codec == "aac"
    assert sr == 48000
    assert abs(res.duration_delta_ms) < 250.0

    manifest = load_json_model(VideoManifest, res.manifest_path)
    assert manifest.resolution == "320x180"
    assert manifest.fps == 24
    assert manifest.visual_mode == "scenes"

    job_row = get_job(job_id, db_path=db_path)
    assert job_row is not None
    assert job_row["status"] == "completed"
    assert job_row["current_stage"] == "03_video"

    # Idempotencia sin force: omite render y conserva el archivo.
    mtime_before = res.output_path.stat().st_mtime_ns
    second = stage_video.run_video_stage(
        job_id,
        channel_cfg=channel,
        test_mode=True,
        clean_tmp=True,
        runs_dir=runs_dir,
        db_path=db_path,
        image_provider=MockPlaceholderImageProvider(),
        encoder="libx264",
    )
    assert second.skipped is True
    assert res.output_path.stat().st_mtime_ns == mtime_before
    # Con clean_tmp=True se elimina tmp_clips/.
    assert not (run_dir / TMP_CLIPS_DIRNAME).exists()


def test_stage_video_burns_subtitles_with_special_chars_path(tmp_path: Path) -> None:
    # Ruta con espacio, apóstrofe y corchetes para verificar el escape de `ass=`.
    runs_dir = tmp_path / "my runs [test's]"
    db_path = tmp_path / "test.db"
    job_id = "20261218_102"
    run_dir = _seed_job(runs_dir, job_id, with_subtitles=True)
    channel = _make_channel(mode="scenes", enable_subtitles=True)

    res = stage_video.run_video_stage(
        job_id,
        channel_cfg=channel,
        test_mode=True,
        clean_tmp=True,
        runs_dir=runs_dir,
        db_path=db_path,
        image_provider=MockPlaceholderImageProvider(),
        encoder="libx264",
    )

    assert res.skipped is False
    assert res.subtitles_burned is True
    assert res.output_path.is_file()
    assert not (run_dir / TMP_CLIPS_DIRNAME).exists()
    assert abs(get_media_duration_sec(res.output_path) - 4.0) < 0.25


def test_stage_video_atmosphere_mode(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    loops_dir = tmp_path / "loops"
    db_path = tmp_path / "test.db"
    job_id = "20261218_103"
    _seed_job(runs_dir, job_id, with_subtitles=False)
    channel = _make_channel(mode="atmosphere", enable_subtitles=False)

    res = stage_video.run_video_stage(
        job_id,
        channel_cfg=channel,
        test_mode=True,
        runs_dir=runs_dir,
        loops_dir=loops_dir,
        db_path=db_path,
        encoder="libx264",
    )

    assert res.skipped is False
    assert res.manifest.visual_mode == "atmosphere"
    assert abs(res.duration_delta_ms) < 250.0


def test_stage_video_atmosphere_uses_configured_loop_asset_and_blocks_traversal(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    loops_dir = tmp_path / "loops"
    db_path = tmp_path / "test.db"
    job_id = "20261218_104"
    _seed_job(runs_dir, job_id, with_subtitles=False)

    # Creamos dos loops reales en `loops_dir`.
    synth = ensure_synthetic_loop(loops_dir, width=320, height=180, fps=24, duration_sec=2.0, encoder="libx264")
    loop_a = loops_dir / "loop_a.mp4"
    loop_b = loops_dir / "loop_b.mp4"
    loop_a.write_bytes(synth.read_bytes())
    loop_b.write_bytes(synth.read_bytes())
    synth.unlink()

    # Path-safety: rechaza traversal o rutas absolutas.
    with pytest.raises(ValueError):
        resolve_loop_asset_path("../outside.mp4", loops_dir=loops_dir)
    with pytest.raises(ValueError):
        resolve_loop_asset_path("/etc/passwd", loops_dir=loops_dir)
    assert resolve_loop_asset_path("assets/loops/loop_b.mp4", loops_dir=loops_dir) == loop_b.resolve()

    channel = _make_channel(
        mode="atmosphere",
        enable_subtitles=False,
        loop_asset="assets/loops/loop_b.mp4",
    )

    normalized_sources: list[Path] = []
    import src.video_render as video_render_mod

    original_normalize = video_render_mod._normalize_loop_clip

    def _spy_normalize(src: Path, *args, **kwargs):
        normalized_sources.append(src)
        return original_normalize(src, *args, **kwargs)

    with patch.object(video_render_mod, "_normalize_loop_clip", side_effect=_spy_normalize):
        res = stage_video.run_video_stage(
            job_id,
            channel_cfg=channel,
            test_mode=True,
            runs_dir=runs_dir,
            loops_dir=loops_dir,
            db_path=db_path,
            encoder="libx264",
        )

    assert res.skipped is False
    assert res.manifest.visual_mode == "atmosphere"
    assert normalized_sources == [loop_b.resolve()]
    assert abs(res.duration_delta_ms) < 250.0


def test_cli_video_requires_job_and_invokes_stage(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["video"])
    assert missing.exit_code == 1
    assert "--job" in missing.output

    fake_manifest = VideoManifest(
        output_path=str(tmp_path / "05_final.mp4"),
        resolution="1280x720",
        fps=24,
        duration_sec=10.0,
        encoder_used="libx264",
        visual_mode="scenes",
    )
    fake_result = stage_video.VideoStageResult(
        job_id="20261218_999",
        manifest=fake_manifest,
        manifest_path=tmp_path / "05_video_manifest.json",
        output_path=tmp_path / "05_final.mp4",
        subtitles_burned=True,
        duration_delta_ms=12.5,
        image_cost_usd=0.0,
        skipped=False,
    )
    with patch.object(stage_video, "run_video_stage", return_value=fake_result) as mock_run:
        res = runner.invoke(app, ["video", "--job", "20261218_999", "--test-mode", "--force", "--clean-tmp"])

    assert res.exit_code == 0, res.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["test_mode"] is True
    assert kwargs["force"] is True
    assert kwargs["clean_tmp"] is True


def test_burn_subtitles_false_skips_burn_but_exports_srt(tmp_path: Path) -> None:
    from src.models import TimestampsDocument, WordTimestamp
    from src.subtitles import CAPTIONS_SRT_FILENAME, TIMESTAMPS_FILENAME

    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261220_105"
    run_dir = _seed_job(runs_dir, job_id, with_subtitles=True)
    save_json_model(
        TimestampsDocument(
            language="en",
            words=[
                WordTimestamp(word="First", start_ms=0, end_ms=1000, probability=0.98),
                WordTimestamp(word="Second", start_ms=2000, end_ms=3000, probability=0.98),
            ],
        ),
        run_dir / TIMESTAMPS_FILENAME,
    )

    channel = _make_channel(mode="scenes", enable_subtitles=True)
    channel.visual.burn_subtitles = False

    res = stage_video.run_video_stage(
        job_id,
        channel_cfg=channel,
        test_mode=True,
        runs_dir=runs_dir,
        db_path=db_path,
        image_provider=MockPlaceholderImageProvider(),
        encoder="libx264",
    )

    assert res.subtitles_burned is False
    srt_path = run_dir / CAPTIONS_SRT_FILENAME
    assert srt_path.is_file()
    assert "First." in srt_path.read_text(encoding="utf-8")


def test_era_coherent_loop_selection_blocks_modern_window_for_ancient_rome(tmp_path: Path) -> None:
    from src.models import BlueprintBlock, FactSheet, ScriptBlueprint
    from src.video_render import select_era_coherent_loops

    loops_dir = tmp_path / "loops"
    loops_dir.mkdir(parents=True)
    (loops_dir / "modern_rain.mp4").write_bytes(b"fake")
    rome_dir = loops_dir / "ancient_rome"
    rome_dir.mkdir()
    (rome_dir / "roman_candles.mp4").write_bytes(b"fake")
    (loops_dir / "synthetic_dark_loop.mp4").write_bytes(b"fake")
    (loops_dir / "catalog.yaml").write_text(
        (
            "assets:\n"
            "  modern_rain.mp4:\n"
            "    tags: [cozy_rain, modern_window]\n"
            "    exclude_eras: [ancient_rome, antiquity]\n"
            "  synthetic_dark_loop.mp4:\n"
            "    tags: [neutral, timeless, fallback]\n"
            "    exclude_eras: []\n"
        ),
        encoding="utf-8",
    )

    rome_bp = ScriptBlueprint(
        working_topic="Daily life in Imperial Rome",
        era_and_setting="Ancient Rome, 1st century CE, Forum and candlelit villas",
        core_angle="Quiet nocturnal walk through Rome",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(),
        visual_anchors=["Roman stone courtyard", "warm oil lamps"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Evening in the Forum",
                target_words=200,
                purpose="setting_scene",
                beats=["Sunset over marble columns"],
            )
        ],
    )

    # Incluso si el canal tenía configurado `modern_rain.mp4`, debe rechazarlo y elegir `ancient_rome`.
    selected = select_era_coherent_loops(
        loops_dir=loops_dir,
        blueprint=rome_bp,
        loop_asset="assets/loops/modern_rain.mp4",
        fallback_loop_asset="assets/loops/synthetic_dark_loop.mp4",
    )
    assert selected == [(rome_dir / "roman_candles.mp4").resolve()]


def test_archive_documentary_rotation_crossfade_and_ken_burns(tmp_path: Path) -> None:
    from PIL import Image
    from src.video_render import render_atmosphere_video

    loops_dir = tmp_path / "loops"
    loops_dir.mkdir(parents=True)
    synth = ensure_synthetic_loop(loops_dir, width=320, height=180, fps=24, duration_sec=3.0, encoder="libx264")
    img_path = loops_dir / "arctic_ship.png"
    Image.new("RGB", (320, 180), color=(20, 35, 50)).save(img_path)

    audio_wav = _write_silence_wav(tmp_path / "master.wav", duration_sec=10.0)
    out_mp4 = tmp_path / "doc_rotated.mp4"

    res = render_atmosphere_video(
        audio_wav,
        out_mp4,
        loops_dir=loops_dir,
        channel_mode="archive_documentary",
        rotation_clip_count=3,
        crossfade_sec=1.0,
        include_audio=True,
        resolution="320x180",
        fps=24,
        encoder="libx264",
    )

    assert synth.is_file()
    assert res.output_path.is_file()
    assert res.clips_rendered == 3
    assert abs(res.duration_sec - 10.0) < 0.35


def test_burn_subtitles_true_raises_explicit_error_when_ass_missing_or_empty(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    # Caso 1: falta 04_subtitles.ass cuando burn_subtitles=True
    job_missing = "20261220_missing_subs"
    _seed_job(runs_dir, job_missing, with_subtitles=False)
    channel = _make_channel(mode="scenes", enable_subtitles=True)
    channel.visual.burn_subtitles = True

    with pytest.raises(RuntimeError, match="SUBTITLES_MISSING_OR_EMPTY"):
        stage_video.run_video_stage(
            job_missing,
            channel_cfg=channel,
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
            image_provider=MockPlaceholderImageProvider(),
            encoder="libx264",
        )
    row = get_job(job_missing, db_path=db_path)
    assert row is not None and row["status"] == "failed"

    # Caso 2: 04_subtitles.ass existe pero tiene 0 líneas de diálogo
    job_empty = "20261220_empty_subs"
    run_empty = _seed_job(runs_dir, job_empty, with_subtitles=False)
    (run_empty / SUBTITLES_FILENAME).write_text(
        "[Script Info]\nScriptType: v4.00+\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SUBTITLES_MISSING_OR_EMPTY"):
        stage_video.run_video_stage(
            job_empty,
            channel_cfg=channel,
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
            image_provider=MockPlaceholderImageProvider(),
            encoder="libx264",
        )


def test_uncharted_archive_channel_has_burn_subtitles_enabled_and_overlay_top_left(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    from src.utils import load_channel_config
    from src.visual_scenes import DocumentaryOverlay, render_documentary_overlay_png

    ch, _ = load_channel_config("horror_nosleep_en")
    assert ch.channel_mode == "archive_documentary"
    assert ch.visual.burn_subtitles is True
    assert ch.visual.should_burn_subtitles is True

    # ARCHIVE LOG se dibuja en la esquina superior izquierda (sin píxeles en el tercio inferior)
    ov_path = render_documentary_overlay_png(
        DocumentaryOverlay(kind="dateline", primary_text="NOVEMBER 1975 · LAKE SUPERIOR", secondary_text="ARCHIVE LOG"),
        tmp_path / "archive_log.png",
        width=1280,
        height=720,
    )
    arr = np.asarray(Image.open(ov_path).convert("RGBA"))
    alpha = arr[:, :, 3]
    top_half_pixels = int((alpha[:360, :] > 0).sum())
    bottom_third_pixels = int((alpha[480:, :] > 0).sum())
    assert top_half_pixels > 0
    assert bottom_third_pixels == 0
