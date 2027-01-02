"""Tests unitarios e integración para la verificación visual post-render (`src/video_qa.py`)."""

from __future__ import annotations

import subprocess
from io import StringIO
from pathlib import Path

import pytest
from PIL import Image
from rich.console import Console
from typer.testing import CliRunner

from src.batch import BatchJobSummary, BatchRunResult, print_batch_summary
from src.cli import app
from src.models import (
    AudioConfig,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    SourceConfig,
    TTSConfig,
    VideoQAConfig,
    VideoVisualQAReport,
    VisualConfig,
    load_json_model,
)
from src.utils import load_channel_config
from src.video_qa import (
    CONTACT_SHEET_FILENAME,
    VISUAL_QA_REPORT_FILENAME,
    compute_key_frame_timestamps,
    verify_video_visual_qa,
)

runner = CliRunner()


def _make_channel_cfg(
    *,
    channel_mode: str = "relatos_nocturnos",
    resolution: str = "640x360",
    fps: int = 24,
    burn_subtitles: bool = False,
    qa: VideoQAConfig | None = None,
) -> ChannelConfig:
    return ChannelConfig(
        channel_id=f"test_{channel_mode}",
        name="Test Channel",
        channel_mode=channel_mode,  # type: ignore[arg-type]
        language="es",
        niche="test",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(provider="kokoro", voice="em_alex"),
        audio=AudioConfig(target_lufs=-16.0),
        visual=VisualConfig(
            mode="atmosphere",
            resolution=resolution,
            fps=fps,
            subtitles_enabled=burn_subtitles,
            enable_subtitles=burn_subtitles,
            burn_subtitles=burn_subtitles,
            qa=qa or VideoQAConfig(),
        ),
        packaging=PackagingConfig(thumbnail_template="tpl.html", brand_colors=["#0F172A"]),
    )


def _run_ffmpeg(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"FFmpeg falló:\n{res.stderr}"


def _build_rich_valid_video(
    out_path: Path,
    *,
    duration_sec: float = 24.0,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    audio_filter: str = "loudnorm=I=-16:TP=-1.5:LRA=11",
    with_intro_card: bool = True,
    with_motion: bool = True,
    with_subtitles_band: bool = False,
    dark_bottom_band: bool = False,
) -> Path:
    """Genera un MP4 sintético rápido con FFmpeg para probar todos los checks reales."""
    v_filters: list[str] = []
    if with_motion:
        # Fondo animado `testsrc2` oscurecido ligeramente para tener textura, entropía y movimiento
        v_src = f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}"
        v_filters.append("eq=brightness=-0.18:contrast=0.9")
    else:
        # Fondo estático congelado (t=0 repetido toda la duración)
        v_src = f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}"
        v_filters.append("loop=loop=-1:size=1:start=0")

    if dark_bottom_band:
        # Fondo oscuro limpio en la banda inferior (simula video nocturno sin subtítulos)
        v_filters.append(
            f"drawbox=x=0:y={int(height*0.70)}:w={width}:h={int(height*0.30)}:color=0x0E131D@1.0:t=fill"
        )

    if with_intro_card:
        # Placa inicial oscura con bloque brillante de texto simulado en la zona central durante t in [0, 5]
        v_filters.append(f"drawbox=x=0:y=0:w={width}:h={height}:color=0x0B1120@1.0:t=fill:enable='lt(t,5)'")
        v_filters.append(
            f"drawbox=x={int(width*0.25)}:y={int(height*0.40)}:w={int(width*0.50)}:h={int(height*0.18)}"
            f":color=0xF8FAFC@1.0:t=fill:enable='lt(t,5)'"
        )

    if with_subtitles_band:
        # Banda blanca de subtítulos simulados en tercio inferior durante t >= 5
        v_filters.append(
            f"drawbox=x={int(width*0.20)}:y={int(height*0.82)}:w={int(width*0.60)}:h={int(height*0.09)}"
            f":color=0xFFFFFF@1.0:t=fill:enable='gte(t,5)'"
        )

    vf_arg = ",".join(v_filters)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        v_src,
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration_sec}",
        "-vf",
        vf_arg,
        "-af",
        audio_filter,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(out_path),
    ]
    _run_ffmpeg(cmd)
    return out_path


def _build_black_video(out_path: Path, *, duration_sec: float = 24.0) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=640x360:r=24:d={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration_sec}",
        "-af",
        "volume=-16dB",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    _run_ffmpeg(cmd)
    return out_path


def _write_sample_srt(path: Path) -> Path:
    content = (
        "1\n00:00:06,000 --> 00:00:09,000\nPrimera línea de subtítulo activo.\n\n"
        "2\n00:00:12,000 --> 00:00:16,000\nSegunda línea de subtítulo activo.\n\n"
        "3\n00:00:18,000 --> 00:00:22,000\nTercera línea de subtítulo activo.\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def test_channel_yamls_load_with_qa_thresholds() -> None:
    """Todos los canales YAML del repo validan contra `ChannelConfig` incluyendo `visual.qa`."""
    for ch in (
        "relatos_nocturnos_es",
        "confesiones_venganza_es",
        "scifi_hfy_en",
        "horror_nosleep_en",
        "misterio_es",
        "demo_en",
    ):
        cfg, _ = load_channel_config(ch, channels_dir="channels")
        assert cfg.visual.qa.enabled is True
        if ch == "scifi_hfy_en":
            assert cfg.visual.qa.expected_lufs == -19.0
            assert cfg.visual.qa.expect_intro_card is True
        elif ch in {"relatos_nocturnos_es", "confesiones_venganza_es"}:
            assert cfg.visual.qa.expected_lufs == -16.0
            assert cfg.visual.qa.expect_intro_card is True


def test_compute_key_frame_timestamps_exact_points() -> None:
    """Para videos >= 18s muestrea exactamente t=2s, t=15s, 50% y 85%."""
    pts = compute_key_frame_timestamps(100.0)
    assert [ts for _, _, ts in pts] == [2.0, 15.0, 50.0, 85.0]


def test_verify_valid_video_passes_under_3_seconds_with_contact_sheet(tmp_path: Path) -> None:
    """Un video válido con placa inicial, movimiento, subtítulos y LUFS en rango pasa en < 3s."""
    mp4 = _build_rich_valid_video(
        tmp_path / "05_final.mp4",
        duration_sec=24.0,
        audio_filter="loudnorm=I=-16:TP=-1.5:LRA=11",
        with_intro_card=True,
        with_motion=True,
        with_subtitles_band=True,
    )
    srt = _write_sample_srt(tmp_path / "05_captions.srt")
    sheet = tmp_path / CONTACT_SHEET_FILENAME
    rep_json = tmp_path / VISUAL_QA_REPORT_FILENAME

    cfg = _make_channel_cfg(
        channel_mode="confesiones_venganza",
        burn_subtitles=True,
        qa=VideoQAConfig(expect_intro_card=True, expected_lufs=-16.0, lufs_tolerance=2.5),
    )
    report = verify_video_visual_qa(
        mp4,
        channel_cfg=cfg,
        srt_path=srt,
        contact_sheet_path=sheet,
        report_path=rep_json,
    )

    assert report.status == "PASS", f"Checks: {[(c.name, c.status, c.summary) for c in report.checks]}"
    assert report.elapsed_sec < 3.0, f"Demasiado lento: {report.elapsed_sec}s"
    assert sheet.is_file()
    with Image.open(sheet) as img:
        assert img.size == (1280, 780)
    assert rep_json.is_file()
    loaded = load_json_model(VideoVisualQAReport, rep_json)
    assert loaded.status == "PASS"
    assert len(loaded.checks) == 5


def test_verify_detects_black_empty_video(tmp_path: Path) -> None:
    """Un video completamente negro falla `black_or_empty_frames`, `intro_card` y `motion`."""
    mp4 = _build_black_video(tmp_path / "black.mp4", duration_sec=24.0)
    cfg = _make_channel_cfg(channel_mode="relatos_nocturnos", burn_subtitles=False)

    report = verify_video_visual_qa(mp4, channel_cfg=cfg)
    by_name = {c.name: c for c in report.checks}

    assert report.status == "FAIL"
    assert by_name["black_or_empty_frames"].status == "FAIL"
    assert by_name["intro_card"].status == "FAIL"
    assert by_name["motion"].status == "FAIL"
    assert (tmp_path / CONTACT_SHEET_FILENAME).is_file()


def test_verify_detects_frozen_video(tmp_path: Path) -> None:
    """Un video congelado (sin cambio entre t=15s y t=50%) falla `motion`."""
    mp4 = _build_rich_valid_video(
        tmp_path / "frozen.mp4",
        duration_sec=24.0,
        audio_filter="loudnorm=I=-16:TP=-1.5:LRA=11",
        with_intro_card=False,
        with_motion=False,
    )
    cfg = _make_channel_cfg(
        channel_mode="archive_documentary",
        burn_subtitles=False,
        qa=VideoQAConfig(expect_intro_card=False, expected_lufs=-16.0, lufs_tolerance=2.5),
    )

    report = verify_video_visual_qa(mp4, channel_cfg=cfg)
    by_name = {c.name: c for c in report.checks}

    assert by_name["black_or_empty_frames"].status == "PASS"
    assert by_name["motion"].status == "FAIL"
    assert report.status == "FAIL"


def test_verify_detects_missing_subtitles_and_lufs_out_of_range(tmp_path: Path) -> None:
    """Falla `subtitles` si falta texto en banda inferior y `technical_integrity` si LUFS está fuera de rango."""
    mp4 = _build_rich_valid_video(
        tmp_path / "no_subs_quiet.mp4",
        duration_sec=24.0,
        audio_filter="volume=-25dB",  # muy fuera de -16 ± 2 LUFS
        with_intro_card=True,
        with_motion=True,
        with_subtitles_band=False,
        dark_bottom_band=True,
    )
    srt = _write_sample_srt(tmp_path / "05_captions.srt")
    cfg = _make_channel_cfg(
        channel_mode="confesiones_venganza",
        burn_subtitles=True,
        qa=VideoQAConfig(
            expect_intro_card=True,
            expected_lufs=-16.0,
            lufs_tolerance=2.0,
        ),
    )

    report = verify_video_visual_qa(mp4, channel_cfg=cfg, srt_path=srt)
    by_name = {c.name: c for c in report.checks}

    assert by_name["subtitles"].status == "FAIL"
    assert by_name["technical_integrity"].status == "FAIL"
    assert "LUFS" in by_name["technical_integrity"].summary
    assert report.status == "FAIL"


def test_cli_verify_video_standalone_pass_and_fail(tmp_path: Path) -> None:
    """El comando independiente `verify-video` funciona sobre cualquier `.mp4` y devuelve exit 0/1."""
    black_mp4 = _build_black_video(tmp_path / "bad.mp4", duration_sec=20.0)
    res_fail = runner.invoke(
        app,
        [
            "verify-video",
            str(black_mp4),
            "--expect-intro",
            "--no-expect-subtitles",
            "--json-out",
            str(tmp_path / "bad_qa.json"),
        ],
    )
    assert res_fail.exit_code == 1
    assert "FAIL" in res_fail.output
    assert (tmp_path / CONTACT_SHEET_FILENAME).is_file()
    assert (tmp_path / "bad_qa.json").is_file()

    good_mp4 = _build_rich_valid_video(
        tmp_path / "good.mp4",
        duration_sec=20.0,
        audio_filter="loudnorm=I=-16:TP=-1.5:LRA=11",
        with_intro_card=True,
        with_motion=True,
    )
    good_sheet = tmp_path / "good_sheet.jpg"
    res_ok = runner.invoke(
        app,
        [
            "verify-video",
            str(good_mp4),
            "--expect-intro",
            "--no-expect-subtitles",
            "--contact-sheet",
            str(good_sheet),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "PASS" in res_ok.output
    assert good_sheet.is_file()


def test_batch_summary_prints_visual_qa_status_and_contact_sheets(tmp_path: Path) -> None:
    """El reporte final del lote incluye PASS/WARN/FAIL y lista de `contact_sheet.jpg`."""
    s1 = tmp_path / "job1" / CONTACT_SHEET_FILENAME
    s2 = tmp_path / "job2" / CONTACT_SHEET_FILENAME
    result = BatchRunResult(
        jobs=[
            BatchJobSummary(
                job_id="20261229_001",
                channel_id="relatos_nocturnos_es",
                status="completed",
                test_mode=True,
                video_duration_sec=35.0,
                estimated_cost_usd=0.0,
                compute_time_sec=12.0,
                visual_qa_status="PASS",
                contact_sheet_path=s1,
            ),
            BatchJobSummary(
                job_id="20261229_002",
                channel_id="confesiones_venganza_es",
                status="completed",
                test_mode=True,
                video_duration_sec=38.0,
                estimated_cost_usd=0.0,
                compute_time_sec=14.0,
                visual_qa_status="FAIL",
                contact_sheet_path=s2,
            ),
        ],
        total_cost_usd=0.0,
        total_compute_time_sec=26.0,
        stopped_by_budget=False,
        max_cost_usd=None,
    )
    buf = StringIO()
    print_batch_summary(result, target_console=Console(file=buf, force_terminal=False, width=140))
    rendered = buf.getvalue()
    assert "Visual QA" in rendered
    assert "PASS" in rendered
    assert "FAIL" in rendered
    assert "contact_sheet.jpg" in rendered
