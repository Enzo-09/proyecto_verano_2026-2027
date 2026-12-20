"""Tests para el endpoint de descarga de recorte de 2 minutos (`GET /api/jobs/{job_id}/preview-2m`)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.db import create_job, init_db, update_job_stage
from src.models import MetadataDocument, save_json_model
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"
TEMPLATES_DIR = REPO_ROOT / "templates"


def _make_client_and_job(
    tmp_path: Path,
    job_id: str,
    *,
    with_video: bool = True,
    with_metadata: bool = True,
) -> tuple[TestClient, Path]:
    db_path = tmp_path / "test.db"
    runs_dir = tmp_path / "runs"
    init_db(db_path)
    create_job(job_id, "demo_en", test_mode=True, db_path=db_path)
    update_job_stage(job_id, current_stage="package", status="completed", db_path=db_path)

    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if with_video:
        (run_dir / "05_final.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42fakevideo")

    if with_metadata:
        metadata = MetadataDocument(
            title_options=[
                "The Lost Expedition of 1845!",
                "Frozen in the Arctic Passage",
                "Two Ships That Never Returned",
                "What Happened to HMS Erebus",
                "The Franklin Mystery Explained",
            ],
            selected_title_index=0,
            description="Full documentary overview of the 1845 expedition.",
            tags=["history", "arctic"],
            thumbnail_path="06_thumbnail.png",
        )
        save_json_model(metadata, run_dir / "06_metadata.json")

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=CHANNELS_DIR,
        templates_dir=TEMPLATES_DIR,
        db_path=db_path,
    )
    return TestClient(app), run_dir


def test_preview_2m_generates_and_reuses_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, run_dir = _make_client_and_job(tmp_path, "20261220_001")
    video_path = run_dir / "05_final.mp4"
    preview_path = run_dir / "05_final_preview_2m.mp4"
    calls: list[list[str]] = []

    def fake_run_cmd(cmd: list[str], *, check: bool = True, cwd=None, logger=None):
        calls.append(list(cmd))
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42trimmed2m")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("src.web.api.run_cmd", fake_run_cmd)

    # 1ra solicitud: genera el recorte con los flags exactos de copia directa
    resp1 = client.get("/api/jobs/20261220_001/preview-2m")
    assert resp1.status_code == 200
    assert resp1.headers["content-type"] == "video/mp4"
    assert (
        resp1.headers["content-disposition"]
        == 'attachment; filename="The_Lost_Expedition_of_1845_2min.mp4"'
    )
    assert resp1.content == b"\x00\x00\x00\x18ftypmp42trimmed2m"
    assert preview_path.is_file()
    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[:13] == [
        "ffmpeg",
        "-y",
        "-ss",
        "0",
        "-i",
        str(video_path.resolve()),
        "-t",
        "120",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
    ]
    assert cmd[13] == "+faststart"

    # 2da solicitud: caché más reciente -> reutiliza sin ejecutar FFmpeg
    resp2 = client.get("/api/jobs/20261220_001/preview-2m")
    assert resp2.status_code == 200
    assert resp2.content == b"\x00\x00\x00\x18ftypmp42trimmed2m"
    assert len(calls) == 1

    # Si el video original se vuelve más reciente -> regenera
    newer_mtime = preview_path.stat().st_mtime + 10
    os.utime(video_path, (newer_mtime, newer_mtime))
    resp3 = client.get("/api/jobs/20261220_001/preview-2m")
    assert resp3.status_code == 200
    assert len(calls) == 2


def test_preview_2m_ffmpeg_failure_returns_500_with_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, run_dir = _make_client_and_job(tmp_path, "20261220_002", with_metadata=False)

    def failing_run_cmd(cmd: list[str], *, check: bool = True, cwd=None, logger=None):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="Invalid data found when processing input",
        )

    monkeypatch.setattr("src.web.api.run_cmd", failing_run_cmd)

    resp = client.get("/api/jobs/20261220_002/preview-2m")
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "Invalid data found when processing input" in detail
    assert not (run_dir / "05_final_preview_2m.mp4").exists()


def test_preview_2m_missing_video_and_invalid_job_id(tmp_path: Path) -> None:
    client, _ = _make_client_and_job(tmp_path, "20261220_003", with_video=False)

    missing = client.get("/api/jobs/20261220_003/preview-2m")
    assert missing.status_code == 404

    traversal = client.get("/api/jobs/..%2F..%2Fetc/preview-2m")
    assert traversal.status_code in {400, 404}

    bad_chars = client.get("/api/jobs/bad;id/preview-2m")
    assert bad_chars.status_code == 400


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible en el entorno")
def test_preview_2m_real_ffmpeg_short_video(tmp_path: Path) -> None:
    client, run_dir = _make_client_and_job(
        tmp_path,
        "20261220_004",
        with_video=False,
        with_metadata=False,
    )
    video_path = run_dir / "05_final.mp4"
    # Crea un MP4 real de 2 segundos (< 120s) para validar que FFmpeg funciona sin fallar
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=2:r=24",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    resp = client.get("/api/jobs/20261220_004/preview-2m")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "video/mp4"
    assert resp.headers["content-disposition"] == 'attachment; filename="20261220_004_2min.mp4"'
    assert len(resp.content) > 1000
    assert (run_dir / "05_final_preview_2m.mp4").is_file()
