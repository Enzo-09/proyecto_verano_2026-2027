"""Tests para `video_metrics`, `src/analytics.py` y `GET /api/experiments`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.analytics import build_experiments_summary, sync_metrics
from src.db import create_job, get_video_metrics, init_db, upsert_video_metrics
from src.models import MetadataDocument, save_json_model
from src.web.api import create_app


def _write_metadata(run_dir: Path, youtube_video_id: str | None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDocument(
        title_options=["Title 1", "Title 2", "Title 3", "Title 4", "Title 5"],
        selected_title_index=0,
        description="Test description",
        chapters=[{"start_sec": 0, "title": "Intro"}],
        tags=["story"],
        thumbnail_hook="THE SIGNAL",
        thumbnail_path=str(run_dir / "06_thumbnail.png"),
        youtube_video_id=youtube_video_id,
    )
    save_json_model(meta, run_dir / "06_metadata.json")


def test_sync_metrics_mock_populates_sqlite(tmp_path: Path) -> None:
    """`sync_metrics(mock=True)` puebla `video_metrics` para jobs con `youtube_video_id`."""
    db_path = tmp_path / "metrics.db"
    runs_dir = tmp_path / "runs"
    init_db(db_path)

    create_job("20261218_001", "demo_en", status="completed", db_path=db_path)
    create_job("20261218_002", "misterio_es", status="completed", db_path=db_path)
    _write_metadata(runs_dir / "20261218_001", "yt_vid_001")
    _write_metadata(runs_dir / "20261218_002", "yt_vid_002")

    result = sync_metrics(mock=True, runs_dir=runs_dir, db_path=db_path)
    assert result.mocked is True
    assert len(result.errors) == 0
    assert len(result.synced) == 2

    m1 = get_video_metrics("yt_vid_001", db_path=db_path)
    m2 = get_video_metrics("yt_vid_002", db_path=db_path)
    assert m1 is not None and m1["views"] > 0 and m1["ctr_pct"] > 0
    assert m2 is not None and m2["views"] > 0 and m2["retention_30s_pct"] > 0


def test_sync_metrics_with_fake_analytics_service(tmp_path: Path) -> None:
    """Verifica el flujo real de YouTube Analytics API v2 con un cliente mockeado."""
    db_path = tmp_path / "api_metrics.db"
    runs_dir = tmp_path / "runs"
    init_db(db_path)

    create_job("20261218_010", "demo_en", status="completed", db_path=db_path)
    _write_metadata(runs_dir / "20261218_010", "yt_real_010")

    class _FakeQuery:
        def __init__(self, metrics: str) -> None:
            self._metrics = metrics

        def execute(self) -> dict[str, Any]:
            if "audienceWatchRatio" in self._metrics:
                return {
                    "columnHeaders": [{"name": "elapsedVideoTimeRatio"}, {"name": "audienceWatchRatio"}],
                    "rows": [[0.05, 0.725], [0.50, 0.45]],
                }
            return {
                "columnHeaders": [
                    {"name": "views"},
                    {"name": "averageViewDuration"},
                    {"name": "averageViewPercentage"},
                ],
                "rows": [[1540, 312.5, 52.1]],
            }

    class _FakeReports:
        def query(self, **kwargs: Any) -> _FakeQuery:
            return _FakeQuery(str(kwargs.get("metrics", "")))

    class _FakeService:
        def reports(self) -> _FakeReports:
            return _FakeReports()

    result = sync_metrics(
        channel_id="demo_en",
        mock=False,
        runs_dir=runs_dir,
        db_path=db_path,
        analytics_service_factory=lambda _ch: _FakeService(),
    )

    assert len(result.errors) == 0
    assert len(result.synced) == 1
    saved = get_video_metrics("yt_real_010", db_path=db_path)
    assert saved is not None
    assert saved["views"] == 1540
    assert saved["avg_view_duration_sec"] == pytest.approx(312.5)
    assert saved["avg_view_percentage"] == pytest.approx(52.1)
    assert saved["retention_30s_pct"] == pytest.approx(72.5)


def test_experiments_endpoint_groups_by_dimensions(tmp_path: Path) -> None:
    """`GET /api/experiments` agrupa promedios por canal, voz, plantilla de miniatura y modo visual."""
    db_path = tmp_path / "exp.db"
    runs_dir = tmp_path / "runs"
    init_db(db_path)

    create_job("20261218_101", "demo_en", status="completed", db_path=db_path)
    create_job("20261218_102", "demo_en", status="completed", db_path=db_path)
    create_job("20261218_103", "misterio_es", status="completed", db_path=db_path)

    upsert_video_metrics(
        "yt_101",
        "20261218_101",
        views=1000,
        impressions=10000,
        ctr_pct=6.0,
        retention_30s_pct=70.0,
        avg_view_percentage=50.0,
        avg_view_duration_sec=300.0,
        db_path=db_path,
    )
    upsert_video_metrics(
        "yt_102",
        "20261218_102",
        views=2000,
        impressions=20000,
        ctr_pct=8.0,
        retention_30s_pct=60.0,
        avg_view_percentage=40.0,
        avg_view_duration_sec=240.0,
        db_path=db_path,
    )
    upsert_video_metrics(
        "yt_103",
        "20261218_103",
        views=500,
        impressions=5000,
        ctr_pct=9.5,
        retention_30s_pct=75.0,
        avg_view_percentage=55.0,
        avg_view_duration_sec=330.0,
        db_path=db_path,
    )

    summary = build_experiments_summary(runs_dir=runs_dir, channels_dir="channels", db_path=db_path)
    assert summary["total_videos"] == 3

    app = create_app(runs_dir=runs_dir, channels_dir="channels", db_path=db_path, web_dist_dir=tmp_path / "none")
    client = TestClient(app)
    resp = client.get("/api/experiments")
    assert resp.status_code == 200
    payload = resp.json()

    assert payload["total_videos"] == 3
    by_channel = {row["label"]: row for row in payload["by_channel"]}
    assert by_channel["demo_en"]["video_count"] == 2
    assert by_channel["demo_en"]["avg_ctr_pct"] == pytest.approx(7.0)
    assert by_channel["demo_en"]["avg_retention_30s_pct"] == pytest.approx(65.0)
    assert by_channel["misterio_es"]["avg_ctr_pct"] == pytest.approx(9.5)

    assert len(payload["by_voice"]) >= 2
    assert len(payload["by_thumbnail_template"]) >= 1
    assert len(payload["by_visual_mode"]) >= 1
    assert len(payload["by_combination"]) >= 2
