"""Tests de Fase B — Creador de Videos y Monitor en Vivo (endpoints del Studio)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from src.db import create_job, get_job, init_db, mark_source_processed
from src.models import JobRunConfig, Scene, ScriptDocument, load_json_model, save_json_model
from src.web.api import create_app
from src.web.worker import StudioWorker


class _StubWorker(StudioWorker):
    """Subclase de `StudioWorker` que registra llamadas a `enqueue` sin lanzar subprocesos."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.enqueued_calls: list[dict[str, Any]] = []

    async def start(self) -> None:
        init_db(self.db_path)

    async def stop(self) -> None:
        return None

    async def enqueue(
        self,
        *,
        job_id: str,
        channel_id: str,
        command: list[str] | None = None,
        test_mode: bool = False,
        force: bool = False,
        pause_after_script: bool = False,
        from_stage: str | None = None,
        stage_hint: str | None = None,
    ) -> dict[str, Any]:
        resolved_cmd = command or self.build_cli_command(
            job_id=job_id,
            channel_id=channel_id,
            test_mode=test_mode,
            force=force,
            pause_after_script=pause_after_script,
            from_stage=from_stage,
        )
        self.enqueued_calls.append(
            {
                "job_id": job_id,
                "channel_id": channel_id,
                "command": resolved_cmd,
                "test_mode": test_mode,
                "pause_after_script": pause_after_script,
                "from_stage": from_stage,
            }
        )
        return await super().enqueue(
            job_id=job_id,
            channel_id=channel_id,
            command=resolved_cmd,
            test_mode=test_mode,
            force=force,
            pause_after_script=pause_after_script,
            from_stage=from_stage,
            stage_hint=stage_hint,
        )


def _make_studio_client(tmp_path: Path) -> tuple[TestClient, _StubWorker, Path, Path, Path]:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio.db"
    preview_cache = tmp_path / ".cache" / "voice_previews"
    worker = _StubWorker(runs_dir=runs_dir, db_path=db_path)
    app = create_app(
        runs_dir=runs_dir,
        channels_dir=Path("channels"),
        assets_dir=Path("assets"),
        templates_dir=Path("templates"),
        prompts_dir=Path("prompts"),
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
        voice_preview_cache_dir=preview_cache,
        worker=worker,
    )
    return TestClient(app), worker, runs_dir, db_path, preview_cache


def test_create_job_writes_config_with_overrides_and_enqueues(tmp_path: Path) -> None:
    client, worker, runs_dir, db_path, _ = _make_studio_client(tmp_path)

    with client:
        resp = client.post(
            "/api/jobs/create",
            json={
                "base_channel": "misterio_es",
                "source_mode": "original",
                "custom_topic": "Un faro abandonado que transmite coordenadas imposibles",
                "custom_tone": "suspenso documental pausado",
                "overrides": {
                    "language": "es",
                    "tts_provider": "edge",
                    "tts_voice": "es-AR-TomasNeural",
                    "target_duration_minutes": 10,
                    "visual_mode": "atmosphere",
                    "enable_subtitles": False,
                    "ambient_db": -20.5,
                    "visual_loop": "synthetic_dark_loop.mp4",
                    "thumbnail_template": "templates/thumbnails/mystery_editorial.html",
                },
                "test_mode": True,
                "pause_after_script": True,
            },
        )

    assert resp.status_code == 201, resp.text
    body = resp.json()
    job_id = body["job_id"]
    assert body["status"] == "queued"
    assert body["config"]["job_id"] == job_id
    assert body["config"]["base_channel"] == "misterio_es"
    assert body["config"]["custom_topic"] == "Un faro abandonado que transmite coordenadas imposibles"
    assert body["config"]["test_mode"] is True
    assert body["config"]["pause_after_script"] is True

    config_path = runs_dir / job_id / "00_job_config.json"
    assert config_path.is_file()
    persisted = load_json_model(JobRunConfig, config_path)
    assert persisted.resolved_channel_config.tts.voice == "es-AR-TomasNeural"
    assert persisted.resolved_channel_config.audio.ambient_db == pytest.approx(-20.5)
    assert persisted.resolved_channel_config.visual.enable_subtitles is False
    assert persisted.resolved_channel_config.script.target_duration_sec == 600
    assert persisted.target_duration_minutes == pytest.approx(10.0)
    assert persisted.target_words == 1500
    assert persisted.overrides.get("visual_loop") == "synthetic_dark_loop.mp4"

    db_row = get_job(job_id, db_path=db_path)
    assert db_row is not None
    assert db_row["status"] == "queued"
    assert db_row["test_mode"] is True

    assert len(worker.enqueued_calls) == 1
    enq = worker.enqueued_calls[0]
    assert enq["job_id"] == job_id
    assert "--test-mode" in enq["command"]
    assert "--stop-after" in enq["command"]
    idx = enq["command"].index("--stop-after")
    assert enq["command"][idx + 1] == "script"


def test_create_job_rejects_invalid_channel_overrides_with_422(tmp_path: Path) -> None:
    client, worker, _, _, _ = _make_studio_client(tmp_path)

    with client:
        # `ambient_db` > 0 viola ChannelConfig.audio.ambient_db <= 0.0
        resp_bad_db = client.post(
            "/api/jobs/create",
            json={
                "base_channel": "misterio_es",
                "overrides": {
                    "ambient_db": 5.0,
                },
            },
        )
        # `visual.mode == "scenes"` sin `image_provider` viola VisualConfig
        resp_bad_visual = client.post(
            "/api/jobs/create",
            json={
                "base_channel": "misterio_es",
                "overrides": {
                    "visual_mode": "scenes",
                },
            },
        )

    assert resp_bad_db.status_code == 422
    assert isinstance(resp_bad_db.json()["detail"], list)
    assert resp_bad_visual.status_code == 422
    assert isinstance(resp_bad_visual.json()["detail"], list)
    assert worker.enqueued_calls == []


def test_reddit_search_returns_enriched_posts_and_marks_already_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _, db_path, _ = _make_studio_client(tmp_path)
    init_db(db_path)
    mark_source_processed("reddit", "t3_used01", "horror_nosleep_en", db_path=db_path)

    long_story = " ".join(f"word{i}" for i in range(120))
    assert len(long_story) > 300

    fake_posts = [
        {
            "id": "t3_used01",
            "subreddit": "nosleep",
            "title": "Already Used Tale",
            "author": "alice",
            "score": 950,
            "word_count": 120,
            "created_utc": 1734500000.0,
            "preview_text": long_story[:300],
            "selftext": long_story,
            "url": "https://www.reddit.com/r/nosleep/comments/used01/already_used_tale/",
        },
        {
            "id": "t3_fresh02",
            "subreddit": "nosleep",
            "title": "Brand New Mystery",
            "author": "bob",
            "score": 420,
            "word_count": 85,
            "created_utc": 1734510000.0,
            "preview_text": "Fresh story preview text",
            "selftext": "Fresh story preview text",
            "url": "https://www.reddit.com/r/nosleep/comments/fresh02/brand_new_mystery/",
        },
    ]

    captured_kwargs: dict[str, Any] = {}

    def _fake_search(subreddit: str, **kwargs: Any) -> list[dict[str, Any]]:
        captured_kwargs["subreddit"] = subreddit
        captured_kwargs.update(kwargs)
        return fake_posts

    monkeypatch.setattr("src.web.api.search_reddit_posts", _fake_search)

    with client:
        resp = client.get(
            "/api/sources/reddit/search",
            params={
                "subreddit": "nosleep",
                "sort": "top",
                "time_filter": "week",
                "limit": 15,
                "min_words": 50,
            },
        )

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert captured_kwargs["subreddit"] == "nosleep"
    assert captured_kwargs["sort"] == "top"
    assert captured_kwargs["time_filter"] == "week"
    assert captured_kwargs["limit"] == 15
    assert captured_kwargs["min_words"] == 50

    posts = payload["posts"]
    assert len(posts) == 2
    assert posts[0]["id"] == "t3_used01"
    assert posts[0]["word_count"] == 120
    assert len(posts[0]["preview_text"]) == 300
    assert posts[0]["already_used"] is True
    assert posts[1]["id"] == "t3_fresh02"
    assert posts[1]["already_used"] is False


def test_reddit_search_handles_network_and_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _, _, _ = _make_studio_client(tmp_path)

    def _raise_rate_limit(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        req = httpx.Request("GET", "https://www.reddit.com/r/nosleep/top.json")
        res = httpx.Response(429, request=req)
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req, response=res)

    monkeypatch.setattr("src.web.api.search_reddit_posts", _raise_rate_limit)

    with client:
        resp_502 = client.get("/api/sources/reddit/search", params={"subreddit": "nosleep"})
        assert resp_502.status_code == 502
        assert "429" in resp_502.json()["detail"]

    def _raise_value_error(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise ValueError("Subreddit inválido")

    monkeypatch.setattr("src.web.api.search_reddit_posts", _raise_value_error)

    with client:
        resp_400 = client.get("/api/sources/reddit/search", params={"subreddit": "bad!sub"})
        assert resp_400.status_code == 400
        assert "Subreddit inválido" in resp_400.json()["detail"]


def test_tts_preview_caches_audio_and_skips_second_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _, _, preview_cache = _make_studio_client(tmp_path)
    calls: list[tuple[str, str, str]] = []

    class _FakeTTSProvider:
        def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
            calls.append((text, voice, str(speed)))
            output_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return 1.2

    monkeypatch.setattr("src.web.api.build_tts_provider", lambda provider, language="en": _FakeTTSProvider())

    req_body = {
        "provider": "kokoro",
        "voice": "am_michael",
        "language": "en",
        "text": "Testing voice preview cache.",
    }

    with client:
        first = client.post("/api/tts/preview", json=req_body)
        assert first.status_code == 200, first.text
        first_data = first.json()
        assert first_data["cached"] is False
        assert first_data["content_type"] == "audio/wav"
        assert first_data["url"].startswith("/api/tts/preview/")
        assert len(calls) == 1

        cached_files = list(preview_cache.glob("*.wav"))
        assert len(cached_files) == 1

        audio_resp = client.get(first_data["url"])
        assert audio_resp.status_code == 200
        assert audio_resp.content.startswith(b"RIFF")

        second = client.post("/api/tts/preview", json=req_body)
        assert second.status_code == 200, second.text
        second_data = second.json()
        assert second_data["cached"] is True
        assert second_data["url"] == first_data["url"]
        assert len(calls) == 1  # No re-invocó al proveedor TTS


def test_approve_script_requires_script_and_enqueues_from_audio(tmp_path: Path) -> None:
    client, worker, runs_dir, db_path, _ = _make_studio_client(tmp_path)
    init_db(db_path)

    job_id = "20261218_099"
    create_job(
        job_id,
        "demo_en",
        status="paused_after_script",
        current_stage="01_script",
        test_mode=True,
        db_path=db_path,
    )

    with client:
        missing_resp = client.post(f"/api/jobs/{job_id}/approve-script")
        assert missing_resp.status_code == 400

    script_doc = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="Paused Script Ready",
        language="en",
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Opening",
                narration_text="The fog rolled over the silent tracks.",
                visual_prompt="Foggy train station at night",
                mood="mysterious",
                pause_after_ms=500,
            )
        ],
    )
    save_json_model(script_doc, runs_dir / job_id / "02_script.json")

    with client:
        ok_resp = client.post(f"/api/jobs/{job_id}/approve-script")

    assert ok_resp.status_code == 200, ok_resp.text
    body = ok_resp.json()
    assert body["job_id"] == job_id
    assert body["status"] == "queued"
    assert body["from_stage"] == "audio"

    db_row = get_job(job_id, db_path=db_path)
    assert db_row is not None
    assert db_row["status"] == "queued"

    assert len(worker.enqueued_calls) == 1
    enq = worker.enqueued_calls[0]
    assert enq["job_id"] == job_id
    assert enq["from_stage"] == "audio"
    assert "--from-stage" in enq["command"]
    idx = enq["command"].index("--from-stage")
    assert enq["command"][idx + 1] == "audio"
    assert "--test-mode" in enq["command"]
