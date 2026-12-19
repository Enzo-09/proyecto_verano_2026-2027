"""Tests para Fase 2: UploadManager concurrente multi-canal, cuota GCP y diagnóstico OAuth."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from src.db import create_job, get_daily_upload_stats, init_db, list_upload_logs, record_upload_log
from src.models import (
    Chapter,
    MetadataDocument,
    Scene,
    ScriptDocument,
    ThumbnailVariantMeta,
    load_json_model,
    save_json_model,
)
from src.web.api import create_app
from src.web.upload_manager import UploadManager
from src.youtube_uploader import (
    FORCED_PRIVACY_STATUS,
    YOUTUBE_DEFAULT_UPLOAD_QUOTA_UNITS,
    UploadResult,
    get_gcp_project_key,
    inspect_channel_oauth_status,
    upload_video,
)


def _write_channel_yaml(channels_dir: Path, slug: str, name: str) -> None:
    channels_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "channel_id": slug,
        "name": name,
        "language": "en",
        "niche": "storytelling",
        "source": {"type": "original", "subreddits": []},
        "llm": {"provider": "openai", "model": "gpt-4o-mini"},
        "tts": {"provider": "edge", "voice": "en-US-GuyNeural"},
        "audio": {"ambient_db": -24.0, "target_lufs": -16.0},
        "visual": {
            "mode": "scenes",
            "resolution": "1920x1080",
            "fps": 30,
            "enable_subtitles": True,
            "image_provider": "mock",
        },
        "packaging": {
            "thumbnail_template": "horror_high_contrast",
            "brand_colors": ["#F59E0B"],
            "default_tags": ["story"],
        },
    }
    (channels_dir / f"{slug}.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False),
        encoding="utf-8",
    )


def _write_client_secret(
    credentials_dir: Path,
    slug: str,
    *,
    client_id: str,
    project_id: str = "demo-gcp-proj",
    client_secret: str = "SUPER_SECRET_VALUE_DO_NOT_LEAK",
) -> Path:
    credentials_dir.mkdir(parents=True, exist_ok=True)
    path = credentials_dir / f"{slug}_client_secret.json"
    payload = {
        "installed": {
            "client_id": client_id,
            "project_id": project_id,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_secret": client_secret,
            "redirect_uris": ["http://localhost"],
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_token_file(credentials_dir: Path, slug: str) -> Path:
    credentials_dir.mkdir(parents=True, exist_ok=True)
    path = credentials_dir / f"{slug}_token.json"
    path.write_text(
        json.dumps(
            {
                "token": "ya29.fake",
                "refresh_token": "1//fake-refresh",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "fake-client.apps.googleusercontent.com",
                "client_secret": "fake-secret",
                "scopes": ["https://www.googleapis.com/auth/youtube.upload"],
            }
        ),
        encoding="utf-8",
    )
    return path


def _seed_ready_job(
    runs_dir: Path,
    db_path: Path,
    *,
    job_id: str,
    channel_id: str,
    with_video: bool = True,
    with_thumb: bool = True,
    with_variants: bool = False,
) -> Path:
    init_db(db_path)
    create_job(job_id, channel_id, status="completed", current_stage="04_package", db_path=db_path)
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if with_video:
        (run_dir / "05_final.mp4").write_bytes(b"fake-mp4-video-content")

    thumb_path = run_dir / "06_thumbnail.png"
    if with_thumb:
        Image.new("RGB", (64, 36), color=(10, 20, 30)).save(thumb_path, format="PNG")

    variants: list[ThumbnailVariantMeta] = []
    if with_variants:
        var_dir = run_dir / "thumb_variants"
        var_dir.mkdir(parents=True, exist_ok=True)
        colors = [(200, 10, 10), (10, 200, 10), (10, 10, 220)]
        hooks = ["FIRST HOOK", "SECOND HOOK", "THIRD HOOK"]
        for idx, (color, hook) in enumerate(zip(colors, hooks)):
            var_file = var_dir / f"variant_{idx + 1}.png"
            Image.new("RGB", (64, 36), color=color).save(var_file, format="PNG")
            variants.append(
                ThumbnailVariantMeta(
                    index=idx,
                    label=f"Variant {idx + 1}",
                    path=f"thumb_variants/variant_{idx + 1}.png",
                    hook_text=hook,
                    template_id="horror_high_contrast",
                    accent_color="#F59E0B",
                    background_path=None,
                )
            )

    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id=channel_id,
            title=f"Story {job_id}",
            language="en",
            target_duration_sec=40,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Intro",
                    narration_text="A short test story.",
                    visual_prompt="Moody foggy pier",
                    mood="mysterious",
                )
            ],
        ),
        run_dir / "02_script.json",
    )

    save_json_model(
        MetadataDocument(
            title_options=[
                f"Title 0 for {job_id}",
                f"Title 1 for {job_id}",
                f"Title 2 for {job_id}",
                f"Title 3 for {job_id}",
                f"Title 4 for {job_id}",
            ],
            selected_title_index=0,
            description="Story description.\n\nChapters:\n00:00 Intro",
            chapters=[Chapter(start_sec=0, title="Intro")],
            tags=["storytelling", "mystery"],
            thumbnail_hook="FIRST HOOK",
            thumbnail_path=str(thumb_path),
            thumbnail_variants=variants,
            selected_thumbnail_index=0,
            youtube_video_id=None,
        ),
        run_dir / "06_metadata.json",
    )
    return run_dir


def test_upload_manager_concurrency_3_channels_1_slot_per_channel(tmp_path: Path) -> None:
    """Verifica concurrencia real en 3 canales simultáneos y máximo 1 slot por canal."""
    runs_dir = tmp_path / "runs"
    creds_dir = tmp_path / "credentials"
    db_path = tmp_path / "test.db"

    _seed_ready_job(runs_dir, db_path, job_id="job_a1", channel_id="chan_a")
    _seed_ready_job(runs_dir, db_path, job_id="job_a2", channel_id="chan_a")
    _seed_ready_job(runs_dir, db_path, job_id="job_b1", channel_id="chan_b")
    _seed_ready_job(runs_dir, db_path, job_id="job_c1", channel_id="chan_c")

    lock = threading.Lock()
    active_total = 0
    max_active_total = 0
    active_by_channel: dict[str, int] = {}
    max_by_channel: dict[str, int] = {}
    three_channels_barrier = threading.Barrier(3, timeout=5.0)
    first_wave_jobs = {"job_a1", "job_b1", "job_c1"}

    def fake_upload_fn(
        job_id: str,
        *,
        title_index: int = 0,
        dry_run: bool = False,
        channel_id: str | None = None,
        runs_dir: str | Path = "runs",
        credentials_dir: str | Path = "credentials",
        db_path: str | Path | None = None,
        show_progress: bool = False,
    ) -> UploadResult:
        nonlocal active_total, max_active_total
        assert channel_id is not None
        with lock:
            active_total += 1
            max_active_total = max(max_active_total, active_total)
            active_by_channel[channel_id] = active_by_channel.get(channel_id, 0) + 1
            max_by_channel[channel_id] = max(
                max_by_channel.get(channel_id, 0),
                active_by_channel[channel_id],
            )
            # Invariante duro: nunca más de 1 subida activa por canal
            assert active_by_channel[channel_id] == 1

        try:
            if job_id in first_wave_jobs:
                # Si no corren los 3 canales realmente en paralelo, esta barrera lanza BrokenBarrierError
                three_channels_barrier.wait()
            else:
                time.sleep(0.05)

            return UploadResult(
                job_id=job_id,
                channel_id=channel_id,
                video_id=f"yt_{job_id}",
                title=f"Title for {job_id}",
                privacy_status=FORCED_PRIVACY_STATUS,
                video_path=Path(runs_dir) / job_id / "05_final.mp4",
                thumbnail_path=Path(runs_dir) / job_id / "06_thumbnail.png",
                thumbnail_uploaded=True,
                dry_run=dry_run,
                payload={"status": {"privacyStatus": FORCED_PRIVACY_STATUS}},
            )
        finally:
            with lock:
                active_total -= 1
                active_by_channel[channel_id] -= 1

    async def _run() -> dict[str, object]:
        mgr = UploadManager(
            runs_dir=runs_dir,
            credentials_dir=creds_dir,
            db_path=db_path,
            max_concurrent_uploads=3,
            upload_fn=fake_upload_fn,
        )
        await mgr.start()
        try:
            # Encolamos dos de chan_a primero para probar que NO hay bloqueo head-of-line
            await mgr.enqueue_batch(
                [
                    {"job_id": "job_a1", "channel_id": "chan_a"},
                    {"job_id": "job_a2", "channel_id": "chan_a"},
                    {"job_id": "job_b1", "channel_id": "chan_b"},
                    {"job_id": "job_c1", "channel_id": "chan_c"},
                ],
                dry_run=False,
            )
            await mgr.wait_idle(timeout=8.0)
            return mgr.get_status()
        finally:
            await mgr.stop()

    status = asyncio.run(_run())
    assert max_active_total == 3
    assert max_by_channel == {"chan_a": 1, "chan_b": 1, "chan_c": 1}
    assert status["active"] == []
    assert status["queued"] == []
    assert len(status["history"]) == 4
    assert all(item["status"] == "done" for item in status["history"])
    assert {item["video_id"] for item in status["history"]} == {
        "yt_job_a1",
        "yt_job_a2",
        "yt_job_b1",
        "yt_job_c1",
    }


def test_batch_upload_enforces_private_and_applies_atomic_overrides(tmp_path: Path) -> None:
    """Verifica `privacyStatus='private'` estricto, overrides atómicos y registro en `upload_logs`."""
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    creds_dir = tmp_path / "credentials"
    db_path = tmp_path / "test.db"

    _write_channel_yaml(channels_dir, "chan_a", "Channel A")
    _write_client_secret(creds_dir, "chan_a", client_id="client-aaa.apps.googleusercontent.com")
    run_dir = _seed_ready_job(
        runs_dir,
        db_path,
        job_id="20261219_001",
        channel_id="chan_a",
        with_variants=True,
    )
    variant_3_bytes = (run_dir / "thumb_variants" / "variant_3.png").read_bytes()

    captured_bodies: list[dict[str, object]] = []

    def _fake_service_factory(*args, **kwargs):
        fake_req = MagicMock()
        fake_req.next_chunk.return_value = (None, {"id": "yt_private_777"})

        def _capture_insert(**insert_kwargs):
            captured_bodies.append(insert_kwargs["body"])
            return fake_req

        svc = MagicMock()
        svc.videos.return_value.insert.side_effect = _capture_insert
        svc.thumbnails.return_value.set.return_value.execute.return_value = {"items": []}
        return svc

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        credentials_dir=creds_dir,
        db_path=db_path,
        web_dist_dir=tmp_path / "missing_dist",
    )

    with patch("src.youtube_uploader.authenticate_youtube", side_effect=_fake_service_factory):
        with TestClient(app) as client:
            # Independencia total entre StudioWorker y UploadManager
            assert app.state.upload_manager is not app.state.worker

            # Intentar colar privacyStatus público/unlisted debe fallar con 422
            bad_resp = client.post(
                "/api/uploads/batch",
                json={
                    "items": [{"job_id": "20261219_001", "privacyStatus": "public"}],
                    "dry_run": False,
                },
            )
            assert bad_resp.status_code == 422

            bad_resp2 = client.post(
                "/api/uploads/batch",
                json={
                    "items": [{"job_id": "20261219_001"}],
                    "privacy_status": "unlisted",
                },
            )
            assert bad_resp2.status_code == 422

            # Subida válida con override de título + title_index + thumbnail_variant_index
            resp = client.post(
                "/api/uploads/batch",
                json={
                    "items": [
                        {
                            "job_id": "20261219_001",
                            "title": "Overridden Mystery Title",
                            "title_index": 2,
                            "thumbnail_variant_index": 2,
                        }
                    ],
                    "dry_run": False,
                },
            )
            assert resp.status_code == 202, resp.text
            body = resp.json()
            assert body["privacy_status"] == "private"
            assert body["count"] == 1

            # Esperar a que termine la subida en segundo plano
            deadline = time.time() + 5.0
            final_status = None
            while time.time() < deadline:
                st = client.get("/api/uploads/status").json()
                if not st["active"] and not st["queued"] and st["history"]:
                    final_status = st
                    break
                time.sleep(0.05)

            assert final_status is not None
            hist_item = final_status["history"][0]
            assert hist_item["status"] == "done"
            assert hist_item["video_id"] == "yt_private_777"
            assert hist_item["privacy_status"] == "private"

    # Verificar que a YouTube llegó estrictamente privacyStatus='private' y el título overrideado
    assert len(captured_bodies) == 1
    assert captured_bodies[0]["status"]["privacyStatus"] == "private"
    assert captured_bodies[0]["snippet"]["title"] == "Overridden Mystery Title"

    # Verificar que 06_metadata.json y 06_thumbnail.png se actualizaron atómicamente
    meta = load_json_model(MetadataDocument, run_dir / "06_metadata.json")
    assert meta.selected_title_index == 2
    assert meta.title_options[2] == "Overridden Mystery Title"
    assert meta.selected_thumbnail_index == 2
    assert meta.thumbnail_hook == "THIRD HOOK"
    assert meta.youtube_video_id == "yt_private_777"
    assert (run_dir / "06_thumbnail.png").read_bytes() == variant_3_bytes

    # Verificar registro en SQLite upload_logs (1,650 unidades)
    logs = list_upload_logs(db_path=db_path)
    assert len(logs) == 1
    assert logs[0]["job_id"] == "20261219_001"
    assert logs[0]["channel_id"] == "chan_a"
    assert logs[0]["youtube_video_id"] == "yt_private_777"
    assert logs[0]["quota_units"] == YOUTUBE_DEFAULT_UPLOAD_QUOTA_UNITS
    assert logs[0]["gcp_project_key"] == get_gcp_project_key("chan_a", credentials_dir=creds_dir)


def test_quota_shared_vs_independent_by_client_id(tmp_path: Path) -> None:
    """Verifica cálculo automático de cuota compartida vs. independiente según `client_id`."""
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    creds_dir = tmp_path / "credentials"
    db_path = tmp_path / "test.db"

    init_db(db_path)
    _write_channel_yaml(channels_dir, "chan_a", "Channel Alpha")
    _write_channel_yaml(channels_dir, "chan_b", "Channel Beta")
    _write_channel_yaml(channels_dir, "chan_c", "Channel Gamma")

    shared_client_id = "111111-shared.apps.googleusercontent.com"
    indep_client_id = "222222-independent.apps.googleusercontent.com"
    secret_sentinel = "SECRET_NEVER_EXPOSE_999"

    _write_client_secret(creds_dir, "chan_a", client_id=shared_client_id, client_secret=secret_sentinel)
    _write_client_secret(creds_dir, "chan_b", client_id=shared_client_id, client_secret=secret_sentinel)
    _write_client_secret(creds_dir, "chan_c", client_id=indep_client_id, client_secret=secret_sentinel)

    key_a = get_gcp_project_key("chan_a", credentials_dir=creds_dir)
    key_b = get_gcp_project_key("chan_b", credentials_dir=creds_dir)
    key_c = get_gcp_project_key("chan_c", credentials_dir=creds_dir)
    assert key_a is not None
    assert key_a == key_b
    assert key_c is not None
    assert key_c != key_a

    # Registrar 2 subidas en chan_a, 1 en chan_b (comparten proyecto) y 1 en chan_c (independiente)
    record_upload_log("j1", "chan_a", key_a, youtube_video_id="v1", quota_units=1650, db_path=db_path)
    record_upload_log("j2", "chan_a", key_a, youtube_video_id="v2", quota_units=1650, db_path=db_path)
    record_upload_log("j3", "chan_b", key_b, youtube_video_id="v3", quota_units=1650, db_path=db_path)
    record_upload_log("j4", "chan_c", key_c, youtube_video_id="v4", quota_units=1650, db_path=db_path)

    stats = get_daily_upload_stats(db_path=db_path)
    assert stats["by_project"][key_a]["uploads"] == 3
    assert stats["by_project"][key_a]["quota_units"] == 4950
    assert stats["by_project"][key_c]["uploads"] == 1
    assert stats["by_project"][key_c]["quota_units"] == 1650

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        credentials_dir=creds_dir,
        db_path=db_path,
        web_dist_dir=tmp_path / "missing_dist",
    )

    with TestClient(app) as client:
        resp = client.get("/api/channels/auth-status")
        assert resp.status_code == 200
        raw_text = resp.text
        # Nunca exponer secretos ni client_id crudos en la API
        assert secret_sentinel not in raw_text
        assert shared_client_id not in raw_text
        assert indep_client_id not in raw_text

        data = resp.json()
        by_id = {c["channel_id"]: c for c in data["channels"]}

        assert by_id["chan_a"]["gcp_project_key"] == key_a
        assert by_id["chan_a"]["uploads_today"] == 3
        assert by_id["chan_a"]["channel_uploads_today"] == 2
        assert by_id["chan_a"]["daily_limit_estimate"] == 6
        assert by_id["chan_a"]["remaining_today"] == 3
        assert by_id["chan_a"]["shared_quota_channels"] == ["chan_b"]

        assert by_id["chan_b"]["gcp_project_key"] == key_b
        assert by_id["chan_b"]["uploads_today"] == 3
        assert by_id["chan_b"]["channel_uploads_today"] == 1
        assert by_id["chan_b"]["daily_limit_estimate"] == 6
        assert by_id["chan_b"]["remaining_today"] == 3
        assert by_id["chan_b"]["shared_quota_channels"] == ["chan_a"]

        assert by_id["chan_c"]["gcp_project_key"] == key_c
        assert by_id["chan_c"]["uploads_today"] == 1
        assert by_id["chan_c"]["channel_uploads_today"] == 1
        assert by_id["chan_c"]["daily_limit_estimate"] == 6
        assert by_id["chan_c"]["remaining_today"] == 5
        assert by_id["chan_c"]["shared_quota_channels"] == []

        # También verificar resumen en GET /api/uploads/status
        up_status = client.get("/api/uploads/status").json()
        projects = {p["gcp_project_key"]: p for p in up_status["quota_summary"]["projects"]}
        assert projects[key_a]["shared"] is True
        assert projects[key_a]["uploads_today"] == 3
        assert projects[key_c]["shared"] is False
        assert projects[key_c]["uploads_today"] == 1


def test_oauth_status_detects_expired_missing_and_connected_plus_auth_start(tmp_path: Path) -> None:
    """Verifica diagnóstico real de OAuth (incluyendo token expirado) y POST /auth/start."""
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    creds_dir = tmp_path / "credentials"
    db_path = tmp_path / "test.db"

    _write_channel_yaml(channels_dir, "chan_ok", "Connected Channel")
    _write_channel_yaml(channels_dir, "chan_expired", "Expired Channel")
    _write_channel_yaml(channels_dir, "chan_no_token", "Missing Token Channel")
    _write_channel_yaml(channels_dir, "chan_no_secret", "Missing Secret Channel")

    _write_client_secret(creds_dir, "chan_ok", client_id="ok-client")
    _write_token_file(creds_dir, "chan_ok")

    _write_client_secret(creds_dir, "chan_expired", client_id="exp-client")
    _write_token_file(creds_dir, "chan_expired")

    _write_client_secret(creds_dir, "chan_no_token", client_id="notok-client")
    # chan_no_secret no tiene ni client_secret ni token

    def _fake_from_authorized_user_file(filename: str, scopes: list[str]):
        if "chan_ok_token.json" in filename:
            cred = MagicMock()
            cred.valid = True
            cred.expired = False
            cred.refresh_token = "rt_ok"
            return cred
        if "chan_expired_token.json" in filename:
            cred = MagicMock()
            cred.valid = False
            cred.expired = True
            cred.refresh_token = "rt_expired_7_days"
            cred.refresh.side_effect = RuntimeError("invalid_grant: Token has been expired or revoked.")
            return cred
        raise AssertionError(f"Token inesperado: {filename}")

    with patch(
        "google.oauth2.credentials.Credentials.from_authorized_user_file",
        side_effect=_fake_from_authorized_user_file,
    ):
        diag_expired = inspect_channel_oauth_status("chan_expired", credentials_dir=creds_dir)
        assert diag_expired["status"] == "expired"
        assert "invalid_grant" in (diag_expired["error"] or "")

        app = create_app(
            runs_dir=runs_dir,
            channels_dir=channels_dir,
            credentials_dir=creds_dir,
            db_path=db_path,
            web_dist_dir=tmp_path / "missing_dist",
        )

        with TestClient(app) as client:
            resp = client.get("/api/channels/auth-status")
            assert resp.status_code == 200
            by_id = {c["channel_id"]: c for c in resp.json()["channels"]}

            assert by_id["chan_ok"]["status"] == "connected"
            assert by_id["chan_ok"]["has_client_secret"] is True
            assert by_id["chan_ok"]["has_token"] is True

            assert by_id["chan_expired"]["status"] == "expired"
            assert by_id["chan_expired"]["has_client_secret"] is True
            assert by_id["chan_expired"]["has_token"] is True

            assert by_id["chan_no_token"]["status"] == "missing_token"
            assert by_id["chan_no_token"]["has_client_secret"] is True
            assert by_id["chan_no_token"]["has_token"] is False

            assert by_id["chan_no_secret"]["status"] == "missing_secret"
            assert by_id["chan_no_secret"]["has_client_secret"] is False
            assert by_id["chan_no_secret"]["has_token"] is False

            # POST /auth/start sin client_secret devuelve 400 claro
            missing_resp = client.post("/api/channels/chan_no_secret/auth/start")
            assert missing_resp.status_code == 400
            assert "chan_no_secret_client_secret.json" in missing_resp.json()["detail"]

            # POST /auth/start evita lanzar 2 flujos simultáneos para el mismo canal
            gate = threading.Event()

            def _blocking_oauth_flow(channel_id: str, **kwargs):
                gate.wait(timeout=5.0)
                return creds_dir / f"{channel_id}_token.json"

            with patch("src.web.api.run_channel_oauth_flow", side_effect=_blocking_oauth_flow):
                first = client.post("/api/channels/chan_no_token/auth/start")
                assert first.status_code == 202
                assert first.json()["status"] == "started"

                second = client.post("/api/channels/chan_no_token/auth/start")
                assert second.status_code == 409

                gate.set()
                # Esperar a que termine el hilo en segundo plano
                time.sleep(0.1)


def test_batch_upload_dry_run_and_validation_errors(tmp_path: Path) -> None:
    """Verifica `dry_run=True` (sin cuota real) y validaciones de archivos requeridos."""
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    creds_dir = tmp_path / "credentials"
    db_path = tmp_path / "test.db"

    _write_channel_yaml(channels_dir, "chan_a", "Channel A")
    _write_channel_yaml(channels_dir, "chan_b", "Channel B")

    _seed_ready_job(runs_dir, db_path, job_id="dry_1", channel_id="chan_a")
    _seed_ready_job(runs_dir, db_path, job_id="dry_2", channel_id="chan_b")
    _seed_ready_job(runs_dir, db_path, job_id="no_video", channel_id="chan_a", with_video=False)
    _seed_ready_job(runs_dir, db_path, job_id="no_thumb", channel_id="chan_a", with_thumb=False)

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        credentials_dir=creds_dir,
        db_path=db_path,
        web_dist_dir=tmp_path / "missing_dist",
    )

    with patch("src.youtube_uploader.authenticate_youtube") as mock_auth:
        with TestClient(app) as client:
            # Validaciones de entrada
            r_not_found = client.post("/api/uploads/batch", json={"items": [{"job_id": "unknown_999"}]})
            assert r_not_found.status_code == 404

            r_no_video = client.post("/api/uploads/batch", json={"items": [{"job_id": "no_video"}]})
            assert r_no_video.status_code == 400
            assert "05_final.mp4" in r_no_video.json()["detail"]

            r_no_thumb = client.post("/api/uploads/batch", json={"items": [{"job_id": "no_thumb"}]})
            assert r_no_thumb.status_code == 400
            assert "06_thumbnail.png" in r_no_thumb.json()["detail"]

            # Dry-run multi-canal
            r_dry = client.post(
                "/api/uploads/batch",
                json={
                    "items": [{"job_id": "dry_1"}, {"job_id": "dry_2"}],
                    "dry_run": True,
                },
            )
            assert r_dry.status_code == 202
            assert r_dry.json()["dry_run"] is True
            assert r_dry.json()["count"] == 2

            deadline = time.time() + 5.0
            final_status = None
            while time.time() < deadline:
                st = client.get("/api/uploads/status").json()
                if not st["active"] and not st["queued"] and len(st["history"]) == 2:
                    final_status = st
                    break
                time.sleep(0.05)

            assert final_status is not None
            assert all(item["status"] == "done" for item in final_status["history"])
            assert all(item["dry_run"] is True for item in final_status["history"])
            assert all(item["video_id"] is None for item in final_status["history"])

    # Dry-run no debe invocar OAuth ni consumir cuota en upload_logs
    assert mock_auth.call_count == 0
    assert list_upload_logs(db_path=db_path) == []
