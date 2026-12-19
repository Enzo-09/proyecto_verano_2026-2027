"""Tests para Fase D — Inspector del Job (Guión, Escenas, Regeneración Puntual y Re-render)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.db import create_job, init_db
from src.models import (
    AudioManifest,
    Scene,
    SceneTiming,
    ScriptDocument,
    VideoManifest,
    load_json_model,
    save_json_model,
)
from src.providers.image import ImageProvider, LocalDiffusersOrComfyProvider
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"
TEMPLATES_DIR = REPO_ROOT / "templates"


def _make_png_bytes(
    width: int = 320,
    height: int = 180,
    color: tuple[int, int, int] = (20, 40, 80),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeStudioWorker:
    """Worker liviano en memoria para verificar encolados sin lanzar subprocesos."""

    def __init__(self, *, worker_status: str = "idle") -> None:
        self.worker_status = worker_status
        self.enqueued: list[dict[str, Any]] = []
        self.heartbeat_interval_sec = 5.0

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def enqueue(self, **kwargs: Any) -> dict[str, Any]:
        self.enqueued.append(dict(kwargs))
        return {
            "job_id": kwargs["job_id"],
            "channel_id": kwargs["channel_id"],
            "status": "queued",
            "stage": kwargs.get("from_stage"),
        }


class _DeterministicFakeImageProvider(ImageProvider):
    """Proveedor de imágenes mockeado que escribe un PNG de color sólido distintivo."""

    def __init__(self, color: tuple[int, int, int] = (220, 40, 60), cost_usd: float = 0.025) -> None:
        self.color = color
        self.cost_usd = cost_usd
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        output_path: Path,
        width: int = 1920,
        height: int = 1080,
        seed: int | None = None,
    ) -> tuple[Path, float]:
        self.calls.append(
            {
                "prompt": prompt,
                "output_path": Path(output_path),
                "width": width,
                "height": height,
                "seed": seed,
            }
        )
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_make_png_bytes(width=64, height=36, color=self.color))
        return dst, self.cost_usd


def _seed_inspector_job(
    tmp_path: Path,
    job_id: str = "20261218_801",
    *,
    status: str = "completed",
    with_script: bool = True,
    with_scene_images: tuple[int, ...] = (1, 2, 3),
    with_audio: bool = True,
    with_video: bool = True,
    worker: _FakeStudioWorker | None = None,
) -> tuple[TestClient, Path, _FakeStudioWorker]:
    runs_dir = tmp_path / "runs"
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio.db"
    init_db(db_path)

    create_job(
        job_id,
        "demo_en",
        status=status,
        current_stage="03_video" if with_video else "01_script",
        test_mode=True,
        db_path=db_path,
    )

    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if with_script:
        script = ScriptDocument(
            job_id=job_id,
            channel_id="demo_en",
            title="The Midnight Station",
            language="en",
            target_duration_sec=180,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Arrival",
                    narration_text="The train slowed down inside the forgotten tunnel.",
                    visual_prompt="Moody vintage subway car entering a dark tiled station",
                    mood="mysterious",
                    pause_after_ms=600,
                ),
                Scene(
                    scene_id=2,
                    chapter_title="Arrival",
                    narration_text="Only one flickering lamp illuminated the empty platform.",
                    visual_prompt="Empty underground platform lit by a single amber bulb",
                    mood="suspense",
                    pause_after_ms=800,
                ),
                Scene(
                    scene_id=3,
                    chapter_title="The Clock",
                    narration_text="The station clock had stopped at nineteen twenty four.",
                    visual_prompt="Dusty brass station clock frozen at midnight, noir lighting",
                    mood="eerie",
                    pause_after_ms=500,
                ),
            ],
        )
        save_json_model(script, run_dir / "02_script.json")

    if with_scene_images:
        scenes_dir = run_dir / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)
        colors = {
            1: (10, 20, 30),
            2: (40, 50, 60),
            3: (70, 80, 90),
        }
        for sid in with_scene_images:
            (scenes_dir / f"scene_{sid:04d}.png").write_bytes(
                _make_png_bytes(64, 36, colors.get(sid, (15, 15, 15)))
            )

    if with_audio:
        master_wav = run_dir / "03_master.wav"
        voice_wav = run_dir / "03_voice_clean.wav"
        master_wav.write_bytes(b"RIFFdemo")
        voice_wav.write_bytes(b"RIFFdemo")
        audio_manifest = AudioManifest(
            voice_clean_path=str(voice_wav),
            master_audio_path=str(master_wav),
            duration_sec=36.0,
            lufs_measured=-16.0,
            scene_timings=[
                SceneTiming(scene_id=1, start_ms=0, end_ms=12000),
                SceneTiming(scene_id=2, start_ms=12000, end_ms=24000),
                SceneTiming(scene_id=3, start_ms=24000, end_ms=36000),
            ],
        )
        save_json_model(audio_manifest, run_dir / "03_audio_manifest.json")

    if with_video:
        final_mp4 = run_dir / "05_final.mp4"
        final_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        video_manifest = VideoManifest(
            output_path=str(final_mp4),
            resolution="1920x1080",
            fps=30,
            duration_sec=36.0,
            encoder_used="libx264",
            visual_mode="scenes",
        )
        save_json_model(video_manifest, run_dir / "05_video_manifest.json")

    fake_worker = worker or _FakeStudioWorker()
    app = create_app(
        runs_dir=runs_dir,
        channels_dir=CHANNELS_DIR,
        assets_dir=assets_dir,
        templates_dir=TEMPLATES_DIR,
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
        worker=fake_worker,  # type: ignore[arg-type]
    )
    client = TestClient(app)
    return client, run_dir, fake_worker


# ---------------------------------------------------------------------------
# 1. GET /api/jobs/{id}/script
# ---------------------------------------------------------------------------


def test_get_job_script_returns_scenes_stats_and_media(tmp_path: Path) -> None:
    client, _run_dir, _worker = _seed_inspector_job(
        tmp_path,
        job_id="20261218_801",
        status="paused_after_script",
        with_scene_images=(1, 3),
        with_audio=False,
        with_video=False,
    )

    resp = client.get("/api/jobs/20261218_801/script")
    assert resp.status_code == 200
    body = resp.json()

    assert body["job_id"] == "20261218_801"
    assert body["status"] == "paused_after_script"
    assert body["script"]["title"] == "The Midnight Station"
    assert len(body["script"]["scenes"]) == 3

    stats = body["stats"]
    assert stats["scene_count"] == 3
    assert stats["total_words"] == 25
    assert stats["estimated_duration_sec"] > 0

    media = {item["scene_id"]: item for item in body["scenes_media"]}
    assert media[1]["image_exists"] is True
    assert media[1]["image_url"].startswith("/api/jobs/20261218_801/files/scenes/scene_0001.png?t=")
    assert isinstance(media[1]["updated_at"], int)

    assert media[2]["image_exists"] is False
    assert media[2]["image_url"] is None
    assert media[2]["updated_at"] is None

    assert media[3]["image_exists"] is True
    assert media[3]["image_url"].startswith("/api/jobs/20261218_801/files/scenes/scene_0003.png?t=")


def test_get_job_script_404_when_missing(tmp_path: Path) -> None:
    client, _run_dir, _worker = _seed_inspector_job(
        tmp_path,
        job_id="20261218_802",
        with_script=False,
        with_scene_images=(),
        with_audio=False,
        with_video=False,
    )
    resp = client.get("/api/jobs/20261218_802/script")
    assert resp.status_code == 404
    assert "02_script.json" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 2. PATCH /api/jobs/{id}/script
# ---------------------------------------------------------------------------


def test_patch_job_script_validates_creates_backup_and_saves_atomically(tmp_path: Path) -> None:
    client, run_dir, _worker = _seed_inspector_job(tmp_path, job_id="20261218_803")
    script_path = run_dir / "02_script.json"
    backup_path = run_dir / "02_script.bak.json"
    original_raw = script_path.read_text(encoding="utf-8")

    # 1) Payload inválido (narration_text vacío + pause_after_ms negativo) -> 422
    bad_resp = client.patch(
        "/api/jobs/20261218_803/script",
        json={
            "patches": [
                {"scene_id": 1, "narration_text": "   ", "pause_after_ms": -50},
            ]
        },
    )
    assert bad_resp.status_code == 422
    assert not backup_path.exists()
    assert script_path.read_text(encoding="utf-8") == original_raw

    # 2) Patch válido solo visual_prompt -> visuals_changed=True, narration_changed=False, crea backup
    vis_resp = client.patch(
        "/api/jobs/20261218_803/script",
        json={
            "patches": [
                {
                    "scene_id": 2,
                    "visual_prompt": "Rainy Victorian station platform with glowing green lantern",
                }
            ]
        },
    )
    assert vis_resp.status_code == 200
    vis_body = vis_resp.json()
    assert vis_body["narration_changed"] is False
    assert vis_body["visuals_changed"] is True
    assert vis_body["backup_created"] is True
    assert backup_path.is_file()
    assert backup_path.read_text(encoding="utf-8") == original_raw

    saved_after_vis = load_json_model(ScriptDocument, script_path)
    assert saved_after_vis.scenes[1].visual_prompt == "Rainy Victorian station platform with glowing green lantern"

    # 3) Segundo PATCH editando narración y pausa -> narration_changed=True, backup original intacto
    nar_resp = client.patch(
        "/api/jobs/20261218_803/script",
        json={
            "title": "The Midnight Station (Director Cut)",
            "patches": [
                {
                    "scene_id": 1,
                    "narration_text": "The midnight express hissed to a halt inside the forgotten tunnel.",
                    "pause_after_ms": 1200,
                }
            ],
        },
    )
    assert nar_resp.status_code == 200
    nar_body = nar_resp.json()
    assert nar_body["narration_changed"] is True
    assert nar_body["visuals_changed"] is False
    assert nar_body["backup_created"] is False
    assert backup_path.read_text(encoding="utf-8") == original_raw

    saved_final = load_json_model(ScriptDocument, script_path)
    assert saved_final.title == "The Midnight Station (Director Cut)"
    assert saved_final.scenes[0].pause_after_ms == 1200
    assert "midnight express" in saved_final.scenes[0].narration_text


# ---------------------------------------------------------------------------
# 3. POST /api/jobs/{id}/scenes/{scene_id}/regenerate-image
# ---------------------------------------------------------------------------


def test_regenerate_single_scene_image_updates_prompt_and_preserves_siblings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, run_dir, _worker = _seed_inspector_job(tmp_path, job_id="20261218_804")

    scene1_path = run_dir / "scenes" / "scene_0001.png"
    scene2_path = run_dir / "scenes" / "scene_0002.png"
    scene3_path = run_dir / "scenes" / "scene_0003.png"
    scene1_before = scene1_path.read_bytes()
    scene2_before = scene2_path.read_bytes()
    scene3_before = scene3_path.read_bytes()

    # Simular clips cacheados en tmp_clips/ para verificar invalidación puntual de scene 2
    tmp_clips = run_dir / "tmp_clips"
    tmp_clips.mkdir(parents=True, exist_ok=True)
    clip1 = tmp_clips / "clip_0001.mp4"
    clip2 = tmp_clips / "clip_0002.mp4"
    clip1.write_bytes(b"clip1")
    clip2.write_bytes(b"clip2")

    fake_provider = _DeterministicFakeImageProvider(color=(240, 30, 50), cost_usd=0.03)
    monkeypatch.setattr("src.web.api.build_image_provider", lambda *_a, **_kw: fake_provider)

    new_prompt = "Ultra detailed cinematic shot of a foggy subway platform with crimson sparks"
    resp = client.post(
        "/api/jobs/20261218_804/scenes/2/regenerate-image",
        json={"visual_prompt": new_prompt},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["scene_id"] == 2
    assert body["visual_prompt"] == new_prompt
    assert body["image_url"].startswith("/api/jobs/20261218_804/files/scenes/scene_0002.png?t=")
    assert isinstance(body["updated_at"], int)
    assert body["cost_usd"] == pytest.approx(0.03)

    # El proveedor se invocó exactamente 1 vez para scene_0002.png
    assert len(fake_provider.calls) == 1
    assert fake_provider.calls[0]["prompt"] == new_prompt
    assert fake_provider.calls[0]["output_path"] == scene2_path

    # El prompt se persistió atómicamente en 02_script.json
    updated_script = load_json_model(ScriptDocument, run_dir / "02_script.json")
    assert updated_script.scenes[1].visual_prompt == new_prompt

    # Solo scene_0002.png cambió; las imágenes hermanas quedan byte-a-byte intactas
    assert scene2_path.read_bytes() != scene2_before
    assert scene1_path.read_bytes() == scene1_before
    assert scene3_path.read_bytes() == scene3_before

    # Solo clip_0002.mp4 fue invalidado; clip_0001.mp4 sigue intacto
    assert not clip2.exists()
    assert clip1.is_file()


def test_regenerate_scene_image_blocks_local_gpu_when_worker_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy_worker = _FakeStudioWorker(worker_status="busy")
    client, _run_dir, _worker = _seed_inspector_job(
        tmp_path,
        job_id="20261218_805",
        worker=busy_worker,
    )

    local_provider = LocalDiffusersOrComfyProvider(backend="a1111")
    monkeypatch.setattr("src.web.api.build_image_provider", lambda *_a, **_kw: local_provider)

    resp = client.post(
        "/api/jobs/20261218_805/scenes/1/regenerate-image",
        json={},
    )
    assert resp.status_code == 409
    assert "VRAM" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 4. POST /api/jobs/{id}/rerender
# ---------------------------------------------------------------------------


def test_rerender_validates_prerequisites_and_enqueues_from_stage(tmp_path: Path) -> None:
    # Job solo con guión (sin audio ni video)
    client, run_dir, worker = _seed_inspector_job(
        tmp_path,
        job_id="20261218_806",
        with_script=True,
        with_audio=False,
        with_video=False,
    )

    # Pedir video sin audio -> 400 claro
    resp_missing_audio = client.post(
        "/api/jobs/20261218_806/rerender",
        json={"from_stage": "video"},
    )
    assert resp_missing_audio.status_code == 400
    assert "03_audio_manifest.json" in resp_missing_audio.json()["detail"]
    assert worker.enqueued == []

    # Pedir audio con guión existente -> 200 y encola con from_stage="audio"
    resp_audio = client.post(
        "/api/jobs/20261218_806/rerender",
        json={"from_stage": "audio"},
    )
    assert resp_audio.status_code == 200
    assert resp_audio.json() == {
        "job_id": "20261218_806",
        "status": "queued",
        "from_stage": "audio",
    }
    assert len(worker.enqueued) == 1
    assert worker.enqueued[0]["job_id"] == "20261218_806"
    assert worker.enqueued[0]["from_stage"] == "audio"

    # Ahora con job completo: pedir rerender desde "video" invalida 05_video_manifest.json
    # pero conserva intactas las imágenes en scenes/ y el audio
    client_full, run_dir_full, worker_full = _seed_inspector_job(
        tmp_path / "full",
        job_id="20261218_807",
        with_script=True,
        with_audio=True,
        with_video=True,
    )
    assert (run_dir_full / "05_video_manifest.json").is_file()
    resp_video = client_full.post(
        "/api/jobs/20261218_807/rerender",
        json={"from_stage": "video"},
    )
    assert resp_video.status_code == 200
    assert resp_video.json() == {
        "job_id": "20261218_807",
        "status": "queued",
        "from_stage": "video",
    }
    assert not (run_dir_full / "05_video_manifest.json").exists()
    assert (run_dir_full / "03_audio_manifest.json").is_file()
    assert (run_dir_full / "scenes" / "scene_0001.png").is_file()
    assert worker_full.enqueued[0]["from_stage"] == "video"
