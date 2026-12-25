"""Tests para Fase E — Gestor de Canales, Prompts, Assets y Armador Visual de Batch."""

from __future__ import annotations

import asyncio
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.batch import load_batch_queue
from src.db import get_job, init_db
from src.models import JobRunConfig, load_json_model
from src.web.api import create_app
from src.web.worker import StudioWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"
TEMPLATES_DIR = REPO_ROOT / "templates"


def _setup_admin_env(tmp_path: Path) -> tuple[TestClient, dict[str, Path], StudioWorker]:
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    assets_dir = tmp_path / "assets"
    prompts_dir = tmp_path / "prompts"
    queues_dir = tmp_path / "queues"
    db_path = tmp_path / "studio.db"

    for d in (runs_dir, channels_dir, assets_dir / "music", assets_dir / "loops", prompts_dir, queues_dir):
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(CHANNELS_DIR / "demo_en.yaml", channels_dir / "demo_en.yaml")

    (prompts_dir / "outline.md").write_text(
        "Write a story in {{language}} for {{channel_name}} about {custom_topic}.\n",
        encoding="utf-8",
    )
    sub_dir = prompts_dir / "custom"
    sub_dir.mkdir(exist_ok=True)
    (sub_dir / "extra.md").write_text("Extra prompt for {{niche}}.\n", encoding="utf-8")

    init_db(db_path)
    worker = StudioWorker(runs_dir=runs_dir, db_path=db_path)
    app = create_app(
        runs_dir=runs_dir,
        channels_dir=channels_dir,
        assets_dir=assets_dir,
        templates_dir=TEMPLATES_DIR,
        prompts_dir=prompts_dir,
        queues_dir=queues_dir,
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
        worker=worker,
    )
    client = TestClient(app)
    paths = {
        "runs": runs_dir,
        "channels": channels_dir,
        "assets": assets_dir,
        "prompts": prompts_dir,
        "queues": queues_dir,
        "db": db_path,
    }
    return client, paths, worker


def _valid_channel_payload(slug: str = "terror_es") -> dict[str, Any]:
    return {
        "slug": slug,
        "config": {
            "channel_id": slug,
            "name": "Terror Nocturno ES",
            "language": "es",
            "niche": "horror_narrado",
            "source": {
                "type": "original",
                "subreddits": [],
                "min_score": 0,
                "min_words": 1500,
                "max_age_days": None,
            },
            "llm": {"provider": "openai", "model": None, "temperature": 0.7, "max_tokens": 4096},
            "tts": {"provider": "edge", "voice": "es-MX-JorgeNeural", "speed": 1.0},
            "audio": {"ambient_track": None, "ambient_db": -24.0, "target_lufs": -16.0},
            "visual": {
                "mode": "scenes",
                "resolution": "1920x1080",
                "fps": 30,
                "enable_subtitles": True,
                "subtitle_style": "clean_bottom",
                "image_provider": "mock",
            },
            "packaging": {
                "thumbnail_template": "templates/thumbnails/horror_high_contrast.html",
                "brand_colors": ["#0B1120", "#EF4444"],
                "default_tags": ["terror", "suspenso"],
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. CRUD de Canales (`channels/*.yaml`)
# ---------------------------------------------------------------------------


def test_channels_crud_validation_clone_and_last_channel_guard(tmp_path: Path) -> None:
    client, paths, _worker = _setup_admin_env(tmp_path)

    # Listar inicial (solo demo_en)
    resp_list = client.get("/api/channels")
    assert resp_list.status_code == 200
    assert [c["slug"] for c in resp_list.json()["channels"]] == ["demo_en"]

    # No se puede borrar el último canal restante -> 400
    resp_del_last = client.delete("/api/channels/demo_en")
    assert resp_del_last.status_code == 400

    # Slug inválido -> 422
    bad_slug = _valid_channel_payload("INVALID SLUG!")
    assert client.post("/api/channels", json=bad_slug).status_code == 422

    # Colisión con canal existente -> 409
    dup_payload = _valid_channel_payload("demo_en")
    assert client.post("/api/channels", json=dup_payload).status_code == 409

    # Config Pydantic inválida (mode=scenes sin image_provider y color hex inválido) -> 422
    bad_cfg = _valid_channel_payload("canal_malo")
    bad_cfg["config"]["visual"]["image_provider"] = None
    bad_cfg["config"]["packaging"]["brand_colors"] = ["not-a-hex"]
    resp_bad_cfg = client.post("/api/channels", json=bad_cfg)
    assert resp_bad_cfg.status_code == 422

    # Crear canal válido -> 201
    good_payload = _valid_channel_payload("terror_es")
    resp_create = client.post("/api/channels", json=good_payload)
    assert resp_create.status_code == 201
    assert resp_create.json()["slug"] == "terror_es"
    assert (paths["channels"] / "terror_es.yaml").is_file()

    # Clonar canal -> 201
    resp_clone = client.post(
        "/api/channels/terror_es/clone",
        json={"new_slug": "terror_es_v2", "new_name": "Terror ES V2"},
    )
    assert resp_clone.status_code == 201
    assert resp_clone.json()["config"]["channel_id"] == "terror_es_v2"
    assert resp_clone.json()["config"]["name"] == "Terror ES V2"
    assert (paths["channels"] / "terror_es_v2.yaml").is_file()

    # Actualizar canal existente -> 200
    updated_cfg = resp_clone.json()["config"]
    updated_cfg["name"] = "Terror ES V2 Editado"
    resp_put = client.put("/api/channels/terror_es_v2", json={"config": updated_cfg})
    assert resp_put.status_code == 200
    assert resp_put.json()["config"]["name"] == "Terror ES V2 Editado"

    # Eliminar canales extra -> 200
    assert client.delete("/api/channels/terror_es_v2").status_code == 200
    assert not (paths["channels"] / "terror_es_v2.yaml").exists()
    assert client.delete("/api/channels/terror_es").status_code == 200

    # Al quedar solo 1, vuelve a proteger -> 400
    assert client.delete("/api/channels/demo_en").status_code == 400


# ---------------------------------------------------------------------------
# 2. Editor de Prompts (`prompts/*.md`)
# ---------------------------------------------------------------------------


def test_prompts_list_read_variables_update_and_traversal_block(tmp_path: Path) -> None:
    client, paths, _worker = _setup_admin_env(tmp_path)

    resp_list = client.get("/api/prompts")
    assert resp_list.status_code == 200
    listed_paths = [p["path"] for p in resp_list.json()["prompts"]]
    assert "outline.md" in listed_paths
    assert "custom/extra.md" in listed_paths

    # Leer con extracción de variables {{...}} y {...}
    resp_get = client.get("/api/prompts/outline.md")
    assert resp_get.status_code == 200
    body = resp_get.json()
    assert body["variables"] == ["language", "channel_name", "custom_topic"]

    # Guardar cambio válido (normaliza CRLF a LF)
    new_text = "New prompt for {{language}} with {{channel_name}} and {custom_topic}.\r\nLine 2."
    resp_put = client.put("/api/prompts/outline.md", json={"content": new_text})
    assert resp_put.status_code == 200
    assert "\r" not in (paths["prompts"] / "outline.md").read_text(encoding="utf-8")
    assert resp_put.json()["variables"] == ["language", "channel_name", "custom_topic"]

    # Rechazar contenido vacío -> 422
    assert client.put("/api/prompts/outline.md", json={"content": "   "}).status_code == 422

    # Bloquear path traversal -> 403/404 (nunca 200)
    resp_trav_get = client.get("/api/prompts/..%2Fsrc%2Fcli.py")
    assert resp_trav_get.status_code in {400, 403}
    resp_trav_put = client.put("/api/prompts/..%2Fsrc%2Fcli.py", json={"content": "pwn"})
    assert resp_trav_put.status_code in {400, 403}


# ---------------------------------------------------------------------------
# 3. Biblioteca de Assets (Upload seguro)
# ---------------------------------------------------------------------------


def test_assets_upload_validates_extensions_and_blocks_traversal(tmp_path: Path) -> None:
    client, paths, _worker = _setup_admin_env(tmp_path)

    # Subida válida de música .wav
    resp_ok_music = client.post(
        "/api/assets/music/upload",
        files={"file": ("Rain Night.wav", b"RIFFfakewavdata", "audio/wav")},
    )
    assert resp_ok_music.status_code == 201
    assert resp_ok_music.json()["filename"] == "rain_night.wav"
    assert (paths["assets"] / "music" / "rain_night.wav").is_file()

    # Extensión no permitida en música (.exe / .py) -> 400
    resp_bad_ext = client.post(
        "/api/assets/music/upload",
        files={"file": ("malware.py", b"print('hi')", "text/plain")},
    )
    assert resp_bad_ext.status_code == 400

    # Path traversal en nombre de archivo -> 403
    resp_trav_loop = client.post(
        "/api/assets/loops/upload",
        files={"file": ("../../evil.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
    )
    assert resp_trav_loop.status_code == 403

    # Extensión no permitida en loops (.sh) -> 400
    resp_bad_loop = client.post(
        "/api/assets/loops/upload",
        files={"file": ("script.sh", b"#!/bin/sh", "text/plain")},
    )
    assert resp_bad_loop.status_code == 400


# ---------------------------------------------------------------------------
# 4. Armador Visual de Batch + corte automático por `max_cost_usd`
# ---------------------------------------------------------------------------


def test_batch_save_yaml_compatible_with_batch_runner(tmp_path: Path) -> None:
    client, paths, _worker = _setup_admin_env(tmp_path)

    resp_save = client.post(
        "/api/batches/save",
        json={
            "name": "night_queue",
            "batch": {
                "items": [
                    {"channel": "demo_en", "count": 2, "test_mode": True},
                ]
            },
        },
    )
    assert resp_save.status_code == 201
    queue_file = paths["queues"] / "night_queue.yaml"
    assert queue_file.is_file()

    # Debe ser 100% compatible con `src/batch.py:load_batch_queue`
    parsed = load_batch_queue(queue_file)
    assert len(parsed) == 1
    assert parsed[0].channel == "demo_en"
    assert parsed[0].count == 2
    assert parsed[0].test_mode is True

    # GET /api/batches la lista correctamente
    resp_list = client.get("/api/batches")
    assert resp_list.status_code == 200
    assert resp_list.json()["batches"][0]["name"] == "night_queue"
    assert resp_list.json()["batches"][0]["total_jobs"] == 2


def test_batch_run_enqueues_and_stops_when_max_cost_exceeded(tmp_path: Path) -> None:
    client, paths, worker = _setup_admin_env(tmp_path)

    # Parchear `build_cli_command` para ejecutar un mini script Python que registra costo $0.60 en SQLite
    db_str = str(paths["db"])

    def _fake_cli_cmd(*, job_id: str, **_kwargs: Any) -> list[str]:
        code = (
            "from src.db import update_job_stage; "
            f"update_job_stage({job_id!r}, status='completed', estimated_cost_usd=0.60, db_path={db_str!r}); "
            "print('Etapa 04 completada')"
        )
        return [sys.executable, "-c", code]

    worker.build_cli_command = _fake_cli_cmd  # type: ignore[method-assign]

    with client:
        resp_run = client.post(
            "/api/batches/run",
            json={
                "items": [
                    {
                        "base_channel": "demo_en",
                        "count": 3,
                        "source_mode": "original",
                        "custom_topic": "A lighthouse that receives radio calls from 1912",
                        "overrides": {},
                        "test_mode": True,
                        "pause_after_script": False,
                    }
                ],
                "max_cost_usd": 1.0,
                "save_as": "budget_test",
            },
        )
        assert resp_run.status_code == 201
        body = resp_run.json()
        assert body["status"] == "queued"
        assert body["saved_as"] == "budget_test.yaml"
        assert len(body["job_ids"]) == 3

        # Verificar que se crearon los 00_job_config.json
        for jid in body["job_ids"]:
            cfg = load_json_model(JobRunConfig, paths["runs"] / jid / "00_job_config.json")
            assert cfg.custom_topic == "A lighthouse that receives radio calls from 1912"

        # Esperar a que el worker procese la cola (job 1 = $0.60, job 2 = $1.20 >= $1.00 -> cancela job 3)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            snap = client.get("/api/queue").json()
            if snap["active_job"] is None and len(snap["queued_jobs"]) == 0:
                break
            time.sleep(0.1)

        snap = client.get("/api/queue").json()
        batch_info = next(b for b in snap["batches"] if b["batch_id"] == body["batch_id"])
        assert batch_info["stopped_by_budget"] is True
        assert batch_info["completed_jobs"] == 2
        assert batch_info["accumulated_cost_usd"] == pytest.approx(1.20)
        assert batch_info["cancelled_due_to_budget"] == [body["job_ids"][2]]

        # Verificar estados finales en SQLite
        assert get_job(body["job_ids"][0], db_path=paths["db"])["status"] == "completed"
        assert get_job(body["job_ids"][1], db_path=paths["db"])["status"] == "completed"
        job3 = get_job(body["job_ids"][2], db_path=paths["db"])
        assert job3["status"] == "cancelled"
        assert "presupuesto" in (job3["error_message"] or "").lower()


def test_batch_run_supports_n_channels_round_robin_and_omits_zero_count(tmp_path: Path) -> None:
    client, paths, worker = _setup_admin_env(tmp_path)
    # Clonar 4 canales a partir de demo_en -> 5 canales disponibles
    base_yaml = (paths["channels"] / "demo_en.yaml").read_text(encoding="utf-8")
    for slug in ("canal_uno", "canal_dos", "canal_tres", "canal_cuatro"):
        text = base_yaml.replace("channel_id: demo_en", f"channel_id: {slug}").replace(
            "name: Demo English Stories", f"name: {slug}"
        )
        (paths["channels"] / f"{slug}.yaml").write_text(text, encoding="utf-8")

    worker.pause_queue()

    with client:
        # 1. Todos con count=0 debe devolver 422
        resp_empty = client.post(
            "/api/batches/run",
            json={
                "items": [
                    {"base_channel": "canal_uno", "count": 0, "test_mode": True},
                    {"base_channel": "canal_dos", "count": 0, "test_mode": True},
                ],
                "round_robin": True,
            },
        )
        assert resp_empty.status_code == 422

        # 2. 4 canales con 1 canal en count=0 y Round-Robin activo
        resp = client.post(
            "/api/batches/run",
            json={
                "items": [
                    {"base_channel": "canal_uno", "count": 2, "test_mode": True},
                    {"base_channel": "canal_dos", "count": 0, "test_mode": True},
                    {"base_channel": "canal_tres", "count": 2, "test_mode": True},
                    {"base_channel": "canal_cuatro", "count": 1, "test_mode": True},
                ],
                "round_robin": True,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["round_robin"] is True
        assert len(body["job_ids"]) == 5

        channels_in_order = [
            load_json_model(JobRunConfig, paths["runs"] / jid / "00_job_config.json").base_channel
            for jid in body["job_ids"]
        ]
        assert "canal_dos" not in channels_in_order
        assert channels_in_order == [
            "canal_uno",
            "canal_tres",
            "canal_cuatro",
            "canal_uno",
            "canal_tres",
        ]

