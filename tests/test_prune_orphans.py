"""Tests para limpieza de jobs huérfanos (`POST /api/jobs/prune-orphans`) y resiliencia ante carpetas borradas."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.db import (
    create_job,
    enqueue_job_queue_item,
    get_job,
    get_video_metrics,
    init_db,
    list_job_queue_items,
    list_jobs,
    upsert_video_metrics,
)
from src.web.api import create_app


def _make_app(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test.db"
    init_db(db_path)
    app = create_app(
        runs_dir=runs_dir,
        channels_dir=Path("channels"),
        assets_dir=Path("assets"),
        templates_dir=Path("templates"),
        prompts_dir=Path("prompts"),
        queues_dir=Path("queues"),
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
    )
    return app, runs_dir, db_path


def test_prune_orphans_removes_missing_and_empty_dirs_and_keeps_valid_jobs(tmp_path: Path) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    # 1. Job huérfano sin carpeta en runs/
    create_job("20261229_missing", "demo_en", status="completed", db_path=db_path)
    enqueue_job_queue_item("20261229_missing", "demo_en", status="completed", db_path=db_path)

    # 2. Job huérfano cuya carpeta existe pero está vacía (sin config ni salidas)
    create_job("20261229_empty", "demo_en", status="failed", db_path=db_path)
    (runs_dir / "20261229_empty").mkdir(parents=True, exist_ok=True)

    # 3. Job huérfano con status='running' obsoleto en SQLite pero NO activo en el worker
    create_job("20261229_stale_running", "demo_en", status="running", db_path=db_path)

    # 4. Job válido con archivo de configuración 00_job_config.json
    create_job("20261229_valid", "demo_en", status="completed", db_path=db_path)
    valid_dir = runs_dir / "20261229_valid"
    valid_dir.mkdir(parents=True, exist_ok=True)
    (valid_dir / "00_job_config.json").write_text("{}", encoding="utf-8")

    with TestClient(app) as client:
        # GET /api/jobs no debe romperse aunque falten carpetas
        resp_list = client.get("/api/jobs")
        assert resp_list.status_code == 200
        assert len(resp_list.json()["jobs"]) == 4

        # Ejecutar limpieza de huérfanos
        resp = client.post("/api/jobs/prune-orphans")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["pruned_count"] == 3
        assert set(payload["pruned_job_ids"]) == {
            "20261229_missing",
            "20261229_empty",
            "20261229_stale_running",
        }
        assert payload["skipped_running_count"] == 0

        # Verificar que solo queda el job válido en SQLite y job_queue quedó limpio
        remaining_jobs = list_jobs(db_path=db_path)
        assert [j["job_id"] for j in remaining_jobs] == ["20261229_valid"]
        assert list_job_queue_items(db_path=db_path) == []

        # Segunda ejecución es idempotente: 0 huérfanos
        resp_again = client.post("/api/jobs/prune-orphans")
        assert resp_again.status_code == 200
        assert resp_again.json()["pruned_count"] == 0


def test_prune_orphans_skips_actively_running_worker_jobs(tmp_path: Path) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    create_job("20261229_active", "demo_en", status="running", db_path=db_path)
    create_job("20261229_ghost", "demo_en", status="completed", db_path=db_path)

    with TestClient(app) as client:
        # Simular job actualmente en ejecución dentro del worker
        app.state.worker._active_jobs_by_id["20261229_active"] = {
            "job_id": "20261229_active",
            "status": "running",
            "stage": "script",
        }
        try:
            resp = client.post("/api/jobs/prune-orphans")
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["pruned_count"] == 1
            assert payload["pruned_job_ids"] == ["20261229_ghost"]
            assert payload["skipped_running_count"] == 1

            remaining_jobs = list_jobs(db_path=db_path)
            assert [j["job_id"] for j in remaining_jobs] == ["20261229_active"]
        finally:
            app.state.worker._active_jobs_by_id.pop("20261229_active", None)


def test_missing_run_folder_does_not_break_jobs_list_or_detail(tmp_path: Path) -> None:
    app, _runs_dir, db_path = _make_app(tmp_path)

    create_job("20261229_ghost_detail", "demo_en", status="completed", db_path=db_path)

    with TestClient(app) as client:
        list_resp = client.get("/api/jobs")
        assert list_resp.status_code == 200
        jobs = list_resp.json()["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == "20261229_ghost_detail"
        assert jobs[0]["thumbnail_url"] is None
        assert jobs[0]["title"] is None

        detail_resp = client.get("/api/jobs/20261229_ghost_detail")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["job"]["job_id"] == "20261229_ghost_detail"
        assert detail["script"] is None
        assert detail["metadata"] is None


def test_delete_single_job_removes_db_metrics_and_disk_folder(tmp_path: Path) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    job_id = "20261229_del_one"
    create_job(job_id, "demo_en", status="completed", db_path=db_path)
    enqueue_job_queue_item(job_id, "demo_en", status="completed", db_path=db_path)
    upsert_video_metrics("yt_vid_123", job_id, views=42, db_path=db_path)

    job_dir = runs_dir / job_id
    (job_dir / "logs").mkdir(parents=True, exist_ok=True)
    (job_dir / "00_job_config.json").write_text("{}", encoding="utf-8")
    (job_dir / "logs" / "script.log").write_text("ok\n", encoding="utf-8")

    with TestClient(app) as client:
        resp = client.delete(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload == {"deleted": True, "job_id": job_id, "removed_dir": True}

        assert not job_dir.exists()
        assert get_job(job_id, db_path=db_path) is None
        assert list_job_queue_items(db_path=db_path) == []
        assert get_video_metrics("yt_vid_123", db_path=db_path) is None

        # Volver a borrar devuelve 404
        resp_404 = client.delete(f"/api/jobs/{job_id}")
        assert resp_404.status_code == 404


def test_delete_single_job_blocks_running_and_path_traversal(tmp_path: Path) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    create_job("20261229_running_db", "demo_en", status="running", db_path=db_path)
    (runs_dir / "20261229_running_db").mkdir(parents=True, exist_ok=True)

    create_job("20261229_worker_active", "demo_en", status="queued", db_path=db_path)
    (runs_dir / "20261229_worker_active").mkdir(parents=True, exist_ok=True)

    # Archivo fuera de runs/ que jamás debe borrarse
    outside_dir = tmp_path / "sensitive"
    outside_dir.mkdir(parents=True, exist_ok=True)
    (outside_dir / "keep.txt").write_text("safe", encoding="utf-8")

    # Symlink dentro de runs/ apuntando afuera
    symlink_dir = runs_dir / "20261229_symlink"
    symlink_dir.symlink_to(outside_dir, target_is_directory=True)
    create_job("20261229_symlink", "demo_en", status="completed", db_path=db_path)

    with TestClient(app) as client:
        # Running en SQLite -> 409
        resp_running = client.delete("/api/jobs/20261229_running_db")
        assert resp_running.status_code == 409
        assert (runs_dir / "20261229_running_db").is_dir()

        # Activo en StudioWorker -> 409
        app.state.worker._active_jobs_by_id["20261229_worker_active"] = {
            "job_id": "20261229_worker_active",
            "status": "running",
            "stage": "audio",
        }
        try:
            resp_active = client.delete("/api/jobs/20261229_worker_active")
            assert resp_active.status_code == 409
            assert (runs_dir / "20261229_worker_active").is_dir()
        finally:
            app.state.worker._active_jobs_by_id.pop("20261229_worker_active", None)

        # Path traversal directo en job_id -> 400
        resp_trav = client.delete("/api/jobs/..sensitive")
        assert resp_trav.status_code == 400
        assert (outside_dir / "keep.txt").is_file()

        # Symlink escape -> 403 y destino intacto
        resp_sym = client.delete("/api/jobs/20261229_symlink")
        assert resp_sym.status_code == 403
        assert (outside_dir / "keep.txt").is_file()


def test_bulk_delete_jobs_deletes_valid_skips_running_and_rejects_traversal(tmp_path: Path) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    for jid, status in [
        ("20261229_b1", "completed"),
        ("20261229_b2", "failed"),
        ("20261229_b_run", "running"),
    ]:
        create_job(jid, "demo_en", status=status, db_path=db_path)
        d = runs_dir / jid
        d.mkdir(parents=True, exist_ok=True)
        (d / "00_job_config.json").write_text("{}", encoding="utf-8")

    with TestClient(app) as client:
        # Path traversal en cualquier ítem aborta todo el lote sin borrar nada
        resp_bad = client.post(
            "/api/jobs/bulk-delete",
            json={"job_ids": ["20261229_b1", "../outside"]},
        )
        assert resp_bad.status_code == 400
        assert (runs_dir / "20261229_b1").is_dir()

        # Lote mixto: borra b1 y b2, omite b_run (running) y reporta missing
        resp = client.post(
            "/api/jobs/bulk-delete",
            json={"job_ids": ["20261229_b1", "20261229_b2", "20261229_b_run", "20261229_nope"]},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["deleted_count"] == 2
        assert payload["deleted_job_ids"] == ["20261229_b1", "20261229_b2"]
        assert payload["skipped_running"] == ["20261229_b_run"]
        assert payload["not_found"] == ["20261229_nope"]
        assert not (runs_dir / "20261229_b1").exists()
        assert not (runs_dir / "20261229_b2").exists()
        assert (runs_dir / "20261229_b_run").is_dir()
        assert [j["job_id"] for j in list_jobs(db_path=db_path)] == ["20261229_b_run"]

        # Si solo se pide borrar jobs en ejecución -> 409 Conflict
        resp_409 = client.post(
            "/api/jobs/bulk-delete",
            json={"job_ids": ["20261229_b_run"]},
        )
        assert resp_409.status_code == 409


def _populate_job_files(job_dir: Path) -> None:
    """Crea archivos conservados y archivos pesados intermedios dentro de un job."""
    (job_dir / "tmp_clips").mkdir(parents=True, exist_ok=True)
    (job_dir / "clips").mkdir(parents=True, exist_ok=True)
    (job_dir / "thumb_variants").mkdir(parents=True, exist_ok=True)

    # Intermedios pesados
    (job_dir / "tmp_clips" / "video_base.mp4").write_bytes(b"V" * 4096)
    (job_dir / "clips" / "scene_0001.wav").write_bytes(b"C" * 1024)
    (job_dir / "03_voice_clean.wav").write_bytes(b"A" * 2048)
    (job_dir / "03_master.wav").write_bytes(b"M" * 3072)
    (job_dir / "05_final_preview_2m.mp4").write_bytes(b"P" * 512)

    # Video final + archivos que siempre se conservan
    (job_dir / "05_final.mp4").write_bytes(b"F" * 8192)
    (job_dir / "00_job_config.json").write_text('{"job_id":"x"}', encoding="utf-8")
    (job_dir / "02_script.json").write_text('{"scenes":[]}', encoding="utf-8")
    (job_dir / "06_metadata.json").write_text('{"title_options":[]}', encoding="utf-8")
    (job_dir / "06_thumbnail.png").write_bytes(b"PNG" * 100)
    (job_dir / "thumb_variants" / "variant_1.png").write_bytes(b"PNG" * 50)


def test_clean_single_job_intermediates_preserves_essential_and_optional_final_mp4(
    tmp_path: Path,
) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    job_id = "20261229_clean_1"
    create_job(job_id, "demo_en", status="completed", db_path=db_path)
    job_dir = runs_dir / job_id
    _populate_job_files(job_dir)

    with TestClient(app) as client:
        # GET /api/jobs expone disk_usage_bytes, cleanable_bytes y total_runs_bytes
        overview = client.get("/api/jobs").json()
        assert overview["total_runs_bytes"] >= 4096 + 1024 + 2048 + 3072 + 512 + 8192
        assert overview["total_cleanable_bytes"] == 4096 + 1024 + 2048 + 3072 + 512
        item = overview["jobs"][0]
        assert item["disk_usage_bytes"] == overview["total_runs_bytes"]
        assert item["cleanable_bytes"] == 4096 + 1024 + 2048 + 3072 + 512

        # 1. Limpiar intermedios conservando 05_final.mp4
        resp = client.post(
            f"/api/jobs/{job_id}/clean-intermediates",
            json={"include_final_video": False},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["freed_bytes"] == 4096 + 1024 + 2048 + 3072 + 512
        assert payload["include_final_video"] is False
        assert not (job_dir / "tmp_clips").exists()
        assert not (job_dir / "clips").exists()
        assert not (job_dir / "03_voice_clean.wav").exists()
        assert not (job_dir / "03_master.wav").exists()
        assert not (job_dir / "05_final_preview_2m.mp4").exists()

        # Esenciales conservados
        assert (job_dir / "05_final.mp4").is_file()
        assert (job_dir / "00_job_config.json").is_file()
        assert (job_dir / "02_script.json").is_file()
        assert (job_dir / "06_metadata.json").is_file()
        assert (job_dir / "06_thumbnail.png").is_file()
        assert (job_dir / "thumb_variants" / "variant_1.png").is_file()

        # 2. Limpiar también 05_final.mp4 cuando include_final_video=True
        resp2 = client.post(
            f"/api/jobs/{job_id}/clean-intermediates",
            json={"include_final_video": True},
        )
        assert resp2.status_code == 200
        payload2 = resp2.json()
        assert payload2["freed_bytes"] == 8192
        assert not (job_dir / "05_final.mp4").exists()
        assert (job_dir / "00_job_config.json").is_file()
        assert (job_dir / "06_thumbnail.png").is_file()


def test_clean_all_intermediates_cleans_finished_and_skips_running(tmp_path: Path) -> None:
    app, runs_dir, db_path = _make_app(tmp_path)

    for jid, status in [
        ("20261229_done_a", "completed"),
        ("20261229_fail_b", "failed"),
        ("20261229_run_c", "running"),
    ]:
        create_job(jid, "demo_en", status=status, db_path=db_path)
        _populate_job_files(runs_dir / jid)

    with TestClient(app) as client:
        # Limpiar job corriendo individualmente -> 409
        resp_409 = client.post("/api/jobs/20261229_run_c/clean-intermediates")
        assert resp_409.status_code == 409

        # Limpieza global solo toca finalizados (completed + failed), omite running
        resp_all = client.post(
            "/api/jobs/clean-all-intermediates",
            json={"include_final_video": False},
        )
        assert resp_all.status_code == 200
        payload = resp_all.json()
        expected_per_job = 4096 + 1024 + 2048 + 3072 + 512
        assert payload["cleaned_jobs_count"] == 2
        assert payload["skipped_running_count"] == 1
        assert payload["freed_bytes"] == expected_per_job * 2
        assert not (runs_dir / "20261229_done_a" / "tmp_clips").exists()
        assert not (runs_dir / "20261229_fail_b" / "03_master.wav").exists()
        assert (runs_dir / "20261229_done_a" / "05_final.mp4").is_file()
        # Job en ejecución quedó intacto
        assert (runs_dir / "20261229_run_c" / "tmp_clips" / "video_base.mp4").is_file()
