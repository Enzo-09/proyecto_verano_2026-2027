"""Tests de integración para Fase A — Cimientos del Studio Backend.

Cubre:
1. Contrato `00_job_config.json` (`JobRunConfig`), `load_effective_channel_config`,
   inyección de `custom_topic`/`custom_tone` y `pinned_reddit_post` en etapa 01,
   y flags CLI `--pause-after-script` / `--stop-after` / `--from-stage`.
2. `GET /api/catalog` (canales, plantillas, música, loops, prompts, voces y modos visuales).
3. Bloqueo de path traversal y servido seguro en `/api/assets/music/...` y `/api/assets/loops/...`.
4. `StudioWorker`: ejecución estrictamente secuencial de 2 jobs mockeados, pausa/reanudación,
   cancelación limpia de subproceso activo y streaming SSE en `GET /api/jobs/{id}/events`.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from src.cli import app as cli_app
from src.db import create_job, get_job, init_db, is_source_processed
from src.models import (
    BlockWriterOutput,
    BlueprintBlock,
    ChannelConfig,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    JobRunConfig,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAReport,
    SourceDocument,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.utils import JOB_CONFIG_FILENAME, load_channel_config, load_effective_channel_config
from src.web.api import create_app
from src.web.worker import WORKER_LOG_FILENAME, StudioWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
stage_script = importlib.import_module("src.stages.01_script")


class FakeLLM(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "prompt": prompt,
                "json_schema": json_schema,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        assert self._responses, "FakeLLM recibió más llamadas de las esperadas."
        return self._responses.pop(0)


def _sample_script(job_id: str, channel_id: str, title: str = "Echoes in the Observatory") -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id=channel_id,
        title=title,
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Opening",
                narration_text="The observatory dome groaned as the storm rolled over the ridge.",
                visual_prompt="Snowy mountain observatory dome under storm clouds at night, cinematic lighting",
                mood="mysterious",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=2,
                narration_text="Inside, the telescope pointed straight down at the floor.",
                visual_prompt="Dark brass telescope inside a wooden dome lit by a single amber lamp",
                mood="tense",
                pause_after_ms=700,
            ),
        ],
    )


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


# ---------------------------------------------------------------------------
# 1. Contrato `00_job_config.json` y etapa 01 + CLI pause/resume
# ---------------------------------------------------------------------------


def test_job_run_config_validation_and_effective_loader(tmp_path: Path) -> None:
    base_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    overridden_cfg = base_cfg.model_copy(
        update={
            "tts": base_cfg.tts.model_copy(update={"voice": "af_heart", "speed": 1.15}),
        }
    )

    job_dir = tmp_path / "runs" / "20261218_101"
    # Sin 00_job_config.json -> carga el canal base
    fallback_cfg, fallback_run = load_effective_channel_config(
        job_dir,
        "demo_en",
        channels_dir=REPO_ROOT / "channels",
    )
    assert fallback_run is None
    assert fallback_cfg.tts.voice == base_cfg.tts.voice

    # Con 00_job_config.json -> usa resolved_channel_config
    job_run = JobRunConfig(
        job_id="20261218_101",
        base_channel="demo_en",
        resolved_channel_config=overridden_cfg,
        overrides={"tts.voice": "af_heart", "tts.speed": 1.15},
        source_mode="original",
        custom_topic="An abandoned observatory receiving Morse code from underground",
        custom_tone="slow-burn dread",
        target_duration_minutes=12.0,
        target_words=1800,
        test_mode=True,
        pause_after_script=True,
    )
    saved = save_json_model(job_run, job_dir / JOB_CONFIG_FILENAME)
    assert saved.is_file()

    loaded_cfg, loaded_run = load_effective_channel_config(
        job_dir,
        "demo_en",
        channels_dir=REPO_ROOT / "channels",
    )
    assert loaded_run is not None
    assert loaded_run.job_id == "20261218_101"
    assert loaded_cfg.tts.voice == "af_heart"
    assert loaded_cfg.tts.speed == 1.15

    # Rechaza campos extra (StrictModel) y fechas inválidas
    with pytest.raises(ValidationError):
        JobRunConfig(
            job_id="20261218_102",
            base_channel="demo_en",
            resolved_channel_config=base_cfg,
            created_at="not-a-date",
        )


def test_stage_01_injects_custom_topic_and_tone_from_job_config(tmp_path: Path) -> None:
    base_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "studio.db"
    job_id = "20261218_201"

    job_run = JobRunConfig(
        job_id=job_id,
        base_channel="demo_en",
        resolved_channel_config=base_cfg,
        overrides={"custom_topic": True},
        source_mode="original",
        custom_topic="A subway train that stops at a station built in 1924",
        custom_tone="melancholic noir suspense",
        test_mode=True,
    )
    save_json_model(job_run, runs_dir / job_id / JOB_CONFIG_FILENAME)

    card = HistoricalCard(
        exact_period="1924",
        thumbnail_date_label="1924",
        specific_location="Manhattan subway tunnel, New York",
        verifiable_facts=["The platform opened in 1904 and was sealed in 1924."],
        period_material_vocabulary=["brass gas lamps", "ceramic subway tiles", "wooden benches"],
        anachronisms_to_avoid=["LED screen", "smartphone"],
    )
    blueprint = ScriptBlueprint(
        working_topic="Platform 1924",
        era_and_setting="Subway tunnel beneath Manhattan, 1924",
        core_angle="A late commuter steps onto a forgotten platform from 1924.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(
                    name="Clara",
                    type="person",
                    verified_role_or_detail="Night archivist riding the express line",
                )
            ],
            key_dates=[FactSheetDate(date="1924", event="Station sealed from service")],
            confirmed_facts=["The tiled platform was closed during line expansion."],
            disputed_or_unknown=["Why the brass lanterns still burn after midnight."],
        ),
        visual_anchors=["Gaslit 1924 tiled subway platform with wooden benches"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Forgotten Stop",
                target_words=100,
                purpose="hook_paradox",
                beats=["Lights flicker", "Doors open to gaslight"],
                do_not_reveal_yet=[],
            )
        ],
    )
    block_out = BlockWriterOutput(
        narration_text=(
            "Clara stepped off the subway train onto the quiet station platform built in 1924. "
            + " ".join(["word"] * 80)
            + "."
        ),
        updated_rolling_summary="Clara steps onto the quiet 1924 platform.",
        updated_active_props_and_setting="Tiled platform, midnight, brass gas lamps, Clara.",
        new_facts_or_names_introduced=["Clara", "1924"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
    fake_llm = FakeLLM(
        [
            LLMResponse(content=card, input_tokens=25, output_tokens=25, model="mock", estimated_cost_usd=0.0005),
            LLMResponse(content=blueprint, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=block_out, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=qa_pass, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.001),
        ]
    )

    result = stage_script.run_script_stage(
        base_cfg,
        job_id=job_id,
        test_mode=False,  # debe heredar test_mode=True desde 00_job_config.json
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert result.skipped is False
    assert len(fake_llm.calls) == 5
    outline_system = str(fake_llm.calls[1]["system"])
    block_prompt = str(fake_llm.calls[2]["prompt"])
    assert "A subway train that stops at a station built in 1924" in outline_system
    assert "melancholic noir suspense" in outline_system
    assert "melancholic noir suspense" in block_prompt


def test_stage_01_uses_pinned_reddit_post_and_marks_processed(tmp_path: Path) -> None:
    base_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "studio.db"
    job_id = "20261218_202"

    pinned_post = {
        "id": "xyz987",
        "subreddit": "nosleep",
        "title": "The Night Watch at Pier 9",
        "selftext": "Every night at midnight, the foghorn answered back from dry land. " * 20,
        "score": 4321,
        "url": "https://www.reddit.com/r/nosleep/comments/xyz987/night_watch/",
        "word_count": 240,
    }
    job_run = JobRunConfig(
        job_id=job_id,
        base_channel="demo_en",
        resolved_channel_config=base_cfg,
        source_mode="reddit",
        pinned_reddit_post_id="xyz987",
        pinned_reddit_post=pinned_post,
        test_mode=True,
    )
    save_json_model(job_run, runs_dir / job_id / JOB_CONFIG_FILENAME)

    def _forbid_feed_fetch(*_args: object, **_kwargs: object) -> SourceDocument:
        raise AssertionError("No debería consultar el feed de Reddit cuando hay `pinned_reddit_post`.")

    script_doc = _sample_script(job_id, "demo_en", title="The Night Watch at Pier 9")
    fake_llm = FakeLLM(
        [
            LLMResponse(content=" ".join(["polished"] * 100), input_tokens=40, output_tokens=40, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=script_doc, input_tokens=40, output_tokens=40, model="mock", estimated_cost_usd=0.001),
        ]
    )

    result = stage_script.run_script_stage(
        base_cfg,
        job_id=job_id,
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
        reddit_fetcher=_forbid_feed_fetch,
    )

    assert result.skipped is False
    saved_source = load_json_model(SourceDocument, result.source_path)
    assert saved_source.source_type == "reddit"
    assert saved_source.source_id == "t3_xyz987"
    assert saved_source.subreddit == "nosleep"
    assert saved_source.title == "The Night Watch at Pier 9"
    assert is_source_processed("reddit", "t3_xyz987", "demo_en", db_path=db_path)


def test_cli_run_pause_after_script_and_from_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "channels").mkdir()
    (tmp_path / "channels" / "demo_en.yaml").write_text(
        (REPO_ROOT / "channels" / "demo_en.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    db_path = tmp_path / "yt_story_lab.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    init_db(db_path)

    job_id = "20261218_301"
    called: list[str] = []

    class _FakeScriptMod:
        @staticmethod
        def run_script_stage(channel_cfg: ChannelConfig, **kwargs: object) -> object:
            called.append("script")
            create_job(job_id, channel_cfg.channel_id, status="completed", current_stage="01_script", db_path=db_path)
            return type("Res", (), {"job_id": job_id, "script_path": Path(f"runs/{job_id}/02_script.json")})()

    class _FakeAudioMod:
        @staticmethod
        def run_audio_stage(*_args: object, **_kwargs: object) -> object:
            called.append("audio")
            return object()

    class _FakeVideoMod:
        @staticmethod
        def run_video_stage(*_args: object, **_kwargs: object) -> object:
            called.append("video")
            return object()

    class _FakePackageMod:
        @staticmethod
        def run_package_stage(*_args: object, **_kwargs: object) -> object:
            called.append("package")
            return type(
                "Pkg",
                (),
                {
                    "metadata_path": Path(f"runs/{job_id}/06_metadata.json"),
                    "thumbnail_path": Path(f"runs/{job_id}/06_thumbnail.png"),
                },
            )()

    fake_modules = {
        "src.stages.01_script": _FakeScriptMod,
        "src.stages.02_audio": _FakeAudioMod,
        "src.stages.03_video": _FakeVideoMod,
        "src.stages.04_package": _FakePackageMod,
    }
    real_import = importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> object:
        if name in fake_modules:
            return fake_modules[name]
        return real_import(name, package)

    runner = CliRunner()
    with patch("src.cli.importlib.import_module", side_effect=_patched_import):
        res_pause = runner.invoke(
            cli_app,
            ["run", "--channel", "demo_en", "--job-id", job_id, "--stop-after", "script"],
        )
        assert res_pause.exit_code == 0, res_pause.output
        assert called == ["script"]
        row = get_job(job_id, db_path=db_path)
        assert row is not None
        assert row["status"] == "paused_after_script"

        # Retomar desde `video` sin re-ejecutar script ni audio
        called.clear()
        res_resume = runner.invoke(
            cli_app,
            ["run", "--channel", "demo_en", "--job-id", job_id, "--from-stage", "video"],
        )
        assert res_resume.exit_code == 0, res_resume.output
        assert called == ["video", "package"]


# ---------------------------------------------------------------------------
# 2. Catálogo dinámico (`GET /api/catalog`)
# ---------------------------------------------------------------------------


def test_api_catalog_scans_disk_dynamically(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        channels_dir=REPO_ROOT / "channels",
        assets_dir=REPO_ROOT / "assets",
        templates_dir=REPO_ROOT / "templates",
        prompts_dir=REPO_ROOT / "prompts",
        db_path=tmp_path / "studio.db",
        web_dist_dir=tmp_path / "no_dist",
    )

    with TestClient(app) as client:
        resp = client.get("/api/catalog")
        assert resp.status_code == 200
        data = resp.json()

    channel_slugs = {c["slug"] for c in data["channels"]}
    assert "demo_en" in channel_slugs
    assert "misterio_es" in channel_slugs
    demo_entry = next(c for c in data["channels"] if c["slug"] == "demo_en")
    assert demo_entry["config"]["tts"]["provider"] == "kokoro"

    template_ids = {t["id"] for t in data["thumbnail_templates"]}
    assert {"horror_high_contrast", "mystery_editorial", "scifi_cinematic"}.issubset(template_ids)

    music_names = {m["filename"] for m in data["music"]}
    assert "demo_ambient.wav" in music_names
    ambient = next(m for m in data["music"] if m["filename"] == "demo_ambient.wav")
    assert ambient["url"] == "/api/assets/music/demo_ambient.wav"
    assert ambient["size_bytes"] > 0

    loop_names = {item["filename"] for item in data["loops"]}
    assert "synthetic_dark_loop.mp4" in loop_names
    loop_item = next(item for item in data["loops"] if item["filename"] == "synthetic_dark_loop.mp4")
    assert loop_item["url"] == "/api/assets/loops/synthetic_dark_loop.mp4"
    assert loop_item["media_type"] == "video/mp4"

    prompt_names = {p["name"] for p in data["prompts"]}
    assert "original_outline.md" in prompt_names
    assert "packaging_metadata.md" in prompt_names

    assert "kokoro" in data["tts_providers"]
    assert "edge" in data["tts_providers"]
    assert len(data["tts_providers"]["kokoro"]["voices"]["en"]) > 0
    assert len(data["tts_providers"]["edge"]["voices"]["es"]) > 0

    assert data["visual_modes"] == ["scenes", "atmosphere"]


# ---------------------------------------------------------------------------
# 3. Bloqueo de path traversal y servido de assets
# ---------------------------------------------------------------------------


def test_assets_endpoint_serves_valid_and_blocks_path_traversal(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    (assets_dir / "music").mkdir(parents=True)
    (assets_dir / "loops").mkdir(parents=True)
    (assets_dir / "music" / "track.wav").write_bytes(b"RIFFdemo")
    (assets_dir / "loops" / "bg.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (tmp_path / ".env").write_text("SECRET_KEY=top_secret\n", encoding="utf-8")

    app = create_app(
        runs_dir=tmp_path / "runs",
        channels_dir=REPO_ROOT / "channels",
        assets_dir=assets_dir,
        templates_dir=REPO_ROOT / "templates",
        prompts_dir=REPO_ROOT / "prompts",
        db_path=tmp_path / "studio.db",
        web_dist_dir=tmp_path / "no_dist",
    )

    with TestClient(app) as client:
        # Assets válidos
        ok_music = client.get("/api/assets/music/track.wav")
        assert ok_music.status_code == 200
        assert ok_music.content == b"RIFFdemo"

        ok_loop = client.get("/api/assets/loops/bg.mp4")
        assert ok_loop.status_code == 200
        assert ok_loop.content.startswith(b"\x00\x00\x00\x18ftyp")

        # Intentos de path traversal (URL-encoded y directos)
        for bad_url in (
            "/api/assets/music/%2e%2e/%2e%2e/.env",
            "/api/assets/music/..%2F..%2F.env",
            "/api/assets/loops/%2e%2e/%2e%2e/.env",
            "/api/assets/music/../.env",
        ):
            resp = client.get(bad_url)
            assert resp.status_code in {400, 403, 404}, f"Esperado bloqueo en {bad_url}, recibido {resp.status_code}"
            assert "top_secret" not in resp.text

        # Archivo inexistente dentro del directorio permitido -> 404
        missing = client.get("/api/assets/music/does_not_exist.wav")
        assert missing.status_code == 404


# ---------------------------------------------------------------------------
# 4. StudioWorker: concurrencia = 1, cancelación limpia y SSE
# ---------------------------------------------------------------------------


def test_studio_worker_strictly_sequential_execution(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "studio.db"
    timeline_file = tmp_path / "timeline.jsonl"

    mock_script = tmp_path / "mock_job.py"
    mock_script.write_text(
        (
            "import json, sys, time\n"
            "job_id, out_path, sleep_sec = sys.argv[1], sys.argv[2], float(sys.argv[3])\n"
            "print(f'1/4 Etapa script ({job_id})', flush=True)\n"
            "with open(out_path, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'job_id': job_id, 'event': 'start', 't': time.monotonic()}) + '\\n')\n"
            "time.sleep(sleep_sec)\n"
            "print(f'4/4 Etapa package ({job_id})', flush=True)\n"
            "with open(out_path, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'job_id': job_id, 'event': 'end', 't': time.monotonic()}) + '\\n')\n"
            "print(f'Pipeline completado: job={job_id}', flush=True)\n"
        ),
        encoding="utf-8",
    )

    async def _run() -> None:
        worker = StudioWorker(runs_dir=runs_dir, db_path=db_path)
        await worker.start()
        try:
            await worker.enqueue(
                job_id="seq_job_1",
                channel_id="demo_en",
                command=[sys.executable, str(mock_script), "seq_job_1", str(timeline_file), "0.35"],
            )
            await worker.enqueue(
                job_id="seq_job_2",
                channel_id="demo_en",
                command=[sys.executable, str(mock_script), "seq_job_2", str(timeline_file), "0.2"],
            )

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                snap = worker.get_queue_snapshot()
                if snap["active_job"] is None and not snap["queued_jobs"]:
                    j1 = get_job("seq_job_1", db_path=db_path)
                    j2 = get_job("seq_job_2", db_path=db_path)
                    if j1 and j2 and j1["status"] == "completed" and j2["status"] == "completed":
                        break
                await asyncio.sleep(0.05)

            j1 = get_job("seq_job_1", db_path=db_path)
            j2 = get_job("seq_job_2", db_path=db_path)
            assert j1 is not None and j1["status"] == "completed"
            assert j2 is not None and j2["status"] == "completed"
            assert (runs_dir / "seq_job_1" / WORKER_LOG_FILENAME).is_file()
            assert (runs_dir / "seq_job_2" / WORKER_LOG_FILENAME).is_file()
        finally:
            await worker.stop()

    asyncio.run(_run())

    events = [json.loads(line) for line in timeline_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["start", "end", "start", "end"]
    assert [e["job_id"] for e in events] == ["seq_job_1", "seq_job_1", "seq_job_2", "seq_job_2"]
    assert events[2]["t"] >= events[1]["t"]


def test_studio_worker_cancel_active_subprocess_and_queue_pause(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "studio.db"
    pid_file = tmp_path / "active.pid"

    long_script = tmp_path / "long_job.py"
    long_script.write_text(
        (
            "import os, sys, time\n"
            "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
            "    f.write(str(os.getpid()))\n"
            "print('2/4 Etapa audio (running)', flush=True)\n"
            "time.sleep(30)\n"
        ),
        encoding="utf-8",
    )

    async def _run() -> None:
        worker = StudioWorker(runs_dir=runs_dir, db_path=db_path, grace_kill_timeout_sec=0.5)
        await worker.start()
        try:
            await worker.enqueue(
                job_id="cancel_running_1",
                channel_id="demo_en",
                command=[sys.executable, str(long_script), str(pid_file)],
            )

            deadline = time.monotonic() + 5.0
            while not pid_file.is_file() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert pid_file.is_file(), "El subproceso mock nunca arrancó."
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())

            # Pausar cola no debe matar el job activo
            snap_paused = worker.pause_queue()
            assert snap_paused["queue_paused"] is True
            assert snap_paused["active_job"] is not None

            # Encolar un segundo job mientras está pausada y cancelarlo en cola
            await worker.enqueue(
                job_id="cancel_queued_2",
                channel_id="demo_en",
                command=[sys.executable, "-c", "print('never')"],
            )
            cancel_q = await worker.cancel_job("cancel_queued_2")
            assert cancel_q == {"job_id": "cancel_queued_2", "cancelled": True, "was_state": "queued"}
            q_row = get_job("cancel_queued_2", db_path=db_path)
            assert q_row is not None and q_row["status"] == "cancelled"

            # Cancelar el job activo
            cancel_r = await worker.cancel_job("cancel_running_1")
            assert cancel_r == {"job_id": "cancel_running_1", "cancelled": True, "was_state": "running"}

            deadline = time.monotonic() + 5.0
            while worker.get_queue_snapshot()["active_job"] is not None and time.monotonic() < deadline:
                await asyncio.sleep(0.05)

            r_row = get_job("cancel_running_1", db_path=db_path)
            assert r_row is not None and r_row["status"] == "cancelled"

            # Verificar que el proceso ya no existe
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)

            snap_resumed = worker.resume_queue()
            assert snap_resumed["queue_paused"] is False
        finally:
            await worker.stop()

    asyncio.run(_run())


def test_api_queue_and_sse_events_streaming(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "studio.db"

    sse_script = tmp_path / "sse_job.py"
    sse_script.write_text(
        (
            "import time\n"
            "print('1/4 Etapa script (sse_test)', flush=True)\n"
            "time.sleep(0.15)\n"
            "print('2/4 Etapa audio (sse_test)', flush=True)\n"
            "time.sleep(0.15)\n"
            "print('Pipeline completado: job=sse_job_1', flush=True)\n"
        ),
        encoding="utf-8",
    )

    worker = StudioWorker(runs_dir=runs_dir, db_path=db_path, heartbeat_interval_sec=1.0)
    app = create_app(
        runs_dir=runs_dir,
        channels_dir=REPO_ROOT / "channels",
        assets_dir=REPO_ROOT / "assets",
        templates_dir=REPO_ROOT / "templates",
        prompts_dir=REPO_ROOT / "prompts",
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
        worker=worker,
    )

    async def _run_sse_test() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # Endpoints de cola pause/resume/status
                q_resp = await client.get("/api/queue")
                assert q_resp.status_code == 200
                q_data = q_resp.json()
                assert {
                    "worker_status",
                    "queue_paused",
                    "active_job",
                    "active_jobs",
                    "lanes",
                    "queued_jobs",
                    "recent_jobs",
                }.issubset(q_data.keys())
                assert [lane["lane_id"] for lane in q_data["lanes"]] == ["gpu", "audio", "render", "package"]

                p_resp = await client.post("/api/queue/pause")
                assert p_resp.status_code == 200 and p_resp.json()["queue_paused"] is True
                r_resp = await client.post("/api/queue/resume")
                assert r_resp.status_code == 200 and r_resp.json()["queue_paused"] is False

                # Encolamos un job y escuchamos SSE en vivo
                await worker.enqueue(
                    job_id="sse_job_1",
                    channel_id="demo_en",
                    command=[sys.executable, str(sse_script)],
                )

                chunks: list[str] = []
                async with client.stream("GET", "/api/jobs/sse_job_1/events") as stream:
                    assert stream.status_code == 200
                    assert "text/event-stream" in stream.headers.get("content-type", "")
                    async for text in stream.aiter_text():
                        chunks.append(text)
                        if "event: done" in "".join(chunks):
                            break

                frames = _parse_sse_frames("".join(chunks))
                event_types = [name for name, _ in frames]
                assert "status" in event_types
                assert "log" in event_types
                assert "stage" in event_types
                assert "done" in event_types

                log_lines = [payload.get("line", "") for name, payload in frames if name == "log"]
                assert any("Etapa script" in str(line) for line in log_lines)
                assert any("Etapa audio" in str(line) for line in log_lines)

                # Al reconectar sobre un job ya finalizado, debe reproducir el historial y cerrar con `done`
                replay_resp = await client.get("/api/jobs/sse_job_1/events")
                assert replay_resp.status_code == 200
                replay_frames = _parse_sse_frames(replay_resp.text)
                replay_types = [name for name, _ in replay_frames]
                assert replay_types[0] == "status"
                assert "log" in replay_types
                assert replay_types[-1] == "done"

    asyncio.run(_run_sse_test())
