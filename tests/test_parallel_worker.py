"""Tests de Fase 4 — Worker paralelo por carriles, SQLite WAL + job_queue, Round-Robin y guardrails de hardware."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from src.db import (
    _connect,
    create_job,
    enqueue_job_queue_item,
    get_job,
    get_job_queue_item,
    init_db,
    recover_interrupted_queue_items,
    update_job_stage,
)
from src.models import (
    AudioManifest,
    ChannelConfig,
    Scene,
    SceneTiming,
    ScriptDocument,
    save_json_model,
)
from src.providers.llm import (
    LLMProvider,
    LLMResponse,
    SAFE_PARALLEL_OLLAMA_MODEL,
    is_large_ollama_model,
)
from src.web.worker import (
    LANE_AUDIO,
    LANE_GPU,
    LANE_PACKAGE,
    LANE_RENDER,
    StudioWorker,
    detect_mixed_ollama_models,
    interleave_round_robin,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_mock_stage_script(path: Path) -> Path:
    path.write_text(
        (
            "import json, os, sys, time\n"
            "job_id, stage, timeline_path, sleep_sec = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])\n"
            "pid_file = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None\n"
            "if pid_file:\n"
            "    with open(pid_file, 'w', encoding='utf-8') as pf:\n"
            "        pf.write(str(os.getpid()))\n"
            "print(f'stage={stage} start job={job_id}', flush=True)\n"
            "with open(timeline_path, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({\n"
            "        'job_id': job_id,\n"
            "        'stage': stage,\n"
            "        'event': 'start',\n"
            "        't': time.monotonic(),\n"
            "        'whisper_device': os.getenv('WHISPER_DEVICE'),\n"
            "        'whisper_compute': os.getenv('WHISPER_COMPUTE_TYPE'),\n"
            "        'whisper_threads': os.getenv('WHISPER_CPU_THREADS'),\n"
            "        'video_encoder': os.getenv('VIDEO_ENCODER'),\n"
            "    }) + '\\n')\n"
            "time.sleep(sleep_sec)\n"
            "with open(timeline_path, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({\n"
            "        'job_id': job_id,\n"
            "        'stage': stage,\n"
            "        'event': 'end',\n"
            "        't': time.monotonic(),\n"
            "    }) + '\\n')\n"
            "print(f'stage={stage} done job={job_id}', flush=True)\n"
        ),
        encoding="utf-8",
    )
    return path


def _load_timeline(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return min(a_end, b_end) > max(a_start, b_start)


def test_sqlite_wal_busy_timeout_and_crash_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "parallel.db"
    runs_dir = tmp_path / "runs"
    timeline = tmp_path / "timeline.jsonl"
    mock_script = _write_mock_stage_script(tmp_path / "mock_stage.py")

    init_db(db_path)

    # 1. Verificar PRAGMA journal_mode=WAL y busy_timeout=5000
    with _connect(db_path) as conn:
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        busy_timeout = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
    assert journal_mode == "wal"
    assert busy_timeout == 5000

    # 2. Simular un job interrumpido que quedó en status="running" en `job_queue` y `jobs`
    create_job("crashed_job_1", "demo_en", status="running", current_stage="02_audio", db_path=db_path)
    enqueue_job_queue_item(
        "crashed_job_1",
        "demo_en",
        stage_next="audio",
        status="running",
        priority=0,
        db_path=db_path,
    )

    # Verificar función de recuperación directa
    recovered = recover_interrupted_queue_items(db_path=db_path)
    assert [r["job_id"] for r in recovered] == ["crashed_job_1"]
    assert recovered[0]["status"] == "queued"
    assert get_job("crashed_job_1", db_path=db_path)["status"] == "queued"

    # Volver a simular crash para probar recuperación automática dentro de `StudioWorker.start()`
    enqueue_job_queue_item(
        "crashed_job_1",
        "demo_en",
        stage_next="audio",
        status="running",
        priority=0,
        db_path=db_path,
    )
    update_job_stage("crashed_job_1", status="running", db_path=db_path)

    async def _run() -> None:
        worker = StudioWorker(runs_dir=runs_dir, channels_dir=REPO_ROOT / "channels", db_path=db_path)

        def _stage_cmd(stage: str, *, job_id: str, **_kwargs: Any) -> list[str]:
            return [sys.executable, str(mock_script), job_id, stage, str(timeline), "0.05"]

        worker.build_stage_command = _stage_cmd  # type: ignore[method-assign]
        await worker.start()
        try:
            assert worker.recovered_job_ids == ["crashed_job_1"]
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                row = get_job("crashed_job_1", db_path=db_path)
                if row and row["status"] == "completed":
                    break
                await asyncio.sleep(0.05)

            assert get_job("crashed_job_1", db_path=db_path)["status"] == "completed"
            q_item = get_job_queue_item("crashed_job_1", db_path=db_path)
            assert q_item is not None and q_item["status"] == "completed"
        finally:
            await worker.stop()

    asyncio.run(_run())

    # Debe haber retomado desde `audio` (sin volver a ejecutar `script`)
    events = _load_timeline(timeline)
    executed_stages = [e["stage"] for e in events if e["event"] == "start"]
    assert executed_stages == ["audio", "video", "package_metadata", "package_thumbnails"]


def test_lane_semaphores_gpu_exclusive_while_audio_and_render_parallel(tmp_path: Path) -> None:
    db_path = tmp_path / "lanes.db"
    runs_dir = tmp_path / "runs"
    timeline = tmp_path / "timeline.jsonl"
    mock_script = _write_mock_stage_script(tmp_path / "mock_stage.py")

    async def _run() -> None:
        worker = StudioWorker(
            runs_dir=runs_dir,
            channels_dir=REPO_ROOT / "channels",
            db_path=db_path,
            gpu_slots=1,
            audio_slots=1,
            render_slots=1,
            package_slots=1,
        )

        # Cada etapa dura ~0.35s para observar solapamiento real entre carriles y exclusión en GPU
        def _stage_cmd(stage: str, *, job_id: str, **_kwargs: Any) -> list[str]:
            dur = "0.35" if stage in {"script", "audio", "video", "package_metadata"} else "0.05"
            return [sys.executable, str(mock_script), job_id, stage, str(timeline), dur]

        worker.build_stage_command = _stage_cmd  # type: ignore[method-assign]
        await worker.start()
        try:
            # Pausamos para encolar todos a la vez y soltarlos simultáneamente
            worker.pause_queue()
            await worker.enqueue(job_id="job_gpu_script", channel_id="demo_en", from_stage="script")
            await worker.enqueue(job_id="job_gpu_meta", channel_id="demo_en", from_stage="package")
            await worker.enqueue(job_id="job_audio_lane", channel_id="demo_en", from_stage="audio")
            await worker.enqueue(job_id="job_render_lane", channel_id="demo_en", from_stage="video")
            worker.resume_queue()

            # Verificar snapshot de carriles mientras están corriendo
            await asyncio.sleep(0.15)
            snap = worker.get_queue_snapshot()
            lane_ids = [lane["lane_id"] for lane in snap["lanes"]]
            assert lane_ids == [LANE_GPU, LANE_AUDIO, LANE_RENDER, LANE_PACKAGE]
            assert len(snap["active_jobs"]) >= 2

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                s = worker.get_queue_snapshot()
                if not s["active_jobs"] and not s["queued_jobs"]:
                    break
                await asyncio.sleep(0.05)

            for jid in ("job_gpu_script", "job_gpu_meta", "job_audio_lane", "job_render_lane"):
                assert get_job(jid, db_path=db_path)["status"] == "completed"
        finally:
            await worker.stop()

    asyncio.run(_run())

    events = _load_timeline(timeline)
    starts = {(e["job_id"], e["stage"]): e for e in events if e["event"] == "start"}
    ends = {(e["job_id"], e["stage"]): e for e in events if e["event"] == "end"}

    # 1. EXCLUSIÓN ESTRICTA EN GPU: `01_script` y `04_package --only-metadata` NUNCA se solapan
    gpu_intervals = [
        (starts[(jid, st)]["t"], ends[(jid, st)]["t"], jid, st)
        for (jid, st) in starts
        if st in {"script", "package_metadata"}
    ]
    for i in range(len(gpu_intervals)):
        for j in range(i + 1, len(gpu_intervals)):
            a_s, a_e, a_id, a_st = gpu_intervals[i]
            b_s, b_e, b_id, b_st = gpu_intervals[j]
            assert not _intervals_overlap(a_s, a_e, b_s, b_e), (
                f"Colisión GPU detectada entre {a_id}:{a_st} y {b_id}:{b_st}"
            )

    # 2. PARALELISMO REAL: `audio` y `video` corrieron en paralelo con GPU (`package_metadata` o `script`)
    audio_s, audio_e = starts[("job_audio_lane", "audio")]["t"], ends[("job_audio_lane", "audio")]["t"]
    video_s, video_e = starts[("job_render_lane", "video")]["t"], ends[("job_render_lane", "video")]["t"]
    assert _intervals_overlap(audio_s, audio_e, video_s, video_e), (
        "02_audio y 03_video deberían correr en paralelo en carriles separados."
    )

    # 3. faster-whisper forzado a cpu / int8 / 8 hilos en modo paralelo
    audio_start_evt = starts[("job_audio_lane", "audio")]
    assert audio_start_evt["whisper_device"] == "cpu"
    assert audio_start_evt["whisper_compute"] == "int8"
    assert audio_start_evt["whisper_threads"] == "8"


def test_round_robin_three_channels_scheduling(tmp_path: Path) -> None:
    # 1. Test unitario del algoritmo Round-Robin
    raw = [
        {"job_id": "a1", "channel_id": "scifi_hfy_en"},
        {"job_id": "a2", "channel_id": "scifi_hfy_en"},
        {"job_id": "b1", "channel_id": "horror_nosleep_en"},
        {"job_id": "b2", "channel_id": "horror_nosleep_en"},
        {"job_id": "c1", "channel_id": "misterio_es"},
        {"job_id": "c2", "channel_id": "misterio_es"},
    ]
    interleaved = interleave_round_robin(raw, key=lambda x: x["channel_id"])
    assert [x["job_id"] for x in interleaved] == ["a1", "b1", "c1", "a2", "b2", "c2"]

    # 2. Test integrado en `StudioWorker.enqueue_batch(..., round_robin=True)`
    db_path = tmp_path / "rr.db"
    runs_dir = tmp_path / "runs"
    timeline = tmp_path / "timeline.jsonl"
    mock_script = _write_mock_stage_script(tmp_path / "mock_stage.py")

    async def _run() -> None:
        worker = StudioWorker(runs_dir=runs_dir, channels_dir=REPO_ROOT / "channels", db_path=db_path)

        def _stage_cmd(stage: str, *, job_id: str, **_kwargs: Any) -> list[str]:
            return [sys.executable, str(mock_script), job_id, stage, str(timeline), "0.04"]

        worker.build_stage_command = _stage_cmd  # type: ignore[method-assign]
        await worker.start()
        try:
            worker.pause_queue()
            await worker.enqueue_batch(
                [
                    {"job_id": "rr_ch1_1", "channel_id": "scifi_hfy_en", "pause_after_script": True},
                    {"job_id": "rr_ch1_2", "channel_id": "scifi_hfy_en", "pause_after_script": True},
                    {"job_id": "rr_ch2_1", "channel_id": "horror_nosleep_en", "pause_after_script": True},
                    {"job_id": "rr_ch2_2", "channel_id": "horror_nosleep_en", "pause_after_script": True},
                    {"job_id": "rr_ch3_1", "channel_id": "misterio_es", "pause_after_script": True},
                    {"job_id": "rr_ch3_2", "channel_id": "misterio_es", "pause_after_script": True},
                ],
                batch_id="batch_rr_test",
                round_robin=True,
            )
            worker.resume_queue()

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                s = worker.get_queue_snapshot()
                if not s["active_jobs"] and not s["queued_jobs"]:
                    break
                await asyncio.sleep(0.05)
        finally:
            await worker.stop()

    asyncio.run(_run())

    events = _load_timeline(timeline)
    script_order = [e["job_id"] for e in events if e["event"] == "start" and e["stage"] == "script"]
    assert script_order == [
        "rr_ch1_1",
        "rr_ch2_1",
        "rr_ch3_1",
        "rr_ch1_2",
        "rr_ch2_2",
        "rr_ch3_2",
    ]


def test_cancel_one_lane_does_not_kill_parallel_job(tmp_path: Path) -> None:
    db_path = tmp_path / "cancel.db"
    runs_dir = tmp_path / "runs"
    timeline = tmp_path / "timeline.jsonl"
    pid_file = tmp_path / "gpu_job.pid"
    mock_script = _write_mock_stage_script(tmp_path / "mock_stage.py")

    async def _run() -> None:
        worker = StudioWorker(
            runs_dir=runs_dir,
            channels_dir=REPO_ROOT / "channels",
            db_path=db_path,
            grace_kill_timeout_sec=0.5,
        )

        def _stage_cmd(stage: str, *, job_id: str, **_kwargs: Any) -> list[str]:
            if job_id == "long_gpu_job":
                return [sys.executable, str(mock_script), job_id, stage, str(timeline), "30.0", str(pid_file)]
            return [sys.executable, str(mock_script), job_id, stage, str(timeline), "0.15"]

        worker.build_stage_command = _stage_cmd  # type: ignore[method-assign]
        await worker.start()
        try:
            await worker.enqueue(job_id="long_gpu_job", channel_id="demo_en", from_stage="script")
            await worker.enqueue(job_id="fast_audio_job", channel_id="demo_en", from_stage="package_thumbnails")

            deadline = time.monotonic() + 5.0
            while not pid_file.is_file() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert pid_file.is_file()
            gpu_pid = int(pid_file.read_text(encoding="utf-8").strip())

            res = await worker.cancel_job("long_gpu_job")
            assert res == {"job_id": "long_gpu_job", "cancelled": True, "was_state": "running"}

            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                s = worker.get_queue_snapshot()
                if not s["active_jobs"] and not s["queued_jobs"]:
                    break
                await asyncio.sleep(0.05)

            assert get_job("long_gpu_job", db_path=db_path)["status"] == "cancelled"
            assert get_job("fast_audio_job", db_path=db_path)["status"] == "completed"

            with pytest.raises(ProcessLookupError):
                os.kill(gpu_pid, 0)
        finally:
            await worker.stop()

    asyncio.run(_run())


def test_hardware_guardrails_large_ollama_9b_and_mixed_models(tmp_path: Path) -> None:
    # 1. Detección de modelos grandes >= 8B
    assert is_large_ollama_model("qwen3.5:9b") is True
    assert is_large_ollama_model("llama3.1:8b") is True
    assert is_large_ollama_model("qwen2.5:14b") is True
    assert is_large_ollama_model("qwen2.5:7b") is False
    assert is_large_ollama_model("gemma2:2b") is False

    # 2. Advertencias de model thrashing y protección 9b + nvenc
    warnings = detect_mixed_ollama_models({"ch1": "qwen2.5:7b", "ch2": "qwen3.5:9b"})
    assert any(SAFE_PARALLEL_OLLAMA_MODEL in w for w in warnings)
    assert any("libx264" in w for w in warnings)

    # 3. Verificar que con un modelo 9b activo en GPU, el carril Render recibe VIDEO_ENCODER=libx264
    db_path = tmp_path / "guard.db"
    runs_dir = tmp_path / "runs"
    channels_dir = tmp_path / "channels"
    channels_dir.mkdir(parents=True, exist_ok=True)
    timeline = tmp_path / "timeline.jsonl"
    mock_script = _write_mock_stage_script(tmp_path / "mock_stage.py")

    # Crear canal con modelo grande qwen3.5:9b
    demo_yaml = (REPO_ROOT / "channels" / "demo_en.yaml").read_text(encoding="utf-8")
    large_yaml = demo_yaml.replace("channel_id: demo_en", "channel_id: large_9b").replace(
        "model: null", "model: qwen3.5:9b"
    )
    if "model: qwen3.5:9b" not in large_yaml:
        large_yaml = large_yaml.replace("provider: openai_compatible", "provider: openai_compatible\n  model: qwen3.5:9b")
    (channels_dir / "large_9b.yaml").write_text(large_yaml, encoding="utf-8")
    (channels_dir / "demo_en.yaml").write_text(demo_yaml, encoding="utf-8")

    async def _run() -> None:
        worker = StudioWorker(runs_dir=runs_dir, channels_dir=channels_dir, db_path=db_path)

        def _stage_cmd(stage: str, *, job_id: str, **_kwargs: Any) -> list[str]:
            dur = "0.4" if stage == "script" else "0.1"
            return [sys.executable, str(mock_script), job_id, stage, str(timeline), dur]

        worker.build_stage_command = _stage_cmd  # type: ignore[method-assign]
        await worker.start()
        try:
            # Arrancar job 9b en GPU primero
            await worker.enqueue(
                job_id="job_9b_gpu",
                channel_id="large_9b",
                from_stage="script",
                pause_after_script=True,
            )
            await asyncio.sleep(0.1)
            # Mientras corre 9b en GPU, lanzar render en carril Render
            await worker.enqueue(
                job_id="job_render_fallback",
                channel_id="demo_en",
                from_stage="video",
            )

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                s = worker.get_queue_snapshot()
                if not s["active_jobs"] and not s["queued_jobs"]:
                    break
                await asyncio.sleep(0.05)
        finally:
            await worker.stop()

    asyncio.run(_run())

    events = _load_timeline(timeline)
    video_evt = next(e for e in events if e["job_id"] == "job_render_fallback" and e["stage"] == "video" and e["event"] == "start")
    assert video_evt["video_encoder"] == "libx264"


class _StubMetadataLLM(LLMProvider):
    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        assert json_schema is not None
        payload = {
            "title": "The Signal Under the Ice: Station Nine Mystery",
            "title_variants": [
                "Nobody Answered the Distress Call from Station Nine",
                "What We Found Below Station Nine in the Ice",
            ],
            "thumbnail_eyebrow": "STATION NINE · 1984",
            "thumbnail_hook": "SIGNAL UNDER ICE",
            "thumbnail_anchor_entities": ["Station Nine", "Ice"],
            "thumbnail_bg_prompt": "Wide 16:9 documentary shot of a remote polar station on the right, dark blue shadow on the left, no text",
            "description": "A tense documentary mystery about Station Nine.",
            "tags": ["mystery", "station nine", "arctic"],
        }
        return LLMResponse(
            content=json_schema.model_validate(payload),
            input_tokens=100,
            output_tokens=80,
            model="qwen2.5:7b",
            estimated_cost_usd=0.0,
        )


def test_stage_04_split_only_metadata_and_only_thumbnails(tmp_path: Path) -> None:
    package_mod = importlib.import_module("src.stages.04_package")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "pkg.db"
    job_id = "20261219_001"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    channel_cfg = ChannelConfig.model_validate(
        {
            "channel_id": "demo_en",
            "name": "Demo EN",
            "language": "en",
            "niche": "sci-fi mystery",
            "source": {"type": "original"},
            "llm": {"provider": "openai_compatible", "model": "qwen2.5:7b"},
            "tts": {"provider": "kokoro", "voice": "am_michael"},
            "audio": {"ambient_track": None},
            "visual": {
                "mode": "scenes",
                "resolution": "1280x720",
                "fps": 30,
                "enable_subtitles": False,
                "image_provider": "mock",
            },
            "packaging": {
                "thumbnail_template": "scifi_cinematic.html",
                "brand_colors": ["#22D3EE", "#0F172A"],
                "default_tags": ["story"],
            },
        }
    )

    script = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Signal Under the Ice",
        language="en",
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Discovery",
                narration_text="The sonar ping returned from four miles beneath the ice sheet.",
                visual_prompt="Dark arctic research station under aurora, cinematic",
                mood="mysterious",
                pause_after_ms=400,
            )
        ],
    )
    save_json_model(script, run_dir / "02_script.json")

    audio_manifest = AudioManifest(
        voice_clean_path=str(run_dir / "03_voice_clean.wav"),
        master_audio_path=str(run_dir / "03_master.wav"),
        duration_sec=35.0,
        lufs_measured=-16.0,
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=35000)],
    )
    save_json_model(audio_manifest, run_dir / "03_audio_manifest.json")

    # Paso 1 (GPU lane): solo metadata LLM
    res_meta = package_mod.run_package_stage(
        job_id,
        channel_cfg=channel_cfg,
        test_mode=True,
        only_metadata=True,
        runs_dir=runs_dir,
        prompts_dir=REPO_ROOT / "prompts",
        templates_dir=REPO_ROOT / "templates" / "thumbnails",
        db_path=db_path,
        llm=_StubMetadataLLM(),
    )
    assert res_meta.metadata_path.is_file()
    assert res_meta.thumbnail_skipped is True
    assert not (run_dir / "06_thumbnail.png").exists()
    assert get_job(job_id, db_path=db_path)["current_stage"] == "04_package_metadata"

    # Paso 2 (Package lane): solo miniaturas Playwright (sin LLM)
    res_thumbs = package_mod.run_package_stage(
        job_id,
        channel_cfg=channel_cfg,
        test_mode=True,
        only_thumbnails=True,
        runs_dir=runs_dir,
        prompts_dir=REPO_ROOT / "prompts",
        templates_dir=REPO_ROOT / "templates" / "thumbnails",
        db_path=db_path,
        llm=None,
    )
    assert res_thumbs.metadata_skipped is True
    assert res_thumbs.thumbnail_path.is_file()
    assert len(res_thumbs.metadata.thumbnail_variants) == 3
    assert get_job(job_id, db_path=db_path)["status"] == "completed"


def test_intermediate_stage_completion_does_not_mark_job_completed_in_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Si una etapa intermedia marca `jobs.status='completed'`, StudioWorker lo mantiene `running` hasta el final."""
    db_path = tmp_path / "studio.db"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    job_id = "20261219_midstatus"
    create_job(job_id, "scifi_hfy_en", test_mode=True, db_path=db_path)

    observed_db_statuses: list[tuple[str, str]] = []

    async def _run() -> None:
        worker = StudioWorker(
            runs_dir=runs_dir,
            db_path=db_path,
            gpu_slots=1,
            audio_slots=1,
            render_slots=1,
            package_slots=1,
        )

        def _fake_build(stage: str, *, job_id: str, channel_id: str, test_mode: bool = False, force: bool = False) -> list[str]:
            # Simula el comportamiento real de 01_script/02_audio/03_video que escriben status='completed' en SQLite
            code = (
                "import sys, time; "
                "from src.db import update_job_stage; "
                f"update_job_stage({job_id!r}, status='completed', current_stage={stage!r}, db_path={str(db_path)!r}); "
                "time.sleep(0.05)"
            )
            return [sys.executable, "-c", code]

        monkeypatch.setattr(worker, "build_stage_command", _fake_build)
        await worker.start()
        try:
            await worker.enqueue(job_id=job_id, channel_id="scifi_hfy_en", test_mode=True)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                state = worker.get_job_state(job_id) or {}
                row = get_job(job_id, db_path=db_path) or {}
                if state.get("status") == "queued":
                    observed_db_statuses.append((str(state.get("stage")), str(row.get("status"))))
                if state.get("status") == "completed":
                    break
                await asyncio.sleep(0.02)
            assert (worker.get_job_state(job_id) or {}).get("status") == "completed"
            assert (get_job(job_id, db_path=db_path) or {}).get("status") == "completed"
        finally:
            await worker.stop()

    asyncio.run(_run())
    # Mientras espera la siguiente etapa, jobs.status nunca debe quedar en 'completed'
    for stage_name, db_status in observed_db_statuses:
        assert db_status in {"queued", "running"}, f"Stage {stage_name} dejó jobs.status={db_status!r}"


def test_retry_failed_job_endpoint_resumes_from_failed_stage_without_deleting_artifacts(
    tmp_path: Path,
) -> None:
    """`POST /api/jobs/{job_id}/retry` reencola desde `package_metadata` reutilizando `05_final.mp4`."""
    from fastapi.testclient import TestClient
    from src.models import VideoManifest
    from src.web.api import create_app

    db_path = tmp_path / "studio.db"
    runs_dir = tmp_path / "runs"
    job_id = "20261219_retry_014"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    create_job(
        job_id,
        "horror_nosleep_en",
        status="failed",
        current_stage="04_package_metadata",
        error_message="El subproceso (package_metadata) terminó con código 1.",
        db_path=db_path,
    )

    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="horror_nosleep_en",
            title="Franklin Expedition",
            language="en",
            target_duration_sec=1440,
            scenes=[
                Scene(scene_id=1, narration_text="Opening scene.", visual_prompt="Arctic ice", mood="tense"),
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path=str(run_dir / "03_voice_clean.wav"),
            master_audio_path=str(run_dir / "03_master.wav"),
            duration_sec=1440.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=1_440_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )
    (run_dir / "05_final.mp4").write_bytes(b"fake-mp4-video-bytes")
    save_json_model(
        VideoManifest(
            output_path=str(run_dir / "05_final.mp4"),
            resolution="1920x1080",
            fps=30,
            duration_sec=1440.0,
            encoder_used="h264_nvenc",
            visual_mode="atmosphere",
        ),
        run_dir / "05_video_manifest.json",
    )

    worker = StudioWorker(
        runs_dir=runs_dir,
        channels_dir=REPO_ROOT / "channels",
        db_path=db_path,
    )
    # Pausamos el worker para inspeccionar la cola sin ejecutar el subproceso real
    worker._paused = True

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=REPO_ROOT / "channels",
        db_path=db_path,
        worker=worker,
    )

    with TestClient(app) as client:
        # Antes del retry, el tablero debe marcar packaging=failed
        list_resp = client.get("/api/jobs")
        assert list_resp.status_code == 200
        job_item = next(j for j in list_resp.json()["jobs"] if j["job_id"] == job_id)
        assert job_item["status"] == "failed"
        assert job_item["stages"]["video"] == "done"
        assert job_item["stages"]["packaging"] == "failed"

        retry_resp = client.post(f"/api/jobs/{job_id}/retry")
        assert retry_resp.status_code == 200
        body = retry_resp.json()
        assert body["job_id"] == job_id
        assert body["status"] == "queued"
        assert body["from_stage"] == "package_metadata"

    # Ningún artefacto completado fue borrado
    assert (run_dir / "02_script.json").is_file()
    assert (run_dir / "03_audio_manifest.json").is_file()
    assert (run_dir / "05_video_manifest.json").is_file()
    assert (run_dir / "05_final.mp4").read_bytes() == b"fake-mp4-video-bytes"


def test_failed_stage_captures_stage_log_and_exposes_real_error_in_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Al fallar `script`, guarda `logs/script.log`, expone el error real en detail/script y permite leer el log."""
    db_path = tmp_path / "studio.db"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    job_id = "20261221_err01"
    create_job(job_id, "horror_nosleep_en", test_mode=True, db_path=db_path)

    async def _run_failing_worker() -> None:
        worker = StudioWorker(
            runs_dir=runs_dir,
            db_path=db_path,
            gpu_slots=1,
            audio_slots=1,
            render_slots=1,
            package_slots=1,
        )

        def _failing_cmd(
            stage: str, *, job_id: str, channel_id: str, test_mode: bool = False, force: bool = False
        ) -> list[str]:
            code = (
                "import sys; "
                "print('INFO starting script stage'); "
                "sys.stderr.write('Traceback (most recent call last):\\n'); "
                "sys.stderr.write('  File \"src/stages/01_script.py\", line 99, in run\\n'); "
                "sys.stderr.write('ValueError: Real failure from local LLM\\n'); "
                "sys.exit(1)"
            )
            return [sys.executable, "-c", code]

        monkeypatch.setattr(worker, "build_stage_command", _failing_cmd)
        await worker.start()
        try:
            await worker.enqueue(job_id=job_id, channel_id="horror_nosleep_en", test_mode=True)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                state = worker.get_job_state(job_id) or {}
                if state.get("status") == "failed":
                    break
                await asyncio.sleep(0.05)
        finally:
            await worker.stop()

    asyncio.run(_run_failing_worker())

    stage_log = runs_dir / job_id / "logs" / "script.log"
    assert stage_log.is_file()
    log_text = stage_log.read_text(encoding="utf-8")
    assert "INFO starting script stage" in log_text
    assert "ValueError: Real failure from local LLM" in log_text

    row = get_job(job_id, db_path=db_path)
    assert row is not None and row["status"] == "failed"
    assert "ValueError: Real failure from local LLM" in str(row["error_message"])

    from fastapi.testclient import TestClient
    from src.web.api import create_app

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=REPO_ROOT / "channels",
        db_path=db_path,
    )
    with TestClient(app) as client:
        detail_resp = client.get(f"/api/jobs/{job_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["error_detail"] is not None
        assert detail["error_detail"]["stage"] == "script"
        assert detail["error_detail"]["exit_code"] == 1
        assert "ValueError: Real failure from local LLM" in detail["error_detail"]["summary"]
        assert "script" in detail["error_detail"]["available_stage_logs"]
        assert "ValueError: Real failure from local LLM" in detail["error_log"]

        # Abrir /script cuando 02_script.json no existe debe devolver el error real de script
        script_resp = client.get(f"/api/jobs/{job_id}/script")
        assert script_resp.status_code == 404
        assert "ValueError: Real failure from local LLM" in script_resp.json()["detail"]

        # Leer log completo del stage y bloquear nombres inválidos
        log_resp = client.get(f"/api/jobs/{job_id}/logs/script")
        assert log_resp.status_code == 200
        assert "ValueError: Real failure from local LLM" in log_resp.json()["content"]

        bad_log_resp = client.get(f"/api/jobs/{job_id}/logs/..bad")
        assert bad_log_resp.status_code == 400

