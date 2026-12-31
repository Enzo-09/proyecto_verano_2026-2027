"""Tests de endurecimiento para batch multi-canal, VRAM Ollama, JSON tolerante, backoff, debug dumps y timeouts."""

from __future__ import annotations

import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel
from rich.console import Console

from src.batch import (
    ERROR_LOG_FILENAME,
    SingleJobExecution,
    print_batch_summary,
    run_batch,
)
from src.models import ChannelConfig
from src.providers.llm import (
    LLMJSONError,
    LLMTimeoutError,
    OpenAICompatibleLLM,
    compute_retry_temperature,
    extract_json_payload,
    unload_ollama_models_for_vram_hygiene,
    wait_for_ollama_vram_release,
)
from src.utils import _resolve_cmd_timeout, run_cmd


class _SamplePayload(BaseModel):
    title: str
    items: list[str]


def _make_completion(content: str, *, finish_reason: str = "stop", model: str = "qwen2.5:7b") -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45),
    )


class _ScriptedClient:
    """Cliente OpenAI mock que registra las temperaturas usadas en cada intento."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.recorded_temperatures: list[float] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: object) -> SimpleNamespace:
        self.recorded_temperatures.append(float(kwargs["temperature"]))  # type: ignore[arg-type]
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# 1. Aislamiento multi-canal y reporte completo de errores en batch
# ---------------------------------------------------------------------------


def test_multichannel_batch_isolates_failure_and_reports_errors(tmp_path: Path) -> None:
    """Si un canal falla en una cola multi-canal, los demás continúan y el error aparece en el resumen."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "multi.db"
    queue_file = tmp_path / "queue.yaml"
    queue_file.write_text(
        "- channel: scifi_hfy_en\n  count: 1\n  test_mode: true\n"
        "- channel: relatos_nocturnos_es\n  count: 1\n  test_mode: true\n"
        "- channel: confesiones_venganza_es\n  count: 1\n  test_mode: true\n"
        "- channel: horror_nosleep_en\n  count: 1\n  test_mode: true\n",
        encoding="utf-8",
    )

    executed: list[str] = []

    def fake_runner(channel_cfg: ChannelConfig, *, job_id: str, **kwargs: object) -> SingleJobExecution:
        executed.append(channel_cfg.channel_id)
        if channel_cfg.channel_id == "relatos_nocturnos_es":
            raise LLMTimeoutError("Ollama /api/chat excedió el timeout de 180.0s")
        return SingleJobExecution(
            job_id=job_id,
            video_duration_sec=36.0,
            estimated_cost_usd=0.0,
            visual_qa_status="PASS",
        )

    result = run_batch(
        queue_path=queue_file,
        runs_dir=runs_dir,
        channels_dir="channels",
        db_path=db_path,
        job_runner=fake_runner,
    )

    assert executed == [
        "scifi_hfy_en",
        "relatos_nocturnos_es",
        "confesiones_venganza_es",
        "horror_nosleep_en",
    ]
    assert result.completed_count == 3
    assert result.failed_count == 1

    failed_job = next(j for j in result.jobs if j.channel_id == "relatos_nocturnos_es")
    assert failed_job.error_log_path == runs_dir / failed_job.job_id / ERROR_LOG_FILENAME
    assert failed_job.error_log_path.is_file()

    buf = StringIO()
    print_batch_summary(result, target_console=Console(file=buf, force_terminal=False, width=140))
    rendered = buf.getvalue()
    assert "Errores registrados en el lote:" in rendered
    assert "relatos_nocturnos_es" in rendered
    assert "LLMTimeoutError" in rendered


# ---------------------------------------------------------------------------
# 2. Gestión determinística de VRAM (`keep_alive: 0` + verificación `/api/ps`)
# ---------------------------------------------------------------------------


def test_ollama_vram_unload_waits_until_api_ps_is_empty() -> None:
    """`unload_ollama_models_for_vram_hygiene` consulta `/api/ps`, envía `keep_alive: 0` y espera confirmación."""
    ps_responses = [
        SimpleNamespace(status_code=200, json=lambda: {"models": [{"name": "gemma3:12b"}]}),
        SimpleNamespace(status_code=200, json=lambda: {"models": [{"name": "gemma3:12b"}]}),
        SimpleNamespace(status_code=200, json=lambda: {"models": []}),
    ]
    posted_payloads: list[dict[str, object]] = []

    def fake_get(url: str, timeout: float = 2.0) -> SimpleNamespace:
        assert url.endswith("/api/ps")
        return ps_responses.pop(0)

    def fake_post(url: str, json: dict[str, object], timeout: float = 2.0) -> SimpleNamespace:
        assert url.endswith("/api/generate")
        posted_payloads.append(json)
        return SimpleNamespace(status_code=200)

    with patch("src.providers.llm.httpx.get", side_effect=fake_get), patch(
        "src.providers.llm.httpx.post", side_effect=fake_post
    ), patch("src.providers.llm.time.sleep", return_value=None):
        unloaded = unload_ollama_models_for_vram_hygiene(
            ["gemma3:12b"],
            base_url="http://localhost:11434/v1",
            verify_release=True,
            max_wait_sec=5.0,
        )

    assert unloaded == ["gemma3:12b"]
    assert posted_payloads == [{"model": "gemma3:12b", "prompt": "", "keep_alive": 0, "stream": False}]
    assert len(ps_responses) == 0


def test_wait_for_vram_release_returns_immediately_when_ollama_unreachable() -> None:
    """Si Ollama no está escuchando, `/api/ps` no bloquea ni duerme."""
    with patch("src.providers.llm.httpx.get", side_effect=httpx.ConnectError("refused")):
        assert wait_for_ollama_vram_release(["qwen2.5:7b"], base_url="http://localhost:11434/v1") is True


# ---------------------------------------------------------------------------
# 3. Parser JSON tolerante, temperature backoff y debug dump condicional
# ---------------------------------------------------------------------------


def test_tolerant_json_parser_handles_fences_prose_and_trailing_commas() -> None:
    """Limpia bloques ```json, texto previo/posterior al `{` y `}` y comas finales sobrantes."""
    messy_1 = (
        "Claro, aquí tenés la respuesta solicitada:\n"
        "```json\n"
        '{\n  "title": "El Tren de Medianoche",\n  "items": ["andén", "niebla",],\n}\n'
        "```\n"
        "Espero que te sirva."
    )
    assert extract_json_payload(messy_1) == {
        "title": "El Tren de Medianoche",
        "items": ["andén", "niebla"],
    }

    messy_unclosed_fence = '```json\n{"title": "Sin cierre", "items": ["a", "b",],}'
    assert extract_json_payload(messy_unclosed_fence) == {"title": "Sin cierre", "items": ["a", "b"]}


def test_structured_retries_decay_temperature_and_write_debug_dumps_only_on_error(tmp_path: Path) -> None:
    """Reduce temperatura progresivamente (0.7 -> 0.4 -> 0.2) y guarda debug dumps SOLO en fallos."""
    assert compute_retry_temperature(0.7, 1) == 0.7
    assert compute_retry_temperature(0.7, 2) == 0.4
    assert compute_retry_temperature(0.7, 3) == 0.2

    # Caso A: éxito en intento 1 -> NO debe crear ningún archivo en debug/
    debug_ok = tmp_path / "job_ok" / "debug"
    client_ok = _ScriptedClient([_make_completion('{"title": "OK", "items": ["uno"]}')])
    llm_ok = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        max_json_retries=2,
        debug_dir=debug_ok,
        debug_stage="script",
        client=client_ok,
    )
    resp = llm_ok.generate("sys", "prompt", json_schema=_SamplePayload, temperature=0.7)
    assert isinstance(resp.content, _SamplePayload)
    assert client_ok.recorded_temperatures == [0.7]
    assert not debug_ok.exists()

    # Caso B: fallo en intentos 1 y 2, éxito en intento 3 -> backoff 0.7 -> 0.4 -> 0.2 y dumps solo de intentos 1 y 2
    debug_retry = tmp_path / "job_retry" / "debug"
    raw_bad_1 = "No es json para nada"
    raw_bad_2 = '{"title": "Falta items"}'
    client_retry = _ScriptedClient(
        [
            _make_completion(raw_bad_1),
            _make_completion(raw_bad_2),
            _make_completion('{"title": "Recuperado", "items": ["a", "b",]}'),
        ]
    )
    llm_retry = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        max_json_retries=2,
        debug_dir=debug_retry,
        debug_stage="script",
        client=client_retry,
    )
    resp2 = llm_retry.generate("sys", "prompt de prueba", json_schema=_SamplePayload, temperature=0.7)
    assert isinstance(resp2.content, _SamplePayload)
    assert resp2.content.title == "Recuperado"
    assert client_retry.recorded_temperatures == [0.7, 0.4, 0.2]

    dump1 = debug_retry / "script__SamplePayload_attempt_1.txt"
    dump2 = debug_retry / "script__SamplePayload_attempt_2.txt"
    dump3 = debug_retry / "script__SamplePayload_attempt_3.txt"
    assert dump1.is_file()
    assert dump2.is_file()
    assert not dump3.exists()

    d1_text = dump1.read_text(encoding="utf-8")
    assert "prompt_chars:" in d1_text
    assert "est_tokens:" in d1_text
    assert "num_ctx:" in d1_text
    assert "max_tokens:" in d1_text
    assert "=== RAW_RESPONSE (full) ===" in d1_text
    assert raw_bad_1 in d1_text


# ---------------------------------------------------------------------------
# 4. Timeouts explícitos en Ollama y subprocesos FFmpeg/ffprobe
# ---------------------------------------------------------------------------


def test_ollama_request_timeout_env_and_exception(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`OLLAMA_REQUEST_TIMEOUT_SEC` configura el timeout y un hang lanza `LLMTimeoutError` + debug dump."""
    monkeypatch.setenv("OLLAMA_REQUEST_TIMEOUT_SEC", "45")
    debug_dir = tmp_path / "debug"
    llm = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        debug_dir=debug_dir,
        debug_stage="script",
    )
    assert llm.timeout == 45.0

    with patch("src.providers.llm.httpx.stream", side_effect=httpx.ReadTimeout("read timed out")):
        with pytest.raises(LLMTimeoutError, match="45.0s"):
            llm.generate("sys", "prompt largo", temperature=0.5)

    assert (debug_dir / "script_attempt_1.txt").is_file()


def test_ollama_streaming_accumulator_and_metrics_log(caplog: pytest.LogCaptureFixture) -> None:
    """`/api/chat` usa `stream: True`, acumula chunks de `message.content` hasta `done: True` y loguea métricas."""
    import contextlib
    import json
    import logging

    captured_payloads: list[dict[str, object]] = []
    stream_lines = [
        json.dumps({"model": "gemma3:12b", "message": {"role": "assistant", "content": "Hola "}, "done": False}),
        json.dumps({"model": "gemma3:12b", "message": {"role": "assistant", "content": "mundo"}, "done": False}),
        json.dumps(
            {
                "model": "gemma3:12b",
                "message": {"role": "assistant", "content": "!"},
                "done": True,
                "done_reason": "stop",
                "load_duration": 1_500_000_000,
                "prompt_eval_duration": 2_000_000_000,
                "prompt_eval_count": 120,
                "eval_duration": 4_000_000_000,
                "eval_count": 80,
            }
        ),
    ]

    class _FakeStreamResp:
        status_code = 200
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self):
            for ln in stream_lines:
                yield ln

    @contextlib.contextmanager
    def _fake_stream(method: str, url: str, *, json: dict, timeout: object):
        captured_payloads.append(json)
        yield _FakeStreamResp()

    llm = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="gemma3:12b",
        keep_alive=0,  # Nunca debe enviarse keep_alive=0 dentro de /api/chat
    )
    with caplog.at_level(logging.INFO, logger="src.providers.llm"):
        with patch("src.providers.llm.httpx.stream", side_effect=_fake_stream):
            resp = llm.generate("sys", "di hola", temperature=0.3)

    assert resp.content == "Hola mundo!"
    assert resp.input_tokens == 120
    assert resp.output_tokens == 80
    assert captured_payloads[0]["stream"] is True
    assert "keep_alive" not in captured_payloads[0]
    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "load_s=1.50" in joined_logs
    assert "prompt_eval_s=2.00" in joined_logs
    assert "eval_tokens=80" in joined_logs
    assert "tok_per_s=20.0" in joined_logs
    assert "done_reason=stop" in joined_logs


def test_ollama_chunk_timeout_retries_structured_once_and_updates_stage_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`OLLAMA_CHUNK_TIMEOUT_SECONDS` corta ante hang de chunk, reintenta 1 vez en llamadas estructuradas
    logueando `partial_chars`, y si falla en `01_script.py` sobrescribe `stage_status.json` con el error de timeout.
    """
    import contextlib
    import importlib
    import json
    import logging
    from pydantic import BaseModel
    from src.checkpoints import load_stage_status, record_stage_status
    from src.utils import load_channel_config

    monkeypatch.setenv("OLLAMA_CHUNK_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "480")

    class _MiniSchema(BaseModel):
        title: str

    llm = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="gemma3:12b",
    )
    assert llm.ollama_chunk_timeout == 12.0
    assert llm.timeout == 480.0

    call_count = 0

    class _HangingMidStreamResp:
        status_code = 200
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self):
            yield json.dumps({"model": "gemma3:12b", "message": {"role": "assistant", "content": '{"title": "par'}, "done": False})
            raise httpx.ReadTimeout("chunk read timed out")

    @contextlib.contextmanager
    def _fake_hanging_stream(method: str, url: str, *, json: dict, timeout: object):
        nonlocal call_count
        call_count += 1
        assert getattr(timeout, "read", None) == 12.0
        yield _HangingMidStreamResp()

    with caplog.at_level(logging.WARNING, logger="src.providers.llm"):
        with patch("src.providers.llm.httpx.stream", side_effect=_fake_hanging_stream):
            with pytest.raises(LLMTimeoutError) as exc_info:
                llm.generate("sys", "genera json", json_schema=_MiniSchema, temperature=0.3)

    # 1 intento inicial + 1 reintento automático = 2 llamadas
    assert call_count == 2
    assert exc_info.value.partial_chars == len('{"title": "par')
    warn_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "partial_chars=14" in warn_logs

    # Verificar que en `01_script.py`, un `LLMTimeoutError` sobrescribe el error previo en `stage_status.json`
    stage_script = importlib.import_module("src.stages.01_script")
    cfg, _ = load_channel_config(Path("channels/horror_nosleep_en.yaml"))
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "timeout_status.db"
    job_id = "20261230_timeout_status"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    record_stage_status(
        run_dir,
        job_id=job_id,
        channel_id=cfg.channel_id,
        stage="script",
        status="failed",
        input_hash="old_hash_from_previous_run",
        output_files=[],
        error="OLD_ERROR_FROM_PREVIOUS_RUN",
    )

    class _AlwaysTimeoutProvider:
        def generate(self, **kwargs):
            raise LLMTimeoutError("Ollama /api/chat CHUNK TIMEOUT (12.0s) para gemma3:12b", partial_chars=14)

    with pytest.raises(LLMTimeoutError):
        stage_script.run_script_stage(
            cfg,
            job_id=job_id,
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=Path("prompts"),
            db_path=db_path,
            llm=_AlwaysTimeoutProvider(),
        )

    st = load_stage_status(run_dir)
    assert st is not None
    assert st.stages["script"].status == "failed"
    assert st.stages["script"].error is not None
    assert "OLD_ERROR_FROM_PREVIOUS_RUN" not in st.stages["script"].error
    assert "LLMTimeoutError" in st.stages["script"].error
    assert "CHUNK TIMEOUT" in st.stages["script"].error


def test_run_cmd_applies_ffmpeg_ffprobe_timeouts_and_aborts_hung_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`run_cmd` aplica timeouts por defecto/env a `ffmpeg`/`ffprobe` y corta procesos colgados."""
    monkeypatch.setenv("FFMPEG_TIMEOUT_SEC", "321")
    monkeypatch.setenv("FFPROBE_TIMEOUT_SEC", "42")
    assert _resolve_cmd_timeout(["ffmpeg", "-version"], None) == 321.0
    assert _resolve_cmd_timeout(["ffprobe", "-version"], None) == 42.0
    assert _resolve_cmd_timeout(["ffmpeg", "-version"], 15.0) == 15.0

    with pytest.raises(subprocess.TimeoutExpired):
        run_cmd([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)
