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

    with patch("src.providers.llm.httpx.post", side_effect=httpx.ReadTimeout("read timed out")):
        with pytest.raises(LLMTimeoutError, match="45.0s"):
            llm.generate("sys", "prompt largo", temperature=0.5)

    assert (debug_dir / "script_attempt_1.txt").is_file()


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
