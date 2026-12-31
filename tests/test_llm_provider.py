"""Tests unitarios con mocks para `src/providers/llm.py`."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import BadRequestError
from pydantic import BaseModel, Field

from src.providers.llm import LLMJSONError, LLMResponse, OpenAICompatibleLLM


class SampleOutput(BaseModel):
    title: str = Field(min_length=1)
    count: int = Field(ge=1)


def _fake_completion(
    content: str,
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    model: str = "gpt-4o-mini",
    finish_reason: str | None = None,
):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def _make_llm(side_effect_or_return, **kwargs) -> tuple[OpenAICompatibleLLM, MagicMock]:
    client = MagicMock()
    if isinstance(side_effect_or_return, list):
        client.chat.completions.create.side_effect = side_effect_or_return
    else:
        client.chat.completions.create.return_value = side_effect_or_return
    llm = OpenAICompatibleLLM(
        base_url=kwargs.pop("base_url", "https://api.openai.com/v1"),
        api_key=kwargs.pop("api_key", "test-key"),
        model=kwargs.pop("model", "gpt-4o-mini"),
        client=client,
        **kwargs,
    )
    return llm, client


def test_generate_plain_text() -> None:
    llm, client = _make_llm(_fake_completion("Hello world", prompt_tokens=100, completion_tokens=50))

    resp = llm.generate(system="You are helpful.", prompt="Say hi", temperature=0.2, max_tokens=64)

    assert isinstance(resp, LLMResponse)
    assert resp.content == "Hello world"
    assert resp.input_tokens == 100
    assert resp.output_tokens == 50
    assert resp.model == "gpt-4o-mini"
    assert resp.estimated_cost_usd > 0.0

    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert "response_format" not in call_kwargs
    assert call_kwargs["temperature"] == 0.2
    assert call_kwargs["max_tokens"] == 64


def test_generate_valid_json_schema() -> None:
    llm, client = _make_llm(_fake_completion('{"title": "Story", "count": 3}'))

    resp = llm.generate(system="Return data.", prompt="Give one", json_schema=SampleOutput)

    assert isinstance(resp.content, SampleOutput)
    assert resp.content == SampleOutput(title="Story", count=3)
    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["response_format"]["type"] == "json_schema"
    assert client.chat.completions.create.call_count == 1


def test_generate_extracts_json_from_markdown_fences_and_dirty_text() -> None:
    raw = 'Here is the JSON you asked for:\n```json\n{"title": "Lantern", "count": 2,}\n```\nHope it helps!'
    llm, _ = _make_llm(_fake_completion(raw), base_url="http://localhost:11434/v1", model="llama3.1:8b")

    resp = llm.generate(system="Return data.", prompt="Give one", json_schema=SampleOutput)

    assert isinstance(resp.content, SampleOutput)
    assert resp.content == SampleOutput(title="Lantern", count=2)
    assert resp.estimated_cost_usd == 0.0


def test_generate_retries_on_invalid_json_and_sends_validation_error() -> None:
    llm, client = _make_llm(
        [
            _fake_completion('{"title": "Bad", "count": 0}', prompt_tokens=20, completion_tokens=10),
            _fake_completion('{"title": "Fixed", "count": 4}', prompt_tokens=40, completion_tokens=12),
        ]
    )

    resp = llm.generate(system="Return data.", prompt="Give one", json_schema=SampleOutput)

    assert resp.content == SampleOutput(title="Fixed", count=4)
    assert resp.input_tokens == 60
    assert resp.output_tokens == 22
    assert client.chat.completions.create.call_count == 2

    second_messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert second_messages[-2]["role"] == "assistant"
    assert second_messages[-2]["content"] == '{"title": "Bad", "count": 0}'
    assert second_messages[-1]["role"] == "user"
    assert "VALIDATION_ERROR" in second_messages[-1]["content"]


def test_generate_raises_after_exhausting_retries() -> None:
    llm, client = _make_llm(
        [
            _fake_completion("not json at all"),
            _fake_completion('{"title": "Still bad", "count": -1}'),
            _fake_completion('{"title": "Nope"}'),
        ],
        max_json_retries=2,
    )

    with pytest.raises(LLMJSONError) as exc_info:
        llm.generate(system="Return data.", prompt="Give one", json_schema=SampleOutput)

    assert client.chat.completions.create.call_count == 3
    assert exc_info.value.raw_output == '{"title": "Nope"}'


def test_generate_falls_back_when_json_schema_format_unsupported() -> None:
    fake_response = SimpleNamespace(
        status_code=400,
        headers={},
        history=[],
        next_request=None,
        request=SimpleNamespace(headers={}),
    )
    bad_req = BadRequestError("json_schema unsupported", response=fake_response, body=None)

    llm, client = _make_llm(
        [
            bad_req,
            _fake_completion('{"title": "Fallback", "count": 1}'),
        ]
    )

    resp = llm.generate(system="Return data.", prompt="Give one", json_schema=SampleOutput)

    assert resp.content == SampleOutput(title="Fallback", count=1)
    assert client.chat.completions.create.call_args_list[0].kwargs["response_format"]["type"] == "json_schema"
    assert client.chat.completions.create.call_args_list[1].kwargs["response_format"]["type"] == "json_object"


def test_uses_env_default_model_when_model_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "qwen3.5:9b")
    llm = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model=None,
        client=MagicMock(),
    )
    assert llm.model == "qwen3.5:9b"


def test_generate_retries_on_empty_plain_text_and_strips_think_blocks() -> None:
    llm, client = _make_llm(
        [
            _fake_completion("", prompt_tokens=10, completion_tokens=20, finish_reason="length"),
            _fake_completion("<think>razonamiento interno</think>\n   ", prompt_tokens=10, completion_tokens=30),
            _fake_completion("<think>pensando...</think>  Texto final útil. ", prompt_tokens=10, completion_tokens=15),
        ],
        base_url="http://localhost:11434/v1",
        model="qwen3.5:9b",
    )

    resp = llm.generate(system="Write a story.", prompt="Go")

    assert resp.content == "Texto final útil."
    assert client.chat.completions.create.call_count == 3
    assert resp.input_tokens == 30
    assert resp.output_tokens == 65


def test_generate_raises_after_exhausting_empty_plain_text_retries() -> None:
    llm, client = _make_llm(
        [
            _fake_completion("", finish_reason="length"),
            _fake_completion("   ", finish_reason="length"),
            _fake_completion("<think>solo pensamiento</think>", finish_reason="length"),
        ],
        base_url="http://localhost:11434/v1",
        model="qwen3.5:9b",
    )

    with pytest.raises(ValueError, match="finish_reason=length"):
        llm.generate(system="Write a story.", prompt="Go")

    assert client.chat.completions.create.call_count == 3


def test_local_endpoint_sets_ollama_num_ctx_and_uses_default_max_tokens() -> None:
    llm, client = _make_llm(
        _fake_completion('{"title": "OK", "count": 1}'),
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        max_tokens=4096,
    )

    llm.generate(system="Return JSON.", prompt="Go", json_schema=SampleOutput)

    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == 4096
    assert call_kwargs["extra_body"]["options"]["num_ctx"] >= 8192


def test_local_endpoint_expands_num_ctx_for_long_scripts_without_truncating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_MAX_CTX", "32768")
    llm, client = _make_llm(
        _fake_completion('{"title": "OK", "count": 1}'),
        base_url="http://localhost:11434/v1",
        model="qwen3.5:9b",
        max_tokens=4096,
        num_ctx=16384,
    )
    long_prompt = " ".join(["history"] * 12000)  # ~96k chars -> ~24k est tokens

    llm.generate(system="Audit long script.", prompt=long_prompt, json_schema=SampleOutput)

    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["extra_body"]["options"]["num_ctx"] > 16384


def test_json_truncation_retries_with_higher_max_tokens_and_clean_messages() -> None:
    llm, client = _make_llm(
        [
            _fake_completion('{"title": "Cut off', finish_reason="length"),
            _fake_completion('{"title": "Complete", "count": 2}', finish_reason="stop"),
        ],
        max_json_retries=1,
    )

    resp = llm.generate(system="Return JSON.", prompt="Go", json_schema=SampleOutput, max_tokens=2000)

    assert resp.content == SampleOutput(title="Complete", count=2)
    assert client.chat.completions.create.call_count == 2
    first_kwargs = client.chat.completions.create.call_args_list[0].kwargs
    second_kwargs = client.chat.completions.create.call_args_list[1].kwargs
    assert first_kwargs["max_tokens"] == 2000
    assert second_kwargs["max_tokens"] == 3000
    assert len(second_kwargs["messages"]) == 2


# ---------------------------------------------------------------------------
# Dual-model routing, decoding presets, <think> sanitization & VRAM hygiene
# ---------------------------------------------------------------------------


def test_dual_model_routing_falls_back_to_default_when_specialized_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "qwen2.5:7b")
    monkeypatch.delenv("LLM_STRUCTURED_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)

    llm, client = _make_llm(
        [
            _fake_completion('{"title": "Plan", "count": 1}', model="qwen2.5:7b"),
            _fake_completion("Clean narration.", model="qwen2.5:7b"),
        ],
        base_url="http://localhost:11434/v1",
        model=None,
    )

    assert llm.model == "qwen2.5:7b"
    assert llm.structured_model == "qwen2.5:7b"
    assert llm.prose_model == "qwen2.5:7b"

    llm.generate(system="Plan.", prompt="Go", json_schema=SampleOutput, task_type="structured")
    llm.generate(system="Narrate.", prompt="Go", task_type="prose")

    assert client.chat.completions.create.call_args_list[0].kwargs["model"] == "qwen2.5:7b"
    assert client.chat.completions.create.call_args_list[1].kwargs["model"] == "qwen2.5:7b"


def test_dual_model_routing_uses_structured_and_prose_env_models_and_unloads_on_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.providers import llm as llm_mod

    monkeypatch.setenv("LLM_DEFAULT_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_STRUCTURED_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_PROSE_MODEL", "qwen3.5:9b")

    unloaded_models: list[str] = []

    def _fake_unload(model=None, *, base_url=None, timeout=5.0):
        unloaded_models.append(str(model))
        return True

    monkeypatch.setattr(llm_mod, "unload_ollama_model", _fake_unload)

    llm, client = _make_llm(
        [
            _fake_completion('{"title": "Outline", "count": 2}', model="qwen2.5:7b"),
            _fake_completion("Atmospheric narration.", model="qwen3.5:9b"),
            _fake_completion('{"title": "Meta", "count": 3}', model="qwen2.5:7b"),
        ],
        base_url="http://localhost:11434/v1",
        model=None,
    )

    assert llm.structured_model == "qwen2.5:7b"
    assert llm.prose_model == "qwen3.5:9b"

    # 1) Structured -> qwen2.5:7b (sin unload previo)
    llm.generate(system="Outline.", prompt="Go", json_schema=SampleOutput, task_type="structured")
    assert unloaded_models == []

    # 2) Prose -> qwen3.5:9b (descarga qwen2.5:7b con keep_alive=0 antes de cargar qwen3.5:9b)
    llm.generate(system="Write scene.", prompt="Go", task_type="prose")
    assert unloaded_models == ["qwen2.5:7b"]

    # 3) De vuelta a structured -> descarga qwen3.5:9b antes de cargar qwen2.5:7b
    llm.generate(system="Metadata.", prompt="Go", json_schema=SampleOutput, task_type="structured")
    assert unloaded_models == ["qwen2.5:7b", "qwen3.5:9b"]

    # 4) Fin de etapa -> descarga modelo activo
    llm.unload_active_models()
    assert unloaded_models == ["qwen2.5:7b", "qwen3.5:9b", "qwen2.5:7b"]

    assert client.chat.completions.create.call_args_list[0].kwargs["model"] == "qwen2.5:7b"
    assert client.chat.completions.create.call_args_list[1].kwargs["model"] == "qwen3.5:9b"
    assert client.chat.completions.create.call_args_list[2].kwargs["model"] == "qwen2.5:7b"


def test_decoding_presets_structured_vs_prose_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_STRUCTURED_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)

    llm, client = _make_llm(
        [
            _fake_completion('{"title": "Structured", "count": 1}', model="qwen2.5:7b"),
            _fake_completion("Rich prose narration.", model="qwen2.5:7b"),
            _fake_completion("Longer prose narration.", model="qwen2.5:7b"),
        ],
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        num_ctx=8192,
    )

    llm.generate(system="Return JSON.", prompt="Go", json_schema=SampleOutput, task_type="structured")
    llm.generate(system="Write prose.", prompt="Go", task_type="prose")
    # Prompt mediano (~3000 tokens estimados) + max_tokens=1500 + 512 -> escala dinámicamente dentro de [4096, 8192]
    llm.generate(system="Write prose.", prompt="x" * 12000, max_tokens=1500, task_type="prose")

    structured_kwargs = client.chat.completions.create.call_args_list[0].kwargs
    prose_short_kwargs = client.chat.completions.create.call_args_list[1].kwargs
    prose_med_kwargs = client.chat.completions.create.call_args_list[2].kwargs

    # Preset structured: temp=0.25, top_p=0.9, repeat_penalty=1.08, num_ctx mínimo 8192
    assert structured_kwargs["temperature"] == 0.25
    assert structured_kwargs["top_p"] == 0.9
    assert structured_kwargs["extra_body"]["options"]["top_p"] == 0.9
    assert structured_kwargs["extra_body"]["options"]["repeat_penalty"] == 1.08
    assert structured_kwargs["extra_body"]["options"]["num_ctx"] == 8192
    assert "min_p" not in structured_kwargs["extra_body"]["options"]
    assert "think" not in structured_kwargs["extra_body"]  # qwen2.5 no es modelo razonador

    # Preset prose corto: mínimo 8192
    assert prose_short_kwargs["temperature"] == 0.72
    assert prose_short_kwargs["top_p"] == 0.92
    assert prose_short_kwargs["extra_body"]["options"]["top_p"] == 0.92
    assert prose_short_kwargs["extra_body"]["options"]["min_p"] == 0.05
    assert prose_short_kwargs["extra_body"]["options"]["repeat_penalty"] == 1.18
    assert prose_short_kwargs["extra_body"]["options"]["num_ctx"] == 8192

    # Preset prose mediano (~3000 est + 1500 + 512 <= 8192): se mantiene en 8192
    assert prose_med_kwargs["extra_body"]["options"]["num_ctx"] == 8192


def test_decoding_preset_prose_remote_openai_uses_frequency_and_presence_penalty() -> None:
    llm, client = _make_llm(
        _fake_completion("Remote prose narration.", model="gpt-4o-mini"),
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-4o-mini",
    )

    llm.generate(system="Write prose.", prompt="Go", task_type="prose")

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["temperature"] == 0.72
    assert kwargs["top_p"] == 0.92
    assert kwargs["frequency_penalty"] == 0.35
    assert kwargs["presence_penalty"] == 0.25
    assert "extra_body" not in kwargs


def test_reasoning_model_sends_think_false_and_falls_back_if_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)
    monkeypatch.delenv("LLM_STRUCTURED_MODEL", raising=False)
    fake_response = SimpleNamespace(
        status_code=400,
        headers={},
        history=[],
        next_request=None,
        request=SimpleNamespace(headers={}),
    )
    bad_req = BadRequestError("unknown field: think", response=fake_response, body=None)

    llm, client = _make_llm(
        [
            bad_req,
            _fake_completion("<think>hidden plan</think>Clean spoken prose.", model="qwen3.5:9b"),
            _fake_completion("Second clean line.", model="qwen3.5:9b"),
        ],
        base_url="http://localhost:11434/v1",
        model="qwen3.5:9b",
    )

    resp1 = llm.generate(system="Narrate.", prompt="Scene 1", task_type="prose")
    assert resp1.content == "Clean spoken prose."
    assert client.chat.completions.create.call_args_list[0].kwargs["extra_body"]["think"] is False
    assert "think" not in client.chat.completions.create.call_args_list[1].kwargs["extra_body"]

    # En la segunda llamada recuerda que Ollama no soportó `think` y no reintenta con error
    resp2 = llm.generate(system="Narrate.", prompt="Scene 2", task_type="prose")
    assert resp2.content == "Second clean line."
    assert "think" not in client.chat.completions.create.call_args_list[2].kwargs["extra_body"]


def test_strip_think_blocks_sanitizes_closed_unclosed_json_and_tts() -> None:
    from src.providers.llm import extract_json_payload, strip_think_blocks
    from src.tts_text_normalizer import sanitize_text_for_tts

    assert strip_think_blocks("<think>step 1\nstep 2</think>\nFinal answer.") == "Final answer."
    assert strip_think_blocks("Visible text.<think>truncated internal reasoning without close") == "Visible text."
    assert strip_think_blocks("<think>a</think>Middle<think>b</think>End") == "MiddleEnd"

    # extract_json_payload limpia <think> antes de parsear
    parsed = extract_json_payload('<think>let me think {"bad": 1}</think>\n{"title": "OK", "count": 5}')
    assert parsed == {"title": "OK", "count": 5}

    # sanitize_text_for_tts impide que cualquier <think> llegue al TTS
    tts_clean = sanitize_text_for_tts("<think>do not speak this</think>The lighthouse beam swept the harbor.")
    assert tts_clean == "The lighthouse beam swept the harbor."
    assert "<think>" not in tts_clean
    assert "do not speak" not in tts_clean


def test_local_ollama_uses_native_api_chat_with_dynamic_num_ctx_and_sampling_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)
    monkeypatch.delenv("LLM_STRUCTURED_MODEL", raising=False)

    import contextlib
    import json as _json

    captured: list[tuple[str, dict]] = []

    @contextlib.contextmanager
    def _fake_stream(method: str, url: str, *, json: dict, timeout: object):
        captured.append((url, json))
        chunk = _json.dumps(
            {
                "model": "gemma3:12b",
                "message": {"role": "assistant", "content": '{"title": "Scene 1", "count": 1}'},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 2650,
                "eval_count": 180,
            }
        )
        yield SimpleNamespace(
            status_code=200,
            headers={},
            iter_lines=lambda: iter([chunk]),
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(llm_mod.httpx, "stream", _fake_stream)

    llm = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="gemma3:12b",
        keep_alive="5m",
    )
    prompt_body = "a" * 10000  # ~2500 est tokens
    resp = llm.generate(
        system="Write block 1.",
        prompt=prompt_body,
        json_schema=SampleOutput,
        max_tokens=1500,
        task_type="prose",
    )

    assert isinstance(resp.content, SampleOutput)
    assert resp.content == SampleOutput(title="Scene 1", count=1)
    assert resp.input_tokens == 2650
    assert resp.output_tokens == 180
    assert len(captured) == 1

    url, payload = captured[0]
    assert url == "http://localhost:11434/api/chat"
    assert payload["model"] == "gemma3:12b"
    assert payload["stream"] is True
    assert payload["keep_alive"] == "5m"
    assert payload["format"] == SampleOutput.model_json_schema()
    assert "think" not in payload  # gemma3 no es razonador

    opts = payload["options"]
    assert opts["temperature"] == 0.72
    assert opts["top_p"] == 0.92
    assert opts["min_p"] == 0.05
    assert opts["repeat_penalty"] == 1.18
    assert opts["num_predict"] == 1500
    assert 4096 < opts["num_ctx"] <= 8192


def test_local_ollama_native_api_chat_sends_think_false_for_reasoning_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)

    import contextlib
    import json as _json

    captured: list[dict] = []

    @contextlib.contextmanager
    def _fake_stream(method: str, url: str, *, json: dict, timeout: object):
        captured.append(json)
        chunk = _json.dumps(
            {
                "model": "qwen3.5:9b",
                "message": {"role": "assistant", "content": "Calm narration."},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 300,
                "eval_count": 40,
            }
        )
        yield SimpleNamespace(
            status_code=200,
            headers={},
            iter_lines=lambda: iter([chunk]),
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(llm_mod.httpx, "stream", _fake_stream)

    llm = OpenAICompatibleLLM(base_url="http://localhost:11434/v1", model="qwen3.5:9b")
    resp = llm.generate(system="Narrate.", prompt="Block 1", task_type="prose")

    assert resp.content == "Calm narration."
    assert captured[0]["think"] is False
    assert captured[0]["options"]["num_ctx"] == 8192


def test_local_ollama_logs_prompt_diagnostics_and_fails_fast_on_400_context_length(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)

    import contextlib

    call_count = 0

    @contextlib.contextmanager
    def _fake_stream(method: str, url: str, *, json: dict, timeout: object):
        nonlocal call_count
        call_count += 1
        err_bytes = b'{"error":"the prompt is longer than the context length currently available to the model"}'
        yield SimpleNamespace(
            status_code=400,
            headers={},
            read=lambda: err_bytes,
        )

    monkeypatch.setattr(llm_mod.httpx, "stream", _fake_stream)

    llm = OpenAICompatibleLLM(base_url="http://localhost:11434/v1", model="gemma3:12b")
    with caplog.at_level(logging.INFO):
        with pytest.raises(BadRequestError) as exc_info:
            llm.generate(
                system="Write scene.",
                prompt="z" * 4000,
                json_schema=SampleOutput,
                max_tokens=1000,
                task_type="prose",
            )

    # No desperdicia reintentos de formato ante error 400 de longitud de contexto
    assert call_count == 1
    err_msg = str(exc_info.value)
    assert "prompt_chars=" in err_msg
    assert "est_tokens=" in err_msg
    assert "num_ctx=" in err_msg
    assert any("prompt_chars=" in rec.message and "num_ctx=" in rec.message for rec in caplog.records)


def test_ollama_dynamic_num_ctx_scales_and_never_exceeds_free_space(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)
    monkeypatch.delenv("LLM_STRUCTURED_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_MAX_CTX", "16384")

    llm, client = _make_llm(
        [
            _fake_completion('{"title": "T1", "count": 1}', model="gemma3:12b"),
            _fake_completion('{"title": "T2", "count": 2}', model="gemma3:12b"),
            _fake_completion('{"title": "T3", "count": 3}', model="gemma3:12b"),
        ],
        base_url="http://localhost:11434/v1",
        model="gemma3:12b",
    )

    # 1) ~7000 est_tokens + 2048 max_tokens + 512 = 9560 > 8192 -> escala a 12288
    llm.generate(system="Sys", prompt="a" * 28000, json_schema=SampleOutput, max_tokens=2048, task_type="prose")
    kw1 = client.chat.completions.create.call_args_list[0].kwargs
    ctx1 = kw1["extra_body"]["options"]["num_ctx"]
    assert ctx1 == 12288
    assert kw1["max_tokens"] <= ctx1 - (28000 // 4)

    # 2) ~11000 est_tokens + 2048 max_tokens + 512 = 13560 > 12288 -> escala a 16384
    llm.generate(system="Sys", prompt="b" * 44000, json_schema=SampleOutput, max_tokens=2048, task_type="prose")
    kw2 = client.chat.completions.create.call_args_list[1].kwargs
    ctx2 = kw2["extra_body"]["options"]["num_ctx"]
    assert ctx2 == 16384
    assert kw2["max_tokens"] <= ctx2 - (44000 // 4)

    # 3) Con OLLAMA_MAX_CTX=8192 y ~6500 est_tokens (>70% de 8192):
    #    loguea warning explícito y clampa max_tokens <= num_ctx - est_tokens
    monkeypatch.setenv("OLLAMA_MAX_CTX", "8192")
    with caplog.at_level(logging.WARNING):
        llm.generate(system="Sys", prompt="c" * 26000, json_schema=SampleOutput, max_tokens=4096, task_type="prose")
    kw3 = client.chat.completions.create.call_args_list[2].kwargs
    ctx3 = kw3["extra_body"]["options"]["num_ctx"]
    est3 = sum(len(m["content"]) for m in kw3["messages"]) // 4
    assert ctx3 == 8192
    assert kw3["max_tokens"] <= ctx3 - est3
    assert any("70%" in rec.message and "num_ctx=8192" in rec.message for rec in caplog.records)


def test_ollama_scene_regeneration_budget_and_length_retry_respect_free_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.models import SceneRegenerationOutput
    from src.providers import llm as llm_mod

    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("LLM_PROSE_MODEL", raising=False)
    monkeypatch.delenv("LLM_STRUCTURED_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_MAX_CTX", "16384")

    # 1) Presupuesto inicial 2048 -> retry 1: 3072 -> retry 2: 4096 (incluso si caller pidió 4096)
    llm, client = _make_llm(
        [
            _fake_completion('{"narration_text": "cut', model="gemma3:12b", finish_reason="length"),
            _fake_completion('{"narration_text": "cut again', model="gemma3:12b", finish_reason="length"),
            _fake_completion('{"narration_text": "Complete scene."}', model="gemma3:12b", finish_reason="stop"),
        ],
        base_url="http://localhost:11434/v1",
        model="gemma3:12b",
        max_json_retries=2,
    )
    resp = llm.generate(
        system="Regen scene.",
        prompt="x" * 8000,
        json_schema=SceneRegenerationOutput,
        max_tokens=4096,
        task_type="prose",
    )
    assert isinstance(resp.content, SceneRegenerationOutput)
    sent_max = [c.kwargs["max_tokens"] for c in client.chat.completions.create.call_args_list]
    assert sent_max == [2048, 3072, 4096]

    # 2) Con OLLAMA_MAX_CTX=8192 y ~6000 est_tokens, el retry por length JAMÁS supera num_ctx - est_tokens
    monkeypatch.setenv("OLLAMA_MAX_CTX", "8192")
    llm_tight, client_tight = _make_llm(
        [
            _fake_completion("", model="gemma3:12b", finish_reason="length"),
            _fake_completion('{"narration_text": "Recovered scene."}', model="gemma3:12b", finish_reason="stop"),
        ],
        base_url="http://localhost:11434/v1",
        model="gemma3:12b",
        max_json_retries=2,
    )
    resp_tight = llm_tight.generate(
        system="Regen scene.",
        prompt="y" * 24000,  # ~6000 est_tokens
        json_schema=SceneRegenerationOutput,
        max_tokens=4096,
        task_type="prose",
    )
    assert isinstance(resp_tight.content, SceneRegenerationOutput)
    for call in client_tight.chat.completions.create.call_args_list:
        kw = call.kwargs
        est = sum(len(m["content"]) for m in kw["messages"]) // 4
        ctx = kw["extra_body"]["options"]["num_ctx"]
        assert ctx == 8192
        assert kw["max_tokens"] <= ctx - est
