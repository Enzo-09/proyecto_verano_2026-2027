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


def test_local_endpoint_expands_num_ctx_for_long_scripts_without_truncating() -> None:
    llm, client = _make_llm(
        _fake_completion('{"title": "OK", "count": 1}'),
        base_url="http://localhost:11434/v1",
        model="qwen3.5:9b",
        max_tokens=4096,
        num_ctx=16384,
    )
    long_prompt = " ".join(["history"] * 12000)  # ~96k chars -> ~32k tokens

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
