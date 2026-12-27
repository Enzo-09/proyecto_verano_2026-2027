"""Interfaz y adaptador para proveedores LLM compatibles con la API de OpenAI.

Soporta de forma uniforme Ollama (http://localhost:11434/v1), OpenRouter,
OpenAI, DeepSeek, Groq y cualquier otro endpoint OpenAI-compatible mediante
variables de entorno (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_DEFAULT_MODEL`).
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from src.utils import get_logger

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_MAX_JSON_RETRIES = 2
DEFAULT_MAX_EMPTY_RETRIES = 2
DEFAULT_LOCAL_MIN_NUM_CTX = 8192
DEFAULT_LOCAL_NUM_CTX_STEP = 2048
DEFAULT_LOCAL_CTX_SAFETY_MARGIN = 1024
DEFAULT_LOCAL_FALLBACK_OUTPUT_TOKENS = 4096

# Tarifas orientativas en USD por 1M de tokens: (input, output).
# Los modelos locales o desconocidos se estiman en 0.0 USD salvo override por env/constructor.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "deepseek-chat": (0.27, 1.10),
}

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0"}
_MODEL_PARAM_SIZE_RE = re.compile(r"(?:^|[:_\-/])(\d+(?:\.\d+)?)\s*b(?=$|[^a-z0-9])", re.IGNORECASE)

SAFE_PARALLEL_OLLAMA_MODEL = "qwen2.5:7b"
LARGE_OLLAMA_PARAMS_B = 8.0


def parse_model_size_billions(model: str | None) -> float | None:
    """Extrae el tamaño aproximado en miles de millones de parámetros (ej. `9b` -> `9.0`)."""
    if not model:
        return None
    match = _MODEL_PARAM_SIZE_RE.search(model.strip())
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def is_large_ollama_model(model: str | None) -> bool:
    """Devuelve True si el modelo parece >= 8B (ej. `qwen3.5:9b`, `llama3.1:8b`, `14b`)."""
    size_b = parse_model_size_billions(model)
    return size_b is not None and size_b >= LARGE_OLLAMA_PARAMS_B


def unload_ollama_model(
    model: str | None = None,
    *,
    base_url: str | None = None,
    timeout: float = 5.0,
) -> bool:
    """Envía `keep_alive: 0` a Ollama para descargar el LLM de VRAM antes de usar generación local de imágenes."""
    load_dotenv()
    resolved_base = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or ""
    if not _is_local_base_url(resolved_base):
        return False

    resolved_model = (model or os.getenv("LLM_DEFAULT_MODEL") or "").strip()
    if not resolved_model:
        return False

    parsed = urlparse(resolved_base)
    root_url = f"{parsed.scheme}://{parsed.netloc}"
    endpoint = f"{root_url}/api/generate"
    logger = get_logger(__name__)
    try:
        import httpx

        resp = httpx.post(
            endpoint,
            json={"model": resolved_model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=timeout,
        )
        ok = 200 <= resp.status_code < 300
        if ok:
            logger.info("Ollama VRAM liberada (`keep_alive: 0`) para modelo=%s", resolved_model)
        else:
            logger.warning(
                "Ollama respondió HTTP %d al intentar descargar modelo=%s (`keep_alive: 0`).",
                resp.status_code,
                resolved_model,
            )
        return ok
    except Exception as exc:
        logger.debug("No se pudo enviar `keep_alive: 0` a Ollama (%s): %s", endpoint, exc)
        return False


class LLMJSONError(ValueError):
    """Error lanzado cuando el LLM no devuelve JSON válido tras los reintentos."""

    def __init__(self, message: str, *, raw_output: str = "", last_error: Exception | None = None) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.last_error = last_error


@dataclass(slots=True)
class LLMResponse:
    """Respuesta normalizada de una llamada a un proveedor LLM."""

    content: str | BaseModel
    input_tokens: int
    output_tokens: int
    model: str
    estimated_cost_usd: float


class LLMProvider(ABC):
    """Interfaz base para proveedores de modelos de lenguaje."""

    @abstractmethod
    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        frequency_penalty: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        """Genera una respuesta de texto plano o validada contra `json_schema`."""


def _is_local_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    host = (urlparse(base_url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _env_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return float(raw)


def _env_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return int(raw)


def _resolve_local_num_ctx(
    messages: list[dict[str, str]],
    max_tokens: int | None,
    configured_num_ctx: int | None,
) -> int:
    prompt_tokens_est = max(256, sum(len(msg["content"]) for msg in messages) // 3)
    output_budget = max_tokens if max_tokens is not None else DEFAULT_LOCAL_FALLBACK_OUTPUT_TOKENS
    needed = prompt_tokens_est + output_budget + DEFAULT_LOCAL_CTX_SAFETY_MARGIN
    rounded = ((needed + DEFAULT_LOCAL_NUM_CTX_STEP - 1) // DEFAULT_LOCAL_NUM_CTX_STEP) * DEFAULT_LOCAL_NUM_CTX_STEP
    floor_ctx = configured_num_ctx if configured_num_ctx is not None else DEFAULT_LOCAL_MIN_NUM_CTX
    return max(floor_ctx, rounded)


def _strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _strip_trailing_commas(text: str) -> str:
    return _TRAILING_COMMA_RE.sub(r"\1", text)


def _try_parse_json(candidate: str) -> Any | None:
    cleaned = candidate.strip()
    if not cleaned:
        return None
    for variant in (cleaned, _strip_trailing_commas(cleaned)):
        try:
            return json.loads(variant)
        except json.JSONDecodeError:
            continue
    return None


def extract_json_payload(raw_text: str) -> Any:
    """Extrae y parsea el primer payload JSON válido desde texto plano o fences markdown."""
    direct = _try_parse_json(raw_text)
    if direct is not None:
        return direct

    for match in _FENCE_RE.finditer(raw_text):
        parsed = _try_parse_json(match.group(1))
        if parsed is not None:
            return parsed

    decoder = json.JSONDecoder()
    for variant in (raw_text, _strip_trailing_commas(raw_text)):
        for idx, ch in enumerate(variant):
            if ch not in "{[":
                continue
            try:
                parsed, _ = decoder.raw_decode(variant, idx)
                return parsed
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("No se encontró un bloque JSON válido en la respuesta.", raw_text, 0)


def _estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    base_url: str | None,
    input_cost_per_1m: float | None,
    output_cost_per_1m: float | None,
) -> float:
    if input_cost_per_1m is None or output_cost_per_1m is None:
        if _is_local_base_url(base_url):
            rates = (0.0, 0.0)
        else:
            normalized = model.split("/")[-1]
            rates = MODEL_PRICING_PER_1M.get(model) or MODEL_PRICING_PER_1M.get(normalized) or (0.0, 0.0)
        in_rate = rates[0] if input_cost_per_1m is None else input_cost_per_1m
        out_rate = rates[1] if output_cost_per_1m is None else output_cost_per_1m
    else:
        in_rate = input_cost_per_1m
        out_rate = output_cost_per_1m

    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 8)


class OpenAICompatibleLLM(LLMProvider):
    """Implementación uniforme para endpoints compatibles con OpenAI Chat Completions."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        max_json_retries: int = DEFAULT_MAX_JSON_RETRIES,
        max_empty_retries: int = DEFAULT_MAX_EMPTY_RETRIES,
        timeout: float = 120.0,
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or None
        self.model = model or (os.getenv("LLM_DEFAULT_MODEL") or "").strip() or DEFAULT_MODEL
        self.max_tokens = max_tokens if max_tokens is not None else _env_int("LLM_MAX_TOKENS")
        self.num_ctx = num_ctx if num_ctx is not None else _env_int("LLM_NUM_CTX")
        self.max_json_retries = max(0, max_json_retries)
        self.max_empty_retries = max(0, max_empty_retries)
        self.input_cost_per_1m = input_cost_per_1m if input_cost_per_1m is not None else _env_float("LLM_INPUT_COST_PER_1M")
        self.output_cost_per_1m = output_cost_per_1m if output_cost_per_1m is not None else _env_float("LLM_OUTPUT_COST_PER_1M")
        self._logger = get_logger(__name__)

        if client is not None:
            self._client = client
        else:
            resolved_key = api_key if api_key is not None else os.getenv("LLM_API_KEY")
            if not resolved_key:
                if _is_local_base_url(self.base_url):
                    resolved_key = "ollama"
                else:
                    raise ValueError("Falta configurar `LLM_API_KEY` para el endpoint remoto.")
            self._client = OpenAI(
                api_key=resolved_key,
                base_url=self.base_url,
                timeout=timeout,
            )

    def _call_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        frequency_penalty: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if frequency_penalty is not None:
            kwargs["frequency_penalty"] = frequency_penalty
        if seed is not None:
            kwargs["seed"] = seed
        if _is_local_base_url(self.base_url):
            local_options: dict[str, Any] = {}
            local_num_ctx = _resolve_local_num_ctx(messages, max_tokens, self.num_ctx)
            if local_num_ctx is not None:
                local_options["num_ctx"] = local_num_ctx
            if repeat_penalty is not None:
                local_options["repeat_penalty"] = repeat_penalty
            if seed is not None:
                local_options["seed"] = seed
            if local_options:
                kwargs["extra_body"] = {"options": local_options}
        if response_format is not None:
            kwargs["response_format"] = response_format
        return self._client.chat.completions.create(**kwargs)

    def _call_with_format_fallback(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int | None,
        json_schema: type[BaseModel] | None,
        frequency_penalty: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
    ) -> Any:
        if json_schema is None:
            try:
                return self._call_completion(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=None,
                    frequency_penalty=frequency_penalty,
                    repeat_penalty=repeat_penalty,
                    seed=seed,
                )
            except BadRequestError:
                if frequency_penalty is None and repeat_penalty is None and seed is None:
                    raise
                self._logger.debug("Endpoint rechazó frequency_penalty/repeat_penalty/seed; reintentando sin ellos.")
                return self._call_completion(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=None,
                )

        schema_dict = json_schema.model_json_schema()
        formats: list[dict[str, Any] | None] = [
            {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema.__name__,
                    "schema": schema_dict,
                    "strict": False,
                },
            },
            {"type": "json_object"},
            None,
        ]

        last_bad_request: BadRequestError | None = None
        for idx, fmt in enumerate(formats):
            try:
                return self._call_completion(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=fmt,
                    frequency_penalty=frequency_penalty,
                    repeat_penalty=repeat_penalty,
                    seed=seed,
                )
            except BadRequestError as exc:
                last_bad_request = exc
                if idx == len(formats) - 1:
                    if frequency_penalty is not None or repeat_penalty is not None or seed is not None:
                        self._logger.debug(
                            "Endpoint rechazó frequency_penalty/repeat_penalty/seed; reintentando sin ellos."
                        )
                        return self._call_completion(
                            messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            response_format=None,
                        )
                    raise
                self._logger.debug(
                    "Endpoint rechazó response_format=%s; probando fallback.",
                    fmt["type"] if fmt else "none",
                )

        assert last_bad_request is not None
        raise last_bad_request

    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        frequency_penalty: float | None = None,
        repeat_penalty: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        system_content = system
        if json_schema is not None:
            schema_json = json.dumps(json_schema.model_json_schema(), ensure_ascii=False)
            system_content = f"{system}\n\nJSON_SCHEMA:\n{schema_json}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ]

        total_input_tokens = 0
        total_output_tokens = 0
        used_model = self.model
        last_raw = ""
        last_finish_reason: str | None = None
        last_error: Exception | None = None

        max_attempts = (self.max_empty_retries + 1) if json_schema is None else (self.max_json_retries + 1)
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        for attempt in range(1, max_attempts + 1):
            completion = self._call_with_format_fallback(
                messages,
                temperature=temperature,
                max_tokens=effective_max_tokens,
                json_schema=json_schema,
                frequency_penalty=frequency_penalty,
                repeat_penalty=repeat_penalty,
                seed=seed,
            )

            first_choice = completion.choices[0] if completion.choices else None
            raw_content = (first_choice.message.content or "") if first_choice is not None else ""
            finish_reason = getattr(first_choice, "finish_reason", None) if first_choice is not None else None
            raw_text = _strip_think_blocks(raw_content)
            last_raw = raw_text
            last_finish_reason = finish_reason
            used_model = getattr(completion, "model", None) or self.model

            usage = getattr(completion, "usage", None)
            if usage is not None:
                total_input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                total_output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

            if json_schema is None:
                if raw_text:
                    if finish_reason == "length":
                        self._logger.warning(
                            "Respuesta truncada (finish_reason=length) para %s (max_tokens=%s, output_tokens=%d).",
                            used_model,
                            effective_max_tokens,
                            total_output_tokens,
                        )
                    cost = _estimate_cost(
                        used_model,
                        total_input_tokens,
                        total_output_tokens,
                        self.base_url,
                        self.input_cost_per_1m,
                        self.output_cost_per_1m,
                    )
                    return LLMResponse(
                        content=raw_text,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        model=used_model,
                        estimated_cost_usd=cost,
                    )
                if attempt >= max_attempts:
                    break
                self._logger.warning(
                    "Respuesta vacía en intento %d/%d para %s (finish_reason=%s); reintentando.",
                    attempt,
                    max_attempts,
                    used_model,
                    finish_reason or "desconocido",
                )
                continue

            try:
                payload = extract_json_payload(raw_text)
                validated = json_schema.model_validate(payload)
                cost = _estimate_cost(
                    used_model,
                    total_input_tokens,
                    total_output_tokens,
                    self.base_url,
                    self.input_cost_per_1m,
                    self.output_cost_per_1m,
                )
                return LLMResponse(
                    content=validated,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    model=used_model,
                    estimated_cost_usd=cost,
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                if attempt >= max_attempts:
                    break
                if finish_reason == "length":
                    next_max_tokens = (
                        round(effective_max_tokens * 1.5)
                        if effective_max_tokens is not None
                        else None
                    )
                    self._logger.warning(
                        "JSON truncado (finish_reason=length) en intento %d/%d para %s (max_tokens=%s -> %s); reintentando.",
                        attempt,
                        max_attempts,
                        json_schema.__name__,
                        effective_max_tokens,
                        next_max_tokens,
                    )
                    effective_max_tokens = next_max_tokens
                    continue
                self._logger.warning(
                    "JSON inválido en intento %d/%d para %s; solicitando corrección.",
                    attempt,
                    max_attempts,
                    json_schema.__name__,
                )
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"VALIDATION_ERROR:\n{exc}\n\n"
                            "Return only valid JSON matching JSON_SCHEMA."
                        ),
                    }
                )

        if json_schema is None:
            reason_info = f" (finish_reason={last_finish_reason})" if last_finish_reason is not None else ""
            raise ValueError(
                f"El LLM `{used_model}` devolvió contenido vacío tras {max_attempts} intentos{reason_info}."
            )

        reason_info = f" (finish_reason={last_finish_reason})" if last_finish_reason == "length" else ""
        raise LLMJSONError(
            f"No se pudo obtener JSON válido para `{json_schema.__name__}` tras {max_attempts} intentos{reason_info}: {last_error}",
            raw_output=last_raw,
            last_error=last_error,
        ) from last_error
