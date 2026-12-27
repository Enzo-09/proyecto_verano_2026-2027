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
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal, TypeVar
from urllib.parse import urlparse

import httpx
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
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>[\s\S]*?</think>", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think\b[^>]*>[\s\S]*$", re.IGNORECASE)
_THINK_STRAY_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0"}
_MODEL_PARAM_SIZE_RE = re.compile(r"(?:^|[:_\-/])(\d+(?:\.\d+)?)\s*b(?=$|[^a-z0-9])", re.IGNORECASE)
_REASONING_MODEL_RE = re.compile(
    r"(?:^|[:_\-/])(qwen3(?:\.\d+)?|deepseek-r1|qwq)(?=$|[:_\-/])",
    re.IGNORECASE,
)

SAFE_PARALLEL_OLLAMA_MODEL = "qwen2.5:7b"
LARGE_OLLAMA_PARAMS_B = 8.0

LLMTaskPreset = Literal["structured", "prose"]


@dataclass(frozen=True, slots=True)
class DecodingPreset:
    """Preset determinístico de parámetros de decodificación por tipo de tarea."""

    name: LLMTaskPreset
    temperature: float
    top_p: float
    min_p: float | None
    repeat_penalty: float
    frequency_penalty: float | None
    presence_penalty: float | None
    num_ctx: int


DECODING_PRESETS: dict[LLMTaskPreset, DecodingPreset] = {
    "structured": DecodingPreset(
        name="structured",
        temperature=0.25,
        top_p=0.9,
        min_p=None,
        repeat_penalty=1.08,
        frequency_penalty=None,
        presence_penalty=None,
        num_ctx=6144,
    ),
    "prose": DecodingPreset(
        name="prose",
        temperature=0.72,
        top_p=0.92,
        min_p=0.05,
        repeat_penalty=1.18,
        frequency_penalty=0.35,
        presence_penalty=0.25,
        num_ctx=8192,
    ),
}


def is_reasoning_model(model: str | None) -> bool:
    """Devuelve True si el modelo es razonador (p. ej. `qwen3`, `qwen3.5:9b`, `deepseek-r1`, `qwq`)."""
    if not model:
        return False
    return bool(_REASONING_MODEL_RE.search(model.strip()))


def resolve_model_for_task(
    task: LLMTaskPreset | None = None,
    *,
    explicit_model: str | None = None,
    structured_model: str | None = None,
    prose_model: str | None = None,
) -> str:
    """Resuelve el modelo LLM según el tipo de tarea con fallback automático a `LLM_DEFAULT_MODEL`.

    Prioridad:
    - `task == "structured"`: `structured_model` -> `LLM_STRUCTURED_MODEL` -> `explicit_model` -> `LLM_DEFAULT_MODEL` -> `DEFAULT_MODEL`
    - `task == "prose"`:      `prose_model` -> `LLM_PROSE_MODEL` -> `explicit_model` -> `LLM_DEFAULT_MODEL` -> `DEFAULT_MODEL`
    - `task is None`:         `explicit_model` -> `LLM_DEFAULT_MODEL` -> `DEFAULT_MODEL`
    """
    default_env = (os.getenv("LLM_DEFAULT_MODEL") or "").strip()
    base_fallback = (explicit_model or "").strip() or default_env or DEFAULT_MODEL

    if task == "structured":
        return (
            (structured_model or "").strip()
            or (os.getenv("LLM_STRUCTURED_MODEL") or "").strip()
            or base_fallback
        )
    if task == "prose":
        return (
            (prose_model or "").strip()
            or (os.getenv("LLM_PROSE_MODEL") or "").strip()
            or base_fallback
        )
    return base_fallback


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


def unload_ollama_models_for_vram_hygiene(
    models: Sequence[str | None] | None = None,
    *,
    include_env_defaults: bool = False,
    base_url: str | None = None,
    timeout: float = 2.0,
) -> list[str]:
    """Envía `keep_alive: 0` a Ollama para todos los modelos configurados (o indicados) para liberar VRAM.

    Se ejecuta entre cambios de modelo (`structured` <-> `prose`), al finalizar la etapa `script`
    y antes de cargar modelos GPU de `audio` (Kokoro/faster-whisper) o `video` (imágenes/NVENC).
    """
    load_dotenv()
    resolved_base = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or ""
    if not _is_local_base_url(resolved_base):
        return []

    raw_candidates: list[str | None] = []
    if models is not None:
        raw_candidates.extend(models)
    if models is None or include_env_defaults:
        raw_candidates.extend(
            [
                os.getenv("LLM_PROSE_MODEL"),
                os.getenv("LLM_STRUCTURED_MODEL"),
                os.getenv("LLM_DEFAULT_MODEL"),
            ]
        )

    unique_models: list[str] = []
    seen: set[str] = set()
    for cand in raw_candidates:
        cleaned = (cand or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_models.append(cleaned)

    unloaded: list[str] = []
    for m in unique_models:
        if unload_ollama_model(model=m, base_url=resolved_base, timeout=timeout):
            unloaded.append(m)
    return unloaded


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


def _env_bool(name: str, *, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _estimate_prompt_tokens(messages: list[dict[str, str]]) -> tuple[int, int]:
    """Devuelve `(prompt_chars, estimated_prompt_tokens)` usando `len(prompt) // 4`."""
    prompt_chars = sum(len(msg.get("content") or "") for msg in messages)
    return prompt_chars, prompt_chars // 4


def _resolve_prose_num_ctx(
    estimated_prompt_tokens: int,
    max_output_tokens: int | None,
    configured_num_ctx: int | None,
) -> int:
    """Escala `num_ctx` dinámicamente para `prose`: `min(8192, max(4096, est_prompt + max_out + 512))`."""
    prose_cap = DECODING_PRESETS["prose"].num_ctx
    cap = min(configured_num_ctx, prose_cap) if configured_num_ctx is not None else prose_cap
    floor = min(4096, cap)
    out_budget = max_output_tokens if max_output_tokens is not None else 1024
    return min(cap, max(floor, estimated_prompt_tokens + out_budget + 512))


def _is_context_length_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "context length" in msg or "prompt is longer" in msg or "maximum context" in msg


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


def strip_think_blocks(text: str) -> str:
    """Sanitizador determinístico que elimina cualquier bloque `<think>...</think>` (cerrado o truncado)."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = _THINK_STRAY_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


def _strip_think_blocks(text: str) -> str:
    return strip_think_blocks(text)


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
    sanitized_text = strip_think_blocks(raw_text)
    direct = _try_parse_json(sanitized_text)
    if direct is not None:
        return direct

    for match in _FENCE_RE.finditer(sanitized_text):
        parsed = _try_parse_json(match.group(1))
        if parsed is not None:
            return parsed

    decoder = json.JSONDecoder()
    for variant in (sanitized_text, _strip_trailing_commas(sanitized_text)):
        for idx, ch in enumerate(variant):
            if ch not in "{[":
                continue
            try:
                parsed, _ = decoder.raw_decode(variant, idx)
                return parsed
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("No se encontró un bloque JSON válido en la respuesta.", sanitized_text, 0)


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
        structured_model: str | None = None,
        prose_model: str | None = None,
        default_task_type: LLMTaskPreset | None = None,
        disable_thinking: bool | None = None,
        max_tokens: int | None = None,
        num_ctx: int | None = None,
        max_json_retries: int = DEFAULT_MAX_JSON_RETRIES,
        max_empty_retries: int = DEFAULT_MAX_EMPTY_RETRIES,
        timeout: float = 120.0,
        keep_alive: str | int | None = None,
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or None
        self.model = resolve_model_for_task(None, explicit_model=model)
        self.structured_model = resolve_model_for_task(
            "structured",
            explicit_model=model,
            structured_model=structured_model,
        )
        self.prose_model = resolve_model_for_task(
            "prose",
            explicit_model=model,
            prose_model=prose_model,
        )
        self.default_task_type = default_task_type
        self.disable_thinking = (
            disable_thinking if disable_thinking is not None else _env_bool("LLM_DISABLE_THINKING", default=True)
        )
        self._ollama_supports_think = True
        self._active_ollama_model: str | None = None
        self.max_tokens = max_tokens if max_tokens is not None else _env_int("LLM_MAX_TOKENS")
        self.num_ctx = num_ctx if num_ctx is not None else _env_int("LLM_NUM_CTX")
        self.max_json_retries = max(0, max_json_retries)
        self.max_empty_retries = max(0, max_empty_retries)
        self.timeout = timeout
        self.keep_alive: str | int | None = (
            keep_alive if keep_alive is not None else (os.getenv("OLLAMA_KEEP_ALIVE") or None)
        )
        self.input_cost_per_1m = input_cost_per_1m if input_cost_per_1m is not None else _env_float("LLM_INPUT_COST_PER_1M")
        self.output_cost_per_1m = output_cost_per_1m if output_cost_per_1m is not None else _env_float("LLM_OUTPUT_COST_PER_1M")
        self._logger = get_logger(__name__)
        self._use_custom_client = client is not None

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

    def _use_native_ollama_chat(self) -> bool:
        """Usa el endpoint nativo `/api/chat` de Ollama para hosts locales cuando no hay cliente mock inyectado."""
        return _is_local_base_url(self.base_url) and not self._use_custom_client

    def _ollama_chat_endpoint(self) -> str:
        parsed = urlparse(self.base_url or "")
        return f"{parsed.scheme}://{parsed.netloc}/api/chat"

    def resolve_model(self, task_type: LLMTaskPreset | None = None) -> str:
        """Devuelve el modelo efectivo para `task_type` (`structured`, `prose` o por defecto)."""
        effective_task = task_type or self.default_task_type
        if effective_task == "structured":
            return self.structured_model
        if effective_task == "prose":
            return self.prose_model
        return self.model

    def unload_active_models(self, *, timeout: float = 2.0) -> list[str]:
        """Descarga de VRAM (`keep_alive: 0`) el modelo Ollama activo o los modelos duales usados."""
        if not _is_local_base_url(self.base_url):
            return []
        targets: list[str] = []
        if self._active_ollama_model:
            targets.append(self._active_ollama_model)
        else:
            targets.extend([self.prose_model, self.structured_model, self.model])
        unloaded = unload_ollama_models_for_vram_hygiene(
            targets,
            base_url=self.base_url,
            timeout=timeout,
        )
        self._active_ollama_model = None
        return unloaded

    def _call_ollama_native_chat(
        self,
        messages: list[dict[str, str]],
        *,
        model_name: str,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        top_p: float | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        local_num_ctx: int | None = None,
        include_think_false: bool = False,
        seed: int | None = None,
        prompt_chars: int = 0,
        est_tokens: int = 0,
    ) -> Any:
        endpoint = self._ollama_chat_endpoint()
        options: dict[str, Any] = {"temperature": temperature}
        if local_num_ctx is not None:
            options["num_ctx"] = local_num_ctx
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if top_p is not None:
            options["top_p"] = top_p
        if min_p is not None:
            options["min_p"] = min_p
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty
        if seed is not None:
            options["seed"] = seed

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        if include_think_false:
            payload["think"] = False
        if response_format is not None:
            fmt_type = response_format.get("type")
            if fmt_type == "json_schema" and isinstance(response_format.get("json_schema"), dict):
                payload["format"] = response_format["json_schema"]["schema"]
            elif fmt_type == "json_object":
                payload["format"] = "json"

        resp = httpx.post(endpoint, json=payload, timeout=self.timeout)
        if resp.status_code == 400:
            err_body: Any = None
            try:
                err_body = resp.json()
                err_msg = err_body.get("error") if isinstance(err_body, dict) else resp.text
            except Exception:
                err_msg = resp.text
            self._logger.error(
                "Ollama /api/chat HTTP 400: model=%s prompt_chars=%d est_tokens=%d num_ctx=%s max_tokens=%s error=%s",
                model_name,
                prompt_chars,
                est_tokens,
                local_num_ctx,
                max_tokens,
                err_msg,
            )
            fake_resp = SimpleNamespace(
                status_code=400,
                headers=getattr(resp, "headers", {}),
                history=[],
                next_request=None,
                request=SimpleNamespace(headers={}),
            )
            raise BadRequestError(
                f"Error code: 400 - {err_msg} (prompt_chars={prompt_chars}, est_tokens={est_tokens}, num_ctx={local_num_ctx})",
                response=fake_resp,
                body=err_body,
            )
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}
        content = msg.get("content") or ""
        done_reason = data.get("done_reason") or ("stop" if data.get("done") else None)
        return SimpleNamespace(
            model=data.get("model") or model_name,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=done_reason,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
            ),
        )

    def _call_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model_name: str,
        temperature: float,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        top_p: float | None = None,
        min_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        repeat_penalty: float | None = None,
        num_ctx_override: int | None = None,
        include_think_false: bool = False,
        seed: int | None = None,
    ) -> Any:
        prompt_chars, est_tokens = _estimate_prompt_tokens(messages)
        is_local = _is_local_base_url(self.base_url)
        local_num_ctx: int | None = None
        if is_local:
            local_num_ctx = (
                num_ctx_override
                if num_ctx_override is not None
                else _resolve_local_num_ctx(messages, max_tokens, self.num_ctx)
            )

        use_native_ollama = self._use_native_ollama_chat()
        self._logger.info(
            "LLM request: model=%s endpoint=%s prompt_chars=%d est_tokens=%d max_tokens=%s num_ctx=%s",
            model_name,
            "ollama:/api/chat" if use_native_ollama else "openai:/chat/completions",
            prompt_chars,
            est_tokens,
            max_tokens,
            local_num_ctx,
        )

        if use_native_ollama:
            return self._call_ollama_native_chat(
                messages,
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                top_p=top_p,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
                local_num_ctx=local_num_ctx,
                include_think_false=include_think_false,
                seed=seed,
                prompt_chars=prompt_chars,
                est_tokens=est_tokens,
            )

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if top_p is not None:
            kwargs["top_p"] = top_p
        if frequency_penalty is not None:
            kwargs["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            kwargs["presence_penalty"] = presence_penalty
        if seed is not None:
            kwargs["seed"] = seed
        if is_local:
            local_options: dict[str, Any] = {}
            if local_num_ctx is not None:
                local_options["num_ctx"] = local_num_ctx
            if top_p is not None:
                local_options["top_p"] = top_p
            if min_p is not None:
                local_options["min_p"] = min_p
            if repeat_penalty is not None:
                local_options["repeat_penalty"] = repeat_penalty
            if seed is not None:
                local_options["seed"] = seed
            extra_body: dict[str, Any] = {}
            if local_options:
                extra_body["options"] = local_options
            if include_think_false:
                extra_body["think"] = False
            if extra_body:
                kwargs["extra_body"] = extra_body
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            return self._client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            self._logger.error(
                "LLM HTTP 400: model=%s prompt_chars=%d est_tokens=%d num_ctx=%s max_tokens=%s error=%s",
                model_name,
                prompt_chars,
                est_tokens,
                local_num_ctx,
                max_tokens,
                exc,
            )
            raise

    def _call_with_format_fallback(
        self,
        messages: list[dict[str, str]],
        *,
        model_name: str,
        temperature: float,
        max_tokens: int | None,
        json_schema: type[BaseModel] | None,
        top_p: float | None = None,
        min_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        repeat_penalty: float | None = None,
        num_ctx_override: int | None = None,
        seed: int | None = None,
    ) -> Any:
        want_think_false = (
            _is_local_base_url(self.base_url)
            and self.disable_thinking
            and self._ollama_supports_think
            and is_reasoning_model(model_name)
        )
        has_optional_sampling = any(
            v is not None
            for v in (top_p, min_p, frequency_penalty, presence_penalty, repeat_penalty, seed)
        )

        def _invoke(fmt: dict[str, Any] | None, *, allow_think: bool, allow_optional: bool) -> Any:
            return self._call_completion(
                messages,
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=fmt,
                top_p=top_p if allow_optional else None,
                min_p=min_p if allow_optional else None,
                frequency_penalty=frequency_penalty if allow_optional else None,
                presence_penalty=presence_penalty if allow_optional else None,
                repeat_penalty=repeat_penalty if allow_optional else None,
                num_ctx_override=num_ctx_override,
                include_think_false=allow_think,
                seed=seed if allow_optional else None,
            )

        if json_schema is None:
            try:
                return _invoke(None, allow_think=want_think_false, allow_optional=True)
            except BadRequestError as exc:
                if _is_context_length_error(exc):
                    raise
                if want_think_false:
                    self._ollama_supports_think = False
                    self._logger.debug("Ollama rechazó `think: false`; reintentando sin `think`.")
                    try:
                        return _invoke(None, allow_think=False, allow_optional=True)
                    except BadRequestError as exc2:
                        if _is_context_length_error(exc2) or not has_optional_sampling:
                            raise
                if not has_optional_sampling:
                    raise
                self._logger.debug(
                    "Endpoint rechazó parámetros de muestreo opcionales; reintentando sin ellos."
                )
                return _invoke(None, allow_think=False, allow_optional=False)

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
                return _invoke(fmt, allow_think=want_think_false, allow_optional=True)
            except BadRequestError as exc:
                if _is_context_length_error(exc):
                    raise
                last_bad_request = exc
                if want_think_false:
                    self._ollama_supports_think = False
                    want_think_false = False
                    self._logger.debug("Ollama rechazó `think: false`; reintentando formato actual sin `think`.")
                    try:
                        return _invoke(fmt, allow_think=False, allow_optional=True)
                    except BadRequestError as exc_no_think:
                        if _is_context_length_error(exc_no_think):
                            raise
                        last_bad_request = exc_no_think
                if idx == len(formats) - 1:
                    if has_optional_sampling:
                        self._logger.debug(
                            "Endpoint rechazó parámetros de muestreo opcionales; reintentando sin ellos."
                        )
                        return _invoke(None, allow_think=False, allow_optional=False)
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
        temperature: float | None = None,
        max_tokens: int | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        repeat_penalty: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        task_type: LLMTaskPreset | None = None,
    ) -> LLMResponse:
        effective_task = task_type or self.default_task_type
        preset = DECODING_PRESETS.get(effective_task) if effective_task is not None else None
        target_model = self.resolve_model(effective_task)
        is_local = _is_local_base_url(self.base_url)

        eff_temperature = (
            temperature
            if temperature is not None
            else (preset.temperature if preset is not None else 0.7)
        )
        eff_top_p = top_p if top_p is not None else (preset.top_p if preset is not None else None)
        eff_min_p = min_p if min_p is not None else (preset.min_p if preset is not None else None)
        eff_repeat_penalty = (
            repeat_penalty
            if repeat_penalty is not None
            else (preset.repeat_penalty if preset is not None else None)
        )
        eff_frequency_penalty = (
            frequency_penalty
            if frequency_penalty is not None
            else (preset.frequency_penalty if (preset is not None and not is_local) else None)
        )
        eff_presence_penalty = (
            presence_penalty
            if presence_penalty is not None
            else (preset.presence_penalty if (preset is not None and not is_local) else None)
        )
        # Higiene de VRAM al alternar entre modelos duales (`structured` <-> `prose`) en Ollama local
        if is_local and self._active_ollama_model and self._active_ollama_model != target_model:
            self._logger.info(
                "Cambio de modelo Ollama (%s -> %s): descargando modelo previo de VRAM (`keep_alive: 0`).",
                self._active_ollama_model,
                target_model,
            )
            unload_ollama_model(model=self._active_ollama_model, base_url=self.base_url)
        if is_local:
            self._active_ollama_model = target_model

        system_content = system
        if json_schema is not None:
            schema_json = json.dumps(
                json_schema.model_json_schema(),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            system_content = f"{system}\n\nJSON_SCHEMA:\n{schema_json}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ]

        total_input_tokens = 0
        total_output_tokens = 0
        used_model = target_model
        last_raw = ""
        last_finish_reason: str | None = None
        last_error: Exception | None = None

        max_attempts = (self.max_empty_retries + 1) if json_schema is None else (self.max_json_retries + 1)
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        eff_num_ctx_override: int | None = None
        if preset is not None and is_local:
            _, est_prompt_tokens = _estimate_prompt_tokens(messages)
            if preset.name == "prose":
                eff_num_ctx_override = _resolve_prose_num_ctx(
                    est_prompt_tokens,
                    effective_max_tokens,
                    self.num_ctx,
                )
            else:
                eff_num_ctx_override = max(
                    preset.num_ctx,
                    est_prompt_tokens + (effective_max_tokens or 1024) + 512,
                )

        for attempt in range(1, max_attempts + 1):
            completion = self._call_with_format_fallback(
                messages,
                model_name=target_model,
                temperature=eff_temperature,
                max_tokens=effective_max_tokens,
                json_schema=json_schema,
                top_p=eff_top_p,
                min_p=eff_min_p,
                frequency_penalty=eff_frequency_penalty,
                presence_penalty=eff_presence_penalty,
                repeat_penalty=eff_repeat_penalty,
                num_ctx_override=eff_num_ctx_override,
                seed=seed,
            )

            first_choice = completion.choices[0] if completion.choices else None
            raw_content = (first_choice.message.content or "") if first_choice is not None else ""
            finish_reason = getattr(first_choice, "finish_reason", None) if first_choice is not None else None
            raw_text = strip_think_blocks(raw_content)
            last_raw = raw_text
            last_finish_reason = finish_reason
            used_model = getattr(completion, "model", None) or target_model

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
