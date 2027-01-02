"""Interfaz y adaptador para proveedores LLM compatibles con la API de OpenAI.

Soporta de forma uniforme Ollama (http://localhost:11434/v1), OpenRouter,
OpenAI, DeepSeek, Groq y cualquier otro endpoint OpenAI-compatible mediante
variables de entorno (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_DEFAULT_MODEL`).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TypeVar
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values, find_dotenv, load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from src.utils import get_logger

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_MAX_JSON_RETRIES = 2
DEFAULT_MAX_EMPTY_RETRIES = 2
DEFAULT_LOCAL_MIN_NUM_CTX = 8192
DEFAULT_OLLAMA_MAX_CTX = 16384
# Modelos locales >= 12B (ej. `gemma3:12b`) no entran completos en 8 GB de VRAM: más contexto = más capas en CPU.
LARGE_OLLAMA_CTX_CAP_PARAMS_B = 12.0
DEFAULT_LARGE_OLLAMA_MAX_CTX = 8192
DEFAULT_OLLAMA_CTX_TIERS: tuple[int, ...] = (8192, 12288, 16384)
DEFAULT_OLLAMA_SAFETY_MARGIN = 512
DEFAULT_OLLAMA_PRESSURE_WARN_RATIO = 0.70
DEFAULT_OLLAMA_CHUNK_TIMEOUT_SEC = 90.0
DEFAULT_OLLAMA_TOTAL_TIMEOUT_SEC = 480.0
DEFAULT_OLLAMA_REQUEST_TIMEOUT_SEC = DEFAULT_OLLAMA_TOTAL_TIMEOUT_SEC
DEFAULT_REMOTE_REQUEST_TIMEOUT_SEC = 120.0
DEFAULT_OLLAMA_VRAM_RELEASE_TIMEOUT_SEC = 10.0
DEFAULT_LOCAL_NUM_CTX_STEP = 4096
DEFAULT_LOCAL_CTX_SAFETY_MARGIN = 512
DEFAULT_LOCAL_FALLBACK_OUTPUT_TOKENS = 2048

# Presupuesto acotado para regeneración de una sola escena (`SceneRegenerationOutput`).
SCENE_REGEN_SCHEMA_NAME = "SceneRegenerationOutput"
SCENE_REGEN_INITIAL_MAX_TOKENS = 2048
SCENE_REGEN_RETRY_MAX_TOKENS = 3072
SCENE_REGEN_MAX_TOKENS_CAP = 4096

# Tarifas orientativas en USD por 1M de tokens: (input, output).
# Los modelos locales o desconocidos se estiman en 0.0 USD salvo override por env/constructor.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "deepseek-chat": (0.27, 1.10),
}

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_OPEN_FENCE_PREFIX_RE = re.compile(r"^\s*```(?:json)?\s*", re.IGNORECASE)
_CLOSE_FENCE_SUFFIX_RE = re.compile(r"\s*```\s*$")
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
        num_ctx=8192,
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


@dataclass(frozen=True, slots=True)
class ModelResolution:
    """Modelo elegido para un tipo de tarea y de dónde salió (`config`, `env` o `default`)."""

    model: str
    origin: Literal["config", "env", "default"]
    key: str


def explain_model_for_task(
    task: LLMTaskPreset | None = None,
    *,
    explicit_model: str | None = None,
    structured_model: str | None = None,
    prose_model: str | None = None,
) -> ModelResolution:
    """Resuelve el modelo LLM según el tipo de tarea e informa qué campo o variable lo definió.

    Prioridad:
    - `task == "structured"`: `structured_model` -> `LLM_STRUCTURED_MODEL` -> `explicit_model` -> `LLM_DEFAULT_MODEL` -> `DEFAULT_MODEL`
    - `task == "prose"`:      `prose_model` -> `LLM_PROSE_MODEL` -> `explicit_model` -> `LLM_DEFAULT_MODEL` -> `DEFAULT_MODEL`
    - `task is None`:         `explicit_model` -> `LLM_DEFAULT_MODEL` -> `DEFAULT_MODEL`
    """
    candidates: list[tuple[Literal["config", "env"], str, str | None]] = []
    if task == "structured":
        candidates += [
            ("config", "structured_model", structured_model),
            ("env", "LLM_STRUCTURED_MODEL", os.getenv("LLM_STRUCTURED_MODEL")),
        ]
    elif task == "prose":
        candidates += [
            ("config", "prose_model", prose_model),
            ("env", "LLM_PROSE_MODEL", os.getenv("LLM_PROSE_MODEL")),
        ]
    candidates += [
        ("config", "model", explicit_model),
        ("env", "LLM_DEFAULT_MODEL", os.getenv("LLM_DEFAULT_MODEL")),
    ]
    for origin, key, value in candidates:
        cleaned = (value or "").strip()
        if cleaned:
            return ModelResolution(model=cleaned, origin=origin, key=key)
    return ModelResolution(model=DEFAULT_MODEL, origin="default", key="DEFAULT_MODEL")


def resolve_model_for_task(
    task: LLMTaskPreset | None = None,
    *,
    explicit_model: str | None = None,
    structured_model: str | None = None,
    prose_model: str | None = None,
) -> str:
    """Devuelve solo el modelo de `explain_model_for_task` (misma prioridad)."""
    return explain_model_for_task(
        task,
        explicit_model=explicit_model,
        structured_model=structured_model,
        prose_model=prose_model,
    ).model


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


def get_ollama_loaded_models(
    *,
    base_url: str | None = None,
    timeout: float = 2.0,
) -> list[str] | None:
    """Consulta `/api/ps` en Ollama local y devuelve los modelos actualmente cargados en VRAM.

    Devuelve `None` si el endpoint no es local o si Ollama no responde.
    """
    load_dotenv()
    resolved_base = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or ""
    if not _is_local_base_url(resolved_base):
        return None

    parsed = urlparse(resolved_base)
    endpoint = f"{parsed.scheme}://{parsed.netloc}/api/ps"
    try:
        resp = httpx.get(endpoint, timeout=timeout)
        if not (200 <= resp.status_code < 300):
            return None
        data = resp.json()
        models = data.get("models") or []
        names: list[str] = []
        for entry in models:
            if isinstance(entry, dict):
                name = str(entry.get("name") or entry.get("model") or "").strip()
                if name:
                    names.append(name)
        return names
    except Exception:
        return None


def wait_for_ollama_vram_release(
    models: Sequence[str] | None = None,
    *,
    base_url: str | None = None,
    max_wait_sec: float | None = None,
    poll_interval_sec: float = 0.3,
    request_timeout: float = 2.0,
) -> bool:
    """Espera activamente consultando `/api/ps` hasta confirmar que Ollama liberó la VRAM.

    Si Ollama no es local o no está accesible, retorna de inmediato sin bloquear.
    """
    load_dotenv()
    resolved_base = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or ""
    if not _is_local_base_url(resolved_base):
        return True

    env_wait = _env_float("OLLAMA_VRAM_RELEASE_TIMEOUT_SEC")
    limit_sec = (
        max(0.0, float(max_wait_sec))
        if max_wait_sec is not None
        else (max(0.0, env_wait) if env_wait is not None else DEFAULT_OLLAMA_VRAM_RELEASE_TIMEOUT_SEC)
    )
    target_set = {m.strip().lower() for m in (models or []) if m and m.strip()}
    logger = get_logger(__name__)
    deadline = time.monotonic() + limit_sec

    while True:
        loaded = get_ollama_loaded_models(base_url=resolved_base, timeout=request_timeout)
        if loaded is None:
            # Ollama no está corriendo o no expone /api/ps: no bloquear.
            return True
        if not target_set:
            still_loaded = loaded
        else:
            still_loaded = [
                m for m in loaded
                if m.lower() in target_set or m.split(":")[0].lower() in {t.split(":")[0] for t in target_set}
            ]
        if not still_loaded:
            logger.info("Ollama VRAM verificada libre vía `/api/ps` (0 modelos residentes).")
            return True
        if time.monotonic() >= deadline:
            logger.warning(
                "Timeout (%.1fs) esperando liberación de VRAM en Ollama; aún residentes: %s",
                limit_sec,
                ", ".join(still_loaded),
            )
            return False
        time.sleep(max(0.05, poll_interval_sec))


def unload_ollama_models_for_vram_hygiene(
    models: Sequence[str | None] | None = None,
    *,
    include_env_defaults: bool = False,
    base_url: str | None = None,
    timeout: float = 2.0,
    verify_release: bool = True,
    max_wait_sec: float | None = None,
) -> list[str]:
    """Envía `keep_alive: 0` a Ollama para todos los modelos configurados/residentes y verifica liberación de VRAM.

    Se ejecuta entre cambios de modelo (`structured` <-> `prose`), al finalizar la etapa `script`
    (tanto en éxito como en error) y antes de cargar Whisper o lanzar `h264_nvenc`.
    """
    load_dotenv()
    resolved_base = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or ""
    if not _is_local_base_url(resolved_base):
        return []

    raw_candidates: list[str | None] = []
    # Incluir también cualquier modelo actualmente residente en `/api/ps`
    currently_loaded = get_ollama_loaded_models(base_url=resolved_base, timeout=timeout)
    if currently_loaded:
        raw_candidates.extend(currently_loaded)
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

    if verify_release and (unloaded or currently_loaded):
        wait_for_ollama_vram_release(
            unloaded or unique_models,
            base_url=resolved_base,
            max_wait_sec=max_wait_sec,
            request_timeout=timeout,
        )
    return unloaded


class LLMTimeoutError(TimeoutError):
    """Error lanzado cuando una llamada al proveedor LLM excede el timeout configurado."""

    def __init__(self, message: str, *, partial_chars: int = 0, partial_text: str = "") -> None:
        super().__init__(message)
        self.partial_chars = int(partial_chars)
        self.partial_text = str(partial_text or "")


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


def _resolve_ollama_max_ctx(configured_num_ctx: int | None = None, model: str | None = None) -> int:
    """Resuelve el techo de `num_ctx` en Ollama. Ningún cálculo dinámico, reintento ni config de canal lo supera.

    Precedencia: `OLLAMA_MAX_NUM_CTX` > `OLLAMA_CONTEXT_LENGTH` > `OLLAMA_MAX_CTX` (nombre anterior) >
    default por tamaño de `model` (8192 si es >= 12B, 16384 en el resto).
    """
    for env_name in ("OLLAMA_MAX_NUM_CTX", "OLLAMA_CONTEXT_LENGTH"):
        env_cap = _env_int(env_name)
        if env_cap is not None and env_cap >= 1024:
            return env_cap
    env_max = _env_int("OLLAMA_MAX_CTX")
    if env_max is not None and env_max >= 1024:
        return max(DEFAULT_LOCAL_MIN_NUM_CTX, env_max)
    size_b = parse_model_size_billions(model)
    if size_b is not None and size_b >= LARGE_OLLAMA_CTX_CAP_PARAMS_B:
        return DEFAULT_LARGE_OLLAMA_MAX_CTX
    if configured_num_ctx is not None and configured_num_ctx > DEFAULT_OLLAMA_MAX_CTX:
        return configured_num_ctx
    return DEFAULT_OLLAMA_MAX_CTX


def resolve_ollama_num_ctx_and_max_tokens(
    est_tokens: int,
    max_tokens: int | None,
    *,
    configured_num_ctx: int | None = None,
    ollama_max_ctx: int | None = None,
    safety_margin: int = DEFAULT_OLLAMA_SAFETY_MARGIN,
    model: str | None = None,
) -> tuple[int, int | None]:
    """Calcula `num_ctx` dinámicamente para Ollama (8192, escalando a 12288/16384 hasta el techo de
    `_resolve_ollama_max_ctx`) y garantiza que `max_tokens` nunca exceda el espacio libre real dentro de `num_ctx`.
    """
    max_ctx_cap = (
        max(DEFAULT_LOCAL_MIN_NUM_CTX, ollama_max_ctx)
        if ollama_max_ctx is not None
        else _resolve_ollama_max_ctx(configured_num_ctx, model)
    )
    min_ctx = min(DEFAULT_LOCAL_MIN_NUM_CTX, max_ctx_cap)
    output_budget = max_tokens if max_tokens is not None else DEFAULT_LOCAL_FALLBACK_OUTPUT_TOKENS
    needed_ctx = est_tokens + output_budget + safety_margin

    chosen_ctx = max_ctx_cap
    for tier in DEFAULT_OLLAMA_CTX_TIERS:
        if tier > max_ctx_cap:
            break
        if tier >= needed_ctx:
            chosen_ctx = tier
            break
    else:
        if needed_ctx <= max_ctx_cap:
            rounded = ((needed_ctx + DEFAULT_LOCAL_NUM_CTX_STEP - 1) // DEFAULT_LOCAL_NUM_CTX_STEP) * DEFAULT_LOCAL_NUM_CTX_STEP
            chosen_ctx = min(max_ctx_cap, max(min_ctx, rounded))

    chosen_ctx = max(min_ctx, min(chosen_ctx, max_ctx_cap))

    if max_tokens is None:
        return chosen_ctx, None

    free_space = max(0, chosen_ctx - est_tokens)
    safe_free_space = max(0, chosen_ctx - est_tokens - safety_margin)
    if max_tokens > free_space:
        clamped = safe_free_space if safe_free_space >= 256 else free_space
        return chosen_ctx, max(1, clamped) if free_space > 0 else 0
    if est_tokens + max_tokens + safety_margin > chosen_ctx and safe_free_space >= 256:
        return chosen_ctx, min(max_tokens, safe_free_space)
    return chosen_ctx, max_tokens


def _resolve_prose_num_ctx(
    estimated_prompt_tokens: int,
    max_output_tokens: int | None,
    configured_num_ctx: int | None,
) -> int:
    """Escala `num_ctx` dinámicamente para `prose` respetando `num_ctx >= est_tokens + max_tokens + 512`."""
    chosen_ctx, _ = resolve_ollama_num_ctx_and_max_tokens(
        estimated_prompt_tokens,
        max_output_tokens,
        configured_num_ctx=configured_num_ctx,
    )
    return chosen_ctx


def _is_context_length_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "context length" in msg or "prompt is longer" in msg or "maximum context" in msg


def _resolve_local_num_ctx(
    messages: list[dict[str, str]],
    max_tokens: int | None,
    configured_num_ctx: int | None,
) -> int:
    _, est_tokens = _estimate_prompt_tokens(messages)
    chosen_ctx, _ = resolve_ollama_num_ctx_and_max_tokens(
        est_tokens,
        max_tokens,
        configured_num_ctx=configured_num_ctx,
    )
    return chosen_ctx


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
    cleaned = text
    while True:
        updated = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
        if updated == cleaned:
            return updated
        cleaned = updated


def _slice_outer_json_bounds(text: str) -> list[str]:
    """Extrae subcadenas desde el primer `{` al último `}` (y `[` a `]`) descartando texto previo/posterior."""
    candidates: list[str] = []
    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj > first_obj:
        candidates.append(text[first_obj : last_obj + 1])

    first_arr = text.find("[")
    last_arr = text.rfind("]")
    if first_arr != -1 and last_arr > first_arr:
        candidates.append(text[first_arr : last_arr + 1])
    return candidates


def _try_parse_json(candidate: str) -> Any | None:
    cleaned = candidate.strip()
    if not cleaned:
        return None
    for variant in (cleaned, _strip_trailing_commas(cleaned)):
        for strict_flag in (True, False):
            try:
                return json.loads(variant, strict=strict_flag)
            except json.JSONDecodeError:
                continue
    return None


def extract_json_payload(raw_text: str) -> Any:
    """Extrae y parsea el primer payload JSON válido tolerando fences markdown, texto extra y comas sobrantes."""
    sanitized_text = strip_think_blocks(raw_text)

    direct = _try_parse_json(sanitized_text)
    if direct is not None:
        return direct

    # 1. Bloques ```json ... ``` completos
    for match in _FENCE_RE.finditer(sanitized_text):
        parsed = _try_parse_json(match.group(1))
        if parsed is not None:
            return parsed

    # 2. Fence markdown sin cierre o con ruido alrededor
    unwrapped = _CLOSE_FENCE_SUFFIX_RE.sub("", _OPEN_FENCE_PREFIX_RE.sub("", sanitized_text)).strip()
    if unwrapped != sanitized_text:
        parsed = _try_parse_json(unwrapped)
        if parsed is not None:
            return parsed

    # 3. Recorte tolerante desde el primer `{` al último `}` (o `[` a `]`) + limpieza de comas finales
    for sliced in _slice_outer_json_bounds(unwrapped):
        parsed = _try_parse_json(sliced)
        if parsed is not None:
            return parsed

    # 4. Escaneo incremental con JSONDecoder.raw_decode
    # IMPORTANTE: si el payload ya arranca con `{` o `[` (JSON de nivel raíz) y falló
    # en los pasos 1-3 (típico ante truncamiento `finish_reason=length`), NO descender
    # a sub-objetos internos como `"fact_sheet": {...}` porque devolvería un hijo
    # parcial como si fuera la raíz y provocaría falsos `extra_forbidden`.
    decoder = json.JSONDecoder()
    for variant in (unwrapped, _strip_trailing_commas(unwrapped)):
        stripped_leading = variant.lstrip()
        if stripped_leading.startswith(("{", "[")):
            first_idx = len(variant) - len(stripped_leading)
            try:
                parsed, _ = decoder.raw_decode(variant, first_idx)
                return parsed
            except json.JSONDecodeError:
                continue
        for idx, ch in enumerate(variant):
            if ch not in "{[":
                continue
            prefix = variant[:idx].rstrip()
            if prefix.endswith((",", '":')):
                continue
            try:
                parsed, _ = decoder.raw_decode(variant, idx)
                return parsed
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("No se encontró un bloque JSON válido en la respuesta.", sanitized_text, 0)


def compute_retry_temperature(base_temperature: float, attempt: int) -> float:
    """Reduce progresivamente la temperatura en reintentos de schemas estructurados (ej. 0.7 -> 0.4 -> 0.2)."""
    base = max(0.0, min(2.0, float(base_temperature)))
    if attempt <= 1:
        return round(base, 3)
    if base >= 0.5:
        schedule = (0.4, 0.2, 0.1)
        idx = min(attempt - 2, len(schedule) - 1)
        return min(round(base, 3), schedule[idx])
    factors = (0.6, 0.3, 0.15)
    idx = min(attempt - 2, len(factors) - 1)
    return max(0.05, round(base * factors[idx], 3))


def _truncate_prompt_for_debug(prompt_text: str, *, head_chars: int = 1600, tail_chars: int = 800) -> str:
    if len(prompt_text) <= head_chars + tail_chars + 64:
        return prompt_text
    omitted = len(prompt_text) - head_chars - tail_chars
    return (
        f"{prompt_text[:head_chars]}\n\n"
        f"... [TRUNCATED {omitted} chars] ...\n\n"
        f"{prompt_text[-tail_chars:]}"
    )


def save_llm_debug_dump(
    debug_dir: str | Path,
    *,
    stage: str,
    attempt: int,
    model: str,
    prompt_text: str,
    raw_response: str,
    error: str,
    prompt_chars: int,
    est_tokens: int,
    num_ctx: int | None,
    max_tokens: int | None,
    temperature: float | None = None,
    schema_name: str | None = None,
    finish_reason: str | None = None,
    operation: str | None = None,
) -> Path:
    """Guarda en `<debug_dir>/<stage>_attempt_<n>.txt` metadata del prompt truncado y la respuesta cruda completa."""
    dst_dir = Path(debug_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    safe_stage = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (stage or "llm").strip()) or "llm"
    dst = dst_dir / f"{safe_stage}_attempt_{attempt}.txt"

    header_lines = [
        f"stage: {stage}",
        f"operation: {operation or 'unknown'}",
        f"attempt: {attempt}",
        f"model: {model}",
        f"schema: {schema_name or 'text'}",
        f"temperature: {temperature}",
        f"prompt_chars: {prompt_chars}",
        f"est_tokens: {est_tokens}",
        f"num_ctx: {num_ctx}",
        f"max_tokens: {max_tokens}",
        f"finish_reason: {finish_reason or 'unknown'}",
        f"error: {error}",
    ]
    body = (
        "=== METADATA ===\n"
        + "\n".join(header_lines)
        + "\n\n=== PROMPT (truncated) ===\n"
        + _truncate_prompt_for_debug(prompt_text)
        + "\n\n=== RAW_RESPONSE (full) ===\n"
        + (raw_response or "")
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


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
        timeout: float | None = None,
        chunk_timeout: float | None = None,
        keep_alive: str | int | None = None,
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        debug_dir: str | Path | None = None,
        debug_stage: str = "llm",
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url if base_url is not None else os.getenv("LLM_BASE_URL")) or None
        is_local_host = _is_local_base_url(self.base_url)
        if timeout is not None:
            resolved_timeout = float(timeout)
        else:
            ollama_total_env = (
                (_env_float("OLLAMA_TIMEOUT_SECONDS") or _env_float("OLLAMA_REQUEST_TIMEOUT_SEC"))
                if is_local_host
                else None
            )
            generic_env_to = _env_float("LLM_REQUEST_TIMEOUT_SEC")
            if ollama_total_env is not None and ollama_total_env > 0:
                resolved_timeout = ollama_total_env
            elif generic_env_to is not None and generic_env_to > 0:
                resolved_timeout = generic_env_to
            else:
                resolved_timeout = (
                    DEFAULT_OLLAMA_TOTAL_TIMEOUT_SEC if is_local_host else DEFAULT_REMOTE_REQUEST_TIMEOUT_SEC
                )
        if chunk_timeout is not None:
            resolved_chunk_timeout = float(chunk_timeout)
        else:
            chunk_env_to = _env_float("OLLAMA_CHUNK_TIMEOUT_SECONDS") if is_local_host else None
            resolved_chunk_timeout = (
                chunk_env_to
                if (chunk_env_to is not None and chunk_env_to > 0)
                else DEFAULT_OLLAMA_CHUNK_TIMEOUT_SEC
            )
        self.ollama_chunk_timeout = (
            min(resolved_chunk_timeout, resolved_timeout) if resolved_timeout > 0 else resolved_chunk_timeout
        )
        self.model = resolve_model_for_task(None, explicit_model=model)
        self.model_resolutions: dict[LLMTaskPreset, ModelResolution] = {
            "structured": explain_model_for_task(
                "structured",
                explicit_model=model,
                structured_model=structured_model,
            ),
            "prose": explain_model_for_task(
                "prose",
                explicit_model=model,
                prose_model=prose_model,
            ),
        }
        self.structured_model = self.model_resolutions["structured"].model
        self.prose_model = self.model_resolutions["prose"].model
        self._configured_model = (model or "").strip() or None
        self._base_url_is_explicit = base_url is not None
        self.default_task_type = default_task_type
        self.disable_thinking = (
            disable_thinking if disable_thinking is not None else _env_bool("LLM_DISABLE_THINKING", default=True)
        )
        self._ollama_supports_think = True
        self._active_ollama_model: str | None = None
        # Etiqueta de la llamada en curso (ej. `generate_scene_5`) para logs, timeouts y volcados de debug.
        self._operation: str = "unknown"
        self.max_tokens = max_tokens if max_tokens is not None else _env_int("LLM_MAX_TOKENS")
        self.num_ctx = num_ctx if num_ctx is not None else _env_int("LLM_NUM_CTX")
        self.max_json_retries = max(0, max_json_retries)
        self.max_empty_retries = max(0, max_empty_retries)
        self.timeout = resolved_timeout
        self.keep_alive: str | int | None = (
            keep_alive if keep_alive is not None else (os.getenv("OLLAMA_KEEP_ALIVE") or None)
        )
        self.input_cost_per_1m = input_cost_per_1m if input_cost_per_1m is not None else _env_float("LLM_INPUT_COST_PER_1M")
        self.output_cost_per_1m = output_cost_per_1m if output_cost_per_1m is not None else _env_float("LLM_OUTPUT_COST_PER_1M")
        self.debug_dir: Path | None = Path(debug_dir) if debug_dir is not None else None
        self.debug_stage: str = debug_stage
        self._logger = get_logger(__name__)
        self._use_custom_client = client is not None

        if client is not None:
            self._client = client
        else:
            resolved_key = api_key if api_key is not None else os.getenv("LLM_API_KEY")
            if not resolved_key:
                if is_local_host:
                    resolved_key = "ollama"
                else:
                    raise ValueError("Falta configurar `LLM_API_KEY` para el endpoint remoto.")
            self._client = OpenAI(
                api_key=resolved_key,
                base_url=self.base_url,
                timeout=resolved_timeout,
            )

    def set_debug_context(
        self,
        *,
        debug_dir: str | Path | None = None,
        stage: str | None = None,
    ) -> None:
        """Configura el directorio `job_dir/debug/` y etiqueta de etapa para volcados automáticos ante error."""
        if debug_dir is not None:
            self.debug_dir = Path(debug_dir)
        if stage is not None:
            self.debug_stage = stage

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

    def unload_active_models(self, *, timeout: float = 2.0, verify_release: bool = True) -> list[str]:
        """Descarga de VRAM (`keep_alive: 0`) el modelo Ollama activo o los modelos duales usados y verifica `/api/ps`."""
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
            verify_release=verify_release,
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
            "stream": True,
            "options": options,
        }
        # Nunca enviar `keep_alive: 0` dentro de una llamada sucesiva de `/api/chat`:
        # la descarga de VRAM se hace explícitamente al final de toda la etapa (`unload_active_models`).
        if self.keep_alive is not None and str(self.keep_alive).strip() != "0":
            payload["keep_alive"] = self.keep_alive
        if include_think_false:
            payload["think"] = False
        if response_format is not None:
            fmt_type = response_format.get("type")
            if fmt_type == "json_schema" and isinstance(response_format.get("json_schema"), dict):
                payload["format"] = response_format["json_schema"]["schema"]
            elif fmt_type == "json_object":
                payload["format"] = "json"

        chunk_timeout_s = max(0.05, float(self.ollama_chunk_timeout))
        total_timeout_s = max(chunk_timeout_s, float(self.timeout))
        http_timeout = httpx.Timeout(
            connect=min(10.0, chunk_timeout_s),
            read=chunk_timeout_s,
            write=min(30.0, chunk_timeout_s),
            pool=min(10.0, chunk_timeout_s),
        )
        content_parts: list[str] = []
        final_chunk: dict[str, Any] = {}
        req_started_at = time.monotonic()

        try:
            with httpx.stream("POST", endpoint, json=payload, timeout=http_timeout) as resp:
                if resp.status_code == 400:
                    raw_err_bytes = resp.read()
                    err_text = raw_err_bytes.decode("utf-8", errors="replace") if raw_err_bytes else ""
                    err_body: Any = None
                    try:
                        err_body = json.loads(err_text)
                        err_msg = err_body.get("error") if isinstance(err_body, dict) else err_text
                    except Exception:
                        err_msg = err_text
                    self._logger.error(
                        "Ollama /api/chat HTTP 400: operation=%s model=%s prompt_chars=%d est_tokens=%d num_ctx=%s max_tokens=%s error=%s",
                        self._operation,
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

                for raw_line in resp.iter_lines():
                    elapsed_total = time.monotonic() - req_started_at
                    if elapsed_total > total_timeout_s:
                        partial_text = "".join(content_parts)
                        self._logger.error(
                            "Ollama /api/chat TOTAL TIMEOUT (%.1fs > %.1fs): operation=%s model=%s partial_chars=%d "
                            "prompt_chars=%d est_tokens=%d num_ctx=%s max_tokens=%s",
                            elapsed_total,
                            total_timeout_s,
                            self._operation,
                            model_name,
                            len(partial_text),
                            prompt_chars,
                            est_tokens,
                            local_num_ctx,
                            max_tokens,
                        )
                        raise LLMTimeoutError(
                            f"Ollama /api/chat excedió el timeout total de {total_timeout_s:.1f}s para `{model_name}` "
                            f"(operation={self._operation}, partial_chars={len(partial_text)}, prompt_chars={prompt_chars}, est_tokens={est_tokens}, num_ctx={local_num_ctx}).",
                            partial_chars=len(partial_text),
                            partial_text=partial_text,
                        )
                    line = (raw_line or "").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if isinstance(chunk, dict):
                        msg_chunk = chunk.get("message") or {}
                        piece = msg_chunk.get("content") or ""
                        if piece:
                            content_parts.append(str(piece))
                        if chunk.get("done") is True:
                            final_chunk = chunk
                            break
        except LLMTimeoutError:
            raise
        except httpx.TimeoutException as exc:
            partial_text = "".join(content_parts)
            elapsed_total = time.monotonic() - req_started_at
            self._logger.error(
                "Ollama /api/chat CHUNK TIMEOUT (chunk=%.1fs, total=%.1fs, elapsed=%.1fs): "
                "operation=%s model=%s partial_chars=%d prompt_chars=%d est_tokens=%d num_ctx=%s max_tokens=%s",
                chunk_timeout_s,
                total_timeout_s,
                elapsed_total,
                self._operation,
                model_name,
                len(partial_text),
                prompt_chars,
                est_tokens,
                local_num_ctx,
                max_tokens,
            )
            raise LLMTimeoutError(
                f"Ollama /api/chat excedió el timeout de chunk ({chunk_timeout_s:.1f}s; total={total_timeout_s:.1f}s) "
                f"para `{model_name}` (operation={self._operation}, partial_chars={len(partial_text)}, prompt_chars={prompt_chars}, "
                f"est_tokens={est_tokens}, num_ctx={local_num_ctx}).",
                partial_chars=len(partial_text),
                partial_text=partial_text,
            ) from exc

        content = "".join(content_parts)
        done_reason = final_chunk.get("done_reason") or ("stop" if final_chunk.get("done") else None)
        load_s = float(final_chunk.get("load_duration") or 0) / 1e9
        prompt_eval_s = float(final_chunk.get("prompt_eval_duration") or 0) / 1e9
        eval_s = float(final_chunk.get("eval_duration") or 0) / 1e9
        eval_tokens = int(final_chunk.get("eval_count") or 0)
        tok_per_s = (eval_tokens / eval_s) if eval_s > 0 else 0.0
        self._logger.info(
            "Ollama /api/chat OK: operation=%s model=%s load_s=%.2f prompt_eval_s=%.2f eval_tokens=%d tok_per_s=%.1f done_reason=%s",
            self._operation,
            final_chunk.get("model") or model_name,
            load_s,
            prompt_eval_s,
            eval_tokens,
            tok_per_s,
            done_reason or "unknown",
        )
        return SimpleNamespace(
            model=final_chunk.get("model") or model_name,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=done_reason,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=int(final_chunk.get("prompt_eval_count") or 0),
                completion_tokens=eval_tokens,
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
        effective_max_tokens = max_tokens
        if is_local:
            resolved_ctx, clamped_max_tokens = resolve_ollama_num_ctx_and_max_tokens(
                est_tokens,
                max_tokens,
                configured_num_ctx=self.num_ctx,
                model=model_name,
            )
            if num_ctx_override is not None:
                local_num_ctx = min(
                    max(resolved_ctx, num_ctx_override),
                    _resolve_ollama_max_ctx(self.num_ctx, model_name),
                )
                if effective_max_tokens is not None:
                    free_space = max(0, local_num_ctx - est_tokens)
                    if effective_max_tokens > free_space:
                        safe_free = max(0, local_num_ctx - est_tokens - DEFAULT_OLLAMA_SAFETY_MARGIN)
                        effective_max_tokens = (
                            safe_free if safe_free >= 256 else (max(1, free_space) if free_space > 0 else 0)
                        )
            else:
                local_num_ctx = resolved_ctx
                effective_max_tokens = clamped_max_tokens

            if max_tokens is not None and effective_max_tokens != max_tokens:
                self._logger.warning(
                    "Ollama max_tokens ajustado de %d a %s para respetar espacio libre en num_ctx=%d (est_tokens=%d).",
                    max_tokens,
                    effective_max_tokens,
                    local_num_ctx,
                    est_tokens,
                )
            if local_num_ctx > 0 and est_tokens > int(local_num_ctx * DEFAULT_OLLAMA_PRESSURE_WARN_RATIO):
                self._logger.warning(
                    "Ollama context pressure alto: est_tokens=%d excede el 70%% de num_ctx=%d (%.1f%%, prompt_chars=%d, max_tokens=%s).",
                    est_tokens,
                    local_num_ctx,
                    (est_tokens / local_num_ctx) * 100.0,
                    prompt_chars,
                    effective_max_tokens,
                )

        use_native_ollama = self._use_native_ollama_chat()
        self._logger.info(
            "LLM request: operation=%s model=%s endpoint=%s prompt_chars=%d est_tokens=%d max_tokens=%s num_ctx=%s",
            self._operation,
            model_name,
            "ollama:/api/chat" if use_native_ollama else "openai:/chat/completions",
            prompt_chars,
            est_tokens,
            effective_max_tokens,
            local_num_ctx,
        )

        if use_native_ollama:
            return self._call_ollama_native_chat(
                messages,
                model_name=model_name,
                temperature=temperature,
                max_tokens=effective_max_tokens,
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
        if effective_max_tokens is not None:
            kwargs["max_tokens"] = effective_max_tokens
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
                "LLM HTTP 400: operation=%s model=%s prompt_chars=%d est_tokens=%d num_ctx=%s max_tokens=%s error=%s",
                self._operation,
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
        operation: str | None = None,
    ) -> LLMResponse:
        effective_task = task_type or self.default_task_type
        self._operation = operation or (json_schema.__name__ if json_schema is not None else "text")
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

        base_messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ]
        messages: list[dict[str, str]] = list(base_messages)

        total_input_tokens = 0
        total_output_tokens = 0
        used_model = target_model
        last_raw = ""
        last_finish_reason: str | None = None
        last_error: Exception | None = None

        max_attempts = (self.max_empty_retries + 1) if json_schema is None else (self.max_json_retries + 1)
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        is_scene_regen_schema = (
            json_schema is not None and json_schema.__name__ == SCENE_REGEN_SCHEMA_NAME
        )
        if is_scene_regen_schema:
            if effective_max_tokens is None or effective_max_tokens > SCENE_REGEN_INITIAL_MAX_TOKENS:
                effective_max_tokens = SCENE_REGEN_INITIAL_MAX_TOKENS

        eff_num_ctx_override: int | None = None
        if is_local:
            _, est_prompt_tokens = _estimate_prompt_tokens(messages)
            eff_num_ctx_override, effective_max_tokens = resolve_ollama_num_ctx_and_max_tokens(
                est_prompt_tokens,
                effective_max_tokens,
                configured_num_ctx=self.num_ctx,
                model=target_model,
            )

        for attempt in range(1, max_attempts + 1):
            attempt_temperature = (
                compute_retry_temperature(eff_temperature, attempt)
                if json_schema is not None
                else eff_temperature
            )
            if json_schema is not None and attempt > 1:
                self._logger.info(
                    "Reintento estructurado %d/%d para %s con temperature backoff: %.2f -> %.2f",
                    attempt,
                    max_attempts,
                    json_schema.__name__,
                    eff_temperature,
                    attempt_temperature,
                )

            cur_prompt_chars, cur_est_tokens = _estimate_prompt_tokens(messages)
            combined_prompt_for_debug = "\n\n".join(
                f"[{m.get('role', 'msg').upper()}]\n{m.get('content', '')}" for m in messages
            )

            timeout_retries_used = 0
            while True:
                try:
                    completion = self._call_with_format_fallback(
                        messages,
                        model_name=target_model,
                        temperature=attempt_temperature,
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
                    break
                except Exception as call_exc:
                    partial_chars_emitted = int(getattr(call_exc, "partial_chars", 0) or 0)
                    partial_text_emitted = str(getattr(call_exc, "partial_text", "") or "")
                    if self.debug_dir is not None:
                        stage_tag = (
                            f"{self.debug_stage}_{json_schema.__name__}"
                            if json_schema is not None
                            else self.debug_stage
                        )
                        save_llm_debug_dump(
                            self.debug_dir,
                            operation=self._operation,
                            stage=stage_tag,
                            attempt=attempt + timeout_retries_used,
                            model=target_model,
                            prompt_text=combined_prompt_for_debug,
                            raw_response=partial_text_emitted,
                            error=f"{type(call_exc).__name__}: {call_exc}",
                            prompt_chars=cur_prompt_chars,
                            est_tokens=cur_est_tokens,
                            num_ctx=eff_num_ctx_override,
                            max_tokens=effective_max_tokens,
                            temperature=attempt_temperature,
                            schema_name=json_schema.__name__ if json_schema is not None else None,
                        )
                    if (
                        isinstance(call_exc, (LLMTimeoutError, TimeoutError))
                        and json_schema is not None
                        and timeout_retries_used < 1
                    ):
                        timeout_retries_used += 1
                        self._logger.warning(
                            "Timeout en llamada estructurada (operation=%s, %s, model=%s, partial_chars=%d antes de cortarse); "
                            "ejecutando 1 reintento automático...",
                            self._operation,
                            json_schema.__name__,
                            target_model,
                            partial_chars_emitted,
                        )
                        continue
                    raise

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
                if self.debug_dir is not None:
                    save_llm_debug_dump(
                        self.debug_dir,
                        operation=self._operation,
                        stage=self.debug_stage,
                        attempt=attempt,
                        model=used_model,
                        prompt_text=combined_prompt_for_debug,
                        raw_response=raw_content,
                        error=f"Empty response (finish_reason={finish_reason or 'unknown'})",
                        prompt_chars=cur_prompt_chars,
                        est_tokens=cur_est_tokens,
                        num_ctx=eff_num_ctx_override,
                        max_tokens=effective_max_tokens,
                        temperature=attempt_temperature,
                        finish_reason=finish_reason,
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
                if self.debug_dir is not None:
                    save_llm_debug_dump(
                        self.debug_dir,
                        operation=self._operation,
                        stage=f"{self.debug_stage}_{json_schema.__name__}",
                        attempt=attempt,
                        model=used_model,
                        prompt_text=combined_prompt_for_debug,
                        raw_response=raw_content,
                        error=f"{type(exc).__name__}: {exc}",
                        prompt_chars=cur_prompt_chars,
                        est_tokens=cur_est_tokens,
                        num_ctx=eff_num_ctx_override,
                        max_tokens=effective_max_tokens,
                        temperature=attempt_temperature,
                        schema_name=json_schema.__name__,
                        finish_reason=finish_reason,
                    )
                if attempt >= max_attempts:
                    break
                if finish_reason == "length":
                    if is_scene_regen_schema:
                        next_max_tokens: int | None = (
                            SCENE_REGEN_RETRY_MAX_TOKENS
                            if attempt == 1
                            else SCENE_REGEN_MAX_TOKENS_CAP
                        )
                    else:
                        next_max_tokens = (
                            min(8192, int(effective_max_tokens * 1.5))
                            if effective_max_tokens is not None
                            else 4096
                        )
                    messages = [dict(m) for m in base_messages]
                    concise_retry_note = (
                        "PREVIOUS_OUTPUT_TRUNCATED (finish_reason=length). "
                        "Return ONLY valid, complete JSON matching JSON_SCHEMA with concise string "
                        "values and compact list items so the entire JSON object fits within the token limit."
                    )
                    if messages and messages[-1].get("role") == "user":
                        messages[-1]["content"] = f"{messages[-1].get('content', '')}\n\n{concise_retry_note}"
                    else:
                        messages.append({"role": "user", "content": concise_retry_note})
                    if is_local:
                        _, cur_est_tokens = _estimate_prompt_tokens(messages)
                        eff_num_ctx_override, next_max_tokens = resolve_ollama_num_ctx_and_max_tokens(
                            cur_est_tokens,
                            next_max_tokens,
                            configured_num_ctx=self.num_ctx,
                            model=target_model,
                        )
                    self._logger.warning(
                        "JSON truncado (finish_reason=length) en intento %d/%d para %s (max_tokens=%s -> %s, num_ctx=%s); reintentando con valores concisos.",
                        attempt,
                        max_attempts,
                        json_schema.__name__,
                        effective_max_tokens,
                        next_max_tokens,
                        eff_num_ctx_override,
                    )
                    effective_max_tokens = next_max_tokens
                    continue
                self._logger.warning(
                    "JSON inválido en intento %d/%d para %s; solicitando corrección.",
                    attempt,
                    max_attempts,
                    json_schema.__name__,
                )
                # Reemplazar historial de reintentos previos para no apilar respuestas JSON
                # grandes y agotar `num_ctx` (dejando sin presupuesto de salida al modelo local).
                messages = list(base_messages)
                if not is_local or len(raw_text) <= 1800:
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
                if is_local:
                    _, retry_est_tokens = _estimate_prompt_tokens(messages)
                    eff_num_ctx_override, effective_max_tokens = resolve_ollama_num_ctx_and_max_tokens(
                        retry_est_tokens,
                        effective_max_tokens,
                        configured_num_ctx=self.num_ctx,
                        model=target_model,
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


_PROVIDER_NAMES_BY_HOST = {
    "api.openai.com": "openai",
    "openrouter.ai": "openrouter",
    "api.deepseek.com": "deepseek",
    "api.groq.com": "groq",
}


def describe_llm_endpoint(base_url: str | None) -> tuple[str, str]:
    """Devuelve `(proveedor_real, url_sin_credenciales)` según el endpoint que recibe las llamadas."""
    if not base_url:
        return "openai", "https://api.openai.com/v1"
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    port = f":{parsed.port}" if parsed.port else ""
    name = "ollama" if _is_local_base_url(base_url) else _PROVIDER_NAMES_BY_HOST.get(host, host or "desconocido")
    return name, f"{parsed.scheme}://{host}{port}{parsed.path}"


def _describe_env_origin(name: str) -> str:
    """Distingue un valor de `.env` de uno exportado en el shell, que tiene prioridad (`load_dotenv` no lo pisa)."""
    dotenv_path = find_dotenv()
    file_value = dotenv_values(dotenv_path).get(name) if dotenv_path else None
    if file_value is not None and file_value == os.getenv(name):
        return f"`.env` ({name})"
    suffix = ", tiene prioridad sobre `.env`" if file_value else ""
    return f"variable de entorno del proceso ({name}{suffix})"


def log_effective_models(
    provider: OpenAICompatibleLLM,
    *,
    job_id: str,
    steps: Sequence[tuple[str, LLMTaskPreset]],
    config_label: str,
    declared_provider: str | None = None,
) -> None:
    """Loguea el proveedor y el modelo que se van a usar en cada paso y de dónde salió cada valor."""
    logger = get_logger(__name__)
    real_provider, safe_url = describe_llm_endpoint(provider.base_url)
    if provider._base_url_is_explicit:
        url_origin = "parámetro explícito"
    elif provider.base_url:
        url_origin = _describe_env_origin("LLM_BASE_URL")
    else:
        url_origin = "default: `LLM_BASE_URL` sin definir"

    lines = [f"Job {job_id}: modelos LLM efectivos | proveedor={real_provider} | endpoint={safe_url} <- {url_origin}"]
    config_model_ignored_by: list[str] = []
    for label, task in steps:
        res = provider.model_resolutions[task]
        if res.origin == "config":
            origin = f"{config_label} (llm.{res.key})"
        elif res.origin == "env":
            origin = _describe_env_origin(res.key)
            if provider._configured_model and res.key not in config_model_ignored_by:
                config_model_ignored_by.append(res.key)
        else:
            origin = "default del código (sin config ni `.env`)"
        lines.append(f"  - {label}: {res.model} <- {origin}")
    logger.info("\n".join(lines))

    if declared_provider and declared_provider.strip().lower() != real_provider:
        logger.warning(
            "Job %s: %s declara llm.provider=%s, pero las llamadas van a %s. Ese campo no elige el endpoint: "
            "lo define `LLM_BASE_URL`.",
            job_id,
            config_label,
            declared_provider,
            real_provider,
        )
    if config_model_ignored_by:
        logger.warning(
            "Job %s: llm.model=%s de %s queda sin efecto porque %s tiene prioridad. Para fijar el modelo desde la "
            "config usá llm.prose_model y llm.structured_model.",
            job_id,
            provider._configured_model,
            config_label,
            " y ".join(config_model_ignored_by),
        )
