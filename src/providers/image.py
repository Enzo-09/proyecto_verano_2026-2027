"""Interfaz y adaptadores intercambiables para proveedores de generación de imágenes.

Soporta tres conectores configurables desde `channels/{channel_id}.yaml` (`visual.image_provider`)
y variables de entorno (`.env`):
- `MockPlaceholderImageProvider`: genera placeholders atmosféricos 16:9 con Pillow (sin API/GPU).
- `OpenAICompatibleImageProvider`: compatible con OpenAI, Together, Fal y Flux vía `httpx`.
- `LocalDiffusersOrComfyProvider`: cliente HTTP para servidores locales Automatic1111/Forge/ComfyUI.
"""

from __future__ import annotations

import base64
import io
import os
import random
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from src.models import ChannelConfig, Scene, VisualConfig
from src.utils import get_logger

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-image-1"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:7860"
DEFAULT_LOCAL_STEPS = 20
DEFAULT_LOCAL_CFG_SCALE = 7.0
SCENES_DIRNAME = "scenes"

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0"}
_SCENE_ID_RE = re.compile(r"scene[_-]?(\d+)", re.IGNORECASE)
_RESOLUTION_RE = re.compile(r"^\s*(\d+)\s*x\s*(\d+)\s*$", re.IGNORECASE)

# Tarifas orientativas en USD por imagen. Se pueden sobreescribir con IMAGE_COST_PER_IMAGE.
MODEL_COST_PER_IMAGE_USD: dict[str, float] = {
    "gpt-image-1": 0.04,
    "dall-e-3": 0.04,
    "dall-e-2": 0.02,
    "black-forest-labs/flux.1-schnell": 0.003,
    "black-forest-labs/flux.1-dev": 0.025,
    "flux-schnell": 0.003,
    "flux-dev": 0.025,
    "flux": 0.025,
}

# Paletas oscuras (color superior, color inferior, acento de grilla/texto) por mood.
_MOOD_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "mysterious": ((11, 18, 34), (24, 34, 61), (120, 150, 200)),
    "mystery": ((11, 18, 34), (24, 34, 61), (120, 150, 200)),
    "suspense": ((16, 14, 28), (39, 25, 52), (165, 130, 195)),
    "tense": ((22, 13, 18), (48, 22, 30), (195, 115, 130)),
    "dark": ((10, 10, 14), (26, 26, 34), (135, 135, 150)),
    "eerie": ((10, 24, 22), (20, 44, 40), (115, 175, 160)),
    "horror": ((18, 9, 10), (42, 14, 16), (185, 95, 95)),
    "melancholic": ((14, 22, 36), (34, 46, 66), (140, 165, 195)),
    "sad": ((14, 22, 36), (34, 46, 66), (140, 165, 195)),
    "calm": ((12, 26, 34), (26, 52, 64), (125, 175, 195)),
    "peaceful": ((12, 26, 34), (26, 52, 64), (125, 175, 195)),
    "warm": ((30, 19, 12), (62, 38, 22), (210, 160, 110)),
    "hopeful": ((18, 28, 38), (46, 62, 72), (185, 195, 150)),
    "nostalgic": ((28, 22, 18), (56, 44, 34), (195, 170, 135)),
    "dramatic": ((18, 12, 24), (48, 26, 36), (205, 140, 145)),
}
_DEFAULT_PALETTE = ((13, 18, 28), (28, 36, 52), (140, 155, 180))


@dataclass(slots=True)
class SceneImageResult:
    """Resultado de generar o reutilizar la imagen de una escena."""

    scene_id: int
    path: Path
    cost_usd: float
    skipped: bool


class ImageProviderError(RuntimeError):
    """Error base al generar imágenes con un proveedor."""


class ImageProviderConnectionError(ImageProviderError):
    """Error de conexión o timeout contra el endpoint del proveedor de imágenes."""


class ImageProvider(ABC):
    """Interfaz base para proveedores de generación de imágenes."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        output_path: Path,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int | None = None,
    ) -> tuple[Path, float]:
        """Genera una imagen para `prompt` en `output_path`.

        Devuelve `(ruta_guardada, costo_estimado_usd)`.
        """


def _validate_generate_args(prompt: str, width: int, height: int) -> str:
    cleaned = prompt.strip()
    if not cleaned:
        raise ValueError("El `prompt` para generar la imagen no puede estar vacío.")
    if width <= 0 or height <= 0:
        raise ValueError(f"Las dimensiones deben ser positivas; se recibió {width}x{height}.")
    return cleaned


def _env_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _is_local_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    host = (urlparse(base_url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _fit_and_save_png(image: Image.Image, output_path: Path, width: int, height: int) -> Path:
    """Ajusta `image` a `(width, height)` con `ImageOps.fit` y la guarda de forma atómica como PNG."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    if rgb.size != (width, height):
        rgb = ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)

    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        rgb.save(tmp_path, format="PNG", optimize=False)
        tmp_path.replace(target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def _decode_and_save_png(raw_bytes: bytes, output_path: Path, width: int, height: int) -> Path:
    """Decodifica bytes de imagen, los recorta/redimensiona a `(width, height)` y guarda PNG."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return _fit_and_save_png(img, output_path, width, height)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageProviderError(f"Los bytes recibidos no corresponden a una imagen válida: {exc}") from exc


def _decode_base64_image(payload: str) -> bytes:
    data = payload.strip()
    if "," in data and data.startswith("data:"):
        data = data.split(",", 1)[1]
    return base64.b64decode(data)


def _is_valid_image_file(path: Path) -> bool:
    """Verifica que `path` exista, no esté vacío y sea una imagen legible."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


def _infer_scene_label(output_path: Path, scene_id: int | None) -> str:
    if scene_id is not None:
        return f"SCENE {scene_id:04d}"
    match = _SCENE_ID_RE.search(output_path.stem)
    if match:
        return f"SCENE {int(match.group(1)):04d}"
    return output_path.stem.upper()


def _infer_mood(prompt: str, mood: str | None) -> str | None:
    if mood and mood.strip():
        return mood.strip().lower()
    lowered = prompt.lower()
    for key in _MOOD_PALETTES:
        if key in lowered:
            return key
    return None


def _select_palette(
    mood: str | None, seed: int | None
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    if mood:
        if mood in _MOOD_PALETTES:
            return _MOOD_PALETTES[mood]
        for key, palette in _MOOD_PALETTES.items():
            if key in mood or mood in key:
                return palette
    if seed is not None:
        palettes = list(_MOOD_PALETTES.values())
        return random.Random(seed).choice(palettes)
    return _DEFAULT_PALETTE


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def parse_resolution(resolution: str) -> tuple[int, int]:
    """Convierte una resolución tipo `'1920x1080'` en `(width, height)`."""
    match = _RESOLUTION_RE.match(resolution)
    if not match:
        raise ValueError(f"Resolución inválida: {resolution!r}. Usá el formato 'WIDTHxHEIGHT'.")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError(f"La resolución debe ser positiva: {resolution!r}.")
    return width, height


class MockPlaceholderImageProvider(ImageProvider):
    """Genera imágenes atmosféricas oscuras con gradiente, grilla sutil y etiqueta discreta."""

    def __init__(self, *, default_mood: str | None = None) -> None:
        self.default_mood = default_mood
        self._logger = get_logger(__name__)

    def generate(
        self,
        prompt: str,
        output_path: Path,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int | None = None,
        *,
        mood: str | None = None,
        scene_id: int | None = None,
    ) -> tuple[Path, float]:
        cleaned_prompt = _validate_generate_args(prompt, width, height)
        target = Path(output_path)

        resolved_mood = _infer_mood(cleaned_prompt, mood or self.default_mood)
        top_rgb, bottom_rgb, accent_rgb = _select_palette(resolved_mood, seed)

        # Gradiente vertical rápido: franja 1xH escalada a WxH con interpolación bilineal.
        strip = Image.new("RGB", (1, height))
        denom = max(1, height - 1)
        strip_pixels = [
            (
                int(top_rgb[0] + (bottom_rgb[0] - top_rgb[0]) * (y / denom)),
                int(top_rgb[1] + (bottom_rgb[1] - top_rgb[1]) * (y / denom)),
                int(top_rgb[2] + (bottom_rgb[2] - top_rgb[2]) * (y / denom)),
            )
            for y in range(height)
        ]
        strip.putdata(strip_pixels)
        canvas = strip.resize((width, height), resample=Image.Resampling.BILINEAR).convert("RGBA")

        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Grilla sutil proporcional al tamaño de salida.
        step = max(48, min(width, height) // 12)
        grid_color = (accent_rgb[0], accent_rgb[1], accent_rgb[2], 24)
        for x in range(step, width, step):
            draw.line([(x, 0), (x, height)], fill=grid_color, width=1)
        for y in range(step, height, step):
            draw.line([(0, y), (width, y)], fill=grid_color, width=1)

        # Marco interior muy tenue y texto discreto en la esquina inferior derecha.
        margin = max(24, min(width, height) // 24)
        border_color = (accent_rgb[0], accent_rgb[1], accent_rgb[2], 42)
        draw.rectangle([(margin, margin), (width - margin, height - margin)], outline=border_color, width=1)

        label = _infer_scene_label(target, scene_id)
        if resolved_mood:
            label = f"{label}  ·  {resolved_mood.upper()}"

        font_size = max(14, min(width, height) // 48)
        font = _load_font(font_size)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        text_x = max(margin, width - margin - text_w - 12)
        text_y = max(margin, height - margin - text_h - 10)
        text_color = (accent_rgb[0], accent_rgb[1], accent_rgb[2], 145)
        draw.text((text_x, text_y), label, fill=text_color, font=font)

        composed = Image.alpha_composite(canvas, overlay)
        saved = _fit_and_save_png(composed, target, width, height)
        return saved, 0.0


class OpenAICompatibleImageProvider(ImageProvider):
    """Conector HTTP para APIs de generación de imágenes OpenAI / Together / Fal / Flux."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        request_size: str | None = None,
        response_format: str | None = None,
        cost_per_image_usd: float | None = None,
        timeout: float | None = None,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url if base_url is not None else os.getenv("IMAGE_BASE_URL")) or DEFAULT_OPENAI_BASE_URL
        self.base_url = self.base_url.strip().rstrip("/")
        self.api_key = (api_key if api_key is not None else os.getenv("IMAGE_API_KEY")) or ""
        self.api_key = self.api_key.strip()
        self.model = (model if model is not None else os.getenv("IMAGE_MODEL")) or DEFAULT_OPENAI_MODEL
        self.model = self.model.strip()
        self.request_size = (
            request_size if request_size is not None else (os.getenv("IMAGE_SIZE") or "").strip() or None
        )
        self.response_format = (
            response_format
            if response_format is not None
            else (os.getenv("IMAGE_RESPONSE_FORMAT") or "").strip() or None
        )
        self.cost_per_image_usd = (
            cost_per_image_usd if cost_per_image_usd is not None else _env_float("IMAGE_COST_PER_IMAGE")
        )
        env_timeout = _env_float("IMAGE_TIMEOUT_SEC")
        self.timeout = timeout if timeout is not None else (env_timeout if env_timeout is not None else DEFAULT_TIMEOUT_SEC)
        self._logger = get_logger(__name__)

    def _estimate_cost(self) -> float:
        if self.cost_per_image_usd is not None:
            return max(0.0, float(self.cost_per_image_usd))
        if _is_local_base_url(self.base_url):
            return 0.0
        lowered = self.model.lower()
        if lowered in MODEL_COST_PER_IMAGE_USD:
            return MODEL_COST_PER_IMAGE_USD[lowered]
        for key, price in MODEL_COST_PER_IMAGE_USD.items():
            if key in lowered:
                return price
        return 0.0

    def generate(
        self,
        prompt: str,
        output_path: Path,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int | None = None,
    ) -> tuple[Path, float]:
        cleaned_prompt = _validate_generate_args(prompt, width, height)
        if not self.api_key and not _is_local_base_url(self.base_url):
            raise ValueError(
                "Falta configurar `IMAGE_API_KEY` en `.env` para `OpenAICompatibleImageProvider` "
                f"(o usá `image_provider: mock` para pruebas). Endpoint: {self.base_url}"
            )

        endpoint = f"{self.base_url}/images/generations"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": cleaned_prompt,
            "n": 1,
            "size": self.request_size or f"{width}x{height}",
        }
        if self.response_format:
            payload["response_format"] = self.response_format
        if seed is not None:
            payload["seed"] = seed

        try:
            response = httpx.post(endpoint, json=payload, headers=headers, timeout=self.timeout)
            response.raise_for_status()
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ImageProviderConnectionError(
                f"No se pudo conectar con el proveedor de imágenes en `{endpoint}`: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300].strip()
            raise ImageProviderError(
                f"Error HTTP {exc.response.status_code} en `{endpoint}`: {detail}"
            ) from exc

        body = response.json()
        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list) or not items or not isinstance(items[0], dict):
            raise ImageProviderError(f"Respuesta inesperada de `{endpoint}`: falta `data[0]`.")

        first = items[0]
        if first.get("b64_json"):
            raw_bytes = _decode_base64_image(str(first["b64_json"]))
        elif first.get("url"):
            image_url = str(first["url"])
            try:
                img_resp = httpx.get(image_url, timeout=self.timeout, follow_redirects=True)
                img_resp.raise_for_status()
                raw_bytes = img_resp.content
            except httpx.HTTPError as exc:
                raise ImageProviderError(
                    f"No se pudo descargar la imagen generada desde `{image_url}`: {exc}"
                ) from exc
        else:
            raise ImageProviderError(
                f"Respuesta inesperada de `{endpoint}`: `data[0]` no contiene `b64_json` ni `url`."
            )

        saved = _decode_and_save_png(raw_bytes, Path(output_path), width, height)
        return saved, self._estimate_cost()


class LocalDiffusersOrComfyProvider(ImageProvider):
    """Wrapper HTTP para servidores locales de generación (Automatic1111/Forge o ComfyUI)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        backend: str | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        checkpoint: str | None = None,
        timeout: float | None = None,
        poll_interval_sec: float = 1.0,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url if base_url is not None else os.getenv("LOCAL_IMAGE_BASE_URL")) or DEFAULT_LOCAL_BASE_URL
        self.base_url = self.base_url.strip().rstrip("/")
        raw_backend = (backend if backend is not None else os.getenv("LOCAL_IMAGE_BACKEND")) or "a1111"
        normalized = raw_backend.strip().lower()
        if normalized in {"a1111", "forge", "automatic1111", "sdapi", "diffusers"}:
            self.backend = "a1111"
        elif normalized in {"comfyui", "comfy"}:
            self.backend = "comfyui"
        else:
            raise ValueError(
                f"Backend local de imágenes no soportado: {raw_backend!r}. Usá 'a1111' o 'comfyui'."
            )
        self.steps = steps if steps is not None else _env_int("LOCAL_IMAGE_STEPS", DEFAULT_LOCAL_STEPS)
        env_cfg = _env_float("LOCAL_IMAGE_CFG_SCALE")
        self.cfg_scale = cfg_scale if cfg_scale is not None else (env_cfg if env_cfg is not None else DEFAULT_LOCAL_CFG_SCALE)
        self.checkpoint = (checkpoint if checkpoint is not None else (os.getenv("LOCAL_IMAGE_CHECKPOINT") or "").strip()) or None
        env_timeout = _env_float("LOCAL_IMAGE_TIMEOUT_SEC")
        self.timeout = timeout if timeout is not None else (env_timeout if env_timeout is not None else DEFAULT_TIMEOUT_SEC)
        self.poll_interval_sec = max(0.05, poll_interval_sec)
        self._logger = get_logger(__name__)

    def _connection_error(self, endpoint: str, exc: Exception) -> ImageProviderConnectionError:
        return ImageProviderConnectionError(
            f"El servidor local de imágenes ({self.backend}) no respondió en `{endpoint}` "
            f"(timeout={self.timeout:.0f}s). Verificá que el servicio esté levantado, ajustá "
            f"`LOCAL_IMAGE_BASE_URL` en `.env` o usá `image_provider: mock` para pruebas. "
            f"Detalle: {exc}"
        )

    def _generate_a1111(self, prompt: str, width: int, height: int, seed: int | None) -> bytes:
        endpoint = f"{self.base_url}/sdapi/v1/txt2img"
        payload: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
            "seed": seed if seed is not None else -1,
        }
        try:
            response = httpx.post(endpoint, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise self._connection_error(endpoint, exc) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300].strip()
            raise ImageProviderError(
                f"Error HTTP {exc.response.status_code} del servidor local `{endpoint}`: {detail}"
            ) from exc

        body = response.json()
        images = body.get("images") if isinstance(body, dict) else None
        if not isinstance(images, list) or not images:
            raise ImageProviderError(f"Respuesta inesperada de `{endpoint}`: falta `images[0]`.")
        return _decode_base64_image(str(images[0]))

    def _generate_comfyui(self, prompt: str, width: int, height: int, seed: int | None) -> bytes:
        endpoint = f"{self.base_url}/prompt"
        workflow = {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed if seed is not None else random.randint(1, 2**31 - 1),
                    "steps": self.steps,
                    "cfg": self.cfg_scale,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": self.checkpoint or "model.safetensors"},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "yt_story_lab", "images": ["8", 0]},
            },
        }
        client_id = uuid.uuid4().hex
        try:
            resp = httpx.post(endpoint, json={"prompt": workflow, "client_id": client_id}, timeout=self.timeout)
            resp.raise_for_status()
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise self._connection_error(endpoint, exc) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300].strip()
            raise ImageProviderError(
                f"Error HTTP {exc.response.status_code} de ComfyUI `{endpoint}`: {detail}"
            ) from exc

        prompt_id = (resp.json() or {}).get("prompt_id")
        if not prompt_id:
            raise ImageProviderError(f"ComfyUI no devolvió `prompt_id` en `{endpoint}`.")

        history_url = f"{self.base_url}/history/{prompt_id}"
        deadline = time.monotonic() + self.timeout
        image_meta: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            try:
                hist_resp = httpx.get(history_url, timeout=self.timeout)
                hist_resp.raise_for_status()
            except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
                raise self._connection_error(history_url, exc) from exc
            data = hist_resp.json()
            entry = data.get(prompt_id) if isinstance(data, dict) else None
            if isinstance(entry, dict):
                outputs = entry.get("outputs") or {}
                for node_out in outputs.values():
                    images = node_out.get("images") if isinstance(node_out, dict) else None
                    if images:
                        image_meta = images[0]
                        break
            if image_meta is not None:
                break
            time.sleep(self.poll_interval_sec)

        if image_meta is None:
            raise ImageProviderConnectionError(
                f"ComfyUI no finalizó la generación `{prompt_id}` antes del timeout ({self.timeout:.0f}s)."
            )

        view_url = f"{self.base_url}/view"
        params = {
            "filename": image_meta["filename"],
            "subfolder": image_meta.get("subfolder", ""),
            "type": image_meta.get("type", "output"),
        }
        try:
            view_resp = httpx.get(view_url, params=params, timeout=self.timeout)
            view_resp.raise_for_status()
            return view_resp.content
        except httpx.HTTPError as exc:
            raise ImageProviderError(f"No se pudo descargar la imagen desde ComfyUI `{view_url}`: {exc}") from exc

    def generate(
        self,
        prompt: str,
        output_path: Path,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int | None = None,
    ) -> tuple[Path, float]:
        cleaned_prompt = _validate_generate_args(prompt, width, height)
        if self.backend == "comfyui":
            raw_bytes = self._generate_comfyui(cleaned_prompt, width, height, seed)
        else:
            raw_bytes = self._generate_a1111(cleaned_prompt, width, height, seed)
        saved = _decode_and_save_png(raw_bytes, Path(output_path), width, height)
        return saved, 0.0


def build_image_provider(
    config: ChannelConfig | VisualConfig | str | None = None,
    *,
    fallback_to_mock: bool = False,
) -> ImageProvider:
    """Construye el proveedor de imágenes adecuado según el YAML del canal o `.env`.

    Si `config` es `None`, consulta `IMAGE_PROVIDER` en `.env` (por defecto `"mock"`).
    Si `fallback_to_mock=True` y falta `IMAGE_API_KEY` para un endpoint remoto,
    devuelve `MockPlaceholderImageProvider` con un aviso en el log.
    """
    load_dotenv()
    logger = get_logger(__name__)

    if isinstance(config, ChannelConfig):
        raw_name = config.visual.image_provider
    elif isinstance(config, VisualConfig):
        raw_name = config.image_provider
    else:
        raw_name = config

    if raw_name is None or not str(raw_name).strip():
        raw_name = (os.getenv("IMAGE_PROVIDER") or "mock").strip()

    normalized = str(raw_name).strip().lower()
    if normalized in {"mock", "placeholder"}:
        return MockPlaceholderImageProvider()

    if normalized in {"openai", "together", "fal", "flux", "openai-compatible", "openai_compatible"}:
        provider = OpenAICompatibleImageProvider()
        if fallback_to_mock and not provider.api_key and not _is_local_base_url(provider.base_url):
            logger.warning(
                "IMAGE_API_KEY no configurada para `%s`; usando MockPlaceholderImageProvider.",
                normalized,
            )
            return MockPlaceholderImageProvider()
        return provider

    if normalized in {"local", "diffusers", "a1111", "forge", "automatic1111"}:
        return LocalDiffusersOrComfyProvider(backend="a1111")

    if normalized in {"comfyui", "comfy"}:
        return LocalDiffusersOrComfyProvider(backend="comfyui")

    raise ValueError(
        f"Proveedor de imágenes no soportado: {raw_name!r}. "
        "Usá 'mock', 'openai', 'together', 'fal', 'flux', 'local' (a1111/forge) o 'comfyui'."
    )


def scene_image_path(run_dir: str | Path, scene_id: int) -> Path:
    """Devuelve la ruta canónica `runs/{job_id}/scenes/scene_{id:04d}.png`."""
    if scene_id < 1:
        raise ValueError(f"`scene_id` debe ser >= 1; se recibió {scene_id}.")
    return Path(run_dir) / SCENES_DIRNAME / f"scene_{scene_id:04d}.png"


def generate_scene_image(
    provider: ImageProvider,
    *,
    run_dir: str | Path,
    scene_id: int,
    prompt: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int | None = None,
    mood: str | None = None,
    force: bool = False,
    logger: Any = None,
) -> SceneImageResult:
    """Genera la imagen de una escena de forma idempotente.

    Si `runs/{job_id}/scenes/scene_{id:04d}.png` ya existe y es una imagen válida
    y `force=False`, la reutiliza sin invocar al proveedor.
    """
    log = logger or get_logger(__name__)
    target = scene_image_path(run_dir, scene_id)

    if not force and _is_valid_image_file(target):
        log.info("Escena %04d: reutilizando imagen existente (%s).", scene_id, target)
        return SceneImageResult(scene_id=scene_id, path=target, cost_usd=0.0, skipped=True)

    if isinstance(provider, MockPlaceholderImageProvider):
        saved_path, cost_usd = provider.generate(
            prompt,
            target,
            width=width,
            height=height,
            seed=seed,
            mood=mood,
            scene_id=scene_id,
        )
    else:
        saved_path, cost_usd = provider.generate(
            prompt,
            target,
            width=width,
            height=height,
            seed=seed,
        )

    log.info("Escena %04d: imagen generada en %s (USD %.4f).", scene_id, saved_path, cost_usd)
    return SceneImageResult(scene_id=scene_id, path=saved_path, cost_usd=cost_usd, skipped=False)


def generate_scenes_images(
    provider: ImageProvider,
    scenes: Sequence[Scene],
    run_dir: str | Path,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    base_seed: int | None = None,
    force: bool = False,
    logger: Any = None,
) -> list[SceneImageResult]:
    """Genera (o reanuda) las imágenes de todas las escenas en orden."""
    results: list[SceneImageResult] = []
    for scene in scenes:
        scene_seed = (base_seed + scene.scene_id) if base_seed is not None else None
        result = generate_scene_image(
            provider,
            run_dir=run_dir,
            scene_id=scene.scene_id,
            prompt=scene.visual_prompt,
            width=width,
            height=height,
            seed=scene_seed,
            mood=scene.mood,
            force=force,
            logger=logger,
        )
        results.append(result)
    return results
