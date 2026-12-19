"""Generador de miniaturas 1280x720 usando plantillas HTML+CSS y Playwright headless.

Soporta:
- Selección automática de la escena con mood más intenso en modo `scenes`, o
  generación de una imagen de fondo dedicada en modo `atmosphere` / fallback.
- Inyección segura (HTML-escaped + base64 `data:` URI) de variables en plantillas
  HTML+CSS (`templates/thumbnails/`).
- Renderizado headless en Chromium a `1280x720` con `device_scale_factor=1`.
- Verificación del límite de YouTube (< 2 MB) con optimización PNG / fallback JPEG 92.
- Generación de 3 variantes de previsualización rápida (`generate_preview_thumbnails`).
"""

from __future__ import annotations

import base64
import html
import io
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from src.models import (
    ChannelConfig,
    MetadataDocument,
    Scene,
    ScriptDocument,
    load_json_model,
)
from src.providers.image import (
    ImageProvider,
    MockPlaceholderImageProvider,
    _is_valid_image_file,
    build_image_provider,
    scene_image_path,
)
from src.utils import get_logger, load_effective_channel_config

THUMBNAIL_WIDTH = 1280
THUMBNAIL_HEIGHT = 720
MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024  # Límite de YouTube: 2 MB

SCRIPT_FILENAME = "02_script.json"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_FILENAME = "06_thumbnail.png"
THUMBNAIL_BG_FILENAME = "06_thumbnail_bg.png"

DEFAULT_TEMPLATES_DIR = Path("templates/thumbnails")
DEFAULT_PREVIEWS_DIR = Path("runs/_thumb_previews")
AVAILABLE_TEMPLATES: tuple[str, ...] = (
    "scifi_cinematic.html",
    "horror_high_contrast.html",
    "mystery_editorial.html",
)

TEMPLATE_DEFAULT_ACCENTS: dict[str, str] = {
    "scifi_cinematic.html": "#F59E0B",
    "horror_high_contrast.html": "#DC2626",
    "mystery_editorial.html": "#F59E0B",
}

MOOD_INTENSITY_SCORES: dict[str, int] = {
    "horror": 100,
    "terrifying": 98,
    "dread": 96,
    "climax": 95,
    "shock": 94,
    "dramatic": 90,
    "tense": 86,
    "ominous": 85,
    "eerie": 84,
    "suspense": 82,
    "dark": 78,
    "urgent": 76,
    "mysterious": 72,
    "mystery": 70,
    "melancholic": 55,
    "sad": 50,
    "nostalgic": 45,
    "warm": 35,
    "hopeful": 30,
    "calm": 20,
    "peaceful": 15,
}

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_DATA_URI_IMAGE_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+$")
_CHROMIUM_BINARIES = ("chromium", "chromium-browser", "google-chrome")
_INSTALL_HINT = "Instalá Chromium para Playwright con: `uv run playwright install chromium`."

_JPEG_QUALITIES = (92, 88, 84, 78)


@dataclass(slots=True)
class ThumbnailResult:
    """Resultado de generar o reutilizar una miniatura."""

    output_path: Path
    width: int
    height: int
    size_bytes: int
    template_name: str
    source_image_path: Path
    scene_id: int | None
    compressed: bool
    image_cost_usd: float
    skipped: bool


def _mood_score(mood: str) -> int:
    normalized = mood.strip().lower()
    if normalized in MOOD_INTENSITY_SCORES:
        return MOOD_INTENSITY_SCORES[normalized]
    for key, score in MOOD_INTENSITY_SCORES.items():
        if key in normalized or normalized in key:
            return score
    return 40


def image_to_data_uri(image_path: str | Path) -> str:
    """Codifica una imagen local como `data:image/...;base64,...`."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Imagen de fondo no encontrada: {path}")
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f"Imagen de fondo vacía: {path}")

    suffix = path.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    mime = mime_map.get(suffix)
    if mime is None:
        with Image.open(io.BytesIO(raw)) as img:
            fmt = (img.format or "PNG").lower()
            mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"

    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def resolve_template_path(
    template: str | Path,
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
) -> Path:
    """Resuelve la ruta de una plantilla HTML desde nombre o ruta explícita."""
    candidate = Path(template)
    if candidate.is_file() and candidate.suffix.lower() == ".html":
        return candidate

    root = Path(templates_dir)
    name = candidate.name
    if not name.lower().endswith(".html"):
        name = f"{candidate.stem}.html"
    resolved = root / name
    if resolved.is_file():
        return resolved

    raise FileNotFoundError(
        f"Plantilla de miniatura no encontrada: {template!r} (buscada en {root}). "
        f"Disponibles: {', '.join(AVAILABLE_TEMPLATES)}"
    )


def pick_template_for_channel(
    channel_cfg: ChannelConfig,
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
) -> Path:
    """Resuelve la plantilla del canal o elige una adecuada según nicho e idioma."""
    configured = Path(channel_cfg.packaging.thumbnail_template)
    if configured.suffix.lower() == ".html":
        try:
            return resolve_template_path(configured, templates_dir)
        except FileNotFoundError:
            pass

    niche = channel_cfg.niche.strip().lower()
    if any(token in niche for token in ("horror", "terror", "nosleep", "creepy", "scary")):
        return resolve_template_path("horror_high_contrast.html", templates_dir)
    if any(token in niche for token in ("sci", "space", "cyber", "futur")):
        return resolve_template_path("scifi_cinematic.html", templates_dir)
    return resolve_template_path("mystery_editorial.html", templates_dir)


def _pick_accent_color(channel_cfg: ChannelConfig, template_name: str) -> str:
    colors = channel_cfg.packaging.brand_colors
    if len(colors) >= 2:
        return colors[1]
    if colors:
        return colors[0]
    return TEMPLATE_DEFAULT_ACCENTS.get(template_name, "#F59E0B")


def render_thumbnail_html(
    template_path: str | Path,
    *,
    image_data_uri: str,
    hook_text: str,
    subtitle_badge: str = "",
    accent_color: str = "#F59E0B",
    extra_css: str = "",
) -> str:
    """Inyecta variables de forma segura en una plantilla HTML+CSS."""
    path = Path(template_path)
    if not path.is_file():
        raise FileNotFoundError(f"Plantilla no encontrada: {path}")
    if not _DATA_URI_IMAGE_RE.match(image_data_uri):
        raise ValueError("`image_data_uri` debe ser un data URI base64 de imagen válido.")
    if not _HEX_COLOR_RE.match(accent_color.strip()):
        raise ValueError(f"`accent_color` debe tener formato hexadecimal #RRGGBB: {accent_color!r}")

    cleaned_hook = " ".join(hook_text.strip().split())
    if not cleaned_hook:
        raise ValueError("`hook_text` no puede estar vacío.")
    cleaned_badge = " ".join(subtitle_badge.strip().split())

    raw_html = path.read_text(encoding="utf-8")
    replacements = {
        "{{image_data_uri}}": image_data_uri,
        "{{hook_text}}": html.escape(cleaned_hook, quote=True),
        "{{subtitle_badge}}": html.escape(cleaned_badge, quote=True),
        "{{accent_color}}": accent_color.strip(),
    }
    for placeholder, value in replacements.items():
        raw_html = raw_html.replace(placeholder, value)

    cleaned_css = extra_css.strip()
    if cleaned_css and "</style>" in raw_html:
        raw_html = raw_html.replace("</style>", f"\n    {cleaned_css}\n  </style>", 1)
    return raw_html


def select_best_scene_image(script: ScriptDocument, run_dir: str | Path) -> tuple[Scene, Path] | None:
    """Elige la imagen de escena válida con mayor intensidad de `mood`."""
    candidates: list[tuple[tuple[int, int], Scene, Path]] = []
    for scene in script.scenes:
        img_path = scene_image_path(run_dir, scene.scene_id)
        if not _is_valid_image_file(img_path):
            continue
        key = (_mood_score(scene.mood), scene.scene_id)
        candidates.append((key, scene, img_path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_scene, best_path = candidates[0]
    return best_scene, best_path


def _pick_most_intense_scene(script: ScriptDocument) -> Scene:
    return max(script.scenes, key=lambda scene: (_mood_score(scene.mood), scene.scene_id))


def resolve_background_image(
    script: ScriptDocument,
    run_dir: str | Path,
    channel_cfg: ChannelConfig,
    *,
    image_provider: ImageProvider | None = None,
    test_mode: bool = False,
    force_bg: bool = False,
) -> tuple[Path, int | None, float]:
    """Devuelve `(ruta_imagen_fondo, scene_id | None, costo_usd)`."""
    logger = get_logger(__name__)
    run_root = Path(run_dir)

    if channel_cfg.visual.mode == "scenes":
        selected = select_best_scene_image(script, run_root)
        if selected is not None:
            scene, img_path = selected
            logger.info(
                "Miniatura: seleccionada escena %04d (mood=%s) -> %s",
                scene.scene_id,
                scene.mood,
                img_path,
            )
            return img_path, scene.scene_id, 0.0

    bg_path = run_root / THUMBNAIL_BG_FILENAME
    if not force_bg and _is_valid_image_file(bg_path):
        logger.info("Miniatura: reutilizando fondo dedicado existente -> %s", bg_path)
        return bg_path, None, 0.0

    target_scene = _pick_most_intense_scene(script)
    if image_provider is not None:
        provider = image_provider
    elif test_mode:
        provider = MockPlaceholderImageProvider(default_mood=target_scene.mood)
    else:
        provider = build_image_provider(channel_cfg, fallback_to_mock=True)

    logger.info(
        "Miniatura: generando imagen de fondo dedicada (%s, mood=%s)...",
        type(provider).__name__,
        target_scene.mood,
    )
    if isinstance(provider, MockPlaceholderImageProvider):
        saved_path, cost_usd = provider.generate(
            target_scene.visual_prompt,
            bg_path,
            width=THUMBNAIL_WIDTH,
            height=THUMBNAIL_HEIGHT,
            seed=target_scene.scene_id,
            mood=target_scene.mood,
            scene_id=target_scene.scene_id,
        )
    else:
        saved_path, cost_usd = provider.generate(
            target_scene.visual_prompt,
            bg_path,
            width=THUMBNAIL_WIDTH,
            height=THUMBNAIL_HEIGHT,
            seed=target_scene.scene_id,
        )
    return saved_path, target_scene.scene_id, float(cost_usd)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def enforce_thumbnail_size(
    png_bytes: bytes,
    output_path: str | Path,
    *,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
) -> tuple[Path, int, bool]:
    """Guarda `png_bytes` en `output_path` garantizando que pese `< max_bytes`.

    Si supera `max_bytes`, intenta primero PNG optimizado y luego JPEG calidad 92
    (descendiendo hasta 78 si fuese necesario), guardando con extensión `.jpg`.
    """
    target = Path(output_path)
    if len(png_bytes) < max_bytes:
        _atomic_write_bytes(target, png_bytes)
        return target, len(png_bytes), False

    with Image.open(io.BytesIO(png_bytes)) as img:
        img.load()

        opt_buf = io.BytesIO()
        img.save(opt_buf, format="PNG", optimize=True, compress_level=9)
        opt_bytes = opt_buf.getvalue()
        if len(opt_bytes) < max_bytes:
            _atomic_write_bytes(target, opt_bytes)
            return target, len(opt_bytes), True

        rgb = img.convert("RGB")
        jpg_target = target.with_suffix(".jpg")
        last_bytes = b""
        for quality in _JPEG_QUALITIES:
            jpg_buf = io.BytesIO()
            rgb.save(jpg_buf, format="JPEG", quality=quality, optimize=True, progressive=True)
            last_bytes = jpg_buf.getvalue()
            if len(last_bytes) < max_bytes:
                _atomic_write_bytes(jpg_target, last_bytes)
                if jpg_target != target and target.exists():
                    target.unlink(missing_ok=True)
                return jpg_target, len(last_bytes), True

    raise ValueError(
        f"No se pudo comprimir la miniatura por debajo de {max_bytes} bytes "
        f"(tamaño mínimo alcanzado: {len(last_bytes)} bytes)."
    )


def _find_system_chromium() -> str | None:
    env_bin = (os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH") or "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in _CHROMIUM_BINARIES:
        found = shutil.which(name)
        if found:
            return found
    return None


def _launch_chromium(playwright: Any, *, executable_path: str | None = None, env: dict[str, str]) -> Any:
    launch_candidates: list[dict[str, Any]] = []
    base_args = ["--disable-dev-shm-usage", "--disable-gpu", "--disable-crash-reporter"]

    if executable_path:
        launch_candidates.append({"executable_path": executable_path, "args": base_args, "env": env})
        launch_candidates.append({"executable_path": executable_path, "args": [*base_args, "--no-sandbox"], "env": env})
    else:
        launch_candidates.append({"args": base_args, "env": env})
        launch_candidates.append({"args": [*base_args, "--no-sandbox"], "env": env})
        system_bin = _find_system_chromium()
        if system_bin:
            launch_candidates.append({"executable_path": system_bin, "args": base_args, "env": env})
            launch_candidates.append({"executable_path": system_bin, "args": [*base_args, "--no-sandbox"], "env": env})

    last_error: Exception | None = None
    for kwargs in launch_candidates:
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"No se pudo iniciar Chromium headless con Playwright: {last_error}. {_INSTALL_HINT}"
    ) from last_error


def render_html_batch_to_png(
    html_documents: list[str],
    *,
    width: int = THUMBNAIL_WIDTH,
    height: int = THUMBNAIL_HEIGHT,
    executable_path: str | None = None,
) -> list[bytes]:
    """Renderiza una lista de documentos HTML a PNG bytes reutilizando un único Chromium."""
    if not html_documents:
        return []
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "El paquete `playwright` no está instalado. Ejecutá `uv sync` y luego "
            "`uv run playwright install chromium`."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="yt_thumb_xdg_") as tmp_dir:
        env = dict(os.environ)
        env["XDG_CONFIG_HOME"] = str(Path(tmp_dir) / "config")
        env["XDG_CACHE_HOME"] = str(Path(tmp_dir) / "cache")

        results: list[bytes] = []
        with sync_playwright() as playwright:
            browser = _launch_chromium(playwright, executable_path=executable_path, env=env)
            try:
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                )
                try:
                    page = context.new_page()
                    for doc in html_documents:
                        page.set_content(doc, wait_until="load")
                        results.append(page.screenshot(type="png", full_page=False))
                finally:
                    context.close()
            finally:
                browser.close()
        return results


def _read_image_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


def _try_load_existing_thumbnail(output_path: Path, template_name: str, max_bytes: int) -> ThumbnailResult | None:
    for candidate in (output_path, output_path.with_suffix(".jpg")):
        if not candidate.is_file():
            continue
        size_bytes = candidate.stat().st_size
        if size_bytes <= 0 or size_bytes >= max_bytes:
            continue
        try:
            width, height = _read_image_dimensions(candidate)
        except (UnidentifiedImageError, OSError):
            continue
        if (width, height) == (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT):
            return ThumbnailResult(
                output_path=candidate,
                width=width,
                height=height,
                size_bytes=size_bytes,
                template_name=template_name,
                source_image_path=candidate,
                scene_id=None,
                compressed=candidate.suffix.lower() == ".jpg",
                image_cost_usd=0.0,
                skipped=True,
            )
    return None


def render_thumbnail(
    template: str | Path,
    background_image: str | Path,
    output_path: str | Path,
    *,
    hook_text: str,
    subtitle_badge: str = "",
    accent_color: str = "#F59E0B",
    extra_css: str = "",
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
    executable_path: str | None = None,
) -> ThumbnailResult:
    """Renderiza una miniatura individual a partir de plantilla HTML e imagen de fondo."""
    template_path = resolve_template_path(template, templates_dir)
    bg_path = Path(background_image)
    data_uri = image_to_data_uri(bg_path)
    rendered_html = render_thumbnail_html(
        template_path,
        image_data_uri=data_uri,
        hook_text=hook_text,
        subtitle_badge=subtitle_badge,
        accent_color=accent_color,
        extra_css=extra_css,
    )
    png_bytes = render_html_batch_to_png([rendered_html], executable_path=executable_path)[0]
    saved_path, size_bytes, compressed = enforce_thumbnail_size(png_bytes, output_path, max_bytes=max_bytes)
    width, height = _read_image_dimensions(saved_path)
    if (width, height) != (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT):
        raise RuntimeError(
            f"Dimensión inesperada de miniatura: {width}x{height} "
            f"(esperado {THUMBNAIL_WIDTH}x{THUMBNAIL_HEIGHT})."
        )
    return ThumbnailResult(
        output_path=saved_path,
        width=width,
        height=height,
        size_bytes=size_bytes,
        template_name=template_path.name,
        source_image_path=bg_path,
        scene_id=None,
        compressed=compressed,
        image_cost_usd=0.0,
        skipped=False,
    )


@dataclass(slots=True)
class ThumbnailVariantRequest:
    """Especificación explícita para renderizar una variante en lote."""

    template_id: str | Path
    hook_text: str
    subtitle_badge: str
    accent_color: str
    background_path: Path
    output_path: Path
    extra_css: str = ""
    label: str = ""


def render_thumbnail_from_params(
    *,
    template_id: str | Path,
    hook_text: str,
    subtitle_badge: str = "",
    accent_color: str = "#F59E0B",
    background_path: str | Path,
    output_path: str | Path,
    extra_css: str = "",
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
    executable_path: str | None = None,
) -> ThumbnailResult:
    """Renderiza una miniatura con parámetros explícitos sin depender de `06_metadata.json`."""
    return render_thumbnail(
        template_id,
        background_path,
        output_path,
        hook_text=hook_text,
        subtitle_badge=subtitle_badge,
        accent_color=accent_color,
        extra_css=extra_css,
        templates_dir=templates_dir,
        max_bytes=max_bytes,
        executable_path=executable_path,
    )


def render_thumbnail_variants(
    variants: list[ThumbnailVariantRequest],
    *,
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
    executable_path: str | None = None,
) -> list[ThumbnailResult]:
    """Renderiza múltiples variantes de miniatura en una única sesión de Chromium."""
    if not variants:
        return []

    data_uri_cache: dict[Path, str] = {}
    html_docs: list[str] = []
    resolved_templates: list[Path] = []

    for spec in variants:
        tpl_path = resolve_template_path(spec.template_id, templates_dir)
        bg_resolved = spec.background_path.resolve()
        if bg_resolved not in data_uri_cache:
            data_uri_cache[bg_resolved] = image_to_data_uri(bg_resolved)
        html_docs.append(
            render_thumbnail_html(
                tpl_path,
                image_data_uri=data_uri_cache[bg_resolved],
                hook_text=spec.hook_text,
                subtitle_badge=spec.subtitle_badge,
                accent_color=spec.accent_color,
                extra_css=spec.extra_css,
            )
        )
        resolved_templates.append(tpl_path)

    png_list = render_html_batch_to_png(html_docs, executable_path=executable_path)

    results: list[ThumbnailResult] = []
    for spec, tpl_path, png_bytes in zip(variants, resolved_templates, png_list):
        saved_path, size_bytes, compressed = enforce_thumbnail_size(
            png_bytes,
            spec.output_path,
            max_bytes=max_bytes,
        )
        width, height = _read_image_dimensions(saved_path)
        if (width, height) != (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT):
            raise RuntimeError(
                f"Dimensión inesperada de miniatura: {width}x{height} "
                f"(esperado {THUMBNAIL_WIDTH}x{THUMBNAIL_HEIGHT})."
            )
        results.append(
            ThumbnailResult(
                output_path=saved_path,
                width=width,
                height=height,
                size_bytes=size_bytes,
                template_name=tpl_path.name,
                source_image_path=spec.background_path,
                scene_id=None,
                compressed=compressed,
                image_cost_usd=0.0,
                skipped=False,
            )
        )
    return results


def _fallback_hook_from_title(title: str) -> str:
    words = [w for w in title.strip().split() if w]
    if not words:
        return "UNTOLD STORY"
    return " ".join(words[:4])


def generate_thumbnail(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    hook_text: str | None = None,
    subtitle_badge: str | None = None,
    template: str | Path | None = None,
    accent_color: str | None = None,
    background_path: str | Path | None = None,
    output_path: str | Path | None = None,
    force: bool = False,
    test_mode: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    image_provider: ImageProvider | None = None,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
    executable_path: str | None = None,
) -> ThumbnailResult:
    """Genera `06_thumbnail.png` (1280x720, < 2 MB) para un `job_id`."""
    logger = get_logger(__name__)
    run_dir = Path(runs_dir) / job_id
    target_output = Path(output_path) if output_path is not None else (run_dir / THUMBNAIL_FILENAME)

    if not force:
        existing = _try_load_existing_thumbnail(target_output, Path(template).name if template else "", max_bytes)
        if existing is not None:
            logger.info("Miniatura omitida (idempotencia): %s ya existe y es válida.", existing.output_path)
            return existing

    script_path = run_dir / SCRIPT_FILENAME
    if not script_path.is_file():
        raise FileNotFoundError(f"Guion no encontrado: {script_path}. Ejecutá primero la etapa `script`.")
    script = load_json_model(ScriptDocument, script_path)

    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )
    template_path = (
        resolve_template_path(template, templates_dir)
        if template is not None
        else pick_template_for_channel(resolved_channel, templates_dir)
    )

    resolved_hook = (hook_text or "").strip()
    if not resolved_hook:
        metadata_path = run_dir / METADATA_FILENAME
        if metadata_path.is_file():
            try:
                metadata = load_json_model(MetadataDocument, metadata_path)
                if metadata.thumbnail_hook:
                    resolved_hook = metadata.thumbnail_hook.strip()
            except ValidationError:
                pass
    if not resolved_hook:
        resolved_hook = _fallback_hook_from_title(script.title)

    resolved_badge = (
        subtitle_badge.strip()
        if subtitle_badge is not None
        else resolved_channel.niche.replace("_", " ").upper()
    )
    resolved_accent = accent_color or _pick_accent_color(resolved_channel, template_path.name)

    if background_path is not None:
        bg_path = Path(background_path)
        scene_id = None
        image_cost = 0.0
    else:
        bg_path, scene_id, image_cost = resolve_background_image(
            script,
            run_dir,
            resolved_channel,
            image_provider=image_provider,
            test_mode=test_mode,
            force_bg=force,
        )

    result = render_thumbnail(
        template_path,
        bg_path,
        target_output,
        hook_text=resolved_hook,
        subtitle_badge=resolved_badge,
        accent_color=resolved_accent,
        templates_dir=templates_dir,
        max_bytes=max_bytes,
        executable_path=executable_path,
    )
    result.scene_id = scene_id
    result.image_cost_usd = image_cost
    logger.info(
        "Miniatura generada: %s (%dx%d, %.1f KB, plantilla=%s)",
        result.output_path,
        result.width,
        result.height,
        result.size_bytes / 1024.0,
        result.template_name,
    )
    return result


def generate_preview_thumbnails(
    channel_cfg: ChannelConfig,
    *,
    output_dir: str | Path = DEFAULT_PREVIEWS_DIR,
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    hook_text: str | None = None,
    subtitle_badge: str | None = None,
    executable_path: str | None = None,
) -> list[ThumbnailResult]:
    """Genera 3 variantes rápidas (una por plantilla) en `runs/_thumb_previews/`."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    is_english = channel_cfg.language.strip().lower().startswith("en")

    sample_variants = [
        (
            "scifi_cinematic.html",
            "eerie",
            "THE SIGNAL RETURNED" if is_english else "LA SEÑAL VOLVIÓ",
            "SCI-FI STORY" if is_english else "RELATO SCI-FI",
            _pick_accent_color(channel_cfg, "scifi_cinematic.html"),
        ),
        (
            "horror_high_contrast.html",
            "horror",
            "DON'T OPEN IT" if is_english else "NO LA ABRAS",
            "TRUE HORROR" if is_english else "TERROR REAL",
            "#DC2626",
        ),
        (
            "mystery_editorial.html",
            "mysterious",
            "NOBODY CAME BACK" if is_english else "NADIE VOLVIÓ",
            "CASE FILE #04" if is_english else "CASO SIN RESOLVER",
            _pick_accent_color(channel_cfg, "mystery_editorial.html"),
        ),
    ]

    mock_provider = MockPlaceholderImageProvider()
    html_docs: list[str] = []
    specs: list[tuple[Path, Path, Path]] = []

    with tempfile.TemporaryDirectory(prefix="yt_thumb_preview_bg_") as bg_tmp:
        for idx, (tpl_name, mood, default_hook, default_badge, accent) in enumerate(sample_variants, start=1):
            tpl_path = resolve_template_path(tpl_name, templates_dir)
            bg_path = Path(bg_tmp) / f"preview_bg_{idx}.png"
            mock_provider.generate(
                f"Atmospheric {mood} scene for thumbnail preview",
                bg_path,
                width=THUMBNAIL_WIDTH,
                height=THUMBNAIL_HEIGHT,
                seed=idx * 17,
                mood=mood,
                scene_id=idx,
            )
            html_docs.append(
                render_thumbnail_html(
                    tpl_path,
                    image_data_uri=image_to_data_uri(bg_path),
                    hook_text=hook_text or default_hook,
                    subtitle_badge=subtitle_badge if subtitle_badge is not None else default_badge,
                    accent_color=accent,
                )
            )
            dst_path = out_root / f"{channel_cfg.channel_id}_{tpl_path.stem}.png"
            specs.append((tpl_path, bg_path, dst_path))

        png_list = render_html_batch_to_png(html_docs, executable_path=executable_path)

    results: list[ThumbnailResult] = []
    for (tpl_path, bg_path, dst_path), png_bytes in zip(specs, png_list):
        saved_path, size_bytes, compressed = enforce_thumbnail_size(png_bytes, dst_path)
        width, height = _read_image_dimensions(saved_path)
        results.append(
            ThumbnailResult(
                output_path=saved_path,
                width=width,
                height=height,
                size_bytes=size_bytes,
                template_name=tpl_path.name,
                source_image_path=bg_path,
                scene_id=None,
                compressed=compressed,
                image_cost_usd=0.0,
                skipped=False,
            )
        )
    return results
