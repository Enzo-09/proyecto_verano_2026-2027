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

from src.metadata_gen import (
    BLUEPRINT_FILENAME,
    HISTORICAL_CARD_FILENAME,
    normalize_thumbnail_hooks,
    resolve_verified_eyebrow,
)
from src.models import (
    ChannelConfig,
    HistoricalCard,
    MetadataDocument,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    ThumbnailVariantMeta,
    load_json_model,
)
from src.providers.image import (
    ImageProvider,
    MockPlaceholderImageProvider,
    _is_valid_image_file,
    build_image_provider,
    scene_image_path,
)
from src.utils import get_logger, load_effective_channel_config, run_cmd
from src.visual_scenes import (
    _is_modern_era,
    has_right_side_visual_interest,
    infer_environment,
    infer_visual_theme,
    render_thumbnail_thematic_bg,
)

THUMBNAIL_WIDTH = 1280
THUMBNAIL_HEIGHT = 720
MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024  # Límite de YouTube: 2 MB

SCRIPT_FILENAME = "02_script.json"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_FILENAME = "06_thumbnail.png"
THUMBNAIL_BG_FILENAME = "06_thumbnail_bg.png"
BASE_VIDEO_REL_PATH = Path("tmp_clips") / "video_base.mp4"
THUMB_VARIANTS_DIRNAME = "thumb_variants"
VARIANT_FILENAMES: tuple[str, ...] = ("variant_1.png", "variant_2.png", "variant_3.png")

DEFAULT_TEMPLATES_DIR = Path("templates/thumbnails")
DEFAULT_PREVIEWS_DIR = Path("runs/_thumb_previews")
DEFAULT_LOOPS_DIR = Path("assets/loops")
AVAILABLE_TEMPLATES: tuple[str, ...] = (
    "sleep_history.html",
    "archive_documentary.html",
    "mystery_editorial.html",
    "relatos_nocturnos.html",
    "confesiones_venganza.html",
    "scifi_cinematic.html",
    "horror_high_contrast.html",
)

_VARIANT_LABELS_EN: tuple[str, ...] = ("Curiosity", "Tension", "Plot Twist")
_VARIANT_LABELS_ES: tuple[str, ...] = ("Curiosidad", "Tensión", "Detalle del giro")
_VARIANT_ACCENT_FALLBACKS: tuple[str, ...] = (
    "#F59E0B",
    "#EF4444",
    "#22D3EE",
    "#A855F7",
    "#10B981",
)
_VARIANT_EXTRA_CSS: tuple[str, ...] = (
    "",
    (
        ".bg-image { filter: contrast(1.28) saturate(1.18) brightness(0.76) !important; "
        "transform: scale(1.10) !important; object-position: 62% 40% !important; }"
    ),
    (
        ".bg-image { filter: contrast(1.18) saturate(1.24) brightness(0.84) !important; "
        "transform: scale(1.06) !important; object-position: 35% 50% !important; }"
    ),
)

TEMPLATE_DEFAULT_ACCENTS: dict[str, str] = {
    "sleep_history.html": "#D8B46A",
    "archive_documentary.html": "#D97706",
    "scifi_cinematic.html": "#F59E0B",
    "horror_high_contrast.html": "#DC2626",
    "mystery_editorial.html": "#F59E0B",
    "relatos_nocturnos.html": "#38BDF8",
    "confesiones_venganza.html": "#DC2626",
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

    if channel_cfg.channel_mode == "sleep_history":
        return resolve_template_path("sleep_history.html", templates_dir)

    niche = channel_cfg.niche.strip().lower()
    if any(token in niche for token in ("sleep", "bedtime")):
        return resolve_template_path("sleep_history.html", templates_dir)
    if any(token in niche for token in ("horror", "terror", "nosleep", "creepy", "scary")):
        return resolve_template_path("horror_high_contrast.html", templates_dir)
    if any(token in niche for token in ("sci", "space", "cyber", "futur")):
        return resolve_template_path("scifi_cinematic.html", templates_dir)
    if channel_cfg.channel_mode == "archive_documentary" and any(
        token in niche for token in ("archive", "expedition", "documentary", "history")
    ):
        return resolve_template_path("archive_documentary.html", templates_dir)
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
    subtitle_badge: str | None = "",
    accent_color: str = "#F59E0B",
    extra_css: str | None = "",
) -> str:
    """Inyecta variables de forma segura en una plantilla HTML+CSS."""
    path = Path(template_path)
    if not path.is_file():
        raise FileNotFoundError(f"Plantilla no encontrada: {path}")
    if not _DATA_URI_IMAGE_RE.match(image_data_uri):
        raise ValueError("`image_data_uri` debe ser un data URI base64 de imagen válido.")
    if not _HEX_COLOR_RE.match(accent_color.strip()):
        raise ValueError(f"`accent_color` debe tener formato hexadecimal #RRGGBB: {accent_color!r}")

    cleaned_hook = " ".join((hook_text or "").strip().split())
    if not cleaned_hook:
        raise ValueError("`hook_text` no puede estar vacío.")
    cleaned_badge = " ".join((subtitle_badge or "").strip().split())

    raw_html = path.read_text(encoding="utf-8")
    replacements = {
        "{{image_data_uri}}": image_data_uri,
        "{{hook_text}}": html.escape(cleaned_hook, quote=True),
        "{{subtitle_badge}}": html.escape(cleaned_badge, quote=True),
        "{{accent_color}}": accent_color.strip(),
    }
    for placeholder, value in replacements.items():
        raw_html = raw_html.replace(placeholder, value)

    cleaned_css = (extra_css or "").strip()
    if cleaned_css and "</style>" in raw_html:
        raw_html = raw_html.replace("</style>", f"\n    {cleaned_css}\n  </style>", 1)
    return raw_html


def select_best_scene_image(script: ScriptDocument, run_dir: str | Path) -> tuple[Scene, Path] | None:
    """Elige la imagen de escena válida con mayor intensidad de `mood`."""
    top = select_top_scene_images(script, run_dir, count=1)
    return top[0] if top else None


def select_top_scene_images(
    script: ScriptDocument,
    run_dir: str | Path,
    *,
    count: int = 3,
) -> list[tuple[Scene, Path]]:
    """Elige hasta `count` imágenes de escena válidas más intensas y variadas."""
    candidates: list[tuple[tuple[int, int], Scene, Path]] = []
    for scene in script.scenes:
        img_path = scene_image_path(run_dir, scene.scene_id)
        if not _is_valid_image_file(img_path):
            continue
        key = (_mood_score(scene.mood), scene.scene_id)
        candidates.append((key, scene, img_path))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[Scene, Path]] = []
    used_scene_ids: set[int] = set()
    used_moods: set[str] = set()

    # Primera pasada: priorizar máxima intensidad con moods distintos
    for _, scene, img_path in candidates:
        mood_key = scene.mood.strip().lower()
        if mood_key in used_moods:
            continue
        selected.append((scene, img_path))
        used_scene_ids.add(scene.scene_id)
        used_moods.add(mood_key)
        if len(selected) >= count:
            return selected

    # Segunda pasada: completar con las siguientes escenas más intensas no repetidas
    for _, scene, img_path in candidates:
        if scene.scene_id in used_scene_ids:
            continue
        selected.append((scene, img_path))
        used_scene_ids.add(scene.scene_id)
        if len(selected) >= count:
            break

    return selected


def _probe_video_duration_sec(video_path: Path) -> float | None:
    """Consulta la duración de un video con `ffprobe` logueando el comando literal."""
    logger = get_logger(__name__)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = run_cmd(cmd, check=False, logger=logger)
    if res.returncode != 0:
        return None
    try:
        dur = float(res.stdout.strip())
        return dur if dur > 0 else None
    except ValueError:
        return None


def extract_atmosphere_frames(
    run_dir: str | Path,
    *,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    count: int = 3,
    force: bool = False,
) -> list[Path]:
    """Extrae `count` frames distintos desde video base limpio (pre-subtítulos) o loops en modo `atmosphere`.

    NUNCA captura frames de `05_final.mp4` para garantizar que los subtítulos quemados no se
    filtren en las miniaturas.
    """
    logger = get_logger(__name__)
    run_root = Path(run_dir)
    variants_dir = run_root / THUMB_VARIANTS_DIRNAME
    frame_paths = [variants_dir / f"bg_frame_{idx}.png" for idx in range(1, count + 1)]

    if not force and all(_is_valid_image_file(fp) for fp in frame_paths):
        logger.info("Miniaturas (atmosphere): reutilizando %d frames extraídos.", count)
        return frame_paths

    # Prioridad de fuentes limpias sin capa de subtítulos:
    # 1. `tmp_clips/video_base.mp4` (renderizado ANTES del quemado de subtítulos ASS).
    # 2. Loops limpios en `assets/loops/*.mp4` (nunca `05_final.mp4`).
    base_video = run_root / BASE_VIDEO_REL_PATH
    video_sources: list[Path] = []
    if base_video.is_file() and base_video.stat().st_size > 0:
        video_sources = [base_video]
    else:
        loops_path = Path(loops_dir)
        if loops_path.is_dir():
            video_sources = sorted(
                p
                for p in loops_path.glob("*.mp4")
                if p.is_file() and p.stat().st_size > 0 and p.name != "05_final.mp4"
            )

    if not video_sources:
        return []

    variants_dir.mkdir(parents=True, exist_ok=True)
    fractions = (0.15, 0.50, 0.85)
    duration_cache: dict[Path, float | None] = {}
    extracted: list[Path] = []

    for idx in range(count):
        src_video = video_sources[idx % len(video_sources)]
        if src_video not in duration_cache:
            duration_cache[src_video] = _probe_video_duration_sec(src_video)
        duration = duration_cache[src_video]
        frac = fractions[idx % len(fractions)]
        if duration is not None and duration > 0.2:
            ts = min(max(0.0, duration * frac), max(0.0, duration - 0.1))
        else:
            ts = float(idx) * 1.5

        out_frame = frame_paths[idx]
        vf = (
            f"scale={THUMBNAIL_WIDTH}:{THUMBNAIL_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={THUMBNAIL_WIDTH}:{THUMBNAIL_HEIGHT}"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(src_video),
            "-frames:v",
            "1",
            "-vf",
            vf,
            str(out_frame),
        ]
        res = run_cmd(cmd, check=False, logger=logger)
        if (res.returncode != 0 or not _is_valid_image_file(out_frame)) and ts > 0.0:
            retry_cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                "0.000",
                "-i",
                str(src_video),
                "-frames:v",
                "1",
                "-vf",
                vf,
                str(out_frame),
            ]
            run_cmd(retry_cmd, check=False, logger=logger)

        if _is_valid_image_file(out_frame):
            extracted.append(out_frame)

    return extracted


def _pick_most_intense_scene(script: ScriptDocument) -> Scene:
    return max(script.scenes, key=lambda scene: (_mood_score(scene.mood), scene.scene_id))


def _load_optional_historical_context(
    run_dir: Path,
) -> tuple[HistoricalCard | None, ScriptBlueprint | None]:
    historical_card: HistoricalCard | None = None
    blueprint: ScriptBlueprint | None = None
    card_path = run_dir / HISTORICAL_CARD_FILENAME
    if card_path.is_file():
        try:
            historical_card = load_json_model(HistoricalCard, card_path)
        except ValidationError:
            pass
    bp_path = run_dir / BLUEPRINT_FILENAME
    if bp_path.is_file():
        try:
            blueprint = load_json_model(ScriptBlueprint, bp_path)
        except ValidationError:
            pass
    return historical_card, blueprint


def resolve_background_image(
    script: ScriptDocument,
    run_dir: str | Path,
    channel_cfg: ChannelConfig,
    *,
    image_provider: ImageProvider | None = None,
    test_mode: bool = False,
    force_bg: bool = False,
    bg_prompt: str | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
) -> tuple[Path, int | None, float]:
    """Devuelve `(ruta_imagen_fondo, scene_id | None, costo_usd)`.

    Garantiza que el fondo seleccionado tenga un elemento visual temático de alto
    contraste en la mitad derecha (nunca un rectángulo plano).
    """
    logger = get_logger(__name__)
    run_root = Path(run_dir)
    if historical_card is None and blueprint is None:
        historical_card, blueprint = _load_optional_historical_context(run_root)

    env = infer_environment(
        script.title,
        bg_prompt,
        blueprint=blueprint,
        historical_card=historical_card,
        script=script,
    )
    theme = (
        env
        if env != "generic_archive"
        else infer_visual_theme(
            script.title,
            bg_prompt,
            blueprint=blueprint,
            historical_card=historical_card,
        )
    )
    modern_era = _is_modern_era(
        script.title,
        bg_prompt,
        blueprint=blueprint,
        historical_card=historical_card,
    )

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
    if not force_bg and _is_valid_image_file(bg_path) and has_right_side_visual_interest(bg_path):
        logger.info("Miniatura: reutilizando fondo dedicado existente -> %s", bg_path)
        return bg_path, None, 0.0

    target_scene = _pick_most_intense_scene(script)
    if image_provider is not None:
        provider = image_provider
    elif test_mode:
        provider = MockPlaceholderImageProvider(default_mood=target_scene.mood)
    else:
        provider = build_image_provider(channel_cfg, fallback_to_mock=True)

    if isinstance(provider, MockPlaceholderImageProvider):
        logger.info(
            "Miniatura: generando fondo temático de alto contraste a la derecha (tema=%s, modo=%s)...",
            theme,
            channel_cfg.channel_mode,
        )
        saved_path = render_thumbnail_thematic_bg(
            bg_path,
            theme=theme,
            channel_mode=channel_cfg.channel_mode,
            variant_index=0,
            width=THUMBNAIL_WIDTH,
            height=THUMBNAIL_HEIGHT,
            modern_era=modern_era,
        )
        return saved_path, target_scene.scene_id, 0.0

    logger.info(
        "Miniatura: generando imagen de fondo dedicada (%s, mood=%s)...",
        type(provider).__name__,
        target_scene.mood,
    )
    prompt_to_use = (bg_prompt or "").strip() or target_scene.visual_prompt
    saved_path, cost_usd = provider.generate(
        prompt_to_use,
        bg_path,
        width=THUMBNAIL_WIDTH,
        height=THUMBNAIL_HEIGHT,
        seed=target_scene.scene_id,
    )
    if not has_right_side_visual_interest(saved_path):
        saved_path = render_thumbnail_thematic_bg(
            saved_path,
            theme=theme,
            channel_mode=channel_cfg.channel_mode,
            variant_index=0,
            base_image_path=saved_path,
            width=THUMBNAIL_WIDTH,
            height=THUMBNAIL_HEIGHT,
            modern_era=modern_era,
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


@dataclass(slots=True)
class ThumbnailVariantsBatchResult:
    """Resultado de generar o reutilizar las 3 variantes de miniatura de un job."""

    variants: list[ThumbnailVariantMeta]
    thumbnail_path: Path
    image_cost_usd: float
    skipped: bool


def _is_valid_thumbnail_file(path: Path, max_bytes: int = MAX_THUMBNAIL_BYTES) -> bool:
    if not path.is_file():
        return False
    size_bytes = path.stat().st_size
    if size_bytes <= 0 or size_bytes >= max_bytes:
        return False
    try:
        width, height = _read_image_dimensions(path)
    except (UnidentifiedImageError, OSError):
        return False
    return (width, height) == (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)


def _build_variant_templates_and_accents(
    channel_cfg: ChannelConfig,
    templates_dir: str | Path,
    *,
    count: int = 3,
) -> tuple[list[Path], list[str]]:
    primary_tpl = pick_template_for_channel(channel_cfg, templates_dir)
    if channel_cfg.channel_mode == "sleep_history":
        # Mantener identidad visual serena y diferenciada de `archive_documentary`
        allowed_pool = ("sleep_history.html",)
    elif channel_cfg.channel_mode == "archive_documentary":
        allowed_pool = ("archive_documentary.html", "mystery_editorial.html", "horror_high_contrast.html")
    else:
        allowed_pool = AVAILABLE_TEMPLATES

    templates: list[Path] = [primary_tpl]
    for tpl_name in allowed_pool:
        try:
            candidate = resolve_template_path(tpl_name, templates_dir)
        except FileNotFoundError:
            continue
        if candidate not in templates:
            templates.append(candidate)
    while len(templates) < count:
        templates.append(templates[len(templates) % len(templates)])

    accents: list[str] = []
    seen_accents: set[str] = set()
    primary_accent = _pick_accent_color(channel_cfg, primary_tpl.name).upper()
    for raw_color in (primary_accent, *channel_cfg.packaging.brand_colors, *_VARIANT_ACCENT_FALLBACKS):
        norm = raw_color.strip().upper()
        if not _HEX_COLOR_RE.match(norm) or norm in seen_accents:
            continue
        seen_accents.add(norm)
        accents.append(norm)
        if len(accents) >= count:
            break
    while len(accents) < count:
        accents.append(_VARIANT_ACCENT_FALLBACKS[len(accents) % len(_VARIANT_ACCENT_FALLBACKS)])

    return templates[:count], accents[:count]


def _resolve_variant_backgrounds(
    script: ScriptDocument,
    run_dir: Path,
    channel_cfg: ChannelConfig,
    *,
    count: int = 3,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    image_provider: ImageProvider | None = None,
    test_mode: bool = False,
    force_bg: bool = False,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    bg_prompt: str | None = None,
) -> tuple[list[Path], float]:
    """Resuelve `count` imágenes de fondo distintas asegurando contraste temático a la derecha."""
    logger = get_logger(__name__)
    env = infer_environment(
        script.title,
        bg_prompt,
        blueprint=blueprint,
        historical_card=historical_card,
        script=script,
    )
    theme = (
        env
        if env != "generic_archive"
        else infer_visual_theme(
            script.title,
            bg_prompt,
            blueprint=blueprint,
            historical_card=historical_card,
        )
    )
    modern_era = _is_modern_era(
        script.title,
        bg_prompt,
        blueprint=blueprint,
        historical_card=historical_card,
    )

    if channel_cfg.visual.mode == "scenes":
        top_scenes = select_top_scene_images(script, run_dir, count=count)
        if top_scenes:
            paths = [img_path for _, img_path in top_scenes]
            while len(paths) < count:
                paths.append(paths[len(paths) % len(top_scenes)])
            logger.info(
                "Miniaturas (scenes): seleccionadas %d escenas (%s).",
                len(top_scenes),
                ", ".join(f"scene_{s.scene_id:04d}" for s, _ in top_scenes),
            )
            return paths[:count], 0.0

    # En `sleep_history` modo atmosphere generamos fondos dedicados limpios (nunca frames de
    # crossfade del video que podrían mezclar dos lunas o quedar oscuros).
    if channel_cfg.visual.mode == "atmosphere" and channel_cfg.channel_mode == "sleep_history":
        variants_dir = run_dir / THUMB_VARIANTS_DIRNAME
        variants_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for idx in range(count):
            bg_path = variants_dir / f"bg_frame_{idx + 1}.png"
            if force_bg or not _is_valid_image_file(bg_path) or not has_right_side_visual_interest(bg_path):
                render_thumbnail_thematic_bg(
                    bg_path,
                    theme=theme,
                    channel_mode=channel_cfg.channel_mode,
                    variant_index=idx,
                    width=THUMBNAIL_WIDTH,
                    height=THUMBNAIL_HEIGHT,
                    modern_era=modern_era,
                )
            paths.append(bg_path)
        return paths, 0.0

    if channel_cfg.visual.mode == "atmosphere":
        frames = extract_atmosphere_frames(run_dir, loops_dir=loops_dir, count=count, force=force_bg)
        if frames:
            paths = list(frames)
            while len(paths) < count:
                paths.append(paths[len(paths) % len(frames)])
            enriched_seen: set[Path] = set()
            for idx, frame_path in enumerate(paths[:count]):
                if frame_path in enriched_seen:
                    continue
                enriched_seen.add(frame_path)
                if not has_right_side_visual_interest(frame_path):
                    logger.info(
                        "Miniaturas (atmosphere): frame %s sin sujeto en mitad derecha; "
                        "componiendo silueta temática (tema=%s).",
                        frame_path.name,
                        theme,
                    )
                    render_thumbnail_thematic_bg(
                        frame_path,
                        theme=theme,
                        channel_mode=channel_cfg.channel_mode,
                        variant_index=idx,
                        base_image_path=frame_path,
                        width=THUMBNAIL_WIDTH,
                        height=THUMBNAIL_HEIGHT,
                        modern_era=modern_era,
                    )
            return paths[:count], 0.0

    # Fallback sin escenas previas o sin video/loop en disco:
    if (image_provider is None and test_mode) or isinstance(image_provider, MockPlaceholderImageProvider):
        variants_dir = run_dir / THUMB_VARIANTS_DIRNAME
        variants_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for idx in range(count):
            bg_path = variants_dir / f"bg_frame_{idx + 1}.png"
            if force_bg or not _is_valid_image_file(bg_path) or not has_right_side_visual_interest(bg_path):
                render_thumbnail_thematic_bg(
                    bg_path,
                    theme=theme,
                    channel_mode=channel_cfg.channel_mode,
                    variant_index=idx,
                    width=THUMBNAIL_WIDTH,
                    height=THUMBNAIL_HEIGHT,
                    modern_era=modern_era,
                )
            paths.append(bg_path)
        return paths, 0.0

    bg_path, _, image_cost = resolve_background_image(
        script,
        run_dir,
        channel_cfg,
        image_provider=image_provider,
        test_mode=test_mode,
        force_bg=force_bg,
        bg_prompt=bg_prompt,
        historical_card=historical_card,
        blueprint=blueprint,
    )
    return [bg_path] * count, image_cost


def _relative_to_run_or_str(path: Path, run_dir: Path) -> str:
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def generate_thumbnail_variants_for_job(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    hooks: list[str] | None = None,
    existing_variants: list[ThumbnailVariantMeta] | None = None,
    subtitle_badge: str | None = None,
    force: bool = False,
    test_mode: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    image_provider: ImageProvider | None = None,
    max_bytes: int = MAX_THUMBNAIL_BYTES,
    executable_path: str | None = None,
) -> ThumbnailVariantsBatchResult:
    """Genera 3 variantes reales en `runs/{job_id}/thumb_variants/variant_1..3.png` en una sola sesión Chromium."""
    logger = get_logger(__name__)
    run_dir = Path(runs_dir) / job_id
    target_official = run_dir / THUMBNAIL_FILENAME

    if not force and existing_variants and len(existing_variants) >= len(VARIANT_FILENAMES):
        existing_official = _try_load_existing_thumbnail(target_official, "", max_bytes)
        all_variants_valid = True
        for variant in existing_variants[: len(VARIANT_FILENAMES)]:
            v_path = Path(variant.path)
            if not v_path.is_absolute():
                v_path = run_dir / v_path
            if not _is_valid_thumbnail_file(v_path, max_bytes):
                all_variants_valid = False
                break
        if existing_official is not None and all_variants_valid:
            logger.info(
                "Variantes de miniatura omitidas (idempotencia): 3 variantes y %s ya son válidas.",
                existing_official.output_path,
            )
            return ThumbnailVariantsBatchResult(
                variants=list(existing_variants),
                thumbnail_path=existing_official.output_path,
                image_cost_usd=0.0,
                skipped=True,
            )

    script_path = run_dir / SCRIPT_FILENAME
    if not script_path.is_file():
        raise FileNotFoundError(f"Guion no encontrado: {script_path}. Ejecutá primero la etapa `script`.")
    script = load_json_model(ScriptDocument, script_path)

    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )

    historical_card, blueprint = _load_optional_historical_context(run_dir)

    metadata_hooks: list[str] = list(hooks or [])
    metadata_titles: list[str] = []
    primary_hook: str | None = None
    metadata_eyebrow: str | None = None
    metadata_bg_prompt: str | None = None
    metadata_path = run_dir / METADATA_FILENAME
    if metadata_path.is_file():
        try:
            meta = load_json_model(MetadataDocument, metadata_path)
            if not metadata_hooks:
                metadata_hooks = list(meta.thumbnail_hooks)
                metadata_titles = list(meta.title_options)
                primary_hook = meta.thumbnail_hook
            metadata_eyebrow = meta.thumbnail_eyebrow
            metadata_bg_prompt = meta.thumbnail_bg_prompt
        except ValidationError:
            pass

    resolved_hooks = normalize_thumbnail_hooks(
        metadata_hooks,
        primary_hook=primary_hook,
        title_options=metadata_titles,
        story_title=script.title,
        language=resolved_channel.language,
        count=len(VARIANT_FILENAMES),
    )

    backgrounds, image_cost = _resolve_variant_backgrounds(
        script,
        run_dir,
        resolved_channel,
        count=len(VARIANT_FILENAMES),
        loops_dir=loops_dir,
        image_provider=image_provider,
        test_mode=test_mode,
        force_bg=force,
        historical_card=historical_card,
        blueprint=blueprint,
        bg_prompt=metadata_bg_prompt,
    )

    templates, accents = _build_variant_templates_and_accents(
        resolved_channel,
        templates_dir,
        count=len(VARIANT_FILENAMES),
    )
    labels = (
        _VARIANT_LABELS_EN
        if resolved_channel.language.strip().lower().startswith("en")
        else _VARIANT_LABELS_ES
    )
    raw_badge = (
        subtitle_badge.strip()
        if subtitle_badge is not None
        else (metadata_eyebrow.strip() if metadata_eyebrow else "")
    )
    resolved_badge = resolve_verified_eyebrow(raw_badge, historical_card=historical_card)

    variants_dir = run_dir / THUMB_VARIANTS_DIRNAME
    variants_dir.mkdir(parents=True, exist_ok=True)

    specs: list[ThumbnailVariantRequest] = []
    for idx, filename in enumerate(VARIANT_FILENAMES):
        specs.append(
            ThumbnailVariantRequest(
                template_id=templates[idx].name,
                hook_text=resolved_hooks[idx],
                subtitle_badge=resolved_badge,
                accent_color=accents[idx],
                background_path=backgrounds[idx],
                output_path=variants_dir / filename,
                extra_css=_VARIANT_EXTRA_CSS[idx % len(_VARIANT_EXTRA_CSS)],
                label=labels[idx],
            )
        )

    rendered_results = render_thumbnail_variants(
        specs,
        templates_dir=templates_dir,
        max_bytes=max_bytes,
        executable_path=executable_path,
    )

    # Copiar variante 0 como miniatura oficial `06_thumbnail.png` (o `.jpg` si se comprimió)
    primary_rendered = rendered_results[0].output_path
    official_target = (
        target_official.with_suffix(".jpg")
        if primary_rendered.suffix.lower() == ".jpg"
        else target_official
    )
    _atomic_write_bytes(official_target, primary_rendered.read_bytes())
    sibling = (
        target_official
        if official_target.suffix.lower() == ".jpg"
        else target_official.with_suffix(".jpg")
    )
    if sibling != official_target and sibling.is_file():
        sibling.unlink(missing_ok=True)

    variant_metas: list[ThumbnailVariantMeta] = []
    for idx, (spec, res) in enumerate(zip(specs, rendered_results)):
        variant_metas.append(
            ThumbnailVariantMeta(
                index=idx,
                label=spec.label,
                path=_relative_to_run_or_str(res.output_path, run_dir),
                hook_text=spec.hook_text,
                template_id=Path(res.template_name).stem,
                accent_color=spec.accent_color,
                background_path=_relative_to_run_or_str(spec.background_path, run_dir),
            )
        )

    logger.info(
        "Variantes de miniatura generadas: %d variantes en %s; oficial=%s",
        len(variant_metas),
        variants_dir,
        official_target,
    )
    return ThumbnailVariantsBatchResult(
        variants=variant_metas,
        thumbnail_path=official_target,
        image_cost_usd=image_cost,
        skipped=False,
    )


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

    historical_card, blueprint = _load_optional_historical_context(run_dir)
    resolved_hook = (hook_text or "").strip()
    metadata_eyebrow: str | None = None
    metadata_bg_prompt: str | None = None
    metadata_path = run_dir / METADATA_FILENAME
    if metadata_path.is_file():
        try:
            metadata = load_json_model(MetadataDocument, metadata_path)
            if not resolved_hook and metadata.thumbnail_hook:
                resolved_hook = metadata.thumbnail_hook.strip()
            metadata_eyebrow = metadata.thumbnail_eyebrow
            metadata_bg_prompt = metadata.thumbnail_bg_prompt
        except ValidationError:
            pass
    if not resolved_hook:
        resolved_hook = _fallback_hook_from_title(script.title)

    raw_badge = (
        subtitle_badge.strip()
        if subtitle_badge is not None
        else (metadata_eyebrow.strip() if metadata_eyebrow else "")
    )
    resolved_badge = resolve_verified_eyebrow(raw_badge, historical_card=historical_card)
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
            bg_prompt=metadata_bg_prompt,
            historical_card=historical_card,
            blueprint=blueprint,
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
