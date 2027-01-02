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
import math
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError
from pydantic import ValidationError

from src.metadata_gen import (
    BLUEPRINT_FILENAME,
    HISTORICAL_CARD_FILENAME,
    STORY_BIBLE_FILENAME,
    load_script_facts,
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
    SleepSceneBible,
    StoryBible,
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
from src.tts_text_normalizer import strip_script_dialogue_voice_tags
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
CONFESIONES_MAX_THUMBNAIL_BYTES = 1_500_000  # Tope estricto para miniaturas de confesiones (< 1.5 MB)
CONFESIONES_MIN_HOOK_FONT_PX = 52
DASTORIES_MIN_HOOK_FONT_PX = 68
# Caja (ancho, alto) y tope en px del hook en cada plantilla: con 2–4 palabras el texto debe leerse a 168x94.
CONFESIONES_HOOK_BOXES: dict[str, tuple[int, int, int]] = {
    "dastories_high_contrast.html": (690, 600, 190),
    "template_reddit_card.html": (1010, 330, 190),
    "template_split_drama.html": (610, 560, 180),
}
# Brillo medio (0–255) que se busca en los fondos de confesiones y mínimo aceptable tras la corrección de color.
CONFESIONES_BG_TARGET_LUMA = 130.0
CONFESIONES_BG_MIN_LUMA = 90.0
CONFESIONES_BG_CANDIDATES = 18
YOUTUBE_DURATION_BADGE_SAFE_ZONE: tuple[int, int, int, int] = (1040, 610, 1280, 720)

SCRIPT_FILENAME = "02_script.json"
METADATA_FILENAME = "06_metadata.json"
THUMBNAIL_FILENAME = "06_thumbnail.png"
THUMBNAIL_BG_FILENAME = "06_thumbnail_bg.png"
BASE_VIDEO_REL_PATH = Path("tmp_clips") / "video_base.mp4"
THUMB_VARIANTS_DIRNAME = "thumb_variants"
VARIANT_FILENAMES: tuple[str, ...] = ("variant_1.png", "variant_2.png", "variant_3.png")

DEFAULT_TEMPLATES_DIR = Path("templates/thumbnails")
DEFAULT_PROMPTS_DIR = Path("prompts")
PROMPT_SLEEP_THUMBNAIL_BG = "04_thumbnail_bg_sleep.md"
SLEEP_SCENE_BIBLE_FILENAME = "02a_sleep_scene_bible.json"
DEFAULT_PREVIEWS_DIR = Path("runs/_thumb_previews")
DEFAULT_LOOPS_DIR = Path("assets/loops")
AVAILABLE_TEMPLATES: tuple[str, ...] = (
    "sleep_history.html",
    "archive_documentary.html",
    "mystery_editorial.html",
    "relatos_nocturnos.html",
    "confesiones_venganza.html",
    "confesiones_venganza_reddit_card.html",
    "template_reddit_card.html",
    "template_split_drama.html",
    "dastories_high_contrast.html",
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
    "confesiones_venganza.html": "#FFD400",
    "confesiones_venganza_reddit_card.html": "#FF4500",
    "template_reddit_card.html": "#E11D48",
    "template_split_drama.html": "#E11D48",
    "dastories_high_contrast.html": "#FFE600",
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
_SLEEP_LONG_NICHE_BADGE_RE = re.compile(
    r"\b(?:relaxing\s+bedtime\s+history|history\s+for\s+sleep|sleep\s+stories\s+for\s+adults|"
    r"boring\s+history\s+for\s+sleep|calm\s+history\s+narration|bedtime\s+history\s+for\s+sleep)\b",
    re.IGNORECASE,
)


def _sanitize_sleep_thumbnail_badge(badge: str) -> str:
    """Oculta `subtitle_badge` largos de nicho/eslogan en `sleep_history.html` preservando eyebrows cortos."""
    cleaned = " ".join((badge or "").strip().split())
    if not cleaned:
        return ""
    if _SLEEP_LONG_NICHE_BADGE_RE.search(cleaned):
        return ""
    words = [w for w in re.split(r"[\s·•|/\-–—]+", cleaned) if w]
    if len(words) > 4 or len(cleaned) > 32:
        return ""
    return cleaned


def _compute_sleep_hook_font_size(hook_text: str) -> int:
    """Calcula un `font-size` en px para que `hook_text` quepa en máximo 2 líneas sin cortes incómodos."""
    cleaned = " ".join((hook_text or "").strip().split())
    if not cleaned:
        return 76
    words = cleaned.split(" ")
    max_word_len = max(len(w) for w in words)
    total_len = len(cleaned)
    size_by_word = int(610 / max(1.0, max_word_len * 0.66))
    size_by_total = int(1120 / max(1.0, total_len * 0.65))
    return max(48, min(80, size_by_word, size_by_total))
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
    raw_configured = (channel_cfg.packaging.thumbnail_template or "").strip()
    if raw_configured:
        try:
            return resolve_template_path(raw_configured, templates_dir)
        except FileNotFoundError:
            pass

    if channel_cfg.channel_mode == "sleep_history":
        return resolve_template_path("sleep_history.html", templates_dir)
    if channel_cfg.channel_mode == "confesiones_venganza":
        return resolve_template_path("template_reddit_card.html", templates_dir)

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


def _text_width_em(text: str) -> float:
    """Ancho aproximado, en `em`, de un texto en Liberation Sans Bold con `letter-spacing: -0.02em`."""
    widths = {" ": 0.28, "I": 0.28, "Í": 0.28, "J": 0.56, "M": 0.83, "W": 0.94, ".": 0.28, ",": 0.28, "¡": 0.33, "!": 0.33}
    return sum(widths.get(ch.upper(), 0.56 if ch.isdigit() else 0.71) - 0.02 for ch in text)


def compute_confesiones_hook_font_size(
    hook_text: str,
    *,
    min_px: int = CONFESIONES_MIN_HOOK_FONT_PX,
    max_px: int = 190,
    box: tuple[int, int] = (1010, 330),
) -> int:
    """El font-size más grande con el que el hook entra en `box` (ancho, alto) sin cortar palabras."""
    words = re.sub(r"(?<=\d) (?=\w)", "_", " ".join((hook_text or "").split())).split()  # "48 HORAS" no se parte
    for size in range(max_px, min_px, -2):
        lines, current = 1, 0.0
        for word in words:
            width = _text_width_em(word) * size
            if width > box[0]:
                break
            joined = width if current == 0 else current + 0.26 * size + width
            if joined > box[0]:
                lines, current = lines + 1, width
            else:
                current = joined
        else:
            if lines * 1.06 * size <= box[1]:
                return size
    return min_px


def build_highlighted_hook_html(
    hook_text: str,
    highlight_span: str | None = None,
) -> str:
    """Construye HTML seguro resaltando `highlight_span` dentro de `hook_text` con `<span class="hook-highlight">`."""
    cleaned = " ".join((hook_text or "").strip().split())
    if not cleaned:
        return ""
    span = " ".join((highlight_span or "").strip().split())
    if span:
        pattern = re.compile(re.escape(span), re.IGNORECASE)
        match = pattern.search(cleaned)
        if match:
            before = html.escape(cleaned[: match.start()], quote=True)
            mid = html.escape(cleaned[match.start() : match.end()], quote=True)
            after = html.escape(cleaned[match.end() :], quote=True)
            return f'{before}<span class="hook-highlight">{mid}</span>{after}'
    # Fallback determinista: resaltar hasta `…` / `:` / `,` o las primeras 3–4 palabras
    for sep in ("…", "...", ":"):
        if sep in cleaned:
            head, tail = cleaned.split(sep, 1)
            if head.strip():
                return (
                    f'<span class="hook-highlight">{html.escape(head.strip() + sep, quote=True)}</span>'
                    f"{html.escape(tail, quote=True)}"
                )
    words = cleaned.split()
    if 2 <= len(words) <= 4:  # en un hook corto, lo fuerte va al final ("LE DIERON 48 HORAS")
        head_n = len(words) // 2
        return (
            f'{html.escape(" ".join(words[:head_n]), quote=True)} '
            f'<span class="hook-highlight">{html.escape(" ".join(words[head_n:]), quote=True)}</span>'
        )
    split_n = min(4, max(2, len(words) // 2))
    head_txt = " ".join(words[:split_n])
    tail_txt = " ".join(words[split_n:])
    if tail_txt:
        return (
            f'<span class="hook-highlight">{html.escape(head_txt, quote=True)}</span> '
            f"{html.escape(tail_txt, quote=True)}"
        )
    return f'<span class="hook-highlight">{html.escape(cleaned, quote=True)}</span>'


def validate_thumbnail_layout_qa(
    html_content: str,
    *,
    output_path: str | Path | None = None,
    max_bytes: int = CONFESIONES_MAX_THUMBNAIL_BYTES,
    min_font_px: int = CONFESIONES_MIN_HOOK_FONT_PX,
) -> list[str]:
    """Control de calidad automático para miniaturas de `confesiones_venganza`:
    - Ningún texto principal baja de `min_font_px` (52px).
    - Ningún elemento fijo invade la esquina inferior derecha reservada al badge de duración de YouTube.
    - Peso final del archivo exportado `<= max_bytes` (< 1.5 MB).
    """
    issues: list[str] = []
    font_matches = [
        int(m.group(1))
        for m in re.finditer(r"(?:--hook-font-size\s*:\s*|(?:\.hook\s*\{[^}]*font-size\s*:\s*))(\d+)px", html_content)
    ]
    if font_matches:
        effective_px = font_matches[-1]
        if effective_px < min_font_px:
            issues.append(
                f"Tamaño de fuente efectivo del hook ({effective_px}px) es menor al mínimo obligatorio ({min_font_px}px)."
            )
    if re.search(r"bottom\s*:\s*0(?:px)?\s*;\s*right\s*:\s*0(?:px)?", html_content, re.IGNORECASE):
        issues.append(
            "Elemento posicionado en la esquina inferior derecha (bottom:0; right:0), "
            "que colisiona con el badge de duración de YouTube."
        )
    if output_path is not None:
        out_file = Path(output_path)
        if not out_file.is_file():
            issues.append(f"Archivo de miniatura no encontrado: {out_file}")
        else:
            size_bytes = out_file.stat().st_size
            if size_bytes > max_bytes:
                issues.append(
                    f"La miniatura excede el límite de peso ({size_bytes} bytes > {max_bytes} bytes)."
                )
    return issues


def render_thumbnail_html(
    template_path: str | Path,
    *,
    image_data_uri: str,
    hook_text: str,
    highlight_span: str | None = None,
    subtitle_badge: str | None = "",
    accent_color: str = "#F59E0B",
    extra_css: str | None = "",
    quote_text: str = "",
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
    is_sleep_template = path.name.lower() == "sleep_history.html"
    if is_sleep_template:
        cleaned_badge = _sanitize_sleep_thumbnail_badge(cleaned_badge)

    raw_html = path.read_text(encoding="utf-8")
    hook_html = build_highlighted_hook_html(cleaned_hook, highlight_span=highlight_span)
    if path.name.lower() in CONFESIONES_HOOK_BOXES:
        hook_html = re.sub(r"(?<=\d) (?=\w)", "&nbsp;", hook_html)
    replacements = {
        "{{image_data_uri}}": image_data_uri,
        "{{hook_text}}": html.escape(cleaned_hook, quote=True),
        "{{hook_html}}": hook_html,
        "{{subtitle_badge}}": html.escape(cleaned_badge, quote=True),
        "{{accent_color}}": accent_color.strip(),
        "{{quote_text}}": html.escape(" ".join((quote_text or "").split()), quote=True),
    }
    for placeholder, value in replacements.items():
        raw_html = raw_html.replace(placeholder, value)

    extra_blocks: list[str] = []
    if is_sleep_template:
        hook_px = _compute_sleep_hook_font_size(cleaned_hook)
        extra_blocks.append(f":root {{ --hook-font-size: {hook_px}px; }}")
    elif path.name.lower() in CONFESIONES_HOOK_BOXES:
        box_w, box_h, max_px = CONFESIONES_HOOK_BOXES[path.name.lower()]
        min_px = DASTORIES_MIN_HOOK_FONT_PX if path.name.lower().startswith("dastories") else CONFESIONES_MIN_HOOK_FONT_PX
        hook_px = compute_confesiones_hook_font_size(cleaned_hook, min_px=min_px, max_px=max_px, box=(box_w, box_h))
        extra_blocks.append(f":root {{ --hook-font-size: {hook_px}px; }}")
    elif path.name.lower() == "confesiones_venganza.html":
        if len(cleaned_hook) > 22:
            extra_blocks.append(".hook { font-size: 94px !important; }")
        elif len(cleaned_hook) > 16:
            extra_blocks.append(".hook { font-size: 106px !important; }")
    elif path.name.lower() == "confesiones_venganza_reddit_card.html":
        if len(cleaned_hook) > 26:
            extra_blocks.append(".hook { font-size: 68px !important; }")
        elif len(cleaned_hook) > 18:
            extra_blocks.append(".hook { font-size: 76px !important; }")
    cleaned_css = (extra_css or "").strip()
    if cleaned_css:
        extra_blocks.append(cleaned_css)
    if extra_blocks and "</style>" in raw_html:
        injected = "\n    ".join(extra_blocks)
        raw_html = raw_html.replace("</style>", f"\n    {injected}\n  </style>", 1)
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


def resolve_confesiones_quote(run_dir: Path, script: ScriptDocument | None = None, *, hook: str = "") -> str:
    """Comienzo de la frase hiriente para el globo de chat (hasta 6 palabras), o `""` si no hay una usable."""
    if script is None:
        script_path = Path(run_dir) / SCRIPT_FILENAME
        if not script_path.is_file():
            return ""
        script = load_json_model(ScriptDocument, script_path)
    for quote in load_script_facts(script, Path(run_dir)).key_quotes:
        clause = re.split(r"[,.;:…!?]", quote.strip("¿¡ "))[0].strip()
        if 2 <= len(clause.split()) <= 6 and len(clause) <= 32 and clause.casefold() not in hook.casefold():
            return clause
    return ""


def score_confesiones_background(image: Image.Image) -> float:
    """Puntúa un frame: premia luz media, contraste, color y nitidez; castiga lo oscuro, lo marrón y lo borroso."""
    small = image.convert("RGB").resize((160, 90))
    gray = small.convert("L")
    luma, contrast = ImageStat.Stat(gray).mean[0], ImageStat.Stat(gray).stddev[0]
    sharpness = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    brown = vivid = 0
    hues: set[int] = set()
    pixels = list(small.convert("HSV").getdata())
    for hue, sat, val in pixels:
        if 10 <= hue <= 35 and sat > 60 and val < 170:
            brown += 1
        elif sat > 90 and val > 120:
            vivid += 1
            hues.add(hue // 32)
    total = len(pixels)
    return (
        1.0 - min(1.0, abs(luma - CONFESIONES_BG_TARGET_LUMA) / 90.0)
        + min(1.0, contrast / 60.0)
        + min(1.0, sharpness / 20.0)
        + vivid / total
        + 0.12 * len(hues)
        - 1.5 * brown / total
        - (1.0 if luma < 70 else 0.0)
    )


def grade_confesiones_background(image: Image.Image) -> Image.Image:
    """Corrección de color: niveles, brillo medio objetivo, saturación y una viñeta suave en los bordes."""
    graded = ImageOps.autocontrast(image.convert("RGB"), cutoff=0.5, preserve_tone=True)
    luma = max(1.0, ImageStat.Stat(graded.convert("L")).mean[0])
    if luma < CONFESIONES_BG_TARGET_LUMA:
        gamma = max(0.45, math.log(CONFESIONES_BG_TARGET_LUMA / 255.0) / math.log(min(0.99, luma / 255.0)))
        graded = graded.point([round(255 * (i / 255) ** gamma) for i in range(256)] * 3)
    graded = ImageEnhance.Contrast(ImageEnhance.Color(graded).enhance(1.05)).enhance(1.05)
    width, height = graded.size
    mask = Image.new("L", (width // 8, height // 8), 185)
    ImageDraw.Draw(mask).ellipse((-width // 40, -height // 40, width // 8 + width // 40, height // 8 + height // 40), fill=255)
    vignette = mask.filter(ImageFilter.GaussianBlur(width // 80)).resize((width, height), Image.Resampling.BICUBIC)
    return ImageChops.multiply(graded, Image.merge("RGB", (vignette,) * 3))


def _extract_frame(source: Path, timestamp: float, target: Path, *, width: int, height: int) -> bool:
    cmd = [
        "ffmpeg", "-y", "-ss", f"{timestamp:.3f}", "-i", str(source), "-frames:v", "1", "-vf",
        f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}", str(target),
    ]  # fmt: skip
    return run_cmd(cmd, check=False, logger=get_logger(__name__)).returncode == 0 and _is_valid_image_file(target)


def extract_confesiones_backgrounds(
    run_dir: str | Path,
    *,
    gameplay_dir: str | Path | None = None,
    count: int = 3,
    force: bool = False,
) -> list[Path]:
    """Elige los `count` frames más luminosos y nítidos del gameplay y les aplica la corrección de color.

    Usa `tmp_clips/video_base.mp4` (sin subtítulos) o, si ya se borró, los clips de gameplay del canal.
    """
    logger = get_logger(__name__)
    run_root = Path(run_dir)
    variants_dir = run_root / THUMB_VARIANTS_DIRNAME
    targets = [variants_dir / f"bg_frame_{idx}.png" for idx in range(1, count + 1)]
    if not force and all(_is_valid_image_file(path) for path in targets):
        return targets

    base_video = run_root / BASE_VIDEO_REL_PATH
    sources = [base_video] if base_video.is_file() and base_video.stat().st_size > 0 else []
    if not sources and gameplay_dir and Path(gameplay_dir).is_dir():
        sources = sorted(p for p in Path(gameplay_dir).glob("*.mp4") if p.stat().st_size > 0)
    if not sources:
        return []

    variants_dir.mkdir(parents=True, exist_ok=True)
    durations = {src: _probe_video_duration_sec(src) or 0.0 for src in sources}
    scored: list[tuple[float, Path, float]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for idx in range(CONFESIONES_BG_CANDIDATES):
            src = sources[idx % len(sources)]
            timestamp = durations[src] * (idx + 0.5) / CONFESIONES_BG_CANDIDATES
            sample = Path(tmp) / f"{idx}.png"
            if _extract_frame(src, timestamp, sample, width=320, height=180):
                with Image.open(sample) as img:
                    scored.append((score_confesiones_background(img), src, timestamp))
    scored.sort(key=lambda item: -item[0])

    result: list[Path] = []
    for (score, src, timestamp), target in zip(scored, targets):
        if not _extract_frame(src, timestamp, target, width=THUMBNAIL_WIDTH, height=THUMBNAIL_HEIGHT):
            continue
        with Image.open(target) as img:
            graded = grade_confesiones_background(img)
        graded.save(target, format="PNG")
        luma = ImageStat.Stat(graded.convert("L")).mean[0]
        log = logger.info if luma >= CONFESIONES_BG_MIN_LUMA else logger.warning
        log("Miniaturas (confesiones): fondo %s de %s en %.1f s (puntaje %.2f, brillo %.0f).", target.name, src.name, timestamp, score, luma)
        result.append(target)
    return result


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


def _load_optional_sleep_story_context(
    run_dir: Path,
    *,
    blueprint: ScriptBlueprint | None = None,
) -> tuple[SleepSceneBible | None, StoryBible | None]:
    sleep_scene_bible: SleepSceneBible | None = (
        blueprint.sleep_scene_bible if blueprint is not None else None
    )
    story_bible: StoryBible | None = (
        blueprint.story_bible if blueprint is not None else None
    )
    if sleep_scene_bible is None:
        ssb_path = run_dir / SLEEP_SCENE_BIBLE_FILENAME
        if ssb_path.is_file():
            try:
                sleep_scene_bible = load_json_model(SleepSceneBible, ssb_path)
            except ValidationError:
                pass
    if story_bible is None:
        sb_path = run_dir / STORY_BIBLE_FILENAME
        if sb_path.is_file():
            try:
                story_bible = load_json_model(StoryBible, sb_path)
            except ValidationError:
                pass
    return sleep_scene_bible, story_bible


def build_sleep_thumbnail_bg_prompt(
    *,
    script: ScriptDocument | None = None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    sleep_scene_bible: SleepSceneBible | None = None,
    story_bible: StoryBible | None = None,
    metadata_bg_prompt: str | None = None,
    prompts_dir: str | Path = DEFAULT_PROMPTS_DIR,
) -> str:
    """Construye el prompt 16:9 de pintura al óleo nocturna desde el Story Bible/Sleep Scene Bible."""
    era = ""
    for candidate in (
        historical_card.exact_period if historical_card is not None else "",
        story_bible.canonical_timeframe if story_bible is not None else "",
        sleep_scene_bible.historical_setting if sleep_scene_bible is not None else "",
        blueprint.era_and_setting if blueprint is not None else "",
    ):
        if candidate and candidate.strip():
            era = candidate.strip()
            break
    era = era or "a quiet historical evening"

    location = ""
    for candidate in (
        historical_card.specific_location if historical_card is not None else "",
        story_bible.canonical_location if story_bible is not None else "",
        (
            sleep_scene_bible.location_progression[0]
            if sleep_scene_bible is not None and sleep_scene_bible.location_progression
            else ""
        ),
        sleep_scene_bible.historical_setting if sleep_scene_bible is not None else "",
        blueprint.era_and_setting if blueprint is not None else "",
        script.title if script is not None else "",
    ):
        if candidate and candidate.strip():
            location = candidate.strip()
            break
    location = location or "a secluded historic landscape"

    weather = ""
    if blueprint is not None and blueprint.environment_lock is not None and blueprint.environment_lock.weather.strip():
        weather = blueprint.environment_lock.weather.strip()

    corpus_parts: list[str] = []
    if sleep_scene_bible is not None:
        corpus_parts.append(sleep_scene_bible.historical_setting)
        corpus_parts.extend(sleep_scene_bible.location_progression)
        corpus_parts.extend(sleep_scene_bible.sensory_palette)
    if historical_card is not None:
        corpus_parts.extend(historical_card.period_material_vocabulary)
    if blueprint is not None:
        corpus_parts.append(blueprint.era_and_setting)
        corpus_parts.extend(blueprint.visual_anchors)
    if metadata_bg_prompt:
        corpus_parts.append(metadata_bg_prompt)
    if script is not None:
        corpus_parts.append(script.title)
        if script.scenes:
            corpus_parts.append(script.scenes[0].visual_prompt)
    corpus_low = " ".join(p for p in corpus_parts if p).lower()

    if not weather:
        if any(tok in corpus_low for tok in ("rain", "drizzle", "downpour", "rainy")):
            weather = "soft steady night rain"
        elif any(tok in corpus_low for tok in ("snow", "winter", "frost", "snowfall")):
            weather = "quiet falling snow at night"
        elif any(tok in corpus_low for tok in ("fog", "mist", "misty")):
            weather = "drifting evening mist"
        elif any(tok in corpus_low for tok in ("wind", "breeze", "gale")):
            weather = "cool nocturnal breeze"
        else:
            weather = "calm nocturnal mist"

    if any(tok in corpus_low for tok in ("carriage", "stagecoach", "coach", "wagon")):
        focal_object = "a weathered wooden carriage lit by a warm glowing oil lantern"
    elif any(tok in corpus_low for tok in ("fireplace", "hearth", "embers", "chimney")):
        focal_object = "a warm stone hearth fireplace with softly glowing amber embers"
    elif any(tok in corpus_low for tok in ("candle", "tallow", "beeswax")):
        focal_object = "a flickering tallow candle glowing beside aged wood and linen"
    elif any(tok in corpus_low for tok in ("lighthouse", "harbor", "harbour", "pier", "dock")):
        focal_object = "a warm amber harbour lantern shining softly above still dark water"
    elif any(tok in corpus_low for tok in ("lantern", "lamp", "oil lamp")):
        focal_object = "a warm glowing brass oil lantern casting amber light into the night"
    else:
        focal_object = "a warm glowing oil lantern beside weathered timber and stone"

    tpl_path = Path(prompts_dir) / PROMPT_SLEEP_THUMBNAIL_BG
    if tpl_path.is_file():
        template_text = tpl_path.read_text(encoding="utf-8").strip()
    else:
        template_text = (
            "Dark nocturnal oil painting, 16:9 widescreen composition set in {{era}}, {{location}}, "
            "during {{weather}}, with {{focal_object}} warmly lit on the right 60% and dark negative space "
            "on the left 40% for text, no text, no watermarks."
        )
    return (
        template_text.replace("{{era}}", era)
        .replace("{{location}}", location)
        .replace("{{weather}}", weather)
        .replace("{{focal_object}}", focal_object)
    )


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
    if not force_bg and _is_valid_image_file(bg_path) and (
        channel_cfg.channel_mode == "sleep_history" or has_right_side_visual_interest(bg_path)
    ):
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
            "Miniatura: generando fondo temático de emergencia (tema=%s, modo=%s)...",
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

    if channel_cfg.channel_mode == "sleep_history":
        sleep_scene_bible, story_bible = _load_optional_sleep_story_context(run_root, blueprint=blueprint)
        prompt_to_use = build_sleep_thumbnail_bg_prompt(
            script=script,
            blueprint=blueprint,
            historical_card=historical_card,
            sleep_scene_bible=sleep_scene_bible,
            story_bible=story_bible,
            metadata_bg_prompt=bg_prompt,
        )
    else:
        prompt_to_use = (bg_prompt or "").strip() or target_scene.visual_prompt

    logger.info(
        "Miniatura: generando imagen de fondo dedicada (%s, mood=%s)...",
        type(provider).__name__,
        target_scene.mood,
    )
    try:
        saved_path, cost_usd = provider.generate(
            prompt_to_use,
            bg_path,
            width=THUMBNAIL_WIDTH,
            height=THUMBNAIL_HEIGHT,
            seed=target_scene.scene_id,
        )
    except Exception as exc:
        logger.warning(
            "Miniatura: falló la generación de imagen de fondo (%s); usando silueta procedural de emergencia.",
            exc,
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

    if channel_cfg.channel_mode != "sleep_history" and not has_right_side_visual_interest(saved_path):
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
    highlight_span: str | None = None,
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
    is_confesiones_tpl = template_path.name.lower() in {
        "template_reddit_card.html",
        "template_split_drama.html",
        "dastories_high_contrast.html",
    }
    effective_max_bytes = min(max_bytes, CONFESIONES_MAX_THUMBNAIL_BYTES) if is_confesiones_tpl else max_bytes
    rendered_html = render_thumbnail_html(
        template_path,
        image_data_uri=data_uri,
        hook_text=hook_text,
        highlight_span=highlight_span,
        subtitle_badge=subtitle_badge,
        accent_color=accent_color,
        extra_css=extra_css,
    )
    png_bytes = render_html_batch_to_png([rendered_html], executable_path=executable_path)[0]
    saved_path, size_bytes, compressed = enforce_thumbnail_size(
        png_bytes,
        output_path,
        max_bytes=effective_max_bytes,
    )
    if is_confesiones_tpl:
        min_px = (
            DASTORIES_MIN_HOOK_FONT_PX
            if template_path.name.lower() == "dastories_high_contrast.html"
            else CONFESIONES_MIN_HOOK_FONT_PX
        )
        qa_issues = validate_thumbnail_layout_qa(
            rendered_html,
            output_path=saved_path,
            max_bytes=effective_max_bytes,
            min_font_px=min_px,
        )
        if qa_issues:
            raise RuntimeError(f"THUMBNAIL_LAYOUT_QA_FAILED ({template_path.name}): {' | '.join(qa_issues)}")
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
    highlight_span: str | None = None
    extra_css: str = ""
    label: str = ""
    quote_text: str = ""


def render_thumbnail_from_params(
    *,
    template_id: str | Path,
    hook_text: str,
    highlight_span: str | None = None,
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
        highlight_span=highlight_span,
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
                highlight_span=spec.highlight_span,
                subtitle_badge=spec.subtitle_badge,
                accent_color=spec.accent_color,
                extra_css=spec.extra_css,
                quote_text=spec.quote_text,
            )
        )
        resolved_templates.append(tpl_path)

    png_list = render_html_batch_to_png(html_docs, executable_path=executable_path)

    results: list[ThumbnailResult] = []
    for spec, tpl_path, rendered_html, png_bytes in zip(variants, resolved_templates, html_docs, png_list):
        is_confesiones_tpl = tpl_path.name.lower() in {
            "template_reddit_card.html",
            "template_split_drama.html",
            "dastories_high_contrast.html",
        }
        effective_max_bytes = min(max_bytes, CONFESIONES_MAX_THUMBNAIL_BYTES) if is_confesiones_tpl else max_bytes
        saved_path, size_bytes, compressed = enforce_thumbnail_size(
            png_bytes,
            spec.output_path,
            max_bytes=effective_max_bytes,
        )
        if is_confesiones_tpl:
            min_px = (
                DASTORIES_MIN_HOOK_FONT_PX
                if tpl_path.name.lower() == "dastories_high_contrast.html"
                else CONFESIONES_MIN_HOOK_FONT_PX
            )
            qa_issues = validate_thumbnail_layout_qa(
                rendered_html,
                output_path=saved_path,
                max_bytes=effective_max_bytes,
                min_font_px=min_px,
            )
            if qa_issues:
                raise RuntimeError(f"THUMBNAIL_LAYOUT_QA_FAILED ({tpl_path.name}): {' | '.join(qa_issues)}")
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
    elif channel_cfg.channel_mode == "confesiones_venganza":
        # Exclusivamente Estilo A (Escena dramática + texto 2 colores) y Estilo B (Tarjeta Reddit viral)
        allowed_pool = ("dastories_high_contrast.html", "template_reddit_card.html", "template_split_drama.html")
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
    if channel_cfg.channel_mode == "confesiones_venganza":
        preferred_accents: tuple[str, ...] = ("#FFE600", "#E11D48", "#E11D2E")
    else:
        preferred_accents = (_pick_accent_color(channel_cfg, primary_tpl.name).upper(), *channel_cfg.packaging.brand_colors, *_VARIANT_ACCENT_FALLBACKS)
    for raw_color in (*preferred_accents, *_VARIANT_ACCENT_FALLBACKS):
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

    # En `sleep_history`, si el job llega con 0 imágenes de escena, generamos automáticamente
    # 1 imagen de fondo 16:9 atmosférica específica del episodio desde el Story Bible/Sleep Scene Bible
    # y dejamos la silueta procedural únicamente como fallback de emergencia ante fallo.
    if channel_cfg.channel_mode == "sleep_history":
        top_scenes = select_top_scene_images(script, run_dir, count=count)
        if top_scenes:
            paths = [img_path for _, img_path in top_scenes]
            while len(paths) < count:
                paths.append(paths[len(paths) % len(top_scenes)])
            return paths[:count], 0.0

        dedicated_bg = run_dir / THUMBNAIL_BG_FILENAME
        if not force_bg and _is_valid_image_file(dedicated_bg):
            logger.info("Miniaturas (sleep_history): reutilizando fondo atmosférico 16:9 -> %s", dedicated_bg)
            return [dedicated_bg] * count, 0.0

        if image_provider is not None:
            provider = image_provider
        elif test_mode:
            provider = MockPlaceholderImageProvider(default_mood="calm")
        else:
            provider = build_image_provider(channel_cfg, fallback_to_mock=True)

        if not isinstance(provider, MockPlaceholderImageProvider):
            sleep_scene_bible, story_bible = _load_optional_sleep_story_context(run_dir, blueprint=blueprint)
            sleep_prompt = build_sleep_thumbnail_bg_prompt(
                script=script,
                blueprint=blueprint,
                historical_card=historical_card,
                sleep_scene_bible=sleep_scene_bible,
                story_bible=story_bible,
                metadata_bg_prompt=bg_prompt,
            )
            logger.info(
                "Miniaturas (sleep_history): 0 imágenes de escena; generando fondo atmosférico 16:9 (%s)...",
                type(provider).__name__,
            )
            try:
                saved_bg, cost_usd = provider.generate(
                    sleep_prompt,
                    dedicated_bg,
                    width=THUMBNAIL_WIDTH,
                    height=THUMBNAIL_HEIGHT,
                    seed=1,
                )
                if _is_valid_image_file(saved_bg):
                    return [saved_bg] * count, float(cost_usd)
                logger.warning(
                    "Miniaturas (sleep_history): imagen generada inválida en %s; usando silueta de emergencia.",
                    saved_bg,
                )
            except Exception as exc:
                logger.warning(
                    "Miniaturas (sleep_history): falló la generación de imagen atmosférica (%s); "
                    "usando silueta procedural de emergencia.",
                    exc,
                )
        else:
            logger.info(
                "Miniaturas (sleep_history): sin proveedor de imagen activo (modo=%s); "
                "usando silueta procedural de emergencia.",
                "test_mode" if test_mode else "mock",
            )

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

    if channel_cfg.channel_mode == "confesiones_venganza":
        frames = extract_confesiones_backgrounds(
            run_dir, gameplay_dir=channel_cfg.visual.gameplay_backgrounds_dir, count=count, force=force_bg
        )
        if frames:
            return [frames[idx % len(frames)] for idx in range(count)], 0.0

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
    highlight_span: str | None = None,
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
    script = strip_script_dialogue_voice_tags(load_json_model(ScriptDocument, script_path))

    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )

    historical_card, blueprint = _load_optional_historical_context(run_dir)

    metadata_hooks: list[str] = list(hooks or [])
    metadata_titles: list[str] = []
    primary_hook: str | None = None
    metadata_highlight_span: str | None = highlight_span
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
            if not metadata_highlight_span and meta.thumbnail_highlight_span:
                metadata_highlight_span = meta.thumbnail_highlight_span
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
        eyebrow=metadata_eyebrow,
        historical_card=historical_card,
        channel_mode=resolved_channel.channel_mode,
        script_facts=(
            load_script_facts(script, run_dir) if resolved_channel.channel_mode == "confesiones_venganza" else None
        ),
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
    resolved_badge = resolve_verified_eyebrow(
        raw_badge,
        historical_card=None if resolved_channel.channel_mode == "confesiones_venganza" else historical_card,
        channel_mode=resolved_channel.channel_mode,
    )

    variants_dir = run_dir / THUMB_VARIANTS_DIRNAME
    variants_dir.mkdir(parents=True, exist_ok=True)

    effective_batch_max_bytes = (
        min(max_bytes, CONFESIONES_MAX_THUMBNAIL_BYTES)
        if resolved_channel.channel_mode == "confesiones_venganza"
        else max_bytes
    )
    is_confesiones = resolved_channel.channel_mode == "confesiones_venganza"
    specs: list[ThumbnailVariantRequest] = []
    for idx, filename in enumerate(VARIANT_FILENAMES):
        specs.append(
            ThumbnailVariantRequest(
                template_id=templates[idx].name,
                hook_text=resolved_hooks[idx],
                highlight_span=metadata_highlight_span if idx == 0 else None,
                subtitle_badge=resolved_badge,
                accent_color=accents[idx],
                background_path=backgrounds[idx],
                output_path=variants_dir / filename,
                extra_css="" if is_confesiones else _VARIANT_EXTRA_CSS[idx % len(_VARIANT_EXTRA_CSS)],
                label=labels[idx],
                quote_text=resolve_confesiones_quote(run_dir, script, hook=resolved_hooks[idx]) if is_confesiones else "",
            )
        )

    rendered_results = render_thumbnail_variants(
        specs,
        templates_dir=templates_dir,
        max_bytes=effective_batch_max_bytes,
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
    script = strip_script_dialogue_voice_tags(load_json_model(ScriptDocument, script_path))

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
    metadata_highlight_span: str | None = None
    metadata_path = run_dir / METADATA_FILENAME
    if metadata_path.is_file():
        try:
            metadata = load_json_model(MetadataDocument, metadata_path)
            if not resolved_hook and metadata.thumbnail_hook:
                resolved_hook = metadata.thumbnail_hook.strip()
            metadata_eyebrow = metadata.thumbnail_eyebrow
            metadata_bg_prompt = metadata.thumbnail_bg_prompt
            metadata_highlight_span = metadata.thumbnail_highlight_span
        except ValidationError:
            pass
    if not resolved_hook and resolved_channel.channel_mode == "confesiones_venganza":
        resolved_hook = normalize_thumbnail_hooks(
            [],
            story_title=script.title,
            language=resolved_channel.language,
            count=1,
            channel_mode=resolved_channel.channel_mode,
            script_facts=load_script_facts(script, run_dir),
        )[0]
    if not resolved_hook:
        resolved_hook = _fallback_hook_from_title(script.title)

    raw_badge = (
        subtitle_badge.strip()
        if subtitle_badge is not None
        else (metadata_eyebrow.strip() if metadata_eyebrow else "")
    )
    resolved_badge = resolve_verified_eyebrow(
        raw_badge,
        historical_card=None if resolved_channel.channel_mode == "confesiones_venganza" else historical_card,
        channel_mode=resolved_channel.channel_mode,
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
            bg_prompt=metadata_bg_prompt,
            historical_card=historical_card,
            blueprint=blueprint,
        )

    effective_max_bytes = (
        min(max_bytes, CONFESIONES_MAX_THUMBNAIL_BYTES)
        if resolved_channel.channel_mode == "confesiones_venganza"
        else max_bytes
    )
    result = render_thumbnail(
        template_path,
        bg_path,
        target_output,
        hook_text=resolved_hook,
        highlight_span=metadata_highlight_span,
        subtitle_badge=resolved_badge,
        accent_color=resolved_accent,
        templates_dir=templates_dir,
        max_bytes=effective_max_bytes,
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
