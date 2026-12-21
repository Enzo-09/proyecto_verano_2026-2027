"""Motor procedural de escenas atmosféricas, placas documentales, overlays y fondos de miniatura.

Genera visuales 16:9 coherentes con la época, el escenario (`environment`) y el párrafo actual
sin requerir APIs externas:
- Escenas documentales variadas (`map_route`, `radio_signal`, `period_artifact`, `archival_landscape`)
  para mantener un ritmo visual de 10–18s en modo `archive_documentary`.
- Overlays minimalistas RGBA (fechas/lugares o citas cortas de radio/archivo) listos para
  superponer en FFmpeg con fade suave.
- 6 variantes nocturnas realmente distintas (sin espejado horizontal y sin lunas duplicadas) de
  muy bajo brillo (20%–30% de luminancia) para `sleep_history`.
- Detección de fondos planos y generación de siluetas/escenas temáticas fieles a la época y al
  escenario en la mitad derecha de las miniaturas 1280x720, diferenciadas por modo de canal.
"""

from __future__ import annotations

import math
import random
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

from src.models import HistoricalCard, ScriptBlueprint, ScriptDocument

DocumentaryShotType = Literal[
    "archival_landscape",
    "map_route",
    "radio_signal",
    "period_artifact",
    "evidence_dossier",
    "timeline_card",
    "transmission_excerpt",
    "radar_sonar_grid",
]

SHOT_CYCLE: tuple[DocumentaryShotType, ...] = (
    "archival_landscape",
    "map_route",
    "evidence_dossier",
    "radio_signal",
    "timeline_card",
    "period_artifact",
    "transmission_excerpt",
    "radar_sonar_grid",
)

SLEEP_VARIANT_COUNT = 6

CANONICAL_ENVIRONMENTS: tuple[str, ...] = (
    "snow_mountains",
    "great_lakes_storm",
    "open_water",
    "arctic_ice",
    "aviation_ocean",
    "renaissance_city",
    "interior_apothecary",
    "ancient_harbor",
    "ancient_city",
    "medieval_town",
    "desert",
    "forest",
    "generic_archive",
)

_INTERIOR_ENVIRONMENTS: frozenset[str] = frozenset({"interior_apothecary"})

_ENVIRONMENT_ALIASES: dict[str, str] = {
    "snow_mountains": "snow_mountains",
    "snowy_mountains": "snow_mountains",
    "snow_mountain": "snow_mountains",
    "mountains_snow": "snow_mountains",
    "alpine": "snow_mountains",
    "winter_mountains": "snow_mountains",
    "great_lakes_storm": "great_lakes_storm",
    "great_lakes": "great_lakes_storm",
    "lake_storm": "great_lakes_storm",
    "lake_superior": "great_lakes_storm",
    "open_water": "open_water",
    "ocean": "open_water",
    "sea": "open_water",
    "maritime": "open_water",
    "arctic_ice": "arctic_ice",
    "arctic_expedition": "arctic_ice",
    "arctic_ocean": "arctic_ice",
    "polar_ice": "arctic_ice",
    "polar": "arctic_ice",
    "aviation_ocean": "aviation_ocean",
    "aviation_pacific": "aviation_ocean",
    "renaissance_city": "renaissance_city",
    "renaissance": "renaissance_city",
    "renaissance_florence": "renaissance_city",
    "florence": "renaissance_city",
    "interior_apothecary": "interior_apothecary",
    "apothecary": "interior_apothecary",
    "herbalist": "interior_apothecary",
    "interior_workshop": "interior_apothecary",
    "ancient_harbor": "ancient_harbor",
    "alexandria": "ancient_harbor",
    "ancient_city": "ancient_city",
    "ancient_rome": "ancient_city",
    "ancient_greece": "ancient_city",
    "medieval_town": "medieval_town",
    "medieval": "medieval_town",
    "desert": "desert",
    "ancient_egypt": "desert",
    "forest": "forest",
    "generic_archive": "generic_archive",
}

_ENVIRONMENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "great_lakes_storm",
        (
            "edmund fitzgerald",
            "lake superior",
            "great lakes",
            "whitefish bay",
            "ore carrier",
            "lake freighter",
            "freighter",
            "gales of november",
            "lake huron",
            "lake michigan",
            "lake erie",
            "soo locks",
            "sault ste",
        ),
    ),
    (
        "snow_mountains",
        (
            "dyatlov",
            "ural mountains",
            "urals",
            "kholat syakhl",
            "snowy mountain",
            "snow mountain",
            "snowy pass",
            "mountain pass",
            "avalanche",
            "blizzard",
            "alpine",
            "snowstorm",
            "frostbite",
            "himalaya",
            "everest",
            "andes",
            "mountain ridge",
            "ski expedition",
            "snow slope",
            "tundra",
            "snow",
        ),
    ),
    (
        "interior_apothecary",
        (
            "apothecary",
            "herbalist",
            "herbal",
            "mortar and pestle",
            "tincture",
            "distillery",
            "alchemist",
            "alchemy",
            "potion",
            "elixir",
            "spice shop",
            "herb shop",
            "dried herbs",
            "scriptorium",
            "monastery library",
            "candlelit workshop",
            "botanical ledger",
        ),
    ),
    (
        "renaissance_city",
        (
            "florence",
            "firenze",
            "renaissance",
            "medici",
            "brunelleschi",
            "duomo",
            "ponte vecchio",
            "tuscany",
            "tuscan",
            "venice",
            "palazzo",
            "campanile",
            "1525",
            "15th century italy",
            "16th century italy",
        ),
    ),
    (
        "aviation_ocean",
        (
            "earhart",
            "amelia",
            "electra",
            "howland",
            "lae",
            "itasca",
            "aircraft",
            "airplane",
            "cockpit",
            "flight",
            "atoll",
            "runway",
            "navigator",
        ),
    ),
    (
        "arctic_ice",
        (
            "franklin",
            "erebus",
            "terror",
            "arctic",
            "northwest passage",
            "iceberg",
            "glacier",
            "polar",
            "pack ice",
            "antarctic",
            "shackleton",
            "endurance",
        ),
    ),
    (
        "ancient_harbor",
        (
            "alexandria",
            "pharos",
            "ptolemaic",
            "ptolemy",
            "library of alexandria",
            "serapeum",
            "cleopatra",
            "carthage",
        ),
    ),
    (
        "ancient_city",
        (
            "rome",
            "roman",
            "romans",
            "colosseum",
            "pompeii",
            "caesar",
            "augustus",
            "forum",
            "aqueduct",
            "tiber",
            "greece",
            "greek",
            "athens",
            "sparta",
            "parthenon",
            "acropolis",
            "delphi",
            "hellenic",
        ),
    ),
    (
        "desert",
        (
            "desert",
            "sahara",
            "dune",
            "caravan",
            "oasis",
            "canyon",
            "egypt",
            "egyptian",
            "pharaoh",
            "nile",
            "pyramid",
            "pyramids",
            "sphinx",
            "giza",
            "thebes",
        ),
    ),
    (
        "medieval_town",
        (
            "medieval",
            "castle",
            "cathedral",
            "monastery",
            "knight",
            "feudal",
            "plague",
            "abbey",
        ),
    ),
    (
        "open_water",
        (
            "ship",
            "vessel",
            "harbor",
            "lighthouse",
            "voyage",
            "sailor",
            "captain",
            "atlantic",
            "pacific",
            "ocean",
            "sea",
            "wreck",
            "shipwreck",
            "mary celeste",
            "ourang medan",
            "malacca",
            "strait",
            "cargo ship",
            "schooner",
            "steamer",
            "bermuda",
        ),
    ),
    (
        "forest",
        (
            "oak island",
            "nova scotia",
            "money pit",
            "misty island",
            "oak tree",
            "forest",
            "woods",
            "woodland",
            "wooded",
            "cabin",
            "pine",
            "wilderness",
            "taiga",
            "timber",
            "oak",
            "island",
            "grove",
            "trees",
            "tree",
            "clearing",
            "cove",
            "shoreline",
            "marsh",
            "swamp",
            "spruce",
            "birch",
            "cedar",
            "foggy woods",
        ),
    ),
)

_THEME_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("alexandria", ("alexandria", "pharos", "ptolemaic", "ptolemy", "library of alexandria", "serapeum", "cleopatra")),
    ("ancient_egypt", ("egypt", "egyptian", "pharaoh", "nile", "pyramid", "pyramids", "sphinx", "giza", "thebes")),
    ("ancient_rome", ("rome", "roman", "romans", "colosseum", "pompeii", "caesar", "augustus", "forum", "aqueduct", "tiber")),
    ("ancient_greece", ("greece", "greek", "athens", "sparta", "parthenon", "acropolis", "delphi", "hellenic")),
    ("great_lakes_storm", ("edmund fitzgerald", "lake superior", "great lakes", "whitefish bay", "ore carrier", "lake freighter", "freighter")),
    ("snow_mountains", ("dyatlov", "ural mountains", "kholat syakhl", "avalanche", "blizzard", "snowy mountain", "mountain pass", "alpine", "himalaya")),
    ("interior_apothecary", ("apothecary", "herbalist", "mortar and pestle", "tincture", "alchemist", "herb shop", "dried herbs")),
    ("renaissance_city", ("florence", "firenze", "renaissance", "medici", "brunelleschi", "duomo", "tuscany", "venice", "palazzo")),
    ("aviation_pacific", ("earhart", "amelia", "electra", "howland", "lae", "itasca", "aircraft", "airplane", "cockpit", "flight", "atoll", "runway", "navigator")),
    ("arctic_expedition", ("franklin", "erebus", "terror", "arctic", "northwest passage", "iceberg", "glacier", "polar", "pack ice")),
    ("medieval", ("medieval", "castle", "cathedral", "monastery", "knight", "feudal", "plague", "abbey")),
    ("maritime", ("ship", "vessel", "harbor", "lighthouse", "voyage", "sailor", "captain", "atlantic", "ocean", "sea", "wreck", "ourang medan", "malacca", "strait")),
    ("desert", ("desert", "sahara", "dune", "caravan", "oasis", "canyon")),
    ("forest", ("oak island", "nova scotia", "money pit", "oak tree", "misty island", "forest", "woods", "woodland", "cabin", "pine", "wilderness", "oak", "island", "grove", "trees", "cove")),
)

_SHOT_KEYWORDS: dict[DocumentaryShotType, tuple[str, ...]] = {
    "map_route": (
        "map", "route", "course", "heading", "miles", "nautical", "latitude", "longitude",
        "island", "atoll", "strait", "passage", "coast", "chart", "navigator", "compass",
        "pacific", "atlantic", "ocean", "expedition", "journey", "departure", "arrived",
        "pass", "ridge", "lake", "bay", "trail",
    ),
    "radio_signal": (
        "radio", "frequency", "khz", "mhz", "transmission", "signal", "static", "broadcast",
        "call", "itasca", "khaqq", "morse", "telegraph", "antenna", "receiver", "message",
        "heard", "voice", "distress", "mayday",
    ),
    "period_artifact": (
        "scroll", "papyrus", "logbook", "diary", "letter", "photograph", "clock", "watch",
        "chronometer", "lamp", "lantern", "coin", "artifact", "relic", "wreckage", "gear",
        "sextant", "instrument", "tablet", "manuscript", "ledger", "journal", "ink",
        "apothecary", "herb", "mortar", "phial", "tent", "camera",
    ),
    "evidence_dossier": (
        "evidence", "investigation", "report", "inquiry", "autopsy", "record", "archive",
        "official", "witness", "crew", "manifest", "file", "board", "finding", "clue",
    ),
    "timeline_card": (
        "timeline", "hours later", "next morning", "years later", "meanwhile", "by dawn",
        "afterward", "sequence", "chronology", "days earlier", "month", "decade",
    ),
    "transmission_excerpt": (
        "quoted", "wrote", "note", "cairn", "entry", "telegram", "log", "testimony",
        "statement", "whispered", "reported", "said",
    ),
    "radar_sonar_grid": (
        "radar", "sonar", "bearing", "knots", "depth", "fathoms", "search", "rescue",
        "sweep", "coordinates", "position", "vanished from", "blip", "tracking",
    ),
}

_FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
)
_FONT_CANDIDATES_MONO: tuple[str, ...] = (
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
)
_FONT_CANDIDATES_SERIF: tuple[str, ...] = (
    "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
)
_FONT_CANDIDATES_ITALIC: tuple[str, ...] = (
    "/usr/share/fonts/noto/NotoSerif-MediumItalic.ttf",
    "/usr/share/fonts/noto/NotoSans-Italic.ttf",
    "/usr/share/fonts/TTF/DejaVuSerif-Italic.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
)

_DATE_MONTH_RE = re.compile(
    r"\b("
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2}(?:,\s*\d{3,4})?"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{3,4}"
    r"|(?:c\.\s*)?\d{1,4}\s*(?:BCE|BC|CE|AD)"
    r"|(?:1[4-9]\d{2}|20[0-2]\d)"
    r")\b",
    re.IGNORECASE,
)
_QUOTED_TEXT_RE = re.compile(r'["“]([^"”]{18,95})["”]')
_RADIO_HINT_RE = re.compile(
    r"\b(radio|transmission|khz|mhz|itasca|khaqq|signal|calling|broadcast|message|distress|morse|logbook|radar)\b",
    re.IGNORECASE,
)
_MODERN_ERA_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass(slots=True)
class DocumentaryOverlay:
    """Placa minimalista opcional para un segmento documental."""

    kind: Literal["dateline", "quote"]
    primary_text: str
    secondary_text: str = ""


def _load_ttf(candidates: tuple[str, ...], size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path_str in candidates:
        p = Path(path_str)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _atomic_save_png(img: Image.Image, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp.png")
    try:
        img.save(tmp, format="PNG")
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def normalize_environment(raw: str | None) -> str | None:
    """Normaliza una etiqueta de escenario (`environment`) al vocabulario canónico."""
    if not raw or not raw.strip():
        return None
    key = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    if not key:
        return None
    if key in _ENVIRONMENT_ALIASES:
        return _ENVIRONMENT_ALIASES[key]
    for alias, canonical in _ENVIRONMENT_ALIASES.items():
        if alias in key or key in alias:
            return canonical
    return None


def infer_environment(
    *texts: str | None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    script: ScriptDocument | None = None,
    explicit_environment: str | None = None,
) -> str:
    """Resuelve el escenario canónico (`environment`) del episodio o escena."""
    for candidate in (
        explicit_environment,
        blueprint.environment if blueprint is not None else None,
    ):
        norm = normalize_environment(candidate)
        if norm and norm != "generic_archive":
            return norm

    if script is not None:
        for scene in script.scenes:
            norm = normalize_environment(scene.environment)
            if norm and norm != "generic_archive":
                return norm

    chunks: list[str] = [t for t in texts if t]
    if script is not None:
        chunks.append(script.title)
    if historical_card is not None:
        chunks.extend(
            [
                historical_card.exact_period,
                historical_card.specific_location,
                *historical_card.period_material_vocabulary,
            ]
        )
    if blueprint is not None:
        chunks.extend(
            [
                blueprint.working_topic,
                blueprint.era_and_setting,
                blueprint.core_angle,
                *blueprint.visual_anchors,
            ]
        )

    combined = " ".join(chunks).lower()
    if not combined.strip():
        return "generic_archive"

    best_env = "generic_archive"
    best_score = 0
    for env_name, keywords in _ENVIRONMENT_KEYWORDS:
        score = 0
        for kw in keywords:
            if kw in combined:
                # Frases multi-palabra son señales mucho más específicas que palabras sueltas.
                score += 3 if " " in kw else 1
        if score > best_score:
            best_score = score
            best_env = env_name
    return best_env


def _is_modern_era(
    *texts: str | None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
) -> bool:
    chunks: list[str] = [t for t in texts if t]
    if historical_card is not None:
        chunks.extend([historical_card.exact_period, historical_card.thumbnail_date_label])
    if blueprint is not None:
        chunks.extend([blueprint.working_topic, blueprint.era_and_setting])
    combined = " ".join(chunks).lower()
    if _MODERN_ERA_YEAR_RE.search(combined):
        return True
    return any(tok in combined for tok in ("freighter", "ore carrier", "radar", "steamship", "aircraft", "radio"))


def infer_visual_theme(
    *texts: str | None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
) -> str:
    """Infiere un tema visual concreto a partir del texto del episodio, blueprint y ficha histórica."""
    if blueprint is not None and blueprint.environment:
        norm_env = normalize_environment(blueprint.environment)
        if norm_env and norm_env != "generic_archive":
            return norm_env

    chunks: list[str] = [t for t in texts if t]
    if historical_card is not None:
        chunks.extend(
            [
                historical_card.exact_period,
                historical_card.specific_location,
                *historical_card.period_material_vocabulary,
            ]
        )
    if blueprint is not None:
        chunks.extend(
            [
                blueprint.working_topic,
                blueprint.era_and_setting,
                blueprint.core_angle,
                *blueprint.visual_anchors,
            ]
        )
    combined = " ".join(chunks).lower()
    if not combined.strip():
        return "generic_archive"

    best_theme = "generic_archive"
    best_hits = 0
    for theme, keywords in _THEME_KEYWORDS:
        hits = sum(2 if " " in kw else 1 for kw in keywords if kw in combined)
        if hits > best_hits:
            best_hits = hits
            best_theme = theme
    return best_theme


def classify_documentary_shot(
    text: str,
    *,
    segment_index: int,
    prev_shot: DocumentaryShotType | None = None,
    recent_shots: tuple[DocumentaryShotType, ...] | list[DocumentaryShotType] | None = None,
) -> DocumentaryShotType:
    """Elige el tipo de plano documental acorde al párrafo actual evitando repeticiones cercanas."""
    lowered = text.lower()
    avoid_recent = set(recent_shots or ())
    if prev_shot is not None:
        avoid_recent.add(prev_shot)

    scores: list[tuple[int, DocumentaryShotType]] = []
    for shot_type, keywords in _SHOT_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > 0:
            scores.append((hits, shot_type))

    if scores:
        scores.sort(key=lambda item: (-item[0], item[1]))
        for _, candidate in scores:
            if candidate not in avoid_recent:
                return candidate

    # Rotación sobre los 8 planos distintos priorizando los que no aparecieron en la ventana reciente.
    for offset in range(len(SHOT_CYCLE)):
        candidate = SHOT_CYCLE[(segment_index + offset) % len(SHOT_CYCLE)]
        if candidate not in avoid_recent:
            return candidate
    chosen = SHOT_CYCLE[segment_index % len(SHOT_CYCLE)]
    if chosen == prev_shot:
        chosen = SHOT_CYCLE[(segment_index + 1) % len(SHOT_CYCLE)]
    return chosen


def extract_documentary_overlay(
    narration_text: str,
    *,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    used_overlays: set[str] | None = None,
    chapter_title: str | None = None,
    chapter_changed: bool = False,
) -> DocumentaryOverlay | None:
    """Extrae una placa minimalista para el HUD `ARCHIVE LOG` (fechas/lugares, citas o cambio de capítulo)."""
    cleaned = " ".join(narration_text.strip().split())
    seen = used_overlays if used_overlays is not None else set()

    location = ""
    if historical_card is not None and historical_card.specific_location.strip():
        loc_parts = [p.strip() for p in historical_card.specific_location.split(",") if p.strip()]
        location = loc_parts[0].upper() if loc_parts else ""
    elif blueprint is not None and blueprint.era_and_setting.strip():
        loc_parts = [p.strip() for p in blueprint.era_and_setting.split(",") if p.strip()]
        if loc_parts and not any(ch.isdigit() for ch in loc_parts[0]):
            location = loc_parts[0][:28].upper()

    if cleaned:
        quote_match = _QUOTED_TEXT_RE.search(cleaned)
        if quote_match:
            quote_raw = " ".join(quote_match.group(1).strip().split())
            if len(quote_raw) > 78:
                quote_raw = quote_raw[:75].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
            key = f"quote:{quote_raw.casefold()}"
            if key not in seen:
                seen.add(key)
                label = "RADIO TRANSMISSION" if _RADIO_HINT_RE.search(cleaned) else "ARCHIVAL RECORD"
                return DocumentaryOverlay(
                    kind="quote",
                    primary_text=f'"{quote_raw}"',
                    secondary_text=label,
                )

        date_match = _DATE_MONTH_RE.search(cleaned)
        if date_match:
            date_str = " ".join(date_match.group(1).strip().split()).upper()
            primary = f"{date_str} · {location}" if location and location not in date_str else date_str
            key = f"date:{primary.casefold()}"
            if key not in seen:
                seen.add(key)
                return DocumentaryOverlay(
                    kind="dateline",
                    primary_text=primary,
                    secondary_text="ARCHIVE LOG",
                )

    # En cada cambio de capítulo o ubicación, refrescar el HUD `ARCHIVE LOG` con datos actualizados.
    clean_chapter = " ".join((chapter_title or "").strip().split())
    if chapter_changed and clean_chapter:
        date_badge = ""
        if historical_card is not None and historical_card.thumbnail_date_label.strip():
            date_badge = historical_card.thumbnail_date_label.strip().upper()
        elif blueprint is not None and blueprint.fact_sheet.key_dates:
            date_badge = blueprint.fact_sheet.key_dates[0].date.strip().upper()

        secondary = "ARCHIVE LOG"
        if date_badge and location:
            secondary = f"ARCHIVE LOG · {date_badge} · {location}"
        elif location:
            secondary = f"ARCHIVE LOG · {location}"
        elif date_badge:
            secondary = f"ARCHIVE LOG · {date_badge}"

        primary = clean_chapter.upper()[:52]
        key = f"chapter:{primary.casefold()}"
        if key not in seen:
            seen.add(key)
            return DocumentaryOverlay(
                kind="dateline",
                primary_text=primary,
                secondary_text=secondary[:56],
            )

    return None


def render_documentary_overlay_png(
    overlay: DocumentaryOverlay,
    output_path: str | Path,
    *,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Renderiza una placa documental sobria en RGBA transparente (esquina superior izquierda).

    Ubicada en la esquina superior izquierda con margen seguro para nunca colisionar
    con los subtítulos centrados en el tercio inferior.
    """
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    scale = height / 1080.0
    pad_x = int(round(26 * scale))
    pad_y = int(round(16 * scale))
    margin_left = int(round(72 * scale))
    margin_top = int(round(64 * scale))
    accent_w = max(3, int(round(5 * scale)))

    if overlay.kind == "dateline":
        label_font = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(16 * scale))))
        main_font = _load_ttf(_FONT_CANDIDATES_BOLD, max(16, int(round(28 * scale))))
    else:
        label_font = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(15 * scale))))
        main_font = _load_ttf(_FONT_CANDIDATES_ITALIC, max(15, int(round(24 * scale))))

    secondary = overlay.secondary_text.strip().upper()
    primary = overlay.primary_text.strip()

    max_box_w = int(width * 0.62)
    sec_bbox = draw.textbbox((0, 0), secondary, font=label_font) if secondary else (0, 0, 0, 0)
    main_bbox = draw.textbbox((0, 0), primary, font=main_font)
    sec_w, sec_h = sec_bbox[2] - sec_bbox[0], sec_bbox[3] - sec_bbox[1]
    main_w, main_h = main_bbox[2] - main_bbox[0], main_bbox[3] - main_bbox[1]

    lines = [primary]
    if main_w > max_box_w - 2 * pad_x and " " in primary:
        words = primary.split()
        mid = len(words) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]
        line_bboxes = [draw.textbbox((0, 0), ln, font=main_font) for ln in lines]
        main_w = max(b[2] - b[0] for b in line_bboxes)
        line_h = max(b[3] - b[1] for b in line_bboxes)
        main_h = line_h * len(lines) + int(round(6 * scale))
    else:
        line_h = main_h

    content_w = max(sec_w, main_w)
    gap = int(round(7 * scale)) if secondary else 0
    box_w = min(max_box_w, content_w + pad_x * 2 + accent_w)
    box_h = pad_y * 2 + sec_h + gap + main_h

    x0 = margin_left
    y0 = margin_top
    y1 = y0 + box_h
    x1 = x0 + box_w

    draw.rectangle([x0, y0, x1, y1], fill=(10, 14, 22, 206), outline=(217, 155, 68, 95), width=1)
    draw.rectangle([x0, y0, x0 + accent_w, y1], fill=(217, 119, 6, 235))

    tx = x0 + accent_w + pad_x
    ty = y0 + pad_y
    if secondary:
        draw.text((tx, ty), secondary, fill=(226, 179, 102, 225), font=label_font)
        ty += sec_h + gap
    for ln in lines:
        draw.text((tx, ty), ln, fill=(244, 246, 250, 242), font=main_font)
        ty += line_h + int(round(6 * scale))

    return _atomic_save_png(canvas, Path(output_path))


# ---------------------------------------------------------------------------
# Primitivas de dibujo atmosférico y siluetas temáticas fieles a la época
# ---------------------------------------------------------------------------


def _vertical_gradient(
    width: int,
    height: int,
    top_rgb: tuple[int, int, int],
    bottom_rgb: tuple[int, int, int],
) -> Image.Image:
    strip = Image.new("RGB", (1, height))
    denom = max(1, height - 1)
    pixels = [
        (
            int(top_rgb[0] + (bottom_rgb[0] - top_rgb[0]) * (y / denom)),
            int(top_rgb[1] + (bottom_rgb[1] - top_rgb[1]) * (y / denom)),
            int(top_rgb[2] + (bottom_rgb[2] - top_rgb[2]) * (y / denom)),
        )
        for y in range(height)
    ]
    strip.putdata(pixels)
    return strip.resize((width, height), resample=Image.Resampling.BILINEAR).convert("RGBA")


def _draw_radial_glow(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
    max_alpha: int,
) -> None:
    w, h = canvas.size
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)
    steps = 10
    for i in range(steps, 0, -1):
        frac = i / float(steps)
        r = radius * frac
        alpha = int(max_alpha * ((1.0 - frac * 0.88) ** 1.6))
        if alpha <= 0:
            continue
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            fill=(color[0], color[1], color[2], alpha),
        )
    blur_r = max(4.0, radius * 0.14)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=blur_r))
    canvas.alpha_composite(glow)


def _draw_stars_and_particles(
    canvas: Image.Image,
    *,
    rng: random.Random,
    count: int,
    color: tuple[int, int, int],
    max_alpha: int,
    y_max_ratio: float = 0.72,
    x_min_ratio: float = 0.0,
) -> None:
    w, h = canvas.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x_min = int(w * x_min_ratio)
    y_max = int(h * y_max_ratio)
    for _ in range(count):
        px = rng.randint(x_min, max(x_min + 1, w - 1))
        py = rng.randint(0, max(1, y_max))
        r = rng.choice((1, 1, 1, 2, 2, 3))
        alpha = rng.randint(max(12, max_alpha // 4), max_alpha)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=(color[0], color[1], color[2], alpha))
    canvas.alpha_composite(layer)


def _draw_single_crescent_moon(
    canvas: Image.Image,
    *,
    cx_ratio: float,
    cy_ratio: float,
    radius_ratio: float,
    sky_rgb: tuple[int, int, int],
    alpha: int = 128,
) -> None:
    """Dibuja como máximo UNA luna creciente sutil (nunca duplicada)."""
    w, h = canvas.size
    moon_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    mdraw = ImageDraw.Draw(moon_layer)
    mx = int(w * cx_ratio)
    my = int(h * cy_ratio)
    mr = max(12, int(h * radius_ratio))
    mdraw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(232, 218, 188, alpha))
    mdraw.ellipse(
        [
            mx - mr + int(mr * 0.45),
            my - mr - int(mr * 0.14),
            mx + mr + int(mr * 0.45),
            my + mr - int(mr * 0.14),
        ],
        fill=(*sky_rgb, 255),
    )
    canvas.alpha_composite(moon_layer.filter(ImageFilter.GaussianBlur(radius=1.0)))


def _draw_mist_bands(
    canvas: Image.Image,
    *,
    y_ratios: tuple[float, ...],
    color: tuple[int, int, int],
    alpha: int,
) -> None:
    w, h = canvas.size
    mist = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(mist)
    for y_r in y_ratios:
        y = int(h * y_r)
        band_h = max(10, int(h * 0.045))
        draw.ellipse([-int(w * 0.1), y - band_h, int(w * 1.1), y + band_h], fill=(*color, alpha))
    mist = mist.filter(ImageFilter.GaussianBlur(radius=max(10, h // 26)))
    canvas.alpha_composite(mist)


def _draw_vignette(canvas: Image.Image, strength: int = 125) -> None:
    w, h = canvas.size
    mask = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(mask)
    steps = 8
    for i in range(steps):
        inset_x = int(w * 0.04 * i)
        inset_y = int(h * 0.04 * i)
        alpha = int(strength * ((steps - i) / float(steps)) * 0.28)
        draw.rectangle(
            [inset_x, inset_y, w - inset_x, h - inset_y],
            outline=(4, 7, 14, alpha),
            width=max(8, int(w * 0.045)),
        )
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(12, w // 32)))
    canvas.alpha_composite(mask)


def _draw_silhouette_for_theme(
    canvas: Image.Image,
    *,
    theme: str,
    focus_x_ratio: float,
    horizon_ratio: float,
    silhouette_rgb: tuple[int, int, int],
    rim_rgb: tuple[int, int, int],
    glow_strength: int,
    variant: int = 0,
    channel_mode: str = "archive_documentary",
    modern_era: bool = False,
) -> None:
    """Dibuja siluetas arquitectónicas/históricas nítidas acordes a la época y escenario."""
    w, h = canvas.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    fx = int(w * focus_x_ratio)
    hy = int(h * horizon_ratio)
    sil = (*silhouette_rgb, 245)
    rim = (*rim_rgb, min(255, glow_strength))

    # Base de suelo/horizonte (salvo interiores que dibujan su propia estructura)
    if theme != "interior_apothecary":
        draw.rectangle([0, hy, w, h], fill=(silhouette_rgb[0], silhouette_rgb[1], silhouette_rgb[2], 235))

    if theme == "great_lakes_storm":
        # Carguero moderno de los Grandes Lagos (ej. Edmund Fitzgerald 1975):
        # casco largo de acero, puente delantero, superestructura trasera con chimenea y olas de tormenta.
        _draw_radial_glow(canvas, fx, hy - int(h * 0.14), w * 0.26, rim_rgb, glow_strength)
        # Lluvia diagonal de tormenta
        rain_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rain_layer)
        rng_r = random.Random(variant * 131 + 17)
        for _ in range(55):
            rx = rng_r.randint(int(w * 0.35), w - 1)
            ry = rng_r.randint(0, hy)
            rlen = rng_r.randint(int(h * 0.04), int(h * 0.11))
            rdraw.line([(rx, ry), (rx - int(rlen * 0.35), ry + rlen)], fill=(205, 222, 238, 48), width=1)
        canvas.alpha_composite(rain_layer)

        # Casco largo de carguero mineralero (sin mástiles de velero ni icebergs)
        hull_left = fx - int(w * 0.22)
        hull_right = fx + int(w * 0.21)
        deck_y = hy - int(h * 0.055)
        draw.polygon(
            [
                (hull_left - int(w * 0.025), deck_y - int(h * 0.015)),
                (hull_right + int(w * 0.02), deck_y),
                (hull_right, hy + int(h * 0.02)),
                (hull_left, hy + int(h * 0.02)),
            ],
            fill=sil,
            outline=rim,
        )
        # Puente delantero (forward pilothouse) típico de lake freighter
        bow_x = hull_left + int(w * 0.02)
        bow_w = int(w * 0.055)
        draw.rectangle([bow_x, deck_y - int(h * 0.125), bow_x + bow_w, deck_y], fill=sil, outline=rim)
        draw.rectangle([bow_x + int(bow_w * 0.15), deck_y - int(h * 0.165), bow_x + int(bow_w * 0.85), deck_y - int(h * 0.125)], fill=sil)
        # Ventanas iluminadas del puente
        draw.rectangle([bow_x + int(bow_w * 0.22), deck_y - int(h * 0.152), bow_x + int(bow_w * 0.78), deck_y - int(h * 0.136)], fill=rim)
        # Mástil de radar delantero
        radar_x = bow_x + bow_w // 2
        draw.line([(radar_x, deck_y - int(h * 0.165)), (radar_x, deck_y - int(h * 0.25))], fill=rim, width=2)
        draw.line([(radar_x - int(w * 0.016), deck_y - int(h * 0.22)), (radar_x + int(w * 0.016), deck_y - int(h * 0.22))], fill=rim, width=2)

        # Escotillas bajas en la cubierta central
        for h_i in range(4):
            hx = hull_left + int(w * (0.10 + h_i * 0.055))
            draw.rectangle([hx, deck_y - int(h * 0.02), hx + int(w * 0.04), deck_y], fill=sil, outline=rim)

        # Superestructura de popa y chimenea (aft stack)
        aft_x = hull_right - int(w * 0.075)
        aft_w = int(w * 0.068)
        draw.rectangle([aft_x, deck_y - int(h * 0.095), aft_x + aft_w, deck_y], fill=sil, outline=rim)
        stack_x = aft_x + int(aft_w * 0.36)
        draw.polygon(
            [
                (stack_x, deck_y - int(h * 0.095)),
                (stack_x + int(w * 0.008), deck_y - int(h * 0.185)),
                (stack_x + int(w * 0.032), deck_y - int(h * 0.185)),
                (stack_x + int(w * 0.028), deck_y - int(h * 0.095)),
            ],
            fill=sil,
            outline=rim,
        )
        # Ventana cálida en popa
        draw.rectangle([aft_x + int(aft_w * 0.18), deck_y - int(h * 0.068), aft_x + int(aft_w * 0.55), deck_y - int(h * 0.054)], fill=rim)

        # Olas encrespadas del Lago Superior
        wave_pts = [(0, hy + int(h * 0.06))]
        for x in range(0, w + 24, 24):
            wy = hy + int(math.sin(x * 0.028 + variant * 1.1) * h * 0.026)
            wave_pts.append((x, wy))
        wave_pts.extend([(w, h), (0, h)])
        draw.polygon(wave_pts, fill=(silhouette_rgb[0] + 6, silhouette_rgb[1] + 10, silhouette_rgb[2] + 16, 245))
        draw.line(wave_pts[1:-2], fill=(*rim_rgb, max(55, glow_strength // 2)), width=2)

    elif theme == "renaissance_city":
        # Silueta renacentista de Florencia: Cúpula octogonal del Duomo + Campanile + palacios toscanos
        _draw_radial_glow(canvas, fx - int(w * 0.02), hy - int(h * 0.24), w * 0.26, rim_rgb, glow_strength)
        dome_cx = fx - int(w * 0.02)
        drum_w = int(w * 0.18)
        drum_h = int(h * 0.14)
        drum_top = hy - int(h * 0.20)

        # Base / nave de la catedral
        draw.rectangle([dome_cx - int(drum_w * 0.85), hy - int(h * 0.11), dome_cx + int(drum_w * 0.95), hy], fill=sil)
        # Tambor octogonal con óculos iluminados
        draw.rectangle([dome_cx - drum_w // 2, drum_top, dome_cx + drum_w // 2, hy - int(h * 0.09)], fill=sil, outline=rim)
        for oc_off in (-0.30, 0.0, 0.30):
            ox = dome_cx + int(drum_w * oc_off)
            oy = drum_top + int(drum_h * 0.42)
            orr = max(4, int(w * 0.008))
            draw.ellipse([ox - orr, oy - orr, ox + orr, oy + orr], fill=rim)

        # Cúpula apuntada de Brunelleschi (curva ojival suave)
        dome_pts: list[tuple[float, float]] = []
        dome_h = int(h * 0.22)
        for i in range(13):
            t = i / 12.0
            x = dome_cx - (drum_w * 0.5) * (1.0 - t) ** 0.78
            y = drum_top - dome_h * math.sin(t * math.pi * 0.5)
            dome_pts.append((x, y))
        for i in range(12, -1, -1):
            t = i / 12.0
            x = dome_cx + (drum_w * 0.5) * (1.0 - t) ** 0.78
            y = drum_top - dome_h * math.sin(t * math.pi * 0.5)
            dome_pts.append((x, y))
        draw.polygon(dome_pts, fill=sil, outline=rim)
        # Nervaduras sutiles de la cúpula
        draw.line([(dome_cx, drum_top - dome_h), (dome_cx, drum_top)], fill=rim, width=2)
        draw.line([(dome_cx, drum_top - dome_h), (dome_cx - int(drum_w * 0.24), drum_top)], fill=(*rim_rgb, max(45, glow_strength // 2)), width=1)
        draw.line([(dome_cx, drum_top - dome_h), (dome_cx + int(drum_w * 0.24), drum_top)], fill=(*rim_rgb, max(45, glow_strength // 2)), width=1)

        # Linterna superior de mármol y aguja
        lan_w = int(w * 0.028)
        lan_top = drum_top - dome_h - int(h * 0.075)
        draw.rectangle([dome_cx - lan_w // 2, lan_top, dome_cx + lan_w // 2, drum_top - dome_h + 2], fill=sil, outline=rim)
        draw.polygon([(dome_cx - lan_w // 2, lan_top), (dome_cx, lan_top - int(h * 0.045)), (dome_cx + lan_w // 2, lan_top)], fill=rim)

        # Campanile de Giotto al costado derecho
        camp_x = dome_cx + int(drum_w * 0.78)
        camp_w = int(w * 0.044)
        camp_top = hy - int(h * 0.44)
        draw.rectangle([camp_x, camp_top, camp_x + camp_w, hy], fill=sil, outline=rim)
        for win_y in (0.39, 0.33, 0.27):
            wy = hy - int(h * win_y)
            draw.rectangle([camp_x + int(camp_w * 0.28), wy, camp_x + int(camp_w * 0.72), wy + int(h * 0.032)], fill=rim)

        # Tejados y palacios toscanos en primer plano
        for bx_off, bw, bh in ((-0.28, 0.11, 0.14), (-0.18, 0.09, 0.17), (0.18, 0.10, 0.15), (0.27, 0.12, 0.12)):
            bx = fx + int(w * bx_off)
            draw.rectangle([bx, hy - int(h * bh), bx + int(w * bw), hy], fill=sil)
            # Ventanas cálidas dispersas
            draw.rectangle([bx + int(w * bw * 0.35), hy - int(h * (bh * 0.65)), bx + int(w * bw * 0.55), hy - int(h * (bh * 0.45))], fill=rim)

    elif theme == "interior_apothecary":
        # Interior de botica histórica: arco de piedra, estantes con frascos, mortero y vela encendida
        # (Sin luna ni cielo exterior)
        candle_x = fx + int(w * 0.02)
        candle_y = hy - int(h * 0.16)
        _draw_radial_glow(canvas, candle_x, candle_y, w * 0.26, rim_rgb, glow_strength)

        # Marco de arco de piedra interior
        arch_l = fx - int(w * 0.22)
        arch_r = fx + int(w * 0.24)
        arch_t = int(h * 0.14)
        draw.rectangle([0, hy, w, h], fill=(silhouette_rgb[0], silhouette_rgb[1], silhouette_rgb[2], 245))
        draw.arc([arch_l, arch_t, arch_r, arch_t + int(h * 0.42)], 180, 360, fill=rim, width=max(3, w // 320))
        draw.line([(arch_l, arch_t + int(h * 0.21)), (arch_l, hy)], fill=rim, width=max(2, w // 420))
        draw.line([(arch_r, arch_t + int(h * 0.21)), (arch_r, hy)], fill=rim, width=max(2, w // 420))

        # Estantes de madera con frascos y botellas de boticario
        for shelf_idx, sy_ratio in enumerate((0.40, 0.55)):
            sy = int(h * sy_ratio)
            draw.rectangle([arch_l + 14, sy, arch_r - 14, sy + max(5, int(h * 0.012))], fill=sil, outline=rim)
            rng_j = random.Random(variant * 53 + shelf_idx * 19)
            jx = arch_l + int(w * 0.025)
            while jx < arch_r - int(w * 0.045):
                jw = rng_j.randint(int(w * 0.018), int(w * 0.032))
                jh = rng_j.randint(int(h * 0.055), int(h * 0.095))
                # Cuerpo del frasco y cuello
                draw.rounded_rectangle([jx, sy - jh, jx + jw, sy], radius=4, fill=sil, outline=rim)
                neck_w = max(4, jw // 3)
                draw.rectangle([jx + (jw - neck_w) // 2, sy - jh - int(h * 0.018), jx + (jw + neck_w) // 2, sy - jh], fill=sil, outline=rim)
                jx += jw + rng_j.randint(int(w * 0.012), int(w * 0.024))

        # Mesa de madera en primer plano + mortero con mano + vela encendida
        draw.rectangle([0, hy - int(h * 0.02), w, h], fill=sil)
        draw.line([(0, hy - int(h * 0.02)), (w, hy - int(h * 0.02))], fill=rim, width=2)
        # Mortero a la izquierda de la vela
        mx = fx - int(w * 0.09)
        my = hy - int(h * 0.02)
        draw.pieslice([mx - int(w * 0.045), my - int(h * 0.09), mx + int(w * 0.045), my + int(h * 0.02)], 0, 180, fill=sil, outline=rim)
        draw.line([(mx + int(w * 0.01), my - int(h * 0.03)), (mx + int(w * 0.055), my - int(h * 0.13))], fill=rim, width=max(4, w // 260))

        # Vela y llama cálida
        cw = max(10, int(w * 0.016))
        draw.rectangle([candle_x - cw // 2, candle_y + int(h * 0.03), candle_x + cw // 2, hy - int(h * 0.02)], fill=sil, outline=rim)
        draw.polygon(
            [
                (candle_x, candle_y - int(h * 0.035)),
                (candle_x - int(cw * 0.65), candle_y + int(h * 0.015)),
                (candle_x, candle_y + int(h * 0.035)),
                (candle_x + int(cw * 0.65), candle_y + int(h * 0.015)),
            ],
            fill=(255, 224, 148, 240),
        )

    elif theme == "snow_mountains":
        # Cordillera alpina nevada + abetos + pequeña tienda iluminada (sin agua ni círculo)
        _draw_radial_glow(canvas, fx, hy - int(h * 0.16), w * 0.28, rim_rgb, glow_strength)
        # Cordillera trasera suave
        back_ridge = [
            (0, hy),
            (int(w * 0.16), hy - int(h * 0.18)),
            (int(w * 0.34), hy - int(h * 0.11)),
            (fx - int(w * 0.14), hy - int(h * 0.30)),
            (fx + int(w * 0.02), hy - int(h * 0.22)),
            (fx + int(w * 0.18), hy - int(h * 0.35)),
            (w, hy - int(h * 0.15)),
            (w, hy),
        ]
        draw.polygon(back_ridge, fill=(silhouette_rgb[0] + 10, silhouette_rgb[1] + 16, silhouette_rgb[2] + 24, 235))
        draw.line(back_ridge[1:-1], fill=(*rim_rgb, max(65, glow_strength // 2)), width=2)

        # Ladera principal nevada en primer plano
        front_slope = [
            (0, hy),
            (fx - int(w * 0.22), hy - int(h * 0.12)),
            (fx - int(w * 0.04), hy - int(h * 0.05)),
            (fx + int(w * 0.16), hy - int(h * 0.16)),
            (w, hy - int(h * 0.06)),
            (w, hy),
        ]
        draw.polygon(front_slope, fill=sil)

        # Abetos silueteados a los costados
        for tx_off, th in ((-0.26, 0.14), (-0.21, 0.11), (0.22, 0.13), (0.26, 0.10)):
            tx = fx + int(w * tx_off)
            tree_h = int(h * th)
            tw = int(w * 0.022)
            draw.polygon([(tx - tw, hy), (tx, hy - tree_h), (tx + tw, hy)], fill=sil)

        # Pequeña carpa de expedición con luz cálida sutil en la ladera
        tent_x = fx + int(w * 0.02)
        tent_y = hy - int(h * 0.03)
        tent_w = int(w * 0.058)
        tent_h = int(h * 0.068)
        draw.polygon([(tent_x - tent_w, tent_y), (tent_x, tent_y - tent_h), (tent_x + tent_w, tent_y)], fill=sil, outline=rim)
        draw.polygon(
            [(tent_x - int(tent_w * 0.28), tent_y), (tent_x, tent_y - int(tent_h * 0.58)), (tent_x + int(tent_w * 0.28), tent_y)],
            fill=(248, 198, 108, 225),
        )

        # Ráfagas de nieve diagonal
        snow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(snow_layer)
        rng_s = random.Random(variant * 97 + 11)
        for _ in range(70):
            sx = rng_s.randint(0, w - 1)
            sy = rng_s.randint(0, hy)
            sr = rng_s.choice((1, 2, 2))
            sdraw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(225, 236, 248, rng_s.randint(45, 115)))
        canvas.alpha_composite(snow_layer)

    elif theme in {"alexandria", "ancient_harbor", "ancient_greece"}:
        # Faro de Alejandría / Templo columnado + haz de luz cálido sobre el puerto
        tower_w = int(w * 0.075)
        tower_h = int(h * 0.44)
        tx = fx + int(w * 0.04)
        _draw_radial_glow(canvas, tx, hy - tower_h - int(h * 0.03), w * 0.22, rim_rgb, glow_strength)
        beam_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(beam_layer)
        bdraw.polygon(
            [
                (tx, hy - tower_h - int(h * 0.02)),
                (tx - int(w * 0.34), hy - int(h * 0.28)),
                (tx - int(w * 0.30), hy - int(h * 0.08)),
            ],
            fill=(*rim_rgb, max(24, glow_strength // 4)),
        )
        bdraw.polygon(
            [
                (tx, hy - tower_h - int(h * 0.02)),
                (w, hy - int(h * 0.32)),
                (w, hy - int(h * 0.10)),
            ],
            fill=(*rim_rgb, max(28, glow_strength // 3)),
        )
        canvas.alpha_composite(beam_layer.filter(ImageFilter.GaussianBlur(radius=max(6, w // 90))))

        draw.rectangle([tx - int(tower_w * 0.85), hy - int(tower_h * 0.42), tx + int(tower_w * 0.85), hy], fill=sil)
        draw.rectangle([tx - int(tower_w * 0.58), hy - int(tower_h * 0.78), tx + int(tower_w * 0.58), hy - int(tower_h * 0.40)], fill=sil)
        draw.rectangle([tx - int(tower_w * 0.34), hy - tower_h, tx + int(tower_w * 0.34), hy - int(tower_h * 0.76)], fill=sil)
        draw.ellipse([tx - int(tower_w * 0.26), hy - tower_h - int(h * 0.065), tx + int(tower_w * 0.26), hy - tower_h + int(h * 0.01)], fill=rim)
        draw.polygon(
            [(tx - int(tower_w * 0.36), hy - tower_h - int(h * 0.05)), (tx, hy - tower_h - int(h * 0.13)), (tx + int(tower_w * 0.36), hy - tower_h - int(h * 0.05))],
            fill=sil,
        )

        col_base_x = fx - int(w * 0.22)
        col_y_top = hy - int(h * 0.21)
        col_span = int(w * 0.26)
        draw.polygon(
            [
                (col_base_x - 16, col_y_top),
                (col_base_x + col_span // 2, col_y_top - int(h * 0.085)),
                (col_base_x + col_span + 16, col_y_top),
            ],
            fill=sil,
            outline=rim,
        )
        draw.rectangle([col_base_x - 10, col_y_top, col_base_x + col_span + 10, col_y_top + int(h * 0.024)], fill=sil)
        for i in range(6):
            cx = col_base_x + int((col_span / 5.0) * i)
            cw = max(6, int(w * 0.014))
            draw.rectangle([cx - cw // 2, col_y_top + int(h * 0.02), cx + cw // 2, hy], fill=sil)
            draw.line([(cx + cw // 2, col_y_top + int(h * 0.02)), (cx + cw // 2, hy)], fill=rim, width=2)

        for k in range(7):
            ry = hy + int(h * (0.03 + k * 0.032))
            rw = int(w * (0.14 - k * 0.014))
            draw.rectangle([tx - rw // 2, ry, tx + rw // 2, ry + max(2, int(h * 0.005))], fill=(*rim_rgb, max(18, glow_strength // (2 + k // 2))))

    elif theme in {"ancient_egypt", "desert"}:
        # Pirámides / dunas sobre el desierto (SIN disco celeste adicional para nunca duplicar lunas)
        _draw_radial_glow(canvas, fx + int(w * 0.05), hy - int(h * 0.22), w * 0.26, rim_rgb, glow_strength)
        p1 = [(fx - int(w * 0.22), hy), (fx - int(w * 0.02), hy - int(h * 0.34)), (fx + int(w * 0.18), hy)]
        draw.polygon(p1, fill=sil)
        draw.line([p1[1], p1[2]], fill=rim, width=3)
        p2 = [(fx + int(w * 0.05), hy), (fx + int(w * 0.20), hy - int(h * 0.23)), (fx + int(w * 0.34), hy)]
        draw.polygon(p2, fill=sil)
        draw.line([p2[1], p2[2]], fill=rim, width=2)

    elif theme in {"ancient_rome", "ancient_city"}:
        # Acueducto romano + arcos y cipreses sobre colina nocturna
        _draw_radial_glow(canvas, fx + int(w * 0.04), hy - int(h * 0.28), w * 0.25, rim_rgb, glow_strength)
        arch_top = hy - int(h * 0.28)
        arch_start = fx - int(w * 0.26)
        arch_end = min(w, fx + int(w * 0.34))
        draw.rectangle([arch_start, arch_top, arch_end, arch_top + int(h * 0.045)], fill=sil)
        draw.line([(arch_start, arch_top), (arch_end, arch_top)], fill=rim, width=2)
        arch_w = int(w * 0.075)
        for ax in range(arch_start, arch_end, arch_w):
            draw.rectangle([ax, arch_top + int(h * 0.04), ax + int(arch_w * 0.28), hy], fill=sil)
            draw.pieslice(
                [ax + int(arch_w * 0.24), arch_top + int(h * 0.04), ax + arch_w, arch_top + int(h * 0.19)],
                180,
                360,
                fill=sil,
            )
            draw.arc(
                [ax + int(arch_w * 0.24), arch_top + int(h * 0.04), ax + arch_w, arch_top + int(h * 0.19)],
                180,
                360,
                fill=rim,
                width=2,
            )
        for offset, scale_c in ((-0.28, 1.0), (-0.23, 0.82), (0.28, 0.92)):
            cx = fx + int(w * offset)
            ch = int(h * 0.24 * scale_c)
            cw = int(w * 0.022 * scale_c)
            draw.polygon([(cx - cw, hy), (cx, hy - ch), (cx + cw, hy)], fill=sil)

    elif theme in {"aviation_pacific", "aviation_ocean"}:
        _draw_radial_glow(canvas, fx + int(w * 0.02), hy - int(h * 0.18), w * 0.26, rim_rgb, glow_strength)
        for r_idx in range(1, 5):
            rr = int(w * 0.07 * r_idx)
            draw.arc(
                [fx - rr, hy - int(h * 0.22) - rr, fx + rr, hy - int(h * 0.22) + rr],
                200,
                340,
                fill=(*rim_rgb, max(26, glow_strength // (1 + r_idx))),
                width=2,
            )
        draw.polygon(
            [
                (fx - int(w * 0.24), hy),
                (fx - int(w * 0.06), hy - int(h * 0.045)),
                (fx + int(w * 0.16), hy - int(h * 0.03)),
                (fx + int(w * 0.30), hy),
            ],
            fill=sil,
        )
        px, py = fx + int(w * 0.01), hy - int(h * 0.24)
        wing_span = int(w * 0.24)
        draw.polygon(
            [
                (px - wing_span // 2, py + int(h * 0.01)),
                (px + wing_span // 2, py - int(h * 0.02)),
                (px + wing_span // 2 - int(w * 0.02), py + int(h * 0.015)),
                (px - wing_span // 2 + int(w * 0.02), py + int(h * 0.032)),
            ],
            fill=sil,
            outline=rim,
        )
        draw.ellipse([px - int(w * 0.032), py - int(h * 0.028), px + int(w * 0.032), py + int(h * 0.042)], fill=sil, outline=rim)
        for side in (-1, 1):
            mx = px + side * int(w * 0.055)
            my = py + int(h * 0.012)
            draw.ellipse([mx - int(w * 0.013), my - int(h * 0.016), mx + int(w * 0.013), my + int(h * 0.016)], fill=sil, outline=rim)
            draw.line([(mx, my - int(h * 0.045)), (mx, my + int(h * 0.045))], fill=rim, width=2)
        draw.rectangle([px - int(w * 0.042), py - int(h * 0.042), px + int(w * 0.042), py - int(h * 0.028)], fill=sil)
        draw.rectangle([px - int(w * 0.044), py - int(h * 0.072), px - int(w * 0.034), py - int(h * 0.026)], fill=sil)
        draw.rectangle([px + int(w * 0.034), py - int(h * 0.072), px + int(w * 0.044), py - int(h * 0.026)], fill=sil)

    elif theme in {"arctic_expedition", "arctic_ice"}:
        _draw_radial_glow(canvas, fx + int(w * 0.03), hy - int(h * 0.24), w * 0.26, rim_rgb, glow_strength)
        ice1 = [(fx - int(w * 0.26), hy), (fx - int(w * 0.14), hy - int(h * 0.30)), (fx - int(w * 0.04), hy - int(h * 0.18)), (fx + int(w * 0.04), hy)]
        ice2 = [(fx + int(w * 0.08), hy), (fx + int(w * 0.20), hy - int(h * 0.35)), (fx + int(w * 0.32), hy)]
        draw.polygon(ice1, fill=(silhouette_rgb[0] + 10, silhouette_rgb[1] + 16, silhouette_rgb[2] + 24, 220))
        draw.line([ice1[1], ice1[2]], fill=rim, width=2)
        draw.polygon(ice2, fill=(silhouette_rgb[0] + 10, silhouette_rgb[1] + 16, silhouette_rgb[2] + 24, 220))
        draw.line([ice2[0], ice2[1]], fill=rim, width=2)
        sx = fx + int(w * 0.01)
        draw.polygon(
            [
                (sx - int(w * 0.11), hy - int(h * 0.04)),
                (sx + int(w * 0.12), hy - int(h * 0.045)),
                (sx + int(w * 0.09), hy + int(h * 0.015)),
                (sx - int(w * 0.09), hy + int(h * 0.015)),
            ],
            fill=sil,
            outline=rim,
        )
        for m_off, m_h in ((-0.045, 0.27), (0.005, 0.34), (0.055, 0.24)):
            mx = sx + int(w * m_off)
            mh = int(h * m_h)
            draw.line([(mx, hy - int(h * 0.04)), (mx, hy - mh)], fill=sil, width=max(3, w // 320))
            for spar in (0.45, 0.68, 0.86):
                sy = hy - int(mh * spar)
                sw = int(w * 0.036 * (1.2 - spar * 0.5))
                draw.line([(mx - sw, sy), (mx + sw, sy)], fill=rim, width=2)

    elif theme in {"maritime", "open_water"}:
        _draw_radial_glow(canvas, fx + int(w * 0.02), hy - int(h * 0.20), w * 0.25, rim_rgb, glow_strength)
        sx = fx + int(w * 0.01)
        if modern_era:
            # Buque de acero moderno / faro costero
            draw.polygon(
                [
                    (sx - int(w * 0.16), hy - int(h * 0.05)),
                    (sx + int(w * 0.16), hy - int(h * 0.04)),
                    (sx + int(w * 0.14), hy + int(h * 0.015)),
                    (sx - int(w * 0.14), hy + int(h * 0.015)),
                ],
                fill=sil,
                outline=rim,
            )
            draw.rectangle([sx - int(w * 0.05), hy - int(h * 0.14), sx + int(w * 0.05), hy - int(h * 0.045)], fill=sil, outline=rim)
            draw.rectangle([sx - int(w * 0.018), hy - int(h * 0.22), sx + int(w * 0.018), hy - int(h * 0.14)], fill=sil, outline=rim)
        else:
            # Velero histórico en mar abierto (sin icebergs)
            draw.polygon(
                [
                    (sx - int(w * 0.11), hy - int(h * 0.04)),
                    (sx + int(w * 0.12), hy - int(h * 0.045)),
                    (sx + int(w * 0.09), hy + int(h * 0.015)),
                    (sx - int(w * 0.09), hy + int(h * 0.015)),
                ],
                fill=sil,
                outline=rim,
            )
            for m_off, m_h in ((-0.045, 0.26), (0.005, 0.34), (0.055, 0.23)):
                mx = sx + int(w * m_off)
                mh = int(h * m_h)
                draw.line([(mx, hy - int(h * 0.04)), (mx, hy - mh)], fill=sil, width=max(3, w // 320))
                for spar in (0.45, 0.68, 0.86):
                    sy = hy - int(mh * spar)
                    sw = int(w * 0.036 * (1.2 - spar * 0.5))
                    draw.line([(mx - sw, sy), (mx + sw, sy)], fill=rim, width=2)

    elif theme in {"medieval", "medieval_town"}:
        _draw_radial_glow(canvas, fx + int(w * 0.02), hy - int(h * 0.26), w * 0.24, rim_rgb, glow_strength)
        base_x = fx - int(w * 0.16)
        castle_w = int(w * 0.32)
        draw.rectangle([base_x, hy - int(h * 0.22), base_x + castle_w, hy], fill=sil)
        for tx_off, th in ((0.0, 0.34), (0.12, 0.42), (0.26, 0.32)):
            tx = base_x + int(w * tx_off)
            tw = int(w * 0.055)
            draw.rectangle([tx, hy - int(h * th), tx + tw, hy], fill=sil)
            draw.polygon(
                [(tx - 4, hy - int(h * th)), (tx + tw // 2, hy - int(h * (th + 0.09))), (tx + tw + 4, hy - int(h * th))],
                fill=sil,
                outline=rim,
            )
            draw.rectangle([tx + tw // 3, hy - int(h * (th - 0.06)), tx + 2 * tw // 3, hy - int(h * (th - 0.11))], fill=rim)

    elif theme == "forest":
        # Bosque/isla brumosa nocturna: colina/orilla con niebla, gran roble silueteado, abetos y linterna cálida
        _draw_radial_glow(canvas, fx, hy - int(h * 0.18), w * 0.28, rim_rgb, glow_strength)
        # Orilla / loma suave de isla boscosa en primer plano
        mound_pts = [
            (0, hy + int(h * 0.02)),
            (int(w * 0.22), hy - int(h * 0.03)),
            (fx - int(w * 0.16), hy - int(h * 0.06)),
            (fx + int(w * 0.04), hy - int(h * 0.08)),
            (fx + int(w * 0.22), hy - int(h * 0.03)),
            (w, hy + int(h * 0.02)),
            (w, h),
            (0, h),
        ]
        draw.polygon(mound_pts, fill=sil)

        # Arboleda de pinos y abetos en segundo plano
        rng_f = random.Random(variant * 71 + 29)
        for i in range(15):
            tx = int(w * (0.04 + i * 0.068))
            if abs(tx - fx) < int(w * 0.09):
                continue
            th = int(h * rng_f.uniform(0.13, 0.27))
            tw = int(w * rng_f.uniform(0.020, 0.036))
            draw.polygon([(tx - tw, hy), (tx, hy - th), (tx + tw, hy)], fill=sil)

        # Gran árbol roble / copa orgánica en el punto focal (motivo bosque/isla)
        trunk_w = max(8, int(w * 0.022))
        trunk_top = hy - int(h * 0.24)
        draw.polygon(
            [
                (fx - int(trunk_w * 0.9), hy),
                (fx - int(trunk_w * 0.45), trunk_top),
                (fx + int(trunk_w * 0.45), trunk_top),
                (fx + int(trunk_w * 0.9), hy),
            ],
            fill=sil,
            outline=rim,
        )
        # Ramas principales
        draw.line([(fx, trunk_top + int(h * 0.04)), (fx - int(w * 0.07), trunk_top - int(h * 0.06))], fill=sil, width=max(4, trunk_w // 2))
        draw.line([(fx, trunk_top + int(h * 0.03)), (fx + int(w * 0.075), trunk_top - int(h * 0.05))], fill=sil, width=max(4, trunk_w // 2))
        # Copa frondosa en capas con borde iluminado sutil
        canopy_blobs = (
            (-0.085, -0.05, 0.075, 0.065),
            (-0.03, -0.10, 0.090, 0.078),
            (0.045, -0.09, 0.085, 0.074),
            (0.095, -0.04, 0.068, 0.060),
            (0.0, -0.04, 0.105, 0.072),
        )
        for ox, oy, rx_r, ry_r in canopy_blobs:
            bx = fx + int(w * ox)
            by = trunk_top + int(h * oy)
            rx = int(w * rx_r)
            ry = int(h * ry_r)
            draw.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=sil)
        draw.arc(
            [fx - int(w * 0.12), trunk_top - int(h * 0.17), fx + int(w * 0.12), trunk_top + int(h * 0.03)],
            195,
            345,
            fill=(*rim_rgb, max(70, glow_strength // 2)),
            width=2,
        )

        # Farol cálido sutil cerca de la base del árbol / sendero entre la niebla
        lan_x = fx - int(w * 0.06)
        lan_y = hy - int(h * 0.055)
        draw.line([(lan_x, hy), (lan_x, lan_y - int(h * 0.025))], fill=sil, width=max(2, w // 420))
        draw.rounded_rectangle(
            [lan_x - int(w * 0.008), lan_y - int(h * 0.015), lan_x + int(w * 0.008), lan_y + int(h * 0.012)],
            radius=3,
            fill=rim,
        )
        _draw_mist_bands(canvas, y_ratios=(horizon_ratio - 0.03, horizon_ratio + 0.04), color=(140, 168, 198), alpha=38)

    elif channel_mode == "sleep_history":
        # Fallback sereno para Sleep History: galería de arcos y linterna colgante (NUNCA 2 picos + círculo)
        _draw_radial_glow(canvas, fx, hy - int(h * 0.20), w * 0.26, rim_rgb, glow_strength)
        arch_w = int(w * 0.12)
        for idx_a in range(-1, 2):
            ax = fx + idx_a * arch_w
            draw.rectangle([ax - arch_w // 2, hy - int(h * 0.32), ax - int(arch_w * 0.34), hy], fill=sil)
            draw.arc([ax - arch_w // 2, hy - int(h * 0.38), ax + arch_w // 2, hy - int(h * 0.20)], 180, 360, fill=rim, width=2)
        # Linterna colgante en el arco central
        draw.line([(fx, hy - int(h * 0.36)), (fx, hy - int(h * 0.25))], fill=rim, width=2)
        draw.rounded_rectangle([fx - int(w * 0.014), hy - int(h * 0.25), fx + int(w * 0.014), hy - int(h * 0.19)], radius=4, fill=rim)

    else:
        # Fallback sobrio de archivo documental: retícula de mapa + lámpara de escritorio (NUNCA 2 picos + círculo)
        _draw_radial_glow(canvas, fx, hy - int(h * 0.22), w * 0.26, rim_rgb, glow_strength)
        for step_x in (-0.18, -0.09, 0.0, 0.09, 0.18):
            lx = fx + int(w * step_x)
            draw.line([(lx, int(h * 0.14)), (lx, hy)], fill=(*rim_rgb, 36), width=1)
        for step_y in (0.24, 0.38, 0.52, 0.64):
            ly = int(h * step_y)
            draw.line([(fx - int(w * 0.22), ly), (fx + int(w * 0.22), ly)], fill=(*rim_rgb, 36), width=1)
        # Dossier / lámpara de archivo
        draw.rectangle([fx - int(w * 0.11), hy - int(h * 0.26), fx + int(w * 0.11), hy - int(h * 0.04)], fill=sil, outline=rim)
        for row_i in range(5):
            ry = hy - int(h * (0.21 - row_i * 0.032))
            draw.line([(fx - int(w * 0.08), ry), (fx + int(w * 0.07), ry)], fill=(*rim_rgb, 110), width=2)

    canvas.alpha_composite(layer)


# ---------------------------------------------------------------------------
# 1. Placas documentales variadas (archive_documentary)
# ---------------------------------------------------------------------------


def _wrap_text_lines(text: str, max_chars: int, max_lines: int = 3) -> list[str]:
    words = " ".join(text.strip().split()).split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if len(lines) == max_lines and len(" ".join(words)) > len(" ".join(lines)):
        lines[-1] = lines[-1][: max(4, max_chars - 3)].rstrip(".,;:") + "..."
    return lines


def render_documentary_plate(
    output_path: str | Path,
    *,
    shot_type: DocumentaryShotType,
    theme: str,
    segment_index: int,
    width: int = 1920,
    height: int = 1080,
    modern_era: bool = False,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    scene_text: str | None = None,
    chapter_title: str | None = None,
) -> Path:
    """Genera una escena documental 16:9 variada (8 tipos) acorde al plano, época y evidencia real."""
    rng = random.Random(segment_index * 7919 + hash(theme) % 997)
    scale = height / 1080.0

    if shot_type == "map_route":
        canvas = _vertical_gradient(width, height, (13, 21, 30), (22, 31, 40))
        _draw_radial_glow(canvas, width * 0.56, height * 0.48, width * 0.38, (186, 138, 72), 68)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        step = max(64, width // 14)
        for x in range(step, width, step):
            draw.line([(x, 0), (x, height)], fill=(195, 175, 138, 32), width=1)
        for y in range(step, height, step):
            draw.line([(0, y), (width, y)], fill=(195, 175, 138, 32), width=1)

        for _ in range(4):
            cx = rng.randint(int(width * 0.15), int(width * 0.85))
            cy = rng.randint(int(height * 0.20), int(height * 0.80))
            pts = []
            for a_idx in range(9):
                ang = (math.tau / 9.0) * a_idx
                rad = rng.randint(int(width * 0.04), int(width * 0.13))
                pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad * 0.65))
            draw.polygon(pts, fill=(38, 48, 56, 125), outline=(212, 182, 128, 95))

        p0 = (int(width * 0.16), int(height * (0.68 if segment_index % 2 == 0 else 0.34)))
        p1 = (int(width * 0.48), int(height * 0.44))
        p2 = (int(width * 0.80), int(height * (0.30 if segment_index % 2 == 0 else 0.66)))
        route_pts = []
        for t_i in range(41):
            t = t_i / 40.0
            rx = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
            ry = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
            route_pts.append((rx, ry))
        for i in range(0, len(route_pts) - 1, 2):
            draw.line([route_pts[i], route_pts[i + 1]], fill=(232, 162, 62, 225), width=max(2, width // 360))
        for wp in (p0, p1, p2):
            r = max(5, width // 170)
            draw.ellipse([wp[0] - r * 2, wp[1] - r * 2, wp[0] + r * 2, wp[1] + r * 2], outline=(232, 162, 62, 160), width=2)
            draw.ellipse([wp[0] - r, wp[1] - r, wp[0] + r, wp[1] + r], fill=(248, 212, 130, 240))

        rcx, rcy, rr = int(width * 0.84), int(height * 0.22), int(min(width, height) * 0.085)
        draw.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=(212, 182, 128, 120), width=2)
        draw.line([(rcx - rr, rcy), (rcx + rr, rcy)], fill=(212, 182, 128, 120), width=1)
        draw.line([(rcx, rcy - rr), (rcx, rcy + rr)], fill=(212, 182, 128, 120), width=1)
        draw.polygon([(rcx, rcy - rr), (rcx - 7, rcy), (rcx + 7, rcy)], fill=(232, 162, 62, 190))

        canvas.alpha_composite(overlay)

    elif shot_type == "radio_signal":
        canvas = _vertical_gradient(width, height, (10, 14, 20), (19, 24, 32))
        _draw_radial_glow(canvas, width * 0.52, height * 0.52, width * 0.34, (217, 130, 43), 85)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        cx, cy = width // 2, int(height * 0.52)
        outer_r = int(min(width, height) * 0.34)
        draw.ellipse([cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r], outline=(224, 178, 108, 140), width=3)
        inner_r = int(outer_r * 0.78)
        draw.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r], outline=(224, 178, 108, 75), width=2)
        for deg in range(-140, 141, 10):
            rad = math.radians(deg - 90)
            tick_len = 16 if deg % 30 == 0 else 8
            x0 = cx + math.cos(rad) * (outer_r - tick_len)
            y0 = cy + math.sin(rad) * (outer_r - tick_len)
            x1 = cx + math.cos(rad) * outer_r
            y1 = cy + math.sin(rad) * outer_r
            draw.line([(x0, y0), (x1, y1)], fill=(240, 200, 130, 165), width=2)

        needle_deg = -65 + ((segment_index * 37) % 130)
        nrad = math.radians(needle_deg - 90)
        draw.line(
            [(cx, cy), (cx + math.cos(nrad) * (outer_r * 0.92), cy + math.sin(nrad) * (outer_r * 0.92))],
            fill=(245, 158, 11, 235),
            width=max(3, width // 420),
        )
        draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(245, 190, 100, 235))

        wave_pts = []
        base_y = int(height * 0.52)
        for x in range(int(width * 0.08), int(width * 0.92), 6):
            norm = (x - width * 0.5) / (width * 0.42)
            env = math.exp(-norm * norm * 3.5)
            amp = height * 0.11 * env * (0.65 + 0.35 * math.sin(x * 0.045 + segment_index))
            y = base_y + math.sin(x * 0.025 + segment_index * 1.3) * amp
            wave_pts.append((x, y))
        if len(wave_pts) >= 2:
            draw.line(wave_pts, fill=(245, 196, 105, 185), width=max(2, width // 540))

        canvas.alpha_composite(overlay)

    elif shot_type == "period_artifact":
        canvas = _vertical_gradient(width, height, (16, 14, 13), (28, 22, 18))
        _draw_radial_glow(canvas, width * 0.54, height * 0.46, width * 0.36, (214, 152, 72), 92)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        cx, cy = int(width * 0.54), int(height * 0.48)
        if theme in {
            "alexandria",
            "ancient_harbor",
            "ancient_rome",
            "ancient_city",
            "ancient_egypt",
            "ancient_greece",
            "medieval",
            "medieval_town",
            "renaissance_city",
            "interior_apothecary",
        }:
            sw, sh = int(width * 0.44), int(height * 0.50)
            draw.rectangle([cx - sw // 2, cy - sh // 2, cx + sw // 2, cy + sh // 2], fill=(42, 33, 24, 215), outline=(212, 168, 102, 145), width=2)
            draw.ellipse([cx - sw // 2 - 22, cy - sh // 2 - 10, cx - sw // 2 + 22, cy + sh // 2 + 10], fill=(32, 24, 17, 235), outline=(212, 168, 102, 135), width=2)
            draw.ellipse([cx + sw // 2 - 22, cy - sh // 2 - 10, cx + sw // 2 + 22, cy + sh // 2 + 10], fill=(32, 24, 17, 235), outline=(212, 168, 102, 135), width=2)
            for row in range(9):
                ly = cy - sh // 2 + int(sh * (0.14 + row * 0.085))
                lw = int(sw * rng.uniform(0.55, 0.78))
                draw.line([(cx - sw // 2 + 48, ly), (cx - sw // 2 + 48 + lw, ly)], fill=(214, 182, 132, 90), width=max(2, height // 360))
        else:
            r = int(min(width, height) * 0.28)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(20, 24, 30, 225), outline=(217, 164, 84, 195), width=max(4, width // 320))
            draw.ellipse([cx - int(r * 0.86), cy - int(r * 0.86), cx + int(r * 0.86), cy + int(r * 0.86)], outline=(217, 164, 84, 95), width=2)
            for deg in range(0, 360, 15):
                rad = math.radians(deg)
                inner = r * (0.74 if deg % 45 == 0 else 0.80)
                draw.line(
                    [(cx + math.cos(rad) * inner, cy + math.sin(rad) * inner), (cx + math.cos(rad) * (r * 0.86), cy + math.sin(rad) * (r * 0.86))],
                    fill=(228, 188, 120, 165),
                    width=2,
                )
            ang = math.radians((segment_index * 47) % 360)
            draw.polygon(
                [
                    (cx + math.cos(ang) * r * 0.70, cy + math.sin(ang) * r * 0.70),
                    (cx + math.cos(ang + 1.57) * 14, cy + math.sin(ang + 1.57) * 14),
                    (cx - math.cos(ang) * r * 0.45, cy - math.sin(ang) * r * 0.45),
                    (cx - math.cos(ang + 1.57) * 14, cy - math.sin(ang + 1.57) * 14),
                ],
                fill=(235, 135, 45, 220),
            )
        canvas.alpha_composite(overlay)

    elif shot_type == "evidence_dossier":
        # Tarjeta de evidencia limpia: ficha de archivo con fecha/ubicación y hecho verificado del episodio
        canvas = _vertical_gradient(width, height, (12, 16, 22), (22, 27, 36))
        _draw_radial_glow(canvas, width * 0.50, height * 0.44, width * 0.38, (217, 145, 58), 64)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Marco tipo expediente archivístico centrado (dejando limpio el tercio inferior para subtítulos)
        card_x0, card_y0 = int(width * 0.16), int(height * 0.17)
        card_x1, card_y1 = int(width * 0.84), int(height * 0.72)
        draw.rectangle([card_x0, card_y0, card_x1, card_y1], fill=(16, 21, 30, 232), outline=(217, 155, 68, 120), width=2)
        draw.rectangle([card_x0, card_y0, card_x0 + max(5, int(7 * scale)), card_y1], fill=(217, 119, 6, 235))

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(19 * scale))))
        bold_f = _load_ttf(_FONT_CANDIDATES_BOLD, max(18, int(round(34 * scale))))
        body_f = _load_ttf(_FONT_CANDIDATES_SERIF, max(14, int(round(24 * scale))))

        header_date = (
            historical_card.thumbnail_date_label.upper()
            if historical_card is not None and historical_card.thumbnail_date_label.strip()
            else (blueprint.fact_sheet.key_dates[0].date.upper() if blueprint and blueprint.fact_sheet.key_dates else "ARCHIVAL RECORD")
        )
        location_txt = (
            historical_card.specific_location
            if historical_card is not None and historical_card.specific_location.strip()
            else (blueprint.era_and_setting if blueprint is not None else theme.replace("_", " ").title())
        )
        facts_pool: list[str] = []
        if historical_card is not None:
            facts_pool.extend(historical_card.verifiable_facts)
        if blueprint is not None:
            facts_pool.extend(blueprint.fact_sheet.confirmed_facts)
        if scene_text and scene_text.strip():
            first_sentence = re.split(r"(?<=[.!?])\s+", scene_text.strip())[0]
            facts_pool.append(first_sentence)
        fact_line = facts_pool[segment_index % len(facts_pool)] if facts_pool else location_txt

        tx = card_x0 + int(42 * scale)
        ty = card_y0 + int(34 * scale)
        draw.text((tx, ty), f"EVIDENCE FILE #{segment_index + 1:02d}  ·  {header_date}", fill=(232, 178, 96, 235), font=mono_f)
        ty += int(42 * scale)
        draw.line([(tx, ty), (card_x1 - int(42 * scale), ty)], fill=(217, 155, 68, 70), width=1)
        ty += int(24 * scale)

        title_txt = (chapter_title or location_txt).strip()[:52]
        draw.text((tx, ty), title_txt, fill=(244, 246, 250, 245), font=bold_f)
        ty += int(56 * scale)

        for ln in _wrap_text_lines(fact_line, max_chars=58, max_lines=3):
            draw.text((tx, ty), ln, fill=(210, 218, 230, 228), font=body_f)
            ty += int(36 * scale)

        # Sello sutil en esquina superior derecha de la ficha
        stamp_w, stamp_h = int(165 * scale), int(40 * scale)
        sx1, sy0 = card_x1 - int(36 * scale), card_y0 + int(28 * scale)
        draw.rectangle([sx1 - stamp_w, sy0, sx1, sy0 + stamp_h], outline=(217, 155, 68, 130), width=2)
        draw.text((sx1 - stamp_w + int(16 * scale), sy0 + int(9 * scale)), "VERIFIED LOG", fill=(217, 155, 68, 170), font=mono_f)
        canvas.alpha_composite(overlay)

    elif shot_type == "timeline_card":
        # Línea de tiempo histórica limpia con hitos verificados del episodio
        canvas = _vertical_gradient(width, height, (11, 17, 26), (20, 28, 40))
        _draw_radial_glow(canvas, width * 0.50, height * 0.45, width * 0.40, (198, 144, 68), 60)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(18 * scale))))
        bold_f = _load_ttf(_FONT_CANDIDATES_BOLD, max(16, int(round(26 * scale))))
        small_f = _load_ttf(_FONT_CANDIDATES_SERIF, max(12, int(round(19 * scale))))

        entries: list[tuple[str, str]] = []
        if blueprint is not None and blueprint.fact_sheet.key_dates:
            entries.extend((kd.date, kd.event) for kd in blueprint.fact_sheet.key_dates[:3])
        if not entries and historical_card is not None and historical_card.key_dates:
            entries.extend((kd.date, kd.event) for kd in historical_card.key_dates[:3])
        if not entries and historical_card is not None:
            entries.append((historical_card.thumbnail_date_label, historical_card.specific_location))
            if historical_card.verifiable_facts:
                entries.append((historical_card.exact_period, historical_card.verifiable_facts[0]))
        if not entries:
            entries.append(("ARCHIVE RECORD", chapter_title or theme.replace("_", " ").title()))

        draw.text((int(width * 0.12), int(height * 0.20)), "CHRONOLOGY  ·  KEY DATES", fill=(232, 178, 96, 225), font=mono_f)
        line_y = int(height * 0.44)
        x_start, x_end = int(width * 0.12), int(width * 0.88)
        draw.line([(x_start, line_y), (x_end, line_y)], fill=(217, 155, 68, 120), width=max(2, int(3 * scale)))

        n_pts = len(entries)
        active_i = segment_index % n_pts
        for i, (dt_label, ev_text) in enumerate(entries):
            frac = 0.5 if n_pts == 1 else (0.12 + 0.76 * (i / float(n_pts - 1)))
            px = int(width * frac)
            r = int((14 if i == active_i else 9) * scale)
            node_fill = (245, 166, 35, 245) if i == active_i else (150, 170, 195, 200)
            if i == active_i:
                draw.ellipse([px - r * 2, line_y - r * 2, px + r * 2, line_y + r * 2], outline=(245, 166, 35, 120), width=2)
            draw.ellipse([px - r, line_y - r, px + r, line_y + r], fill=node_fill)

            date_txt = dt_label.strip().upper()[:22]
            draw.text((px - int(95 * scale), line_y - int(58 * scale)), date_txt, fill=(244, 246, 250, 240 if i == active_i else 170), font=bold_f)
            ev_y = line_y + int(34 * scale)
            for ln in _wrap_text_lines(ev_text, max_chars=26, max_lines=3):
                draw.text((px - int(105 * scale), ev_y), ln, fill=(208, 218, 232, 225 if i == active_i else 155), font=small_f)
                ev_y += int(26 * scale)

        canvas.alpha_composite(overlay)

    elif shot_type == "transmission_excerpt":
        # Tarjeta limpia con extracto de mensaje, bitácora o cita verificada en pantalla
        canvas = _vertical_gradient(width, height, (14, 15, 19), (24, 22, 24))
        _draw_radial_glow(canvas, width * 0.48, height * 0.45, width * 0.36, (224, 150, 56), 72)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(18 * scale))))
        italic_f = _load_ttf(_FONT_CANDIDATES_ITALIC, max(18, int(round(34 * scale))))

        excerpt = ""
        if scene_text:
            q_match = _QUOTED_TEXT_RE.search(scene_text)
            if q_match:
                excerpt = q_match.group(1).strip()
        if not excerpt and blueprint is not None and blueprint.fact_sheet.verified_quotes:
            excerpt = blueprint.fact_sheet.verified_quotes[segment_index % len(blueprint.fact_sheet.verified_quotes)]
        if not excerpt and historical_card is not None and historical_card.verified_quotes:
            excerpt = historical_card.verified_quotes[segment_index % len(historical_card.verified_quotes)]
        if not excerpt and scene_text and scene_text.strip():
            excerpt = re.split(r"(?<=[.!?])\s+", scene_text.strip())[0]
        if not excerpt:
            excerpt = chapter_title or "Archival log entry preserved from the original record."

        bx0, by0 = int(width * 0.14), int(height * 0.22)
        bx1, by1 = int(width * 0.86), int(height * 0.68)
        draw.rectangle([bx0, by0, bx1, by1], fill=(15, 18, 24, 215), outline=(224, 168, 88, 90), width=1)
        draw.rectangle([bx0, by0, bx0 + max(5, int(6 * scale)), by1], fill=(235, 152, 42, 240))

        tx = bx0 + int(48 * scale)
        ty = by0 + int(36 * scale)
        draw.text((tx, ty), "RECORDED EXCERPT  ·  ARCHIVE TRANSCRIPT", fill=(235, 178, 92, 225), font=mono_f)
        ty += int(58 * scale)
        for ln in _wrap_text_lines(f'"{excerpt}"', max_chars=46, max_lines=3):
            draw.text((tx, ty), ln, fill=(246, 244, 238, 242), font=italic_f)
            ty += int(48 * scale)

        canvas.alpha_composite(overlay)

    elif shot_type == "radar_sonar_grid":
        # Grilla polar de rastreo / coordenadas marítimas o aéreas (distinta del dial de radio)
        canvas = _vertical_gradient(width, height, (8, 16, 22), (14, 26, 34))
        cx, cy = int(width * 0.56), int(height * 0.46)
        _draw_radial_glow(canvas, cx, cy, width * 0.30, (92, 188, 164), 78)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        max_r = int(min(width, height) * 0.34)
        for ring in range(1, 5):
            rr = int(max_r * (ring / 4.0))
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(112, 206, 182, 95), width=2)
        for deg in range(0, 360, 30):
            rad = math.radians(deg)
            draw.line(
                [(cx, cy), (cx + math.cos(rad) * max_r, cy + math.sin(rad) * max_r)],
                fill=(112, 206, 182, 55),
                width=1,
            )

        sweep_deg = (segment_index * 53 + 25) % 360
        srad = math.radians(sweep_deg)
        draw.polygon(
            [
                (cx, cy),
                (cx + math.cos(srad) * max_r, cy + math.sin(srad) * max_r),
                (cx + math.cos(srad - 0.32) * max_r, cy + math.sin(srad - 0.32) * max_r),
            ],
            fill=(112, 222, 192, 42),
        )
        draw.line([(cx, cy), (cx + math.cos(srad) * max_r, cy + math.sin(srad) * max_r)], fill=(156, 242, 214, 215), width=3)

        # Marcadores de posición / rumbos
        for b_idx in range(3):
            b_ang = math.radians((sweep_deg - 22 - b_idx * 48) % 360)
            b_dist = max_r * (0.34 + b_idx * 0.22)
            bx = cx + math.cos(b_ang) * b_dist
            by = cy + math.sin(b_ang) * b_dist
            br = max(4, int(6 * scale))
            draw.ellipse([bx - br * 2, by - br * 2, bx + br * 2, by + br * 2], outline=(245, 178, 72, 150), width=2)
            draw.ellipse([bx - br, by - br, bx + br, by + br], fill=(252, 210, 118, 240))

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(17 * scale))))
        loc_tag = (
            historical_card.specific_location.split(",")[0].upper()
            if historical_card is not None and historical_card.specific_location.strip()
            else theme.replace("_", " ").upper()
        )
        draw.text((int(width * 0.10), int(height * 0.22)), f"TRACKING SECTOR  ·  {loc_tag}", fill=(156, 226, 206, 210), font=mono_f)
        draw.text((int(width * 0.10), int(height * 0.27)), f"BEARING {sweep_deg:03d}°  ·  SCAN ACTIVE", fill=(235, 184, 98, 195), font=mono_f)
        canvas.alpha_composite(overlay)

    else:
        canvas = _vertical_gradient(width, height, (11, 18, 28), (24, 34, 48))
        if theme not in _INTERIOR_ENVIRONMENTS:
            _draw_stars_and_particles(canvas, rng=rng, count=55, color=(215, 225, 240), max_alpha=95, y_max_ratio=0.58)
        _draw_silhouette_for_theme(
            canvas,
            theme=theme,
            focus_x_ratio=0.54 + (segment_index % 3 - 1) * 0.04,
            horizon_ratio=0.72,
            silhouette_rgb=(10, 14, 21),
            rim_rgb=(218, 156, 74),
            glow_strength=115,
            variant=segment_index,
            channel_mode="archive_documentary",
            modern_era=modern_era,
        )

    _draw_vignette(canvas, strength=135)
    return _atomic_save_png(canvas.convert("RGB"), Path(output_path))


# ---------------------------------------------------------------------------
# 2. Escenas nocturnas de bajo brillo para Sleep History (6 variantes distintas, sin espejado ni doble luna)
# ---------------------------------------------------------------------------

_SLEEP_VARIANT_SPECS: tuple[dict[str, object], ...] = (
    # 0: Paisaje nocturno amplio con silueta temática y una única luna creciente
    {
        "composition": "wide_landscape",
        "top_rgb": (11, 19, 36),
        "bottom_rgb": (27, 35, 54),
        "amber_xy": (0.62, 0.56),
        "cool_xy": (0.24, 0.24),
        "focus_x": 0.56,
        "horizon": 0.74,
        "rim_rgb": (212, 160, 88),
        "mist": (0.71,),
        "draw_moon": True,
        "moon_xy": (0.19, 0.20),
        "star_count": 95,
        "mote_count": 32,
    },
    # 1: Bóveda celeste nocturna + niebla ascendente y motas doradas (sin silueta duplicada)
    {
        "composition": "starfield_canopy",
        "top_rgb": (9, 15, 32),
        "bottom_rgb": (24, 30, 46),
        "amber_xy": (0.50, 0.82),
        "cool_xy": (0.68, 0.24),
        "focus_x": 0.60,
        "horizon": 0.88,
        "rim_rgb": (220, 170, 98),
        "mist": (0.62, 0.78),
        "draw_moon": False,
        "moon_xy": (0.19, 0.20),
        "star_count": 160,
        "mote_count": 58,
    },
    # 2: Luz cálida de linterna/hogar con bokeh suave y viñeta íntima (sin luna ni horizonte repetido)
    {
        "composition": "warm_hearth_lantern",
        "top_rgb": (15, 19, 32),
        "bottom_rgb": (38, 29, 34),
        "amber_xy": (0.54, 0.54),
        "cool_xy": (0.22, 0.24),
        "focus_x": 0.54,
        "horizon": 0.76,
        "rim_rgb": (236, 176, 94),
        "mist": (0.68,),
        "draw_moon": False,
        "moon_xy": (0.22, 0.22),
        "star_count": 35,
        "mote_count": 72,
    },
    # 3: Niebla crepuscular baja sobre agua/suelo sereno con reflejos ámbar y luna única sutil
    {
        "composition": "mist_reflection",
        "top_rgb": (10, 18, 35),
        "bottom_rgb": (26, 36, 52),
        "amber_xy": (0.48, 0.64),
        "cool_xy": (0.76, 0.26),
        "focus_x": 0.52,
        "horizon": 0.62,
        "rim_rgb": (206, 162, 102),
        "mist": (0.56, 0.66, 0.78),
        "draw_moon": True,
        "moon_xy": (0.24, 0.22),
        "star_count": 85,
        "mote_count": 34,
    },
    # 4: Silueta temática distante enmarcada por neblina nocturna fría (sin luna)
    {
        "composition": "distant_silhouette",
        "top_rgb": (13, 22, 39),
        "bottom_rgb": (30, 35, 50),
        "amber_xy": (0.42, 0.58),
        "cool_xy": (0.72, 0.28),
        "focus_x": 0.44,
        "horizon": 0.72,
        "rim_rgb": (218, 168, 96),
        "mist": (0.68, 0.76),
        "draw_moon": False,
        "moon_xy": (0.19, 0.20),
        "star_count": 75,
        "mote_count": 40,
    },
    # 5: Nubes nocturnas suaves y resplandor cálido en el horizonte con polvo luminoso (sin luna)
    {
        "composition": "twilight_clouds",
        "top_rgb": (12, 20, 38),
        "bottom_rgb": (34, 34, 46),
        "amber_xy": (0.66, 0.72),
        "cool_xy": (0.28, 0.26),
        "focus_x": 0.50,
        "horizon": 0.80,
        "rim_rgb": (210, 164, 104),
        "mist": (0.44, 0.58, 0.74),
        "draw_moon": False,
        "moon_xy": (0.19, 0.20),
        "star_count": 90,
        "mote_count": 50,
    },
)


def render_sleep_atmosphere_plate(
    output_path: str | Path,
    *,
    theme: str,
    scene_index: int,
    width: int = 1920,
    height: int = 1080,
    modern_era: bool = False,
) -> Path:
    """Genera una de 6 composiciones nocturnas genuinamente distintas (20%–30% luminancia).

    Alterna encuadres diferentes (paisaje temático, cielo estrellado, linterna cálida,
    reflejos en niebla, silueta distante y nubes nocturnas) para evitar efecto fantasma
    en transiciones largas `xfade` y nunca duplica lunas ni espeja horizontalmente.
    """
    variant_idx = scene_index % SLEEP_VARIANT_COUNT
    spec = _SLEEP_VARIANT_SPECS[variant_idx]
    composition = str(spec["composition"])
    rng = random.Random(scene_index * 4999 + hash(theme) % 991)

    top_rgb = spec["top_rgb"]  # type: ignore[assignment]
    bottom_rgb = spec["bottom_rgb"]  # type: ignore[assignment]
    amber_xy = spec["amber_xy"]  # type: ignore[assignment]
    cool_xy = spec["cool_xy"]  # type: ignore[assignment]
    rim_rgb = spec["rim_rgb"]  # type: ignore[assignment]
    mist_ratios = spec["mist"]  # type: ignore[assignment]

    canvas = _vertical_gradient(width, height, top_rgb, bottom_rgb)

    _draw_radial_glow(canvas, width * amber_xy[0], height * amber_xy[1], width * 0.34, (196, 142, 74), 86)
    _draw_radial_glow(canvas, width * cool_xy[0], height * cool_xy[1], width * 0.28, (96, 134, 192), 60)

    is_interior = theme in _INTERIOR_ENVIRONMENTS
    if not is_interior:
        _draw_stars_and_particles(
            canvas,
            rng=rng,
            count=int(spec["star_count"]),
            color=(210, 224, 245),
            max_alpha=115,
            y_max_ratio=0.72 if composition == "starfield_canopy" else 0.64,
        )
    _draw_stars_and_particles(
        canvas,
        rng=rng,
        count=int(spec["mote_count"]),
        color=(232, 186, 118),
        max_alpha=82,
        y_max_ratio=0.88,
    )

    _draw_mist_bands(canvas, y_ratios=mist_ratios, color=(120, 146, 182), alpha=30)

    if composition in {"wide_landscape", "distant_silhouette"}:
        _draw_silhouette_for_theme(
            canvas,
            theme=theme,
            focus_x_ratio=float(spec["focus_x"]),
            horizon_ratio=float(spec["horizon"]),
            silhouette_rgb=(10, 15, 27),
            rim_rgb=rim_rgb,
            glow_strength=108,
            variant=variant_idx,
            channel_mode="sleep_history",
            modern_era=modern_era,
        )
    elif composition == "warm_hearth_lantern":
        # Composición íntima de luz cálida y bokeh suave (sin silueta de paisaje repetida)
        bokeh = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(bokeh)
        for _ in range(18):
            bx = rng.randint(int(width * 0.14), int(width * 0.86))
            by = rng.randint(int(height * 0.20), int(height * 0.80))
            br = rng.randint(max(12, width // 65), max(24, width // 26))
            bdraw.ellipse([bx - br, by - br, bx + br, by + br], fill=(236, 178, 96, rng.randint(24, 62)))
        canvas.alpha_composite(bokeh.filter(ImageFilter.GaussianBlur(radius=max(8, width // 85))))
        _draw_radial_glow(canvas, width * 0.54, height * 0.52, width * 0.18, (248, 198, 118), 115)
    elif composition == "mist_reflection":
        # Horizonte sereno sobre agua/llanura con reflejos horizontales suaves
        hy = int(height * float(spec["horizon"]))
        refl = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(refl)
        rdraw.rectangle([0, hy, width, height], fill=(10, 16, 28, 225))
        for k in range(14):
            ry = hy + int((height - hy) * (0.06 + k * 0.065))
            rw = int(width * (0.34 - k * 0.016))
            cx = int(width * 0.48) + rng.randint(-int(width * 0.03), int(width * 0.03))
            rdraw.rectangle([cx - rw // 2, ry, cx + rw // 2, ry + max(2, height // 240)], fill=(*rim_rgb, max(20, 92 - k * 5)))
        canvas.alpha_composite(refl.filter(ImageFilter.GaussianBlur(radius=2.0)))
    elif composition == "twilight_clouds":
        # Capas de nubes nocturnas suaves sobre el horizonte iluminado
        clouds = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(clouds)
        for _ in range(9):
            cx = rng.randint(int(width * 0.05), int(width * 0.95))
            cy = rng.randint(int(height * 0.28), int(height * 0.74))
            rx = rng.randint(int(width * 0.14), int(width * 0.30))
            ry = rng.randint(int(height * 0.04), int(height * 0.09))
            cdraw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(24, 34, 52, rng.randint(75, 130)))
        canvas.alpha_composite(clouds.filter(ImageFilter.GaussianBlur(radius=max(12, width // 48))))
    else:
        # `starfield_canopy`: cielo estrellado con silueta muy baja en el borde inferior
        low_hill = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(low_hill)
        hy = int(height * 0.88)
        hdraw.polygon([(0, height), (0, hy), (int(width * 0.35), hy - int(height * 0.04)), (int(width * 0.72), hy - int(height * 0.02)), (width, hy - int(height * 0.05)), (width, height)], fill=(8, 12, 22, 235))
        canvas.alpha_composite(low_hill)

    # Como máximo UNA luna creciente sutil y solo en variantes exteriores seleccionadas
    if not is_interior and bool(spec["draw_moon"]):
        moon_xy = spec["moon_xy"]  # type: ignore[assignment]
        _draw_single_crescent_moon(
            canvas,
            cx_ratio=float(moon_xy[0]),
            cy_ratio=float(moon_xy[1]),
            radius_ratio=0.030,
            sky_rgb=top_rgb,
            alpha=125,
        )

    _draw_vignette(canvas, strength=115)

    rgb = canvas.convert("RGB")
    mean_luma = ImageStat.Stat(rgb.convert("L")).mean[0]
    target_min, target_max = 51.0, 76.0
    if mean_luma > 0.0 and (mean_luma < target_min or mean_luma > target_max):
        target_luma = 62.0 if mean_luma < target_min else 72.0
        factor = target_luma / mean_luma
        rgb = rgb.point(lambda p: max(0, min(255, int(round(p * factor)))))

    return _atomic_save_png(rgb, Path(output_path))


# ---------------------------------------------------------------------------
# 3. Evaluación de interés visual derecho + fondos temáticos para miniaturas
# ---------------------------------------------------------------------------


def has_right_side_visual_interest(
    image_path: str | Path,
    *,
    min_luma_std: float = 18.0,
    min_edge_mean: float = 2.0,
) -> bool:
    """Devuelve True si la mitad derecha (45%–100% X) tiene contraste/estructura real (no fondo liso)."""
    path = Path(image_path)
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            gray = img.convert("L")
            w, h = gray.size
            right_half = gray.crop((int(w * 0.45), 0, w, h))
            right_small = right_half.resize((320, 320), resample=Image.Resampling.BILINEAR)
            luma_std = ImageStat.Stat(right_small).stddev[0]
            edges = right_small.filter(ImageFilter.FIND_EDGES)
            edge_mean = ImageStat.Stat(edges).mean[0]
            return luma_std >= min_luma_std and edge_mean >= min_edge_mean
    except Exception:
        return False


def render_thumbnail_thematic_bg(
    output_path: str | Path,
    *,
    theme: str,
    channel_mode: str = "archive_documentary",
    variant_index: int = 0,
    base_image_path: str | Path | None = None,
    width: int = 1280,
    height: int = 720,
    modern_era: bool = False,
) -> Path:
    """Genera un fondo 1280x720 con zona izquierda limpia y silueta fiel a la época a la derecha.

    Diferencia claramente `sleep_history` vs `archive_documentary` y garantiza que nunca se
    dupliquen elementos celestes (como dos lunas).
    """
    rng = random.Random(variant_index * 3571 + hash(theme) % 997)
    is_sleep = channel_mode == "sleep_history"
    is_interior = theme in _INTERIOR_ENVIRONMENTS

    if is_sleep:
        top_rgb = (10, 17, 34) if variant_index != 2 else (14, 19, 36)
        bottom_rgb = (24, 30, 48) if variant_index != 1 else (32, 27, 40)
        rim_rgb = (236, 178, 92) if variant_index % 2 == 0 else (218, 162, 102)
        sil_rgb = (8, 12, 22)
        glow_strength = 185
    else:
        top_rgb = (9, 14, 21) if variant_index != 1 else (11, 17, 25)
        bottom_rgb = (25, 34, 45) if variant_index != 2 else (30, 26, 28)
        rim_rgb = (242, 158, 52) if variant_index != 1 else (120, 195, 232)
        sil_rgb = (7, 10, 15)
        glow_strength = 205

    canvas = _vertical_gradient(width, height, top_rgb, bottom_rgb)

    # Mezcla sutil solo para textura atmosférica en modo documental (nunca en sleep donde podría
    # traer una luna previa de un frame del video y duplicarla).
    if not is_sleep and base_image_path is not None and Path(base_image_path).is_file():
        try:
            with Image.open(base_image_path) as base_img:
                resized = base_img.convert("RGBA").resize((width, height), resample=Image.Resampling.LANCZOS)
                canvas = Image.blend(canvas, resized, alpha=0.25)
        except Exception:
            pass

    focus_x = 0.74 if variant_index % 2 == 0 else 0.71
    _draw_radial_glow(canvas, width * focus_x, height * 0.44, width * 0.30, rim_rgb, glow_strength)
    _draw_radial_glow(canvas, width * (focus_x + 0.05), height * 0.56, width * 0.16, (255, 228, 168), 120)

    if not is_interior:
        _draw_stars_and_particles(
            canvas,
            rng=rng,
            count=75 if is_sleep else 45,
            color=(230, 238, 250),
            max_alpha=140 if is_sleep else 110,
            y_max_ratio=0.62,
            x_min_ratio=0.40,
        )

    # En modo sleep exterior: como máximo UNA única luna creciente en el cuadrante superior derecho
    # (y nunca en interiores ni duplicada en el encuadre).
    if is_sleep and not is_interior and variant_index == 0:
        _draw_single_crescent_moon(
            canvas,
            cx_ratio=0.87,
            cy_ratio=0.18,
            radius_ratio=0.042,
            sky_rgb=top_rgb,
            alpha=155,
        )

    _draw_silhouette_for_theme(
        canvas,
        theme=theme,
        focus_x_ratio=focus_x,
        horizon_ratio=0.75,
        silhouette_rgb=sil_rgb,
        rim_rgb=rim_rgb,
        glow_strength=glow_strength,
        variant=variant_index,
        channel_mode=channel_mode,
        modern_era=modern_era,
    )

    left_scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(left_scrim)
    scrim_end = int(width * 0.48)
    for x in range(scrim_end):
        alpha = int(205 * ((1.0 - x / float(scrim_end)) ** 1.4))
        ldraw.line([(x, 0), (x, height)], fill=(top_rgb[0], top_rgb[1], top_rgb[2], alpha))
    canvas.alpha_composite(left_scrim)

    _draw_vignette(canvas, strength=105)
    return _atomic_save_png(canvas.convert("RGB"), Path(output_path))
