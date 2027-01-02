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

import html
import math
import random
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

from src.i18n import (
    format_localized_date,
    get_month_name,
    is_spanish_language,
    normalize_language_code,
    t,
)
from src.models import (
    EnvironmentLock,
    FactSheet,
    HistoricalCard,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    SleepSceneBible,
    StoryBible,
)
from src.script_guards import (
    check_historical_temporal_consistency,
    detect_consecutive_chronological_progression_issues,
    extract_chronological_years,
    format_signed_year,
    format_signed_year_range,
    infer_default_era,
    is_unnatural_or_ungrammatical_chapter_title,
    parse_time_window,
    parse_year_mentions,
)
from src.tts_text_normalizer import (
    detect_broken_possessives,
    detect_markdown_syntax,
    detect_suspicious_glued_tokens,
    sanitize_display_text,
)

DocumentaryShotType = Literal[
    "archival_landscape",
    "map_route",
    "radio_signal",
    "period_artifact",
    "evidence_dossier",
    "timeline_card",
    "transmission_excerpt",
    "radar_sonar_grid",
    "atmospheric_chart",
    "archival_ledger",
    "network_nodes",
    "seismic_wave",
    "quote_highlight",
    "chronology_strip",
    "telegram_transcript",
]

ThemeCategory = Literal[
    "maritime",
    "geological_climate",
    "urban_historical",
    "aerial",
]

SHOT_CYCLE: tuple[DocumentaryShotType, ...] = (
    "network_nodes",
    "evidence_dossier",
    "chronology_strip",
    "telegram_transcript",
    "seismic_wave",
    "archival_ledger",
    "quote_highlight",
    "map_route",
    "timeline_card",
    "period_artifact",
    "atmospheric_chart",
    "archival_landscape",
    "radio_signal",
    "transmission_excerpt",
    "radar_sonar_grid",
)

DATA_CARD_SHOT_TYPES: frozenset[DocumentaryShotType] = frozenset(
    {
        "evidence_dossier",
        "timeline_card",
        "archival_ledger",
        "chronology_strip",
    }
)

BROLL_PROCEDURAL_SHOT_TYPES: frozenset[DocumentaryShotType] = frozenset(
    {
        "network_nodes",
        "seismic_wave",
        "quote_highlight",
        "telegram_transcript",
        "map_route",
        "period_artifact",
        "archival_landscape",
        "atmospheric_chart",
        "radio_signal",
        "radar_sonar_grid",
        "transmission_excerpt",
    }
)

MAX_BROLL_SCENE_SHARE = 0.30

SHOT_TYPE_CATEGORIES: dict[DocumentaryShotType, frozenset[ThemeCategory]] = {
    "archival_landscape": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "map_route": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "evidence_dossier": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "timeline_card": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "chronology_strip": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "telegram_transcript": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "period_artifact": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "transmission_excerpt": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "network_nodes": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "seismic_wave": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "quote_highlight": frozenset({"maritime", "geological_climate", "urban_historical", "aerial"}),
    "atmospheric_chart": frozenset({"geological_climate", "maritime", "aerial"}),
    "archival_ledger": frozenset({"urban_historical", "geological_climate", "maritime"}),
    "radio_signal": frozenset({"maritime", "aerial"}),
    "radar_sonar_grid": frozenset({"maritime", "aerial"}),
}

SLEEP_VARIANT_COUNT = 6

SLEEP_COMPOSITIONS: tuple[str, ...] = (
    "wide_landscape",
    "starfield_canopy",
    "warm_hearth_lantern",
    "mist_reflection",
    "distant_silhouette",
    "twilight_clouds",
)

CHANNEL_VISUAL_REGISTRY: dict[str, dict[str, Any]] = {
    "archive_documentary": {
        "allowed_plate_types": frozenset(SHOT_CYCLE),
        "allowed_sleep_compositions": frozenset(),
        "allow_sleep_lantern_tree": False,
        "fallback_plate": "archival_landscape",
    },
    "sleep_history": {
        "allowed_plate_types": frozenset(),
        "allowed_sleep_compositions": frozenset(SLEEP_COMPOSITIONS),
        "allow_sleep_lantern_tree": True,
        "fallback_composition": "twilight_clouds",
    },
    "relatos_nocturnos": {
        "allowed_plate_types": frozenset(SHOT_CYCLE),
        "allowed_sleep_compositions": frozenset(SLEEP_COMPOSITIONS),
        "allow_sleep_lantern_tree": False,
        "fallback_plate": "archival_landscape",
        "fallback_composition": "mist_reflection",
    },
    "confesiones_venganza": {
        "allowed_plate_types": frozenset(SHOT_CYCLE),
        "allowed_sleep_compositions": frozenset(SLEEP_COMPOSITIONS),
        "allow_sleep_lantern_tree": False,
        "fallback_plate": "archival_landscape",
        "fallback_composition": "distant_silhouette",
    },
}


def validate_visual_template_for_channel(channel_mode: str, template_name: str) -> None:
    """Valida que una plantilla o composición visual pertenezca estrictamente a `channel_mode`."""
    reg = CHANNEL_VISUAL_REGISTRY.get(channel_mode)
    if reg is None:
        raise ValueError(f"channel_mode visual no registrado: {channel_mode!r}")
    if channel_mode == "archive_documentary":
        if template_name not in reg["allowed_plate_types"]:
            raise ValueError(
                f"Plantilla visual {template_name!r} no permitida para channel_mode='archive_documentary'."
            )
    elif channel_mode == "sleep_history":
        if template_name not in reg["allowed_sleep_compositions"]:
            raise ValueError(
                f"Composición visual {template_name!r} no permitida para channel_mode='sleep_history'."
            )

CANONICAL_ENVIRONMENTS: tuple[str, ...] = (
    "coastal_hill",
    "urban_archive",
    "snow_mountains",
    "volcanic_climate",
    "cabin_woods",
    "space_station",
    "night_window",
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
_WATER_SLEEP_THEMES: frozenset[str] = frozenset(
    {
        "open_water",
        "great_lakes_storm",
        "arctic_ice",
        "arctic_expedition",
        "maritime",
        "ancient_harbor",
        "alexandria",
    }
)
_CABIN_WINDOW_THEMES: frozenset[str] = frozenset({"cabin_woods", "forest", "interior_apothecary"})

_THEME_TO_CATEGORY: dict[str, ThemeCategory] = {
    "open_water": "maritime",
    "great_lakes_storm": "maritime",
    "arctic_ice": "maritime",
    "arctic_expedition": "maritime",
    "maritime": "maritime",
    "aviation_ocean": "aerial",
    "aviation_pacific": "aerial",
    "aerial": "aerial",
    "coastal_hill": "geological_climate",
    "volcanic_climate": "geological_climate",
    "snow_mountains": "geological_climate",
    "mountain_snow": "geological_climate",
    "desert": "geological_climate",
    "forest": "geological_climate",
    "cabin_woods": "geological_climate",
    "space_station": "aerial",
    "night_window": "urban_historical",
    "urban_archive": "urban_historical",
    "interior_archive": "urban_historical",
    "renaissance_city": "urban_historical",
    "interior_apothecary": "urban_historical",
    "ancient_harbor": "urban_historical",
    "alexandria": "urban_historical",
    "ancient_city": "urban_historical",
    "ancient_rome": "urban_historical",
    "ancient_greece": "urban_historical",
    "ancient_egypt": "urban_historical",
    "medieval_town": "urban_historical",
    "medieval": "urban_historical",
    "generic_archive": "urban_historical",
}

_ENVIRONMENT_ALIASES: dict[str, str] = {
    "coastal_hill": "coastal_hill",
    "coastal_hills": "coastal_hill",
    "hillside": "coastal_hill",
    "coastal_ridge": "coastal_hill",
    "morro": "coastal_hill",
    "urban_archive": "urban_archive",
    "urban_historical": "urban_archive",
    "city_archive": "urban_archive",
    "interior_archive": "urban_archive",
    "snow_mountains": "snow_mountains",
    "mountain_snow": "snow_mountains",
    "snowy_mountains": "snow_mountains",
    "snow_mountain": "snow_mountains",
    "mountains_snow": "snow_mountains",
    "alpine": "snow_mountains",
    "winter_mountains": "snow_mountains",
    "volcanic_climate": "volcanic_climate",
    "volcano": "volcanic_climate",
    "volcanic": "volcanic_climate",
    "eruption": "volcanic_climate",
    "climate_anomaly": "volcanic_climate",
    "geological_climate": "volcanic_climate",
    "cabin_woods": "cabin_woods",
    "cabin": "cabin_woods",
    "log_cabin": "cabin_woods",
    "cozy_cabin": "cabin_woods",
    "cottage": "cabin_woods",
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
    "aerial": "aviation_ocean",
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
    "space_station": "space_station",
    "orbital_station": "space_station",
    "spacecraft": "space_station",
    "starship": "space_station",
    "spaceship": "space_station",
    "deep_space": "space_station",
    "lunar_base": "space_station",
    "night_window": "night_window",
    "rain_cabin": "cabin_woods",
    "ocean_night": "open_water",
    "generic_archive": "generic_archive",
}

_ENVIRONMENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "space_station",
        (
            "space station",
            "orbital station",
            "observation deck",
            "cupola",
            "spacecraft",
            "starship",
            "spaceship",
            "zero gravity",
            "airlock",
            "viewport",
            "deep space",
            "orbital",
            "lunar base",
            "mars habitat",
            "nebula",
        ),
    ),
    (
        "coastal_hill",
        (
            "morro do vintem",
            "morro do vintém",
            "vintem hill",
            "vintém hill",
            "niteroi",
            "niterói",
            "lead masks",
            "coastal hill",
            "grassy hill",
            "hillside",
            "hilltop",
            "overlooking the bay",
        ),
    ),
    (
        "urban_archive",
        (
            "urban archive",
            "police station",
            "courthouse",
            "morgue",
            "autopsy",
            "municipal archive",
            "case file",
            "newspaper office",
            "catacombs",
            "subway",
            "downtown",
        ),
    ),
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
        "volcanic_climate",
        (
            "mount tambora",
            "tambora",
            "sumbawa",
            "year without a summer",
            "volcanic winter",
            "volcanic eruption",
            "volcano",
            "eruption",
            "caldera",
            "ash cloud",
            "stratospheric ash",
            "pyroclastic",
            "krakatoa",
            "vesuvius",
            "crop failure",
            "frost log",
            "june frost",
            "summer frost",
            "killing frost",
            "climate anomaly",
            "famine",
            "earthquake",
            "lava",
        ),
    ),
    (
        "cabin_woods",
        (
            "log cabin",
            "wooden cabin",
            "mountain cabin",
            "winter cabin",
            "snowy cabin",
            "remote cabin",
            "cabin in the woods",
            "cabin",
            "cottage",
            "hearthfire",
            "hearth",
            "fireplace",
            "woodstove",
            "wood stove",
            "embers",
            "fireside",
            "chalet",
            "homestead",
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
    ("volcanic_climate", ("mount tambora", "tambora", "sumbawa", "year without a summer", "volcanic", "volcano", "eruption", "caldera", "ash cloud", "krakatoa", "crop failure", "summer frost", "climate anomaly")),
    ("cabin_woods", ("log cabin", "wooden cabin", "winter cabin", "cabin in the woods", "cabin", "cottage", "hearth", "fireplace", "woodstove", "embers", "fireside", "homestead")),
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
    "atmospheric_chart": (
        "temperature", "frost", "snowfall", "ash", "eruption", "volcano", "climate",
        "harvest", "crop", "famine", "barometer", "pressure", "atmosphere", "plume",
        "winter", "freeze", "storm", "wind", "weather", "sky", "sunlight",
    ),
    "archival_ledger": (
        "ledger", "census", "parish", "tax", "register", "chronicle", "almanac",
        "gazette", "municipal", "diary", "town", "village", "province", "district",
        "price", "grain", "wheat", "archive", "record",
    ),
    "network_nodes": (
        "trade", "network", "networks", "alliance", "alliances", "collapse", "collapsed",
        "supply", "copper", "tin", "bronze", "merchant", "merchants", "kingdom", "kingdoms",
        "empire", "empires", "severed", "disrupted", "isolated", "diplomatic", "correspondence",
        "exchange", "import", "export", "palace", "palaces", "comercio", "alianza", "colapso", "red",
    ),
    "seismic_wave": (
        "earthquake", "earthquakes", "seismic", "tremor", "fault", "shattered", "disaster",
        "catastrophe", "shock", "shockwave", "signal", "trace", "pulse", "reading", "readings",
        "surge", "spike", "impact", "destruction", "rupture", "collapsed walls",
        "terremoto", "sismo", "desastre", "señal", "temblor",
    ),
    "quote_highlight": (
        "tablet", "tablets", "inscription", "inscriptions", "letter", "letters", "wrote",
        "written", "percent", "hundred", "thousand", "million", "ships", "cities", "men",
        "soldiers", "destroyed", "vanished", "lost", "claimed", "reported", "number",
        "tablilla", "carta", "cifra", "número",
    ),
    "chronology_strip": (
        "chronology", "sequence", "timeline", "december", "january", "february", "march",
        "april", "may", "june", "july", "august", "september", "october", "november",
        "days later", "weeks later", "next day", "morning", "midnight", "before", "after",
        "cronología", "secuencia", "días después",
    ),
    "telegram_transcript": (
        "telegram", "telegraph", "dispatch", "cable", "message", "logbook", "log",
        "superintendent", "captain", "steamer", "lighthouse", "station", "entry",
        "report", "commissioner", "board", "telegrama", "despacho", "bitácora",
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
    r"|\d{1,2}(?:°|º)?\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"(?:\s+de\s+\d{3,4})?"
    r"|(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"\s+de\s+\d{3,4}"
    r"|(?:c\.\s*)?\d{1,4}\s*(?:BCE|BC|CE|AD|a\.?\s*C\.?|d\.?\s*C\.?)"
    r"|(?:1[4-9]\d{2}|20[0-2]\d)"
    r")\b",
    re.IGNORECASE,
)
_QUOTED_TEXT_RE = re.compile(r'["“«]([^"”»]{18,95})["”»]')
_RADIO_HINT_RE = re.compile(
    r"\b(radio|transmission|transmisi[oó]n|khz|mhz|itasca|khaqq|signal|se[ñn]al|calling|broadcast|message|mensaje|distress|socorro|morse|logbook|bit[aá]cora|radar)\b",
    re.IGNORECASE,
)
_MODERN_ERA_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Detección de datos numéricos cuantitativos reales (población, metros, temperaturas, toneladas, porcentajes, etc.)
# para reservar gráficos de curva SOLO a hechos cuantitativos y nunca a hechos cualitativos sin ejes.
_NUMERIC_METRIC_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(million|thousand|billion|people|inhabitants|residents|victims|skeletons|bodies|men|crew|passengers|"
    r"meters|metres|m\b|feet|ft\b|kilometers|kilometres|km\b|miles|fathoms|yards|"
    r"degrees|°c|°f|celsius|fahrenheit|inches|mm\b|cm\b|"
    r"tons|tonnes|kilograms|kg\b|pounds|lbs\b|knots|mph|kph|percent|%)\b",
    re.IGNORECASE,
)
_YEAR_FOUR_DIGIT_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9])\b")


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
    fact_sheet: FactSheet | None = None,
    script: ScriptDocument | None = None,
    explicit_environment: str | None = None,
) -> str:
    """Resuelve el escenario canónico (`environment`) del episodio o escena dando prioridad a `setting_type`."""
    effective_fs = fact_sheet or (blueprint.fact_sheet if blueprint is not None else None)
    for candidate in (
        explicit_environment,
        effective_fs.setting_type if effective_fs is not None else None,
        historical_card.setting_type if historical_card is not None else None,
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

    # En `sleep_history`, si existe `sleep_scene_bible.historical_setting`, priorizarlo sobre menciones secundarias.
    if blueprint is not None and blueprint.sleep_scene_bible is not None and not texts:
        setting_low = blueprint.sleep_scene_bible.historical_setting.lower()
        best_setting_env = "generic_archive"
        best_setting_score = 0
        for env_name, keywords in _ENVIRONMENT_KEYWORDS:
            score = sum(3 if " " in kw else 1 for kw in keywords if kw in setting_low)
            if score > best_setting_score:
                best_setting_score = score
                best_setting_env = env_name
        if best_setting_env != "generic_archive":
            return best_setting_env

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
        if blueprint.sleep_scene_bible is not None:
            chunks.extend(
                [
                    blueprint.sleep_scene_bible.historical_setting,
                    *blueprint.sleep_scene_bible.location_progression,
                    *blueprint.sleep_scene_bible.sensory_palette,
                ]
            )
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
        if blueprint.sleep_scene_bible is not None:
            chunks.extend(
                [
                    blueprint.sleep_scene_bible.historical_setting,
                    *blueprint.sleep_scene_bible.location_progression,
                    *blueprint.sleep_scene_bible.sensory_palette,
                ]
            )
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


def resolve_sleep_segment_theme(
    blueprint: ScriptBlueprint | None,
    *,
    segment_index: int,
    total_segments: int,
    fallback_theme: str,
) -> str:
    """Resuelve el tema visual de un segmento `sleep_history` usando `historical_setting` y `location_progression`."""
    if blueprint is None or blueprint.sleep_scene_bible is None:
        return fallback_theme
    bible = blueprint.sleep_scene_bible
    loc_list = bible.location_progression
    loc_idx = min(
        len(loc_list) - 1,
        int((segment_index / max(1, total_segments)) * len(loc_list)),
    )
    current_location = loc_list[loc_idx]

    loc_env = infer_environment(f"{bible.historical_setting} {current_location}")
    if loc_env != "generic_archive":
        return loc_env
    setting_env = infer_environment(bible.historical_setting)
    if setting_env != "generic_archive":
        return setting_env
    setting_theme = infer_visual_theme(f"{bible.historical_setting} {current_location}")
    if setting_theme != "generic_archive":
        return setting_theme
    return fallback_theme


_INTERNAL_BEAT_LABELS: frozenset[str] = frozenset(
    {
        "hook",
        "hook paradox",
        "opening hook",
        "mystery hook",
        "setting scene",
        "setting the scene",
        "cold open",
        "teaser",
        "intro",
        "introduction",
        "outro",
        "conclusion",
        "epilogue",
        "prologue",
        "setup",
        "set up",
        "inciting incident",
        "rising action",
        "falling action",
        "turning point",
        "midpoint",
        "climax",
        "resolution",
        "denouement",
        "payoff",
        "theories",
        "evidence review",
        "deep dive",
        "aftermath summary",
        "calm opening",
        "gentle descent",
        "sleep drift",
        "soft fade",
        "ambient close",
        "lullaby close",
        "drift to sleep",
        "sensory immersion",
        "daily ritual",
        "narrative arc",
        "story beat",
        "beat",
    }
)
_STRUCTURAL_ONLY_RE = re.compile(
    r"^(?:act|part|block|scene|section|beat|segment|chapter)\s*(?:\d+|[ivxlcdm]+)\b[\s:.\-–—]*$",
    re.IGNORECASE,
)
_STRUCTURAL_PREFIX_RE = re.compile(
    r"^(?:act|part|block|scene|section|beat|segment|chapter)\s*(?:\d+|[ivxlcdm]+)\s*[:.\-–—]+\s*",
    re.IGNORECASE,
)


def infer_theme_category(theme_or_env: str | None) -> ThemeCategory:
    """Clasifica un tema o `environment` en su categoría temática (`maritime`, `geological_climate`, `urban_historical`, `aerial`)."""
    if not theme_or_env or not theme_or_env.strip():
        return "urban_historical"
    raw = theme_or_env.strip().lower()
    if raw in _THEME_TO_CATEGORY:
        return _THEME_TO_CATEGORY[raw]
    norm = normalize_environment(raw)
    if norm and norm in _THEME_TO_CATEGORY:
        return _THEME_TO_CATEGORY[norm]
    return "urban_historical"


_TIMELINE_MONTH_NUM: dict[str, int] = {
    "january": 1, "jan": 1, "enero": 1,
    "february": 2, "feb": 2, "febrero": 2,
    "march": 3, "mar": 3, "marzo": 3,
    "april": 4, "apr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "june": 6, "jun": 6, "junio": 6,
    "july": 7, "jul": 7, "julio": 7,
    "august": 8, "aug": 8, "agosto": 8,
    "september": 9, "sep": 9, "sept": 9, "septiembre": 9,
    "october": 10, "oct": 10, "octubre": 10,
    "november": 11, "nov": 11, "noviembre": 11,
    "december": 12, "dec": 12, "diciembre": 12,
}
_YEAR_RANGE_RE = re.compile(r"\b(\d{3,4})\s*[-–—]\s*(\d{2,4})\b")
_BC_ERA_RE = re.compile(r"\b(\d{1,4})\s*(?:B\.?C\.?E?\.?|A\.?C\.?)(?!\w)", re.IGNORECASE)
_AD_SUFFIX_RE = re.compile(r"\b(\d{1,4})\s*(?:A\.?\s*D\.?|C\.?\s*E\.?)(?!\w)", re.IGNORECASE)
_AD_PREFIX_RE = re.compile(r"(?<!\w)(?:A\.?\s*D\.?|C\.?\s*E\.?)\s*(\d{1,4})\b", re.IGNORECASE)
_BC_NORMALIZE_RE = re.compile(r"\b(\d{1,4})\s*(?:B\.?\s*C\.?\s*E?\.?|A\.?\s*C\.?)(?!\w)", re.IGNORECASE)


def normalize_timeline_date_label(raw_date: str, *, language: str = "en") -> str:
    """Normaliza etiquetas de fecha de línea de tiempo (`'1431 AD'` -> `'1431'`, `'A.D. 1431'` -> `'1431'`)."""
    cleaned = sanitize_archival_date(raw_date, language=language) or " ".join((raw_date or "").strip().split())
    if not cleaned:
        return ""
    cleaned = _AD_SUFFIX_RE.sub(r"\1", cleaned)
    cleaned = _AD_PREFIX_RE.sub(r"\1", cleaned)
    bc_lbl = t("era.bc", language).upper()
    cleaned = _BC_NORMALIZE_RE.sub(rf"\1 {bc_lbl}", cleaned)
    return " ".join(cleaned.split()).strip()


def _parse_timeline_date_span(raw_date: str) -> tuple[int, int, int, int | None]:
    """Parsea `(start_year, start_month, start_day, end_year)` para ordenar y deduplicar hitos."""
    text = (raw_date or "").strip()
    if not text:
        return (999999, 0, 0, None)

    m_bc = _BC_ERA_RE.search(text)
    if m_bc:
        return (-int(m_bc.group(1)), 0, 0, None)

    m_range = _YEAR_RANGE_RE.search(text)
    if m_range:
        start_y = int(m_range.group(1))
        end_raw = m_range.group(2)
        if len(end_raw) == 2 and len(m_range.group(1)) == 4:
            end_y = int(m_range.group(1)[:2] + end_raw)
        else:
            end_y = int(end_raw)
        if end_y < start_y:
            start_y, end_y = end_y, start_y
        return (start_y, 0, 0, end_y)

    # ISO YYYY-MM-DD
    m_iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m_iso:
        return (int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)), None)

    years = [int(y) for y in _YEAR_FOUR_DIGIT_RE.findall(text)]
    if not years:
        return (999999, 0, 0, None)
    start_y = years[0]

    month = 0
    day = 0
    low = text.casefold()
    for m_name, m_num in _TIMELINE_MONTH_NUM.items():
        if re.search(rf"\b{re.escape(m_name)}\b", low):
            month = m_num
            break
    if month > 0:
        m_day = re.search(r"\b([1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b", low)
        if m_day:
            cand_day = int(m_day.group(1))
            if 1 <= cand_day <= 31:
                day = cand_day
    return (start_y, month, day, None)


_GARBAGE_PREFIX_RE = re.compile(
    r"^(?:story|section|paragraph|beat|scene|narration|summary|text|transcript|excerpt|draft|note)\s*[:\-]?\s+"
    r"(?:the|a|an|in|on|at|by|during|after|before|this|that|these|those|two|three|one|initial|early)\b",
    re.IGNORECASE,
)

_COMMON_FINITE_VERBS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "has", "have", "had",
        "did", "does", "do", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "found", "left", "led", "sent", "received", "reported", "published", "sailed", "vanished",
        "discovered", "recorded", "claimed", "noted", "wrote", "heard", "saw", "seen", "made", "took",
        "gave", "went", "came", "became", "began", "begun", "kept", "held", "built", "lost", "died",
        "sank", "burned", "exploded", "drifted", "floated", "arrived", "departed", "returned", "reached",
        "showed", "proved", "revealed", "confirmed", "denied", "cited", "described", "documented",
        "investigated", "inspected", "examined", "recovered", "abandoned", "survived", "collapsed",
        "failed", "struck", "hit", "fell", "rose", "stood", "lay", "sat", "ran", "met", "told", "said",
        "spoke", "read", "cut", "put", "set", "sent", "paid", "brought", "bought", "caught", "fought",
        "thought", "sought", "taught", "knew", "grew", "threw", "drew", "flew", "blew", "broke",
        "spoke", "chose", "drove", "rode", "wrote", "wore", "tore", "bore", "swore", "forgave",
        "emerged", "appeared", "occurred", "happened", "started", "ended", "continued", "remained",
        "dated", "tracked", "traced", "mapped", "logged", "intercepted", "transmitted", "broadcast",
        "decoded", "carved", "inscribed", "funded", "landed", "reduced", "packed", "included",
        "fue", "era", "fueron", "eran", "es", "son", "está", "están", "estaba", "estaban",
        "hay", "había", "habían", "tuvo", "tuvieron", "tiene", "tienen", "tenía", "tenían",
        "halló", "hallaron", "dejó", "dejaron", "envió", "recibió", "reportó", "publicó",
        "desapareció", "descubrió", "registró", "afirmó", "escribió", "llegó", "zarpó",
        "regresó", "confirmó", "reveló", "mostró", "ocurrió", "comenzó", "inició", "abrió",
        "ordenó", "examinó", "analizó", "comparó", "arrojó", "produjo", "apareció",
        "permaneció", "quedó", "ocultaba", "llevaba", "mostraba", "indicaba", "incluía",
        "encontró", "encontraron", "ubicó", "ubicaron", "localizó", "localizaron",
        "eliminaron", "cortaron", "compararon", "arrojaron", "examinaron", "analizaron",
        "concluyeron", "determinaron", "investigaron", "embalsamó", "preservó", "resultó",
        "resultaron", "muestra", "revela", "indica", "sugiere", "confirma", "describe",
        "señala", "apunta", "mantiene", "sigue", "siguen", "alcanzó", "alcanzaron",
    }
)

_REGULAR_VERB_SUFFIX_RE = re.compile(r"^[a-z]{3,}(?:ed|ized|ised|ated|ified|ied)$")
_SPANISH_FINITE_VERB_SUFFIX_RE = re.compile(
    r"^[a-záéíóúüñ]{3,}(?:aron|ieron|aban|ían|ió|aba|ía|ó)$"
)
_PRESENT_3RD_VERB_RE = re.compile(
    r"^(?:leads?|sails?|arrives?|returns?|finds?|shows?|reveals?|confirms?|reports?|claims?|"
    r"emerges?|begins?|ends?|remains?|contains?|includes?|describes?|records?|documents?|marks?|"
    r"tracks?|traces?|suggests?|indicates?|points?|links?|connects?|mentions?|cites?|states?|"
    r"recalls?|details?|notes?|warns?|signals?|sends?|receives?|carries?|holds?|stands?|lies?)$"
)


def _has_finite_verb_or_predicate(text: str) -> bool:
    """Heurística determinista para detectar si una frase contiene al menos un verbo finito (bloquea fragmentos nominales)."""
    tokens = re.findall(r"[A-Za-zÀ-ÿ']+", (text or "").casefold())
    if not tokens:
        return False
    for idx, tok in enumerate(tokens):
        base = tok.strip("'")
        if not base:
            continue
        if base in _COMMON_FINITE_VERBS:
            return True
        if _PRESENT_3RD_VERB_RE.match(base):
            return True
        if _SPANISH_FINITE_VERB_SUFFIX_RE.match(base):
            if idx > 0 or len(tokens) >= 5:
                return True
        if _REGULAR_VERB_SUFFIX_RE.match(base):
            # Evitar confundir adjetivos aislados al inicio sin sujeto ni otro verbo
            if idx > 0 or len(tokens) >= 6:
                return True
    return False


def _strip_garbage_prefix(text: str) -> str:
    """Elimina prefijos basura tipo `'Story The 1940 version...'` solo si el resto es una oración limpia."""
    cleaned = " ".join((text or "").strip().split())
    if _GARBAGE_PREFIX_RE.match(cleaned):
        stripped = re.sub(
            r"^(?:story|section|paragraph|beat|scene|narration|summary|text|transcript|excerpt|draft|note)\s*[:\-]?\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if stripped:
            return stripped[0].upper() + stripped[1:]
    return cleaned


_TIMELINE_PLURAL_NOUNS = (
    "cities|kingdoms|empires|palaces|raiders|invaders|ships|vessels|earthquakes|"
    "fortresses|tablets|records|reports|letters|settlers|sailors|soldiers|tribes|"
    "peoples|routes|ruins|flames|storms|waves|years|decades|centuries|attacks|battles"
)
_TIMELINE_A_BEFORE_PLURAL_RE = re.compile(
    rf"\b(?:a|an)\s+(?=(?:{_TIMELINE_PLURAL_NOUNS})\b)",
    re.IGNORECASE,
)
_TIMELINE_A_BEFORE_VOWEL_RE = re.compile(
    r"\b(a)\s+(?=(?:earthquake|empire|invasion|attack|inscription|expedition|ancient|archival|unknown|unexplained|abandoned|island|uprising|alliance|aegean|anatolian|assyrian|egyptian|archive|artifact)\b)",
    re.IGNORECASE,
)
_TIMELINE_AN_BEFORE_CONSONANT_RE = re.compile(
    r"\b(an)\s+(?=(?:bronze|iron|city|kingdom|palace|raider|ship|vessel|fortress|tablet|record|report|letter|storm|wave|war|battle|trade|collapse|crisis|drought|famine|siege)\b)",
    re.IGNORECASE,
)
_TIMELINE_PLURAL_WAS_RE = re.compile(
    rf"\b({_TIMELINE_PLURAL_NOUNS})\s+was\b",
    re.IGNORECASE,
)
_TIMELINE_PLURAL_IS_RE = re.compile(
    rf"\b({_TIMELINE_PLURAL_NOUNS})\s+is\b",
    re.IGNORECASE,
)
_TIMELINE_PLURAL_HAS_RE = re.compile(
    rf"\b({_TIMELINE_PLURAL_NOUNS})\s+has\b",
    re.IGNORECASE,
)
_TIMELINE_DOUBLED_WORD_RE = re.compile(
    r"\b(the|in|of|and|a|an|to|for|with|on|at|from|by|el|la|los|las|de|del|en|y)\s+\1\b",
    re.IGNORECASE,
)
_TIMELINE_SINGULAR_MAP = {
    "years": "year",
    "centuries": "century",
    "decades": "decade",
    "cities": "city",
    "ships": "ship",
    "palaces": "palace",
    "kingdoms": "kingdom",
    "empires": "empire",
    "earthquakes": "earthquake",
}
_TIMELINE_ONE_PLURAL_RE = re.compile(
    r"\b1\s+(years|centuries|decades|cities|ships|palaces|kingdoms|empires|earthquakes)\b",
    re.IGNORECASE,
)


def clean_timeline_caption_style(caption: str) -> str:
    """Limpieza rápida de estilo y plurales obvios en etiquetas cortas de la línea de tiempo."""
    cleaned = " ".join((caption or "").strip().split())
    if not cleaned:
        return ""
    cleaned = _TIMELINE_DOUBLED_WORD_RE.sub(r"\1", cleaned)
    cleaned = _TIMELINE_A_BEFORE_PLURAL_RE.sub("", cleaned)
    cleaned = _TIMELINE_A_BEFORE_VOWEL_RE.sub(
        lambda m: "An " if m.group(1)[0].isupper() else "an ",
        cleaned,
    )
    cleaned = _TIMELINE_AN_BEFORE_CONSONANT_RE.sub(
        lambda m: "A " if m.group(1)[0].isupper() else "a ",
        cleaned,
    )
    cleaned = _TIMELINE_PLURAL_WAS_RE.sub(r"\1 were", cleaned)
    cleaned = _TIMELINE_PLURAL_IS_RE.sub(r"\1 are", cleaned)
    cleaned = _TIMELINE_PLURAL_HAS_RE.sub(r"\1 have", cleaned)
    cleaned = _TIMELINE_ONE_PLURAL_RE.sub(
        lambda m: f"1 {_TIMELINE_SINGULAR_MAP.get(m.group(1).lower(), m.group(1))}",
        cleaned,
    )
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip().rstrip(",;:—–-")
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _compact_timeline_caption(event_raw: str, *, max_words: int = 12) -> str:
    """Mantiene la leyenda de timeline en 1 oración completa y concisa (<= `max_words`), sin truncamiento bruto."""
    display = sanitize_display_text(event_raw or "", drop_heading_lines=False)
    cleaned = _strip_garbage_prefix(" ".join(display.strip().split()))
    if not cleaned:
        return ""
    # Si hay múltiples oraciones, priorizar la primera oración completa
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    primary_sent = sentences[0] if sentences else cleaned
    # Compactar paréntesis accesorios si excede el límite
    if len(primary_sent.split()) > max_words:
        no_parens = re.sub(r"\s*\([^)]*\)", "", primary_sent).strip()
        no_parens = re.sub(r"\s{2,}", " ", no_parens)
        if no_parens:
            primary_sent = no_parens
    words = primary_sent.split()
    if len(words) <= max_words:
        if not _ends_with_dangling_word(primary_sent):
            return clean_timeline_caption_style(primary_sent)
        return ""
    # Intentar una cláusula independiente natural completa dentro del límite (NUNCA cortar a mitad de frase)
    clauses = [
        c.strip().rstrip(",;:-")
        for c in re.split(
            r"[;—–]|,\s+(?:while|although|though|before|after|where|which|leaving|that|and|but)\b"
            r"|\s+(?:despite|although|though|while|because|in\s+order\s+to|to\s+establish|to\s+create|to\s+form|to\s+build)\b",
            primary_sent,
            flags=re.IGNORECASE,
        )
        if c.strip()
    ]
    for clause in clauses:
        cw = clause.split()
        if 4 <= len(cw) <= max_words and not _ends_with_dangling_word(clause) and _has_finite_verb_or_predicate(clause):
            rebuilt = clause.rstrip(".") + ("." if primary_sent.endswith(".") else "")
            return clean_timeline_caption_style(rebuilt)
    # Prohibido hacer slicing bruto `words[:max_words]`: si no se puede compactar en oración completa, rechazar.
    return ""


def _timeline_caption_tokens(caption: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "from", "into", "onto", "that", "this", "was", "were", "are",
        "had", "has", "have", "its", "his", "her", "their", "colony", "roanoke", "island", "settlers",
    }
    return {
        tok.casefold()
        for tok in re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", caption or "")
        if tok.casefold() not in stop
    }


def _timeline_captions_duplicate(cap_a: str, cap_b: str) -> bool:
    norm_a = re.sub(r"[^a-z0-9]+", " ", (cap_a or "").casefold()).strip()
    norm_b = re.sub(r"[^a-z0-9]+", " ", (cap_b or "").casefold()).strip()
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b or norm_a in norm_b or norm_b in norm_a:
        return True
    toks_a = _timeline_caption_tokens(cap_a)
    toks_b = _timeline_caption_tokens(cap_b)
    if len(toks_a) >= 2 and len(toks_b) >= 2:
        overlap = len(toks_a & toks_b) / min(len(toks_a), len(toks_b))
        if overlap >= 0.65:
            return True
    return False


def validate_timeline_entries(
    entries: Sequence[tuple[str, str]],
    *,
    story_bible: StoryBible | None = None,
) -> tuple[bool, list[str]]:
    """Valida una línea temporal: orden cronológico estricto, cero descripciones duplicadas/contradictorias y fechas en `story_bible`."""
    reasons: list[str] = []
    if not entries:
        return False, ["timeline has no entries"]

    bible_allowed_dates: set[str] = set()
    bible_allowed_years: set[int] = set()
    if story_bible is not None and story_bible.verified_timeline:
        for item in story_bible.verified_timeline:
            norm_dt = normalize_timeline_date_label(item.date)
            if norm_dt:
                bible_allowed_dates.add(re.sub(r"[^a-z0-9]+", " ", norm_dt.casefold()).strip())
                sy, _sm, _sd, _ey = _parse_timeline_date_span(norm_dt)
                if sy != 999999:
                    bible_allowed_years.add(sy)

    prev_key: tuple[int, int, int] | None = None
    prev_label: str = ""
    seen_date_to_event: dict[str, str] = {}
    seen_ymd_to_event: dict[tuple[int, int, int], str] = {}
    seen_events: list[tuple[str, str]] = []

    for idx, (raw_dt, raw_ev) in enumerate(entries, start=1):
        md_dt = detect_markdown_syntax(raw_dt or "")
        md_ev = detect_markdown_syntax(raw_ev or "")
        if md_dt or md_ev:
            samples = ", ".join((md_dt + md_ev)[:4])
            reasons.append(f"entry {idx} contains forbidden Markdown syntax ({samples})")
        norm_dt = normalize_timeline_date_label(raw_dt)
        ev = " ".join((raw_ev or "").strip().split())
        if not norm_dt or not ev:
            reasons.append(f"entry {idx} has empty date or event description")
            continue
        if _GARBAGE_PREFIX_RE.match(ev):
            reasons.append(f"entry {idx} has garbage prefix in timeline caption: {ev!r}")
        if _ends_with_dangling_word(ev) or "..." in ev or "…" in ev:
            reasons.append(f"entry {idx} has truncated or incomplete timeline caption: {ev!r}")

        sy, sm, sd, _ey = _parse_timeline_date_span(norm_dt)
        curr_key = (sy, sm, sd)
        dt_norm_key = re.sub(r"[^a-z0-9]+", " ", norm_dt.casefold()).strip()

        # 1) Fechas deben coincidir con `story_bible` si existe
        if bible_allowed_dates and dt_norm_key not in bible_allowed_dates:
            reasons.append(
                f"timeline date '{raw_dt}' (normalized '{norm_dt}') does not match any date in story_bible.verified_timeline"
            )

        # 2) Orden cronológico estricto ascendente (sin saltos atrás ni fechas duplicadas)
        if prev_key is not None and sy != 999999 and prev_key[0] != 999999:
            if curr_key < prev_key:
                reasons.append(
                    f"chronological order violation: '{raw_dt}' appears after later date '{prev_label}'"
                )
            elif curr_key == prev_key:
                reasons.append(
                    f"duplicate/contradictory timeline date '{raw_dt}' (conflicts with '{prev_label}')"
                )

        # 3) Misma fecha con descripciones contradictorias o duplicadas
        if dt_norm_key in seen_date_to_event:
            reasons.append(
                f"duplicate/contradictory description on date '{raw_dt}': '{ev}' vs '{seen_date_to_event[dt_norm_key]}'"
            )
        elif sy != 999999 and curr_key in seen_ymd_to_event:
            reasons.append(
                f"duplicate/contradictory description on date '{raw_dt}': '{ev}' vs '{seen_ymd_to_event[curr_key]}'"
            )
        else:
            seen_date_to_event[dt_norm_key] = ev
            if sy != 999999:
                seen_ymd_to_event[curr_key] = ev

        # 4) Descripciones duplicadas en fechas distintas
        for prev_dt, prev_ev in seen_events:
            if _timeline_captions_duplicate(ev, prev_ev):
                reasons.append(
                    f"duplicate/near-duplicate timeline description across dates '{prev_dt}' and '{raw_dt}': '{ev}'"
                )
                break
        seen_events.append((raw_dt, ev))

        # 5) Contradicción interna de año dentro de la propia leyenda vs la fecha del nodo
        if sy != 999999 and sy > 0:
            ev_years = [int(y) for y in _YEAR_FOUR_DIGIT_RE.findall(ev)]
            if ev_years and sy not in ev_years:
                reasons.append(
                    f"contradictory year in timeline caption for '{raw_dt}': caption cites {ev_years[0]}"
                )

        if sy != 999999:
            prev_key = curr_key
            prev_label = raw_dt

    return (len(reasons) == 0), reasons


def extract_distinct_timeline_entries(
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    story_bible: StoryBible | None = None,
    *,
    language: str = "en",
) -> list[tuple[str, str]]:
    """Extrae entradas de línea temporal ordenadas cronológicamente y sin fechas/descripciones duplicadas o contradictorias."""
    raw_entries: list[tuple[str, str]] = []
    seen_dates: set[str] = set()
    seen_year_only_keys: set[tuple[int, int, int, int | None]] = set()
    seen_event_keys: set[str] = set()
    seen_captions: list[str] = []

    def _add(date_raw: str, event_raw: str) -> None:
        dt = normalize_timeline_date_label(date_raw, language=language)
        ev = _compact_timeline_caption(event_raw, max_words=12)
        if not dt or not ev:
            return
        norm_key = re.sub(r"[^a-z0-9]+", " ", dt.lower()).strip()
        ev_key = re.sub(r"[^a-z0-9]+", " ", ev.lower()).strip()
        if not norm_key or norm_key in seen_dates or (ev_key and ev_key in seen_event_keys):
            return
        sy, sm, sd, ey = _parse_timeline_date_span(dt)
        # Rechazar contradicción interna obvia de año dentro de la descripción
        if sy != 999999 and sy > 0 and ey is None:
            ev_years = [int(y) for y in _YEAR_FOUR_DIGIT_RE.findall(ev)]
            if ev_years and sy not in ev_years:
                return
        span_key = (sy, sm, sd, ey)
        if sy != 999999 and span_key in seen_year_only_keys:
            return
        if any(_timeline_captions_duplicate(ev, prev_ev) for prev_ev in seen_captions):
            return
        seen_dates.add(norm_key)
        if ev_key:
            seen_event_keys.add(ev_key)
        seen_captions.append(ev)
        if sy != 999999:
            seen_year_only_keys.add(span_key)
        raw_entries.append((dt, ev))

    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    if effective_bible is not None and effective_bible.verified_timeline:
        for item in effective_bible.verified_timeline:
            _add(item.date, item.event)
    if not raw_entries:
        if blueprint is not None and blueprint.fact_sheet.verified_timeline:
            for kd in blueprint.fact_sheet.verified_timeline:
                _add(kd.date, kd.event)
        if blueprint is not None and blueprint.fact_sheet.key_dates:
            for kd in blueprint.fact_sheet.key_dates:
                _add(kd.date, kd.event)
        if historical_card is not None and historical_card.verified_timeline:
            for kd in historical_card.verified_timeline:
                _add(kd.date, kd.event)
        if historical_card is not None and historical_card.key_dates:
            for kd in historical_card.key_dates:
                _add(kd.date, kd.event)

    if not raw_entries:
        return []

    parsed: list[tuple[int, int, int, int | None, str, str]] = []
    for dt, ev in raw_entries:
        sy, sm, sd, ey = _parse_timeline_date_span(dt)
        parsed.append((sy, sm, sd, ey, dt, ev))

    # Deduplicar rangos amplios redundantes (ej. 1584-1587 / 1587-1590) cuando existen hitos específicos dentro de ese rango
    specific_years = {sy for sy, _sm, _sd, ey, _dt, _ev in parsed if ey is None and sy != 999999}
    filtered: list[tuple[int, int, int, int | None, str, str]] = []
    for item in parsed:
        sy, sm, sd, ey, dt, ev = item
        if ey is not None and any(sy <= y <= ey for y in specific_years):
            continue
        filtered.append(item)

    if not filtered:
        filtered = parsed

    # Ordenar estrictamente en orden cronológico ascendente por año/mes/día de inicio
    filtered.sort(key=lambda t: (t[0], t[1], t[2], 1 if t[3] is not None else 0))

    # Eliminar rangos solapados residuales y nodos duplicados del mismo año sin mes/día distinto
    final_entries: list[tuple[str, str]] = []
    seen_ranges: list[tuple[int, int]] = []
    seen_exact_years: set[tuple[int, int, int]] = set()
    for sy, sm, sd, ey, dt, ev in filtered:
        if ey is not None:
            if any(prev_s <= sy <= prev_e or prev_s <= ey <= prev_e for prev_s, prev_e in seen_ranges):
                continue
            seen_ranges.append((sy, ey))
        elif sy != 999999:
            ymd = (sy, sm, sd)
            if ymd in seen_exact_years:
                continue
            # Si ya existe un hito más específico (con mes/día) o un hito genérico para el mismo año sin mes/día distinto
            if sm == 0 and sd == 0 and any(py == sy for py, _pm, _pd in seen_exact_years):
                continue
            seen_exact_years.add(ymd)
        final_entries.append((dt, ev))

    return final_entries


def resolve_active_timeline_index(
    entries: list[tuple[str, str]],
    *,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    story_bible: StoryBible | None = None,
    segment_index: int = 0,
    total_segments: int = 1,
    min_index: int = 0,
) -> int:
    """Resuelve el índice de nodo activo del timeline acorde a la escena actual y avanzando obligatoriamente."""
    if not entries:
        return 0
    n = len(entries)
    clamped_min = max(0, min(min_index, n - 1))

    # 1) Si `story_bible.scene_outline` tiene un ítem que coincide con `chapter_title` y `primary_milestone_date`
    if story_bible is not None and story_bible.scene_outline and chapter_title:
        ch_low = chapter_title.strip().casefold()
        for item in story_bible.scene_outline:
            if item.scene_title.strip().casefold() == ch_low and item.primary_milestone_date:
                target_dt = sanitize_archival_date(item.primary_milestone_date).casefold()
                for idx, (dt, _) in enumerate(entries):
                    if dt.casefold() == target_dt and idx >= clamped_min:
                        return idx

    # 2) Si la escena menciona explícitamente una fecha presente en `entries`
    if scene_text and scene_text.strip():
        m_date = _DATE_MONTH_RE.search(scene_text)
        if m_date:
            cand_norm = sanitize_archival_date(m_date.group(1)).casefold()
            cand_years = set(_YEAR_FOUR_DIGIT_RE.findall(m_date.group(1)))
            for idx, (dt, _) in enumerate(entries):
                if idx < clamped_min:
                    continue
                if cand_norm and cand_norm == dt.casefold():
                    return idx
                if cand_years and (cand_years & set(_YEAR_FOUR_DIGIT_RE.findall(dt))):
                    return idx

        # 3) Mejor solapamiento léxico con el texto de la escena actual
        scene_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", scene_text)}
        best_idx: int | None = None
        best_score = 0
        for idx in range(clamped_min, n):
            dt, ev = entries[idx]
            ev_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", f"{dt} {ev}")}
            score = len(scene_words & ev_words)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is not None and best_score >= 2:
            return best_idx

    # 4) Progresión cronológica proporcional al avance del video, respetando `clamped_min`
    if total_segments > 1:
        progressed = min(n - 1, int((segment_index / float(total_segments)) * n))
        return max(clamped_min, progressed)
    return max(clamped_min, segment_index % n)


_GENERIC_PLACE_DESCRIPTOR_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "island",
        "colony",
        "settlement",
        "fort",
        "city",
        "town",
        "village",
        "harbor",
        "harbour",
        "bay",
        "port",
        "site",
        "ruins",
        "mystery",
        "expedition",
        "lost",
    }
)


def _normalize_place_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (label or "").casefold()).strip()


def _primary_place_segment(label: str) -> str:
    head = re.split(r"[,;/·\-–—]+", label or "", maxsplit=1)[0]
    return _normalize_place_key(head)


def _core_place_toponym(label: str) -> str:
    """Devuelve el núcleo del topónimo sin artículos ni sufijos genéricos (ej. 'The Roanoke Colony' -> 'roanoke')."""
    primary = _primary_place_segment(label)
    tokens = [tok for tok in primary.split() if tok not in _GENERIC_PLACE_DESCRIPTOR_WORDS]
    return " ".join(tokens)


_GEO_CONTAINMENT_PARENTS: dict[str, frozenset[str]] = {
    "roanoke": frozenset({"north carolina", "united states", "usa", "us", "north america"}),
    "roanoke island": frozenset({"north carolina", "united states", "usa", "us", "north america"}),
    "roanoke colony": frozenset({"roanoke island", "north carolina", "united states", "usa", "north america"}),
    "croatoan": frozenset({"north carolina", "united states", "usa", "us", "north america"}),
    "croatoan island": frozenset({"north carolina", "united states", "usa", "us", "north america"}),
    "hatteras island": frozenset({"north carolina", "united states", "usa", "us", "north america"}),
    "jamestown": frozenset({"virginia", "united states", "usa", "us", "north america"}),
    "north carolina": frozenset({"united states", "usa", "us", "north america"}),
    "virginia": frozenset({"united states", "usa", "us", "north america"}),
    "california": frozenset({"united states", "usa", "us", "north america"}),
    "mount wilson": frozenset({"california", "united states", "usa", "us", "north america"}),
    "plymouth": frozenset({"england", "united kingdom", "uk", "britain", "great britain"}),
    "london": frozenset({"england", "united kingdom", "uk", "britain", "great britain"}),
    "england": frozenset({"united kingdom", "uk", "britain", "great britain", "europe"}),
    "nuremberg": frozenset({"bavaria", "germany", "europe"}),
    "ansbach": frozenset({"bavaria", "germany", "europe"}),
    "bavaria": frozenset({"germany", "europe"}),
    "antikythera": frozenset({"greece", "mediterranean", "europe"}),
    "athens": frozenset({"greece", "europe"}),
    "angkor": frozenset({"cambodia", "khmer empire", "southeast asia"}),
    "angkor wat": frozenset({"angkor", "cambodia", "khmer empire", "southeast asia"}),
    "niteroi": frozenset({"rio de janeiro", "brazil", "brasil", "south america"}),
    "morro do vintem": frozenset({"niteroi", "rio de janeiro", "brazil", "brasil", "south america"}),
    "rio de janeiro": frozenset({"brazil", "brasil", "south america"}),
    "alexandria": frozenset({"egypt", "ptolemaic egypt", "africa"}),
    "florence": frozenset({"tuscany", "italy", "europe"}),
    "paris": frozenset({"france", "europe"}),
    "oak island": frozenset({"nova scotia", "canada", "north america"}),
    "nova scotia": frozenset({"canada", "north america"}),
}


def _are_geographically_nested(
    place_a: str,
    place_b: str,
    *,
    extra_parent_map: dict[str, set[str]] | None = None,
) -> bool:
    """Devuelve True si `place_a` está geográficamente contenido dentro de `place_b` o viceversa."""
    ka = _normalize_place_key(place_a)
    kb = _normalize_place_key(place_b)
    ca = _core_place_toponym(place_a)
    cb = _core_place_toponym(place_b)
    if not ka or not kb:
        return False

    def _parents_of(key: str, core: str) -> set[str]:
        res: set[str] = set()
        for k in (key, core):
            if k in _GEO_CONTAINMENT_PARENTS:
                res.update(_GEO_CONTAINMENT_PARENTS[k])
            if extra_parent_map and k in extra_parent_map:
                res.update(extra_parent_map[k])
        return res

    parents_a = _parents_of(ka, ca)
    parents_b = _parents_of(kb, cb)
    if kb in parents_a or (cb and cb in parents_a):
        return True
    if ka in parents_b or (ca and ca in parents_b):
        return True
    return False


def _places_collide(
    place_a: str,
    place_b: str,
    *,
    extra_parent_map: dict[str, set[str]] | None = None,
) -> bool:
    """Devuelve True si dos waypoints refieren al mismo lugar (exacto, contenido, mismo núcleo o anidamiento geográfico)."""
    ka = _normalize_place_key(place_a)
    kb = _normalize_place_key(place_b)
    if not ka or not kb:
        return True
    if ka == kb or ka in kb or kb in ka:
        return True
    pa = _primary_place_segment(place_a)
    pb = _primary_place_segment(place_b)
    if pa and pb and (pa == pb or pa in kb or pb in ka):
        return True
    ca = _core_place_toponym(place_a)
    cb = _core_place_toponym(place_b)
    # Rechazar etiquetas genéricas sin topónimo propio (ej. "THE LOST COLONY", "THE SETTLEMENT")
    if not ca or not cb:
        return True
    if ca == cb:
        return True
    if _are_geographically_nested(place_a, place_b, extra_parent_map=extra_parent_map):
        return True
    return False


GeoEntityType = Literal[
    "country",
    "city",
    "strait",
    "sea",
    "ocean",
    "port",
    "island",
    "region",
    "bay",
    "river",
    "mountain",
    "lake",
    "cape",
    "channel",
    "peninsula",
    "harbor",
    "coast",
]

VALID_GEO_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "country",
        "city",
        "strait",
        "sea",
        "ocean",
        "port",
        "island",
        "region",
        "bay",
        "river",
        "mountain",
        "lake",
        "cape",
        "channel",
        "peninsula",
        "harbor",
        "coast",
    }
)


@dataclass(slots=True)
class MapRouteNode:
    """Nodo geográfico verificado con tipo geográfico válido y coordenadas `(lat, lon)`."""

    name: str
    geo_type: GeoEntityType
    lat: float
    lon: float


# Diccionario determinístico de ubicaciones geográficas verificables (países, ciudades, estrechos, mares, puertos, islas, regiones)
VERIFIED_GEOGRAPHIC_LOCATIONS: dict[str, tuple[GeoEntityType, float, float]] = {
    # Estrechos, mares, océanos y bahías
    "strait of malacca": ("strait", 2.5, 101.2),
    "malacca strait": ("strait", 2.5, 101.2),
    "sunda strait": ("strait", -6.0, 105.8),
    "bering strait": ("strait", 65.7, -168.4),
    "strait of gibraltar": ("strait", 35.97, -5.5),
    "strait of magellan": ("strait", -53.5, -70.8),
    "franklin strait": ("strait", 71.5, -96.5),
    "english channel": ("channel", 50.2, -0.5),
    "indian ocean": ("ocean", -10.0, 80.0),
    "pacific ocean": ("ocean", 0.0, -160.0),
    "atlantic ocean": ("ocean", 15.0, -35.0),
    "arctic ocean": ("ocean", 80.0, 0.0),
    "southern ocean": ("ocean", -65.0, 0.0),
    "south china sea": ("sea", 12.0, 113.0),
    "java sea": ("sea", -5.0, 110.0),
    "andaman sea": ("sea", 10.0, 95.0),
    "sulu sea": ("sea", 8.0, 120.0),
    "celebes sea": ("sea", 3.0, 122.0),
    "banda sea": ("sea", -6.0, 128.0),
    "timor sea": ("sea", -11.0, 127.0),
    "mediterranean": ("sea", 35.0, 18.0),
    "mediterranean sea": ("sea", 35.0, 18.0),
    "aegean sea": ("sea", 38.0, 25.0),
    "north sea": ("sea", 56.0, 3.0),
    "baltic sea": ("sea", 58.0, 20.0),
    "caribbean sea": ("sea", 15.0, -75.0),
    "red sea": ("sea", 20.0, 38.0),
    "black sea": ("sea", 43.0, 34.0),
    "arabian sea": ("sea", 15.0, 65.0),
    "bering sea": ("sea", 58.0, -178.0),
    "bay of bengal": ("bay", 15.0, 88.0),
    "chesapeake bay": ("bay", 37.5, -76.1),
    "whitefish bay": ("bay", 46.7, -84.9),
    "hudson bay": ("bay", 60.0, -85.0),
    "gulf of mexico": ("bay", 25.0, -90.0),
    "gulf of aden": ("bay", 12.5, 48.0),
    "persian gulf": ("bay", 26.5, 52.0),
    "lake superior": ("lake", 47.7, -87.5),
    "lake michigan": ("lake", 43.8, -87.0),
    "lake huron": ("lake", 44.8, -82.4),
    "great lakes": ("lake", 45.8, -84.8),
    # Sudeste Asiático / Caso Ourang Medan / Pacífico
    "sumatra": ("island", -0.59, 101.34),
    "java": ("island", -7.61, 110.71),
    "borneo": ("island", 1.0, 114.0),
    "indonesia": ("country", -2.5, 118.0),
    "dutch east indies": ("region", -2.5, 118.0),
    "malaysia": ("country", 4.21, 101.97),
    "malaya": ("region", 4.21, 101.97),
    "singapore": ("port", 1.35, 103.82),
    "penang": ("port", 5.41, 100.33),
    "medan": ("city", 3.59, 98.67),
    "batavia": ("port", -6.2, 106.81),
    "jakarta": ("city", -6.2, 106.81),
    "semarang": ("port", -6.97, 110.42),
    "surabaya": ("port", -7.25, 112.75),
    "manila": ("port", 14.6, 120.98),
    "philippines": ("country", 12.88, 121.77),
    "marshall islands": ("island", 7.13, 171.18),
    "howland island": ("island", 0.81, -176.62),
    "lae": ("port", -6.73, 147.0),
    "guam": ("island", 13.44, 144.79),
    "ceylon": ("island", 7.87, 80.77),
    "sri lanka": ("country", 7.87, 80.77),
    "angkor": ("region", 13.41, 103.87),
    "angkor wat": ("region", 13.41, 103.87),
    "cambodia": ("country", 12.56, 104.99),
    "khmer empire": ("region", 13.41, 103.87),
    "southeast asia": ("region", 10.0, 105.0),
    # Europa
    "trieste": ("port", 45.65, 13.78),
    "italy": ("country", 41.87, 12.57),
    "rome": ("city", 41.9, 12.5),
    "florence": ("city", 43.77, 11.25),
    "tuscany": ("region", 43.77, 11.25),
    "venice": ("port", 45.44, 12.32),
    "genoa": ("port", 44.41, 8.93),
    "sicily": ("island", 37.6, 14.0),
    "sardinia": ("island", 40.12, 9.01),
    "netherlands": ("country", 52.13, 5.29),
    "holland": ("region", 52.13, 5.29),
    "amsterdam": ("port", 52.37, 4.9),
    "rotterdam": ("port", 51.92, 4.48),
    "england": ("country", 52.35, -1.17),
    "united kingdom": ("country", 55.38, -3.44),
    "britain": ("country", 55.38, -3.44),
    "great britain": ("island", 55.38, -3.44),
    "london": ("city", 51.51, -0.13),
    "plymouth": ("port", 50.37, -4.14),
    "liverpool": ("port", 53.41, -2.99),
    "southampton": ("port", 50.91, -1.4),
    "portsmouth": ("port", 50.82, -1.09),
    "ireland": ("island", 53.41, -8.24),
    "scotland": ("region", 56.49, -4.2),
    "germany": ("country", 51.16, 10.45),
    "bavaria": ("region", 48.79, 11.5),
    "nuremberg": ("city", 49.45, 11.08),
    "ansbach": ("city", 49.3, 10.57),
    "hamburg": ("port", 53.55, 9.99),
    "berlin": ("city", 52.52, 13.4),
    "france": ("country", 46.23, 2.21),
    "paris": ("city", 48.86, 2.35),
    "marseille": ("port", 43.3, 5.37),
    "spain": ("country", 40.46, -3.75),
    "madrid": ("city", 40.42, -3.7),
    "portugal": ("country", 39.4, -8.22),
    "lisbon": ("port", 38.72, -9.14),
    "azores": ("island", 37.74, -25.68),
    "madeira": ("island", 32.76, -16.96),
    "canary islands": ("island", 28.29, -16.63),
    "greece": ("country", 39.07, 21.82),
    "athens": ("city", 37.98, 23.73),
    "antikythera": ("island", 35.86, 23.3),
    "crete": ("island", 35.24, 24.81),
    "malta": ("island", 35.94, 14.38),
    "cyprus": ("island", 35.13, 33.43),
    "gibraltar": ("port", 36.14, -5.35),
    "vienna": ("city", 48.21, 16.37),
    "austria": ("country", 47.52, 14.55),
    "switzerland": ("country", 46.82, 8.23),
    "norway": ("country", 60.47, 8.47),
    "sweden": ("country", 60.13, 18.64),
    "denmark": ("country", 56.26, 9.5),
    "iceland": ("island", 64.96, -19.02),
    "russia": ("country", 61.52, 105.32),
    "moscow": ("city", 55.76, 37.62),
    "siberia": ("region", 60.0, 105.0),
    "ural mountains": ("mountain", 60.0, 59.0),
    "dyatlov pass": ("mountain", 61.75, 59.46),
    "europe": ("region", 50.0, 10.0),
    # América
    "united states": ("country", 37.09, -95.71),
    "usa": ("country", 37.09, -95.71),
    "north america": ("region", 45.0, -100.0),
    "roanoke": ("island", 35.9, -75.67),
    "roanoke island": ("island", 35.9, -75.67),
    "croatoan": ("island", 35.25, -75.6),
    "croatoan island": ("island", 35.25, -75.6),
    "hatteras island": ("island", 35.25, -75.6),
    "outer banks": ("coast", 35.56, -75.47),
    "north carolina": ("region", 35.76, -79.02),
    "virginia": ("region", 37.43, -78.66),
    "jamestown": ("city", 37.21, -76.78),
    "new york": ("port", 40.71, -74.01),
    "baltimore": ("port", 39.29, -76.61),
    "boston": ("port", 42.36, -71.06),
    "philadelphia": ("port", 39.95, -75.17),
    "washington": ("city", 38.91, -77.04),
    "norfolk": ("port", 36.85, -76.29),
    "charleston": ("port", 32.78, -79.93),
    "savannah": ("port", 32.08, -81.09),
    "new orleans": ("port", 29.95, -90.07),
    "san francisco": ("port", 37.77, -122.42),
    "california": ("region", 36.78, -119.42),
    "mount wilson": ("mountain", 34.22, -118.06),
    "chicago": ("city", 41.88, -87.63),
    "detroit": ("city", 42.33, -83.05),
    "duluth": ("port", 46.79, -92.1),
    "cleveland": ("port", 41.5, -81.69),
    "sault ste marie": ("port", 46.5, -84.35),
    "alaska": ("region", 64.2, -149.49),
    "hawaii": ("island", 19.9, -155.58),
    "florida": ("peninsula", 27.66, -81.52),
    "bermuda": ("island", 32.31, -64.75),
    "bahamas": ("island", 25.03, -77.4),
    "cuba": ("island", 21.52, -77.78),
    "puerto rico": ("island", 18.22, -66.59),
    "canada": ("country", 56.13, -106.35),
    "nova scotia": ("peninsula", 44.68, -63.74),
    "oak island": ("island", 44.51, -64.29),
    "halifax": ("port", 44.65, -63.57),
    "king william island": ("island", 69.0, -97.5),
    "beechey island": ("island", 74.72, -91.85),
    "northwest passage": ("channel", 74.0, -95.0),
    "greenland": ("island", 71.71, -42.6),
    "mexico": ("country", 23.63, -102.55),
    "panama": ("country", 8.54, -80.78),
    "costa rica": ("country", 9.75, -83.75),
    "brazil": ("country", -14.24, -51.93),
    "brasil": ("country", -14.24, -51.93),
    "rio de janeiro": ("port", -22.91, -43.17),
    "niteroi": ("city", -22.88, -43.1),
    "morro do vintem": ("mountain", -22.88, -43.09),
    "argentina": ("country", -38.42, -63.62),
    "chile": ("country", -35.68, -71.54),
    "peru": ("country", -9.19, -75.02),
    "tierra del fuego": ("island", -54.0, -68.5),
    "cape horn": ("cape", -55.98, -67.27),
    "falkland islands": ("island", -51.8, -59.52),
    "south america": ("region", -15.0, -60.0),
    # África, Oriente Medio, Asia, Oceanía
    "egypt": ("country", 26.82, 30.8),
    "ptolemaic egypt": ("region", 26.82, 30.8),
    "alexandria": ("port", 31.2, 29.92),
    "suez": ("port", 29.97, 32.55),
    "south africa": ("country", -30.56, 22.94),
    "cape town": ("port", -33.92, 18.42),
    "africa": ("region", 0.0, 20.0),
    "india": ("country", 20.59, 78.96),
    "mumbai": ("port", 19.08, 72.88),
    "calcutta": ("port", 22.57, 88.36),
    "kolkata": ("port", 22.57, 88.36),
    "china": ("country", 35.86, 104.2),
    "shanghai": ("port", 31.23, 121.47),
    "hong kong": ("port", 22.32, 114.17),
    "japan": ("country", 36.2, 138.25),
    "tokyo": ("city", 35.68, 139.65),
    "australia": ("country", -25.27, 133.78),
    "sydney": ("port", -33.87, 151.21),
    "new zealand": ("country", -40.9, 174.89),
    "antarctica": ("region", -82.86, 135.0),
    "arctic": ("region", 78.0, 0.0),
}

_NON_GEO_ENTITY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        # Periódicos, diarios, publicaciones y medios
        r"\b(?:il\s+piccolo|locomotief|advertentie|advertentieblad|handelsblad|handels|en\s+advertentie)\b",
        r"\b(?:gazette|herald|chronicle|tribune|journal|newspaper|magazine|proceedings|bulletin|almanac|dispatch|observer|courier|mercury|daily|weekly|times|post|press|review|edition|report|news)\b",
        # Barcos y embarcaciones
        r"^(?:s\.?s\.?|h\.?m\.?s\.?|u\.?s\.?s\.?|m\.?v\.?|r\.?m\.?s\.?)\s+",
        r"\b(?:ourang\s+medan|silver\s+star|city\s+of\s+baltimore|mary\s+celeste|edmund\s+fitzgerald|titanic|vessel|freighter|steamer|schooner|ship|boat|submarine|cruiser|destroyer)\b",
        # Organizaciones, agencias e instituciones
        r"\b(?:coast\s+guard|merchant\s+marine|council|board|committee|commission|agency|bureau|department|ministry|institute|university|college|museum|archive|library|society|association|company|corporation|lloyd'?s|cia|fbi|nato|unesco|authority|office|service|navy|admiralty|headquarters)\b",
        # Títulos de personas
        r"^(?:dr|prof|professor|capt|captain|sir|mr|mrs|ms|admiral|commander|king|queen|emperor|president|governor|detective|inspector)\.?\s+",
    )
)

_GEO_PREFIX_STRIP_RE = re.compile(
    r"^(?:the\s+|port\s+of\s+|harbor\s+of\s+|harbour\s+of\s+|city\s+of\s+|island\s+of\s+|off\s+the\s+coast\s+of\s+|near\s+)",
    re.IGNORECASE,
)


def is_non_geographic_entity(
    name: str,
    *,
    entity_type: str | None = None,
    known_non_places: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Devuelve el motivo si `name` es un diario, barco, organización o persona (nunca ploteable en mapa)."""
    cleaned = " ".join((name or "").strip().split())
    if not cleaned:
        return "empty entity name"
    if entity_type is not None:
        et = entity_type.strip().casefold()
        if et and et not in {"place", "location"} and et not in VALID_GEO_ENTITY_TYPES:
            return f"non-geographic entity type '{entity_type}'"
    norm = _normalize_place_key(cleaned)
    if known_non_places and norm in known_non_places:
        return f"entity '{cleaned}' is classified as non-place (person/org/ship/publication)"
    for pat in _NON_GEO_ENTITY_PATTERNS:
        if pat.search(cleaned):
            return f"entity '{cleaned}' matches non-geographic pattern (publication/ship/organization/person)"
    return None


def resolve_verified_geographic_node(
    raw_name: str,
    *,
    entity_type: str | None = None,
    known_non_places: set[str] | frozenset[str] | None = None,
) -> MapRouteNode | None:
    """Resuelve `raw_name` a un `MapRouteNode` verificable con `geo_type` y coordenadas válidas, o `None`."""
    cleaned = " ".join((raw_name or "").strip().split())
    if len(cleaned) < 3 or len(cleaned) > 36:
        return None
    if is_non_geographic_entity(cleaned, entity_type=entity_type, known_non_places=known_non_places) is not None:
        return None

    candidates: list[str] = []
    norm_full = _normalize_place_key(cleaned)
    if norm_full:
        candidates.append(norm_full)
    stripped = _GEO_PREFIX_STRIP_RE.sub("", cleaned).strip()
    norm_stripped = _normalize_place_key(stripped)
    if norm_stripped and norm_stripped not in candidates:
        candidates.append(norm_stripped)
    if "," in cleaned:
        head = _normalize_place_key(cleaned.split(",", 1)[0])
        if head and head not in candidates:
            candidates.append(head)

    for cand in candidates:
        entry = VERIFIED_GEOGRAPHIC_LOCATIONS.get(cand)
        if entry is not None:
            gtype, lat, lon = entry
            if not (math.isfinite(lat) and math.isfinite(lon)):
                return None
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None
            return MapRouteNode(name=cleaned.upper(), geo_type=gtype, lat=lat, lon=lon)
    return None


def validate_map_route_node_specs(
    nodes: Sequence[MapRouteNode | dict[str, Any]],
    *,
    canonical_location: str | None = None,
) -> tuple[bool, list[MapRouteNode], list[str]]:
    """Valida nodos estructurados de mapa exigiendo tipo geográfico válido, coordenadas válidas y cero diarios/barcos/personas."""
    reasons: list[str] = []
    valid_nodes: list[MapRouteNode] = []

    for idx, raw in enumerate(nodes, start=1):
        if isinstance(raw, MapRouteNode):
            name = raw.name
            geo_type = raw.geo_type
            lat = raw.lat
            lon = raw.lon
        elif isinstance(raw, dict):
            name = str(raw.get("name") or "").strip()
            geo_type = str(raw.get("geo_type") or raw.get("type") or "").strip().casefold()
            lat = raw.get("lat")
            lon = raw.get("lon")
        else:
            reasons.append(f"map node {idx} has unsupported schema type")
            continue

        non_geo_reason = is_non_geographic_entity(name, entity_type=geo_type or None)
        if non_geo_reason is not None:
            reasons.append(f"map node {idx} rejected: {non_geo_reason}")
            continue
        if geo_type not in VALID_GEO_ENTITY_TYPES:
            reasons.append(
                f"map node {idx} ('{name}') missing valid geographic geo_type (got {geo_type!r})"
            )
            continue
        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (TypeError, ValueError):
            reasons.append(f"map node {idx} ('{name}') has non-numeric coordinates ({lat!r}, {lon!r})")
            continue
        if not (math.isfinite(lat_f) and math.isfinite(lon_f)) or not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            reasons.append(f"map node {idx} ('{name}') has out-of-range coordinates ({lat_f}, {lon_f})")
            continue
        if lat_f == 0.0 and lon_f == 0.0:
            reasons.append(f"map node {idx} ('{name}') has placeholder (0.0, 0.0) coordinates")
            continue
        # Verificar que el nombre sea efectivamente una entidad geográfica verificable
        if resolve_verified_geographic_node(name, entity_type=geo_type) is None:
            reasons.append(f"map node {idx} ('{name}') is not a verifiable geographic location")
            continue

        node = MapRouteNode(name=name.upper(), geo_type=geo_type, lat=lat_f, lon=lon_f)  # type: ignore[arg-type]
        valid_nodes.append(node)

    if len(valid_nodes) < 2:
        reasons.append("fewer than 2 verified geographic map nodes with valid coordinates")
        return False, [], reasons

    names_ok, _names, name_reasons = validate_map_route_nodes(
        [n.name for n in valid_nodes],
        canonical_location=canonical_location,
    )
    if not names_ok:
        reasons.extend(name_reasons)
    return (len(reasons) == 0), (valid_nodes if len(reasons) == 0 else []), reasons


def validate_map_route_nodes(
    waypoints: Sequence[str],
    *,
    max_labels: int = 3,
    excluded_parents: set[str] | frozenset[str] | None = None,
    canonical_location: str | None = None,
    known_non_places: set[str] | frozenset[str] | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Valida nodos de `map_route`: solo ubicaciones geográficas verificables con coordenadas válidas, sin anidamiento ni duplicados."""
    reasons: list[str] = []
    parent_keys = {_normalize_place_key(p) for p in (excluded_parents or ()) if p and p.strip()}
    extra_parent_map: dict[str, set[str]] = {}
    if canonical_location and "," in canonical_location:
        parts = [_normalize_place_key(p) for p in canonical_location.split(",") if p.strip()]
        for i in range(len(parts)):
            if parts[i]:
                ancestors = set(parts[i + 1 :])
                if ancestors:
                    extra_parent_map.setdefault(parts[i], set()).update(ancestors)
                    core_i = _core_place_toponym(parts[i])
                    if core_i:
                        extra_parent_map.setdefault(core_i, set()).update(ancestors)

    valid: list[str] = []
    for raw in waypoints:
        cleaned = " ".join((raw or "").strip().split()).upper()
        if len(cleaned) < 3 or len(cleaned) > 28:
            continue
        non_geo = is_non_geographic_entity(cleaned, known_non_places=known_non_places)
        if non_geo is not None:
            reasons.append(f"non-geographic map node rejected: {non_geo}")
            continue
        geo_node = resolve_verified_geographic_node(cleaned, known_non_places=known_non_places)
        if geo_node is None:
            reasons.append(f"unverified/non-geographic map node '{cleaned}' has no valid geographic type or coordinates")
            continue
        if not _core_place_toponym(cleaned):
            reasons.append(f"generic/semantic-duplicate node '{cleaned}' lacks a distinct toponym")
            continue
        if parent_keys and _normalize_place_key(cleaned) in parent_keys:
            reasons.append(f"node '{cleaned}' is an administrative parent of another waypoint")
            continue
        collided = next(
            (
                existing
                for existing in valid
                if _places_collide(cleaned, existing, extra_parent_map=extra_parent_map)
            ),
            None,
        )
        if collided is not None:
            reasons.append(f"node '{cleaned}' collides semantically or geographically with '{collided}'")
            continue
        valid.append(cleaned)
        if len(valid) >= max(2, max_labels):
            break

    while len(valid) >= 2 and _places_collide(valid[0], valid[-1], extra_parent_map=extra_parent_map):
        removed = valid.pop()
        reasons.append(f"destination '{removed}' collides with origin '{valid[0]}'")

    if len(valid) < 2:
        reasons.append("fewer than 2 distinct non-nested geographic waypoints")
        return False, [], reasons
    return (len(reasons) == 0), valid, reasons


def validate_map_route_waypoints(
    waypoints: Sequence[str],
    *,
    max_labels: int = 3,
    excluded_parents: set[str] | frozenset[str] | None = None,
    canonical_location: str | None = None,
    known_non_places: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Valida waypoints de mapa: exige ubicaciones geográficas verificables, elimina duplicados/padres y garantiza origen != destino."""
    _ok, valid, _reasons = validate_map_route_nodes(
        waypoints,
        max_labels=max_labels,
        excluded_parents=excluded_parents,
        canonical_location=canonical_location,
        known_non_places=known_non_places,
    )
    return valid if len(valid) >= 2 else []


def extract_map_place_labels(
    scene_text: str | None = None,
    *,
    story_bible: StoryBible | None = None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    fact_sheet: FactSheet | None = None,
    max_labels: int = 3,
) -> list[str]:
    """Extrae 2–3 ubicaciones geográficas verificables DISTINTAS de la misma granularidad (bloquea diarios/barcos/personas/orgs)."""
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    effective_fs = fact_sheet or (blueprint.fact_sheet if blueprint is not None else None)
    scene_low = (scene_text or "").casefold()

    raw_places: list[str] = []
    admin_parents: set[str] = set()
    known_non_places: set[str] = set()

    if effective_fs is not None:
        for person in effective_fs.key_people:
            pk = _normalize_place_key(person)
            if pk:
                known_non_places.add(pk)
        for ent in effective_fs.entities:
            if ent.type != "place":
                ek = _normalize_place_key(ent.name)
                if ek:
                    known_non_places.add(ek)
    if historical_card is not None:
        for person in historical_card.key_people:
            pk = _normalize_place_key(person)
            if pk:
                known_non_places.add(pk)
        for ent in historical_card.real_entities:
            if ent.type != "place":
                ek = _normalize_place_key(ent.name)
                if ek:
                    known_non_places.add(ek)

    def _push_location_hierarchy(loc_str: str | None) -> None:
        if not loc_str or not loc_str.strip():
            return
        comma_parts = [p.strip() for p in loc_str.split(",") if p.strip()]
        if not comma_parts:
            return
        local_head = comma_parts[0]
        for parent_part in comma_parts[1:]:
            for sub_parent in re.split(r"[/;·\-–—]+", parent_part):
                p_clean = " ".join(sub_parent.strip().split())
                p_key = _normalize_place_key(p_clean)
                if len(p_key) >= 3 and not p_clean.isdigit() and not _YEAR_FOUR_DIGIT_RE.fullmatch(p_clean):
                    admin_parents.add(p_key)

        for peer in re.split(r"(?:->|[/;·\-–—]+)", local_head):
            cleaned = " ".join(peer.strip().split())
            if len(cleaned) >= 3 and not cleaned.isdigit() and not _YEAR_FOUR_DIGIT_RE.fullmatch(cleaned):
                raw_places.append(cleaned)

    if effective_bible is not None:
        _push_location_hierarchy(effective_bible.canonical_location)
        if effective_fs is not None:
            for ent in effective_fs.entities:
                if ent.type == "place":
                    _push_location_hierarchy(ent.name.strip())
        for ent_name in effective_bible.canonical_entities:
            cleaned = ent_name.strip()
            if not cleaned:
                continue
            if cleaned.casefold() in effective_bible.canonical_location.casefold():
                _push_location_hierarchy(cleaned)

    if effective_fs is not None:
        for ent in effective_fs.entities:
            if ent.type == "place":
                _push_location_hierarchy(ent.name.strip())
        _push_location_hierarchy(effective_fs.real_location)
        _push_location_hierarchy(effective_fs.exact_location)

    if historical_card is not None:
        for ent in historical_card.real_entities:
            if ent.type == "place":
                _push_location_hierarchy(ent.name.strip())
        _push_location_hierarchy(historical_card.real_location)
        _push_location_hierarchy(historical_card.specific_location)

    if blueprint is not None and not raw_places:
        _push_location_hierarchy(blueprint.era_and_setting)

    deduped: list[str] = []
    seen: set[str] = set()
    for place in raw_places:
        cleaned = " ".join(place.strip().split())
        if len(cleaned) < 3 or len(cleaned) > 28:
            continue
        norm_key = _normalize_place_key(cleaned)
        if not norm_key or norm_key in admin_parents:
            continue
        if resolve_verified_geographic_node(cleaned, known_non_places=known_non_places) is None:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned.upper())

    if not deduped:
        return []

    # Priorizar lugares mencionados explícitamente en la escena actual en su orden de aparición (origen -> destino)
    in_scene = sorted(
        (p for p in deduped if p.casefold() in scene_low),
        key=lambda p: scene_low.find(p.casefold()),
    )
    others = [p for p in deduped if p not in in_scene]
    ordered = [*in_scene, *others]
    return validate_map_route_waypoints(
        ordered,
        max_labels=max_labels,
        excluded_parents=admin_parents,
        canonical_location=(
            effective_bible.canonical_location
            if effective_bible is not None
            else (effective_fs.real_location if effective_fs is not None else None)
        ),
        known_non_places=known_non_places,
    )


def extract_numeric_data_points(
    text: str | None = None,
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
) -> list[tuple[str, float, str]]:
    """Extrae pares cuantitativos reales `(etiqueta, valor, unidad)` desde texto, blueprint o ficha histórica."""
    sources: list[str] = []
    if text and text.strip():
        sources.append(text)
    if historical_card is not None and historical_card.verifiable_facts:
        sources.extend(historical_card.verifiable_facts)
    if blueprint is not None and blueprint.fact_sheet.confirmed_facts:
        sources.extend(blueprint.fact_sheet.confirmed_facts)

    points: list[tuple[str, float, str]] = []
    seen: set[tuple[float, str]] = set()
    for src in sources:
        for match in _NUMERIC_METRIC_RE.finditer(src):
            raw_num = match.group(1).replace(",", "")
            unit = match.group(2).strip().lower()
            try:
                val = float(raw_num)
            except ValueError:
                continue
            if unit == "million":
                val *= 1_000_000.0
                unit = "count"
            elif unit == "thousand":
                val *= 1_000.0
                unit = "count"
            elif unit == "billion":
                val *= 1_000_000_000.0
                unit = "count"
            key = (val, unit)
            if key in seen:
                continue
            seen.add(key)
            label = f"{match.group(1)} {match.group(2).strip()}"
            points.append((label, val, unit))
    return points


def has_real_numeric_data(
    text: str | None = None,
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
) -> bool:
    """Devuelve True solo si hay datos numéricos cuantitativos reales (población, metros, grados, cifras)."""
    if text and _NUMERIC_METRIC_RE.search(text):
        return True
    points = extract_numeric_data_points(text, blueprint=blueprint, historical_card=historical_card)
    return len(points) >= 2


def _collect_verified_dates(
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    *,
    language: str = "en",
) -> list[str]:
    """Recopila fechas verificadas priorizando `story_bible.verified_timeline`."""
    verified: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None) -> None:
        if not raw or not raw.strip():
            return
        cleaned = sanitize_archival_date(raw, language=language) or " ".join(raw.strip().split())
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            verified.append(cleaned)

    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    if effective_bible is not None:
        for item in effective_bible.verified_timeline:
            _add(item.date)
        if verified:
            return verified

    if blueprint is not None and blueprint.fact_sheet.verified_timeline:
        for kd in blueprint.fact_sheet.verified_timeline:
            _add(kd.date)
    if blueprint is not None and blueprint.fact_sheet.key_dates:
        for kd in blueprint.fact_sheet.key_dates:
            _add(kd.date)
    if historical_card is not None:
        for kd in historical_card.verified_timeline:
            _add(kd.date)
        for kd in historical_card.key_dates:
            _add(kd.date)
        _add(historical_card.exact_period)
        _add(historical_card.thumbnail_date_label)
    return verified


def _resolve_verified_date_from_text(
    scene_text: str | None,
    *,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    language: str = "en",
) -> str:
    """Extrae una fecha desde `scene_text` garantizando consistencia estricta con `story_bible` / Fact Sheet."""
    if not scene_text or not scene_text.strip():
        return ""
    match = _DATE_MONTH_RE.search(scene_text)
    if not match:
        return ""
    candidate_raw = " ".join(match.group(1).strip().split())
    candidate = sanitize_archival_date(candidate_raw, language=language) or candidate_raw.upper()
    verified_dates = _collect_verified_dates(
        historical_card=historical_card,
        blueprint=blueprint,
        story_bible=story_bible,
        language=language,
    )
    if not verified_dates:
        return candidate.upper()

    cand_years = set(_YEAR_FOUR_DIGIT_RE.findall(candidate))
    for v_date in verified_dates:
        if candidate.casefold() == v_date.casefold():
            return v_date.upper()
    for v_date in verified_dates:
        v_years = set(_YEAR_FOUR_DIGIT_RE.findall(v_date))
        if cand_years and v_years and (cand_years & v_years):
            return v_date.upper()
    # Si el texto menciona un año ajeno a la Story Bible / Fact Sheet, no emitir una fecha contradictoria.
    return ""


def get_compatible_shot_types(
    theme_category: ThemeCategory,
    *,
    has_primary_quote: bool = True,
    distinct_date_count: int | None = None,
    has_numeric_data: bool | None = None,
) -> tuple[DocumentaryShotType, ...]:
    """Devuelve solo los planos documentales compatibles con `theme_category`, citas reales, fechas y datos numéricos."""
    compatible: list[DocumentaryShotType] = []
    for shot in SHOT_CYCLE:
        if theme_category not in SHOT_TYPE_CATEGORIES[shot]:
            continue
        if shot == "transmission_excerpt" and not has_primary_quote:
            continue
        if shot == "timeline_card" and distinct_date_count is not None and distinct_date_count < 3:
            continue
        if shot == "atmospheric_chart" and has_numeric_data is False:
            continue
        compatible.append(shot)
    if compatible:
        return tuple(compatible)
    fallback: list[DocumentaryShotType] = ["archival_landscape", "evidence_dossier", "map_route"]
    if distinct_date_count is None or distinct_date_count >= 3:
        fallback.insert(2, "timeline_card")
    return tuple(fallback)


def is_internal_structure_label(text: str | None) -> bool:
    """Devuelve True si `text` es un nombre interno de estructura o beat del guion (nunca renderizable)."""
    if not text or not text.strip():
        return True
    cleaned = " ".join(text.strip().split())
    if _STRUCTURAL_ONLY_RE.match(cleaned):
        return True
    norm = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    if not norm or norm in _INTERNAL_BEAT_LABELS:
        return True
    stripped = _STRUCTURAL_PREFIX_RE.sub("", cleaned).strip()
    if stripped != cleaned:
        if not stripped:
            return True
        stripped_norm = re.sub(r"[^a-z0-9]+", " ", stripped.lower()).strip()
        if stripped_norm in _INTERNAL_BEAT_LABELS or _STRUCTURAL_ONLY_RE.match(stripped):
            return True
    return False


def clean_diegetic_chapter_title(chapter_title: str | None) -> str | None:
    """Devuelve un título diegético limpio o `None` si el texto es un nombre interno de estructura/beat."""
    if not chapter_title or is_internal_structure_label(chapter_title):
        return None
    cleaned = " ".join(chapter_title.strip().split())
    cleaned = _STRUCTURAL_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned or is_internal_structure_label(cleaned):
        return None
    return cleaned


_CONSECUTIVE_DUP_WORD_RE = re.compile(r"\b([A-Za-zÀ-ÿ]{2,})\s+\1\b", re.IGNORECASE)
_DANGLING_END_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "in", "of", "and", "but", "or", "to", "for", "with", "from",
        "by", "at", "on", "into", "onto", "new", "old", "that", "which", "who", "as",
        "its", "their", "his", "her", "this", "these", "those",
        "concerning", "regarding", "involving", "about", "according", "following", "during",
        "through", "between", "against", "under", "over", "without", "within", "upon",
        "toward", "towards", "including", "containing", "describing", "mentioning",
        "claiming", "alleging", "merchant", "initial", "reported", "alleged", "various",
        "several", "certain", "another", "other", "such", "both", "each", "every",
        "while", "where", "when", "since", "until", "before", "after", "because",
        "although", "though", "whether", "whose", "whom",
        "el", "la", "los", "las", "un", "una", "de", "del", "en", "y", "o", "por", "para", "con",
        "sobre", "según", "mediante", "durante", "entre", "hacia", "hasta", "desde",
    }
)


def is_truncated_or_broken_title(title: str | None, *, max_words: int = 5) -> str | None:
    """Valida que un título de Evidence File o capítulo sea completo (<= 5 palabras semánticas, sin truncamiento ni prefijos basura)."""
    if not title or not title.strip():
        return "empty title"
    cleaned = " ".join(title.strip().split())
    if detect_markdown_syntax(cleaned):
        return f"title contains forbidden Markdown syntax: {cleaned!r}"
    if "..." in cleaned or "…" in cleaned:
        return f"title contains ellipsis truncation: {cleaned!r}"
    if re.search(r"[,;:\-–—]$", cleaned):
        return f"title ends with dangling punctuation: {cleaned!r}"
    if _GARBAGE_PREFIX_RE.match(cleaned):
        return f"title starts with garbage prefix: {cleaned!r}"

    # Separar sufijo de fecha opcional (`TÍTULO · 1947` o `1947 · LUGAR`)
    parts = [p.strip() for p in re.split(r"\s*·\s*", cleaned) if p.strip()]
    semantic_parts = [
        p
        for p in parts
        if not re.fullmatch(
            r"(?:(?:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\s+(?:\d{1,2},?\s+)?"
            r"|(?:\d{1,2}(?:°|º)?\s+DE\s+)?(?:ENERO|FEBRERO|MARZO|ABRIL|MAYO|JUNIO|JULIO|AGOSTO|SEPTIEMBRE|OCTUBRE|NOVIEMBRE|DICIEMBRE)\s+DE\s+)?"
            r"\d{1,4}(?:\s*[–\-]\s*\d{1,4}|\s*(?:BC|BCE|A\.?\s*C\.?|D\.?\s*C\.?))?",
            p,
            flags=re.IGNORECASE,
        )
    ]
    core = semantic_parts[0] if semantic_parts else cleaned
    core_words = core.split()
    if len(core_words) > max_words:
        return f"title exceeds {max_words}-word semantic limit ({len(core_words)} words): {cleaned!r}"
    last_tok = re.sub(r"[^A-Za-zÀ-ÿ0-9]+$", "", core_words[-1]).casefold() if core_words else ""
    if not last_tok or last_tok in _DANGLING_END_WORDS:
        return f"title ends with dangling/truncated word '{last_tok}': {cleaned!r}"
    return None


def is_valid_archival_quote(quote: str | None) -> bool:
    """Chequeo determinista de sanidad/ortografía para citas primarias antes de renderizar Quote Card."""
    if not quote or not quote.strip():
        return False
    cleaned = " ".join(quote.strip().split()).strip('"“”')
    words = cleaned.split()
    if len(cleaned) < 12 or len(words) < 3:
        return False
    if _CONSECUTIVE_DUP_WORD_RE.search(cleaned):
        return False
    if detect_suspicious_glued_tokens(cleaned) or detect_broken_possessives(cleaned):
        return False
    if any(ord(ch) < 32 or ch == "\ufffd" for ch in cleaned):
        return False
    last_tok = re.sub(r"[^A-Za-zÀ-ÿ0-9]+$", "", words[-1]).casefold()
    if not last_tok or last_tok in _DANGLING_END_WORDS:
        return False
    return True


_RISE_PHASE_RE = re.compile(
    r"\b(?:rise|rose|golden\s+age|peak|zenith|height\s+of|flourish(?:ed|ing)?|prosper(?:ed|ity|ous)?|"
    r"built|construction|commissioned|expanded|expansion|founded|founding|thrived|auge|esplendor)\b",
    re.IGNORECASE,
)
_DECLINE_PHASE_RE = re.compile(
    r"\b(?:decline|declined|collapse|collapsed|fall|fell|downfall|abandon(?:ed|ment)?|ruin|ruins|"
    r"sacked|destroyed|destruction|deserted|vanished|end\s+of\s+the\s+empire|colapso|declive|ca[ií]da|abandono)\b",
    re.IGNORECASE,
)
_QUOTE_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")


def _quote_contradicts_scene(quote: str, scene_text: str | None) -> bool:
    """Devuelve True si una cita contradice el año o la fase narrativa (auge vs declive) de la escena."""
    if not scene_text or not scene_text.strip():
        return False
    scene_years = set(_QUOTE_YEAR_RE.findall(scene_text))
    quote_years = set(_QUOTE_YEAR_RE.findall(quote))
    if scene_years and quote_years and not (scene_years & quote_years):
        return True
    scene_is_rise_only = bool(_RISE_PHASE_RE.search(scene_text)) and not bool(_DECLINE_PHASE_RE.search(scene_text))
    quote_is_decline = bool(_DECLINE_PHASE_RE.search(quote))
    if scene_is_rise_only and quote_is_decline:
        return True
    scene_is_decline_only = bool(_DECLINE_PHASE_RE.search(scene_text)) and not bool(_RISE_PHASE_RE.search(scene_text))
    quote_is_rise_only = bool(_RISE_PHASE_RE.search(quote)) and not bool(_DECLINE_PHASE_RE.search(quote))
    if scene_is_decline_only and quote_is_rise_only:
        return True
    return False


def extract_primary_quote(
    scene_text: str | None,
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    fact_sheet: FactSheet | None = None,
    used_quotes: set[str] | None = None,
    segment_index: int = 0,
    require_scene_match: bool = False,
) -> str | None:
    """Extrae únicamente una cita primaria verificada, sana y coherente con la escena actual."""
    seen = used_quotes if used_quotes is not None else set()

    verified_pool: list[str] = []
    if fact_sheet is not None and fact_sheet.verified_quotes:
        verified_pool.extend(fact_sheet.verified_quotes)
    if blueprint is not None and blueprint.fact_sheet.verified_quotes:
        verified_pool.extend(blueprint.fact_sheet.verified_quotes)
    if historical_card is not None and historical_card.verified_quotes:
        verified_pool.extend(historical_card.verified_quotes)

    if not verified_pool:
        return None

    verified_norm_map: dict[str, str] = {}
    for item in verified_pool:
        cand = " ".join(item.strip().split()).strip('"“”')
        if is_valid_archival_quote(cand):
            verified_norm_map.setdefault(cand.casefold(), cand)

    if not verified_norm_map:
        return None

    # 1) Si la escena cita explícitamente una de las citas verificadas, priorizar esa
    if scene_text and scene_text.strip():
        scene_low = scene_text.casefold()
        for match in _QUOTED_TEXT_RE.finditer(scene_text):
            quote_raw = " ".join(match.group(1).strip().split()).strip('"“”')
            qkey = quote_raw.casefold()
            if qkey in verified_norm_map and qkey not in seen:
                return verified_norm_map[qkey]
        for qkey, qval in verified_norm_map.items():
            if qkey in scene_low and qkey not in seen:
                return qval

    # 2) Filtrar citas que contradigan el año o la fase narrativa (ej. cita de declive en escena de auge)
    compatible_quotes = [
        qval
        for qkey, qval in verified_norm_map.items()
        if qkey not in seen and not _quote_contradicts_scene(qval, scene_text)
    ]
    if not compatible_quotes:
        return None

    # 3) Si hay texto de escena, priorizar citas que compartan términos de contenido con esta escena
    if scene_text and scene_text.strip():
        scene_tokens = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", scene_text)}
        scored = [
            (len(scene_tokens & {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", q)}), q)
            for q in compatible_quotes
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if scored[0][0] >= 1:
            return scored[0][1]
        if require_scene_match:
            return None

    n = len(compatible_quotes)
    return compatible_quotes[segment_index % n]


def _extract_location_tag(
    *,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    theme: str = "generic_archive",
    language: str = "en",
) -> str:
    if historical_card is not None and historical_card.specific_location.strip():
        loc_parts = [p.strip() for p in historical_card.specific_location.split(",") if p.strip()]
        if loc_parts:
            return loc_parts[0][:28].upper()
    if blueprint is not None and blueprint.fact_sheet.exact_location and blueprint.fact_sheet.exact_location.strip():
        loc_parts = [p.strip() for p in blueprint.fact_sheet.exact_location.split(",") if p.strip()]
        if loc_parts:
            return loc_parts[0][:28].upper()
    if blueprint is not None and blueprint.era_and_setting.strip():
        loc_parts = [p.strip() for p in blueprint.era_and_setting.split(",") if p.strip()]
        for part in loc_parts:
            if not any(ch.isdigit() for ch in part):
                return part[:28].upper()
    if theme and theme != "generic_archive" and not is_spanish_language(language):
        return theme.replace("_", " ").upper()[:28]
    return t("labels.archival_field", language)


_EXPLICIT_EVENT_RANGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:from|between)\s+(1[0-9]{3}|20[0-2][0-9])\s+(?:to|and|through|until)\s+(1[0-9]{3}|20[0-2][0-9])\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:entre|desde|de)\s+(1[0-9]{3}|20[0-2][0-9])\s+(?:y|a|hasta)\s+(1[0-9]{3}|20[0-2][0-9])\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![\d/#:\-$£€A-Za-z])(1[0-9]{3}|20[0-2][0-9])\s*[–—-]\s*(1[0-9]{3}|20[0-2][0-9])(?![\d/#:\-A-Za-z])"
    ),
)


def _extract_explicit_event_range(text: str) -> tuple[int, int] | None:
    """Devuelve `(lo, hi)` únicamente si el texto expresa explícitamente un rango temporal `A–B`."""
    if not text or not text.strip():
        return None
    for pat in _EXPLICIT_EVENT_RANGE_PATTERNS:
        for match in pat.finditer(text):
            y1, y2 = int(match.group(1)), int(match.group(2))
            if 1000 <= y1 < y2 <= 2099:
                return (y1, y2)
    return None


def _extract_year_bounds(
    date_str: str | None,
    *,
    default_era: str | None = None,
) -> tuple[int, int] | None:
    """Extrae `(min_year, max_year)` con signo (`BC`/`BCE` negativos, `AD`/`CE` positivos) usando el parser unificado."""
    if not date_str or not date_str.strip():
        return None
    norm = sanitize_display_text(date_str, drop_heading_lines=False)
    eff_era = infer_default_era(norm) or default_era
    years = parse_year_mentions(norm, default_era=eff_era, exclude_contextual_mentions=True)
    if years:
        return (min(years), max(years))
    return parse_time_window(norm, default_era=eff_era)


def _resolve_outline_milestone_date(
    story_bible: StoryBible | None,
    *,
    scene: Scene | None = None,
    chapter_title: str | None = None,
    language: str = "en",
) -> str:
    """Obtiene la fecha estructurada del `scene_outline` para el bloque puntual si existe."""
    if story_bible is None or not story_bible.scene_outline:
        return ""
    ch_title = (chapter_title or (scene.chapter_title if scene is not None else None) or "").strip()
    ch_low = ch_title.casefold()
    if ch_low:
        for item in story_bible.scene_outline:
            if item.scene_title.strip().casefold() == ch_low and item.primary_milestone_date:
                dt = sanitize_archival_date(item.primary_milestone_date, language=language)
                if dt:
                    return dt
    if scene is not None:
        for item in story_bible.scene_outline:
            if item.scene_index == scene.scene_id and item.primary_milestone_date:
                # Solo usar match por índice si no hay conflicto de título explícito con otro ítem
                if not ch_low or not item.scene_title.strip() or item.scene_title.strip().casefold() == ch_low:
                    dt = sanitize_archival_date(item.primary_milestone_date, language=language)
                    if dt:
                        return dt
    return ""


def _upgrade_year_to_full_date_from_text(year: int, text: str, *, language: str = "en") -> str | None:
    """Si `text` contiene una fecha completa (`MONTH DD, YYYY` / `D de mes de YYYY`) para `year`, la devuelve en mayúsculas."""
    if not text:
        return None
    for m_dt in _DATE_MONTH_RE.finditer(text):
        cand = sanitize_archival_date(m_dt.group(1), language=language)
        if cand and _extract_year_bounds(cand) == (year, year):
            return cand.upper()
    return None


def validate_archival_date_range(
    date_str: str | None,
    *,
    reference_years: Sequence[int] = (),
    max_span_years: int = 40,
    current_year: int | None = None,
) -> str | None:
    """Valida que una fecha o rango de fechas de encabezado sea históricamente coherente.

    Rechaza años futuros (`> current_year`) y rangos alucinados que mezclan un evento histórico
    con el año actual/moderno (ej. `1895–2025` en un caso de 1900).
    Devuelve una razón textual si es inválido, o `None` si es válido.
    """
    if not date_str or not str(date_str).strip():
        return None
    eff_current = current_year if current_year is not None else datetime.now(timezone.utc).year
    raw_years = [int(y) for y in re.findall(r"\b(1\d{3}|2\d{3})\b", str(date_str))]
    for ry in raw_years:
        if ry > eff_current:
            return f"archival date contains future year ({ry} > {eff_current}): {date_str!r}"
    bounds = _extract_year_bounds(str(date_str))
    if bounds is None:
        if len(raw_years) >= 2:
            bounds = (min(raw_years), max(raw_years))
        else:
            return None
    start_y, end_y = bounds
    ref_set = {int(y) for y in reference_years if isinstance(y, int)}

    if end_y > eff_current:
        return f"archival date contains future year ({end_y} > {eff_current}): {date_str!r}"
    if start_y != end_y:
        span = end_y - start_y
        # Caso típico de alucinación: evento histórico (< 1980) unido con año moderno (>= 2020), ej. 1895–2025
        if 0 < start_y < 1980 and end_y >= 2020 and end_y not in ref_set:
            return (
                f"hallucinated modern-end date range ({start_y}–{end_y}) in historical header: {date_str!r}"
            )
        if span > max_span_years and (not ref_set or (end_y not in ref_set)):
            return (
                f"implausibly wide date range ({start_y}–{end_y}, span={span}y > {max_span_years}y): {date_str!r}"
            )
    return None


def resolve_scene_date_truth(
    scene: Scene | None = None,
    *,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    evidence_bullets: Sequence[str] | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    segment_index: int = 0,
    language: str = "en",
) -> tuple[str, str]:
    """Fuente única de verdad temporal `(primary_year, date_label)` compartida por HUD, tarjeta y narración.

    1) Prioriza `scene.date_label` / `scene.primary_year` si están definidos en `02_script.json`.
    2) Luego prioriza el hito estructurado de `story_bible.scene_outline` para ese bloque puntual.
    3) Como fallback por regex sobre la narración, excluye códigos (`/`, `-`, `#`) y referencias
       editoriales/bibliográficas (`1859 translation`, `date stamp from 1941`), y solo devuelve
       un rango `A–B` cuando el texto expresa explícitamente inicio y fin del mismo evento.
    4) Solo si nada de lo anterior aporta fecha, cae al timeline / `fact_sheet` / `historical_card`.
    """
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    fs = blueprint.fact_sheet if blueprint is not None else None
    bc_lbl = t("era.bc", language)
    archival_record_lbl = t("labels.archival_record", language)

    if scene is not None:
        explicit_label = sanitize_archival_date(scene.date_label, language=language) if scene.date_label else ""
        explicit_year = sanitize_archival_date(scene.primary_year, language=language) if scene.primary_year else ""
        if explicit_label and validate_archival_date_range(explicit_label) is not None:
            explicit_label = ""
        if explicit_year and validate_archival_date_range(explicit_year) is not None:
            explicit_year = ""
        if explicit_label or explicit_year:
            date_label = explicit_label or explicit_year
            if explicit_year:
                primary_year = explicit_year
            else:
                bounds = _extract_year_bounds(date_label)
                if bounds is not None:
                    primary_year = (
                        f"{abs(bounds[0])} {bc_lbl}"
                        if bounds[0] < 0
                        else (f"{bounds[0]}–{bounds[1]}" if bounds[0] != bounds[1] else str(bounds[0]))
                    )
                else:
                    primary_year = date_label
            return primary_year, date_label

    raw_text = scene_text if scene_text is not None else (scene.narration_text if scene is not None else "")
    clean_narration = sanitize_display_text(raw_text, language=language, drop_heading_lines=False) if raw_text and raw_text.strip() else ""
    ch_title = chapter_title or (scene.chapter_title if scene is not None else None)

    # Prioridad 2: fecha estructurada del bloque puntual en `story_bible.scene_outline`
    # (verificando que no sea un código/año espurio `< 1500` cuando la narración sí tiene una fecha cronológica real)
    outline_dt = _resolve_outline_milestone_date(effective_bible, scene=scene, chapter_title=ch_title, language=language)
    if outline_dt:
        bounds = _extract_year_bounds(outline_dt)
        narration_years = extract_chronological_years(clean_narration, exclude_contextual_mentions=True) if clean_narration else []
        outline_is_spurious = bool(
            bounds is not None
            and bounds[0] == bounds[1]
            and 0 < bounds[0] < 1500
            and narration_years
            and bounds[0] not in narration_years
        )
        if not outline_is_spurious:
            if bounds is not None and bounds[0] > 0:
                if bounds[0] == bounds[1]:
                    upgraded = _upgrade_year_to_full_date_from_text(bounds[0], clean_narration, language=language)
                    # Solo conservar el formato más específico (ej. DECEMBER 1, 1948 vs 1948)
                    if upgraded and len(outline_dt) <= 4:
                        return str(bounds[0]), upgraded
                    return str(bounds[0]), outline_dt
                rng = f"{bounds[0]}–{bounds[1]}"
                return rng, rng
            return outline_dt, outline_dt

    # Prioridad 3: fallback seguro sobre narración (y bullets solo si la narración no aporta fecha)
    candidate_texts: list[str] = []
    if clean_narration:
        candidate_texts.append(clean_narration)
    if evidence_bullets:
        bullets_joined = " ".join(
            sanitize_display_text(b, language=language, drop_heading_lines=False)
            for b in evidence_bullets
            if b and b.strip()
        )
        if bullets_joined:
            candidate_texts.append(bullets_joined)

    for text_source in candidate_texts:
        # 3a) Rango explícito inicio-fin del mismo evento ("Between 1940 and 1952", "entre 1948 y 1950", "1940–1952")
        explicit_rng = _extract_explicit_event_range(text_source)
        if explicit_rng is not None:
            rng_label = f"{explicit_rng[0]}–{explicit_rng[1]}"
            if validate_archival_date_range(rng_label) is None:
                return rng_label, rng_label

        # 3b) Años cronológicos reales (sin códigos 1171/7 ni citas editoriales/bibliográficas 1859/1941)
        bc_years = [-int(m.group(1)) for m in _BC_ERA_RE.finditer(text_source)]
        ad_years = extract_chronological_years(text_source, exclude_contextual_mentions=True)
        ordered_years: list[int] = []
        for y in bc_years + ad_years:
            if y not in ordered_years:
                ordered_years.append(y)

        if ordered_years:
            # Preferir la fecha completa (Mes Día, Año / D de mes de Año) más temprana de la acción principal
            for m_dt in _DATE_MONTH_RE.finditer(text_source):
                cand = sanitize_archival_date(m_dt.group(1), language=language)
                cand_bounds = _extract_year_bounds(cand)
                if cand and cand_bounds is not None and cand_bounds[0] == cand_bounds[1] and cand_bounds[0] in ordered_years:
                    yr = cand_bounds[0]
                    yr_str = f"{abs(yr)} {bc_lbl}" if yr < 0 else str(yr)
                    return yr_str, cand.upper()
            # Sin fecha completa: tomar el año principal (primer año cronológico de la acción del bloque),
            # NUNCA fabricar un rango "A–B" uniendo años desconectados.
            primary = ordered_years[0]
            yr_str = f"{abs(primary)} {bc_lbl}" if primary < 0 else str(primary)
            return yr_str, yr_str

    timeline_entries = extract_distinct_timeline_entries(
        blueprint=blueprint,
        historical_card=historical_card,
        story_bible=effective_bible,
        language=language,
    )
    if timeline_entries:
        active_tl_idx = resolve_active_timeline_index(
            timeline_entries,
            scene_text=raw_text or None,
            chapter_title=ch_title,
            story_bible=effective_bible,
            segment_index=segment_index,
        )
        dt = timeline_entries[active_tl_idx][0]
        bounds = _extract_year_bounds(dt)
        yr_s = (
            (f"{bounds[0]}–{bounds[1]}" if bounds[0] != bounds[1] else str(bounds[0]))
            if bounds and bounds[0] > 0
            else dt
        )
        return yr_s, dt

    raw_fallback = (
        (effective_bible.canonical_timeframe if effective_bible is not None else None)
        or (fs.real_year if fs is not None and fs.real_year else None)
        or (historical_card.real_year if historical_card is not None and historical_card.real_year else None)
        or (historical_card.thumbnail_date_label if historical_card is not None else None)
        or (historical_card.exact_period if historical_card is not None else None)
        or archival_record_lbl
    )
    cleaned_fb = sanitize_archival_date(raw_fallback, language=language) or archival_record_lbl
    bounds = _extract_year_bounds(cleaned_fb)
    yr_s = (
        (f"{bounds[0]}–{bounds[1]}" if bounds[0] != bounds[1] else str(bounds[0]))
        if bounds and bounds[0] > 0
        else cleaned_fb
    )
    return yr_s, cleaned_fb


def build_diegetic_card_title(
    *,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    canonical_date: str | None = None,
    theme: str = "generic_archive",
    card_index: int = 0,
    language: str = "en",
) -> str:
    """Genera un título diegético completo (<= 5 palabras semánticas), sincronizado con `canonical_date` y sin truncar."""
    archival_record_lbl = t("labels.archival_record", language)
    date_str = (
        sanitize_archival_date(canonical_date, language=language)
        if canonical_date and canonical_date.strip()
        else resolve_scene_date_truth(
            scene_text=scene_text,
            chapter_title=chapter_title,
            historical_card=historical_card,
            blueprint=blueprint,
            story_bible=story_bible,
            segment_index=card_index,
            language=language,
        )[1]
    )
    if date_str.upper() in {"ARCHIVAL RECORD", archival_record_lbl.upper()}:
        date_str = ""

    location_str = _extract_location_tag(
        historical_card=historical_card,
        blueprint=blueprint,
        theme=theme,
        language=language,
    )

    diegetic_chapter = clean_diegetic_chapter_title(chapter_title)
    if diegetic_chapter and is_truncated_or_broken_title(diegetic_chapter, max_words=5) is None:
        upper_ch = diegetic_chapter.upper()
        # Evitar contradiction de año entre `chapter_title` y `date_str`
        ch_bounds = _extract_year_bounds(upper_ch)
        dt_bounds = _extract_year_bounds(date_str)
        year_conflict = bool(
            ch_bounds and dt_bounds and not (dt_bounds[0] <= ch_bounds[0] <= dt_bounds[1] and dt_bounds[0] <= ch_bounds[1] <= dt_bounds[1])
        )
        if not year_conflict:
            if date_str and date_str not in upper_ch and len(upper_ch) + len(date_str) + 3 <= 54:
                return f"{upper_ch} · {date_str}"
            if len(upper_ch) <= 54:
                return upper_ch

    field_log_lbl = t("labels.field_log", language)
    # Prohibido hacer slicing de `matched_entry.split()[:4]`: usar siempre campos estructurados cortos y completos.
    if date_str and location_str and location_str not in date_str and len(location_str.split()) <= 4:
        return f"{date_str} · {location_str}"
    if date_str:
        return f"{field_log_lbl} · {date_str}"
    if location_str and len(location_str.split()) <= 4:
        return f"{field_log_lbl} · {location_str}"
    return t("labels.archival_field_log", language)


_NETWORK_NODE_GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "launch", "acquisition", "discovery", "mystery", "history", "story", "record", "records",
        "report", "reports", "chapter", "scene", "evidence", "timeline", "archive", "vessel",
        "ship", "crew", "captain", "voyage", "journey", "construction", "origin", "legacy",
        "aftermath", "investigation", "incident", "event", "events", "period", "era", "century",
        "painting", "letter", "diary", "logbook", "harbor", "harbour", "port", "island", "bay",
        "sea", "ocean", "coast", "shore", "winter", "summer", "spring", "autumn", "fall",
        "north", "south", "east", "west", "early", "late", "mid", "the", "in", "on", "at",
        "by", "from", "after", "before", "during", "however", "meanwhile", "british", "american",
        "canadian", "french", "spanish", "english", "maritime", "atlantic", "pacific",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
    }
)

_MULTIWORD_ENTITY_RE = re.compile(
    r"\b([A-ZÁÉÍÓÚÜÑ][a-zA-ZÁÉÍÓÚÜÑáéíóúüñ']{1,}(?:\s+(?:[A-Z]\.|of|de|del|la|the|and|[A-ZÁÉÍÓÚÜÑ][a-zA-ZÁÉÍÓÚÜÑáéíóúüñ']{1,})){1,3})\b"
)

_QUOTE_FRAMING_OPENING_RE = re.compile(
    r"^(?:the\s+story\s+begins|our\s+story\s+begins|it\s+all\s+began|this\s+story\s+begins|"
    r"the\s+year\s+(?:is|was)\b|it\s+(?:is|was)\s+(?:the\s+year\s+)?(?:1\d{3}|20\d{2}|(?:january|february|march|april|may|june|july|august|september|october|november|december))|"
    r"in\s+the\s+year\s+(?:1\d{3}|20\d{2})\b|imagine\b|picture\s+(?:a|an|this|the)\b|"
    r"welcome\s+to\b|in\s+this\s+(?:episode|video|story)\b|"
    r"la\s+historia\s+comienza|todo\s+comenz[oó]|el\s+a[ñn]o\s+es\b|corre\s+el\s+a[ñn]o\b)",
    re.IGNORECASE,
)

_INTRO_NARRATIVE_BULLET_RE = re.compile(
    r"^(?:the\s+year\s+(?:is|was)\b|the\s+story\s+begins|our\s+story\s+begins|it\s+all\s+began|"
    r"this\s+story\s+begins|it\s+(?:is|was)\s+(?:a\s+)?(?:cold|dark|winter|stormy|quiet|bleak)\b|"
    r"imagine\b|picture\s+(?:a|an|this|the)\b|welcome\s+to\b|today\s+we\b|in\s+this\s+(?:episode|video|story)\b|"
    r"la\s+historia\s+comienza|todo\s+comenz[oó]|el\s+a[ñn]o\s+es\b|imagina\b|bienvenidos\b)",
    re.IGNORECASE,
)


def extract_network_topology_node_labels(
    *,
    chapter_title: str | None = None,
    scene_text: str | None = None,
    evidence_bullets: Sequence[str] | None = None,
    fact_sheet: Any | None = None,
    story_bible: Any | None = None,
    historical_card: Any | None = None,
    max_nodes: int = 5,
) -> list[str]:
    """Extrae etiquetas de entidades completas y tipadas para los nodos de `network_nodes`.

    Nunca parte entidades multi-palabra (`Nova Scotia`, `Mary Celeste`, `Spencer's Island`,
    `Richard W. Wright`) en nodos separados ni usa sustantivos genéricos (`Launch`, `Acquisition`).
    """
    scene_corpus = " ".join(
        p for p in (chapter_title or "", scene_text or "", " ".join(evidence_bullets or ())) if p
    )
    scene_corpus_l = scene_corpus.casefold()

    typed_pool: list[str] = []
    if fact_sheet is not None:
        for ent in getattr(fact_sheet, "entities", ()) or ():
            name = str(getattr(ent, "name", "") or "").strip()
            if name:
                typed_pool.append(name)
        for kp in getattr(fact_sheet, "key_people", ()) or ():
            name = str(kp or "").strip()
            if name:
                typed_pool.append(name)
    if story_bible is not None:
        for ent in getattr(story_bible, "canonical_entities", ()) or ():
            name = str(ent or "").strip()
            if name:
                typed_pool.append(name)
    if historical_card is not None:
        for ent in getattr(historical_card, "real_entities", ()) or ():
            name = str(getattr(ent, "name", "") or "").strip()
            if name:
                typed_pool.append(name)
        for kp in getattr(historical_card, "key_people", ()) or ():
            name = str(kp or "").strip()
            if name:
                typed_pool.append(name)

    def _is_valid_entity_label(raw: str) -> bool:
        cleaned = " ".join(raw.strip().strip(",.;:!?\"'()").split())
        if len(cleaned) < 3 or len(cleaned) > 48:
            return False
        words = cleaned.split()
        if len(words) == 1:
            return cleaned.casefold() not in _NETWORK_NODE_GENERIC_STOPWORDS
        # Rechazar frases donde todas las palabras son stopwords o empiezan/terminan con genéricos tipo "Amazon Launch"
        if words[-1].casefold() in _NETWORK_NODE_GENERIC_STOPWORDS and words[-1].casefold() not in {
            "island", "bay", "sea", "ocean", "harbor", "harbour", "port", "river", "strait", "cape", "mountain"
        }:
            return False
        if words[0].casefold() in _NETWORK_NODE_GENERIC_STOPWORDS and words[0].casefold() not in {"bay", "port", "cape", "mount", "fort", "saint", "san", "santa"}:
            return False
        return any(w.casefold() not in _NETWORK_NODE_GENERIC_STOPWORDS for w in words)

    selected: list[str] = []

    def _try_add(raw: str) -> None:
        cleaned = " ".join(raw.strip().strip(",.;:!?\"'()").split())
        if not _is_valid_entity_label(cleaned):
            return
        cand_l = cleaned.casefold()
        for idx, existing in enumerate(selected):
            ex_l = existing.casefold()
            if cand_l == ex_l or cand_l in ex_l:
                return
            if ex_l in cand_l:
                # Reemplazar subcadena parcial (ej. "Wright") por entidad completa ("Richard W. Wright")
                selected[idx] = cleaned
                return
        selected.append(cleaned)

    # 1) Entidades tipadas que aparecen literalmente en la escena activa
    for ent in typed_pool:
        if ent.casefold() in scene_corpus_l:
            _try_add(ent)
            if len(selected) >= max_nodes:
                return selected[:max_nodes]

    # 2) Entidades multi-palabra extraídas directamente de la escena activa (ej. "Spencer's Island", "Richard W. Wright")
    for m in _MULTIWORD_ENTITY_RE.finditer(scene_corpus):
        _try_add(m.group(1))
        if len(selected) >= max_nodes:
            return selected[:max_nodes]

    # 3) Fallback a entidades tipadas restantes del episodio (completas, sin partir palabras)
    for ent in typed_pool:
        _try_add(ent)
        if len(selected) >= max_nodes:
            return selected[:max_nodes]

    return selected[:max_nodes]


def validate_unique_quote_highlight(
    phrase: str,
    used_phrases: Sequence[str] | set[str] | None,
    *,
    max_overlap: float = 0.75,
) -> bool:
    """Validación determinística que bloquea duplicados exactos o cuasi-duplicados entre quote cards."""
    cleaned = " ".join((phrase or "").strip().split())
    if not cleaned:
        return False
    if not used_phrases:
        return True
    norm = cleaned.casefold().rstrip(".!?")
    for prev in used_phrases:
        prev_clean = " ".join((prev or "").strip().split())
        if not prev_clean:
            continue
        prev_norm = prev_clean.casefold().rstrip(".!?")
        if norm == prev_norm or norm in prev_norm or prev_norm in norm:
            return False
        if _bullet_token_overlap(cleaned, prev_clean) >= max_overlap:
            return False
    return True


def extract_quote_highlight_phrase(
    scene_text: str | None,
    *,
    evidence_bullets: Sequence[str] | None = None,
    chapter_title: str | None = None,
    max_words: int = 12,
    language: str = "en",
    segment_index: int = 0,
    exclude_phrases: Sequence[str] | set[str] | None = None,
    strict_unique: bool = False,
) -> str:
    """Extrae 1 frase corta o dato numérico clave de la escena activa (máx. 10–12 palabras) para `quote_highlight`.

    Evita frases genéricas de apertura ("The year is 1900", "The story begins in late 1860...") y, en segmentos
    posteriores (`segment_index > 0`), prioriza bullets o frases activas sin repetir tarjetas previas.
    Si `strict_unique=True` y ningún candidato es único frente a `exclude_phrases`, devuelve `""`.
    """
    excluded_list = [p for p in (exclude_phrases or ()) if p and p.strip()]
    scene_sentences: list[str] = []
    if scene_text and scene_text.strip():
        cleaned_text = sanitize_display_text(
            " ".join(scene_text.strip().split()),
            language=language,
            drop_heading_lines=False,
        )
        for sent in re.split(r"(?<=[.!?])\s+", cleaned_text):
            s = sent.strip()
            if s:
                scene_sentences.append(s)

    bullet_candidates: list[str] = []
    if evidence_bullets:
        for b in evidence_bullets:
            if b and b.strip():
                bullet_candidates.append(
                    sanitize_display_text(" ".join(b.strip().split()), language=language, drop_heading_lines=False)
                )

    # En segmentos posteriores (segment_index > 0), priorizar bullets de la escena activa y
    # oraciones posteriores a la apertura para no repetir la frase inicial en minutos posteriores.
    ordered_sentences = list(scene_sentences)
    if segment_index > 0 and len(ordered_sentences) > 1:
        rot = segment_index % len(ordered_sentences)
        if rot == 0:
            rot = 1
        ordered_sentences = ordered_sentences[rot:] + ordered_sentences[:rot]

    candidates = (bullet_candidates + ordered_sentences) if segment_index > 0 else (ordered_sentences + bullet_candidates)

    def _fit_clause(raw: str) -> str:
        words = raw.split()
        if 4 <= len(words) <= max_words and not _ends_with_dangling_word(raw):
            return raw.rstrip(" ,;:-—–")
        for clause in re.split(r"[;—–]|,\s+", raw):
            c = clause.strip().rstrip(" ,;:-—–")
            cw = c.split()
            if 4 <= len(cw) <= max_words and not _ends_with_dangling_word(c):
                return c
        if len(words) > max_words:
            kept = list(words[:max_words])
            while len(kept) > 4 and kept[-1].rstrip(",.;:!?—–-").casefold() in _LOCATION_DANGLING_WORDS:
                kept.pop()
            if len(kept) >= 4:
                return " ".join(kept).rstrip(" ,;:-—–")
        return ""

    def _is_acceptable(phrase: str, *, allow_framing: bool = False) -> bool:
        if not phrase:
            return False
        if not validate_unique_quote_highlight(phrase, excluded_list):
            return False
        if not allow_framing and _QUOTE_FRAMING_OPENING_RE.search(phrase):
            return False
        return True

    # 1) Priorizar oración/cláusula corta sin apertura genérica que conserve un dato numérico o año real
    for cand in candidates:
        if any(ch.isdigit() for ch in cand):
            fitted = _fit_clause(cand)
            if fitted and any(ch.isdigit() for ch in fitted) and _is_acceptable(fitted, allow_framing=False):
                return fitted

    # 2) Luego cualquier frase/cláusula declarativa limpia de la escena sin apertura genérica
    for cand in candidates:
        fitted = _fit_clause(cand)
        if _is_acceptable(fitted, allow_framing=False):
            return fitted

    # 3) Fallback permitiendo apertura si era la única frase disponible y NO es duplicada
    if not strict_unique:
        for cand in candidates:
            fitted = _fit_clause(cand)
            if _is_acceptable(fitted, allow_framing=True):
                return fitted

    # 4) Fallback al título diegético de la escena (solo si no está repetido)
    clean_ch = clean_diegetic_chapter_title(chapter_title)
    if clean_ch and _is_acceptable(clean_ch, allow_framing=False):
        return clean_ch
    if strict_unique:
        return ""
    return t("labels.archival_record", language)


def select_next_documentary_shot(
    text: str,
    *,
    segment_index: int,
    prev_shot: DocumentaryShotType | None = None,
    recent_shots: Sequence[DocumentaryShotType] | None = None,
    scene_shot_counts: dict[str, int] | None = None,
    scene_total_clips: int = 1,
    theme: str | None = None,
    theme_category: ThemeCategory | None = None,
    has_primary_quote: bool | None = None,
    distinct_date_count: int | None = None,
    has_numeric_data: bool | None = None,
) -> DocumentaryShotType:
    """Director visual anti-repetición para documentales.

    Reglas:
    1. Ningún template de B-roll puede repetirse de forma consecutiva (`cand != prev_shot`).
    2. Ningún template de B-roll puede superar el 30% (`MAX_BROLL_SCENE_SHARE`) del total de clips visuales de una escena.
    3. Alterna entre tarjetas de datos (`evidence_dossier`, `timeline_card`, `archival_ledger`) y distintos B-rolls
       procedurales según palabras clave semánticas del bloque.
    """
    lowered = (text or "").lower()
    recent_list = list(recent_shots or ())
    avoid_recent = set(recent_list)
    if prev_shot is not None:
        avoid_recent.add(prev_shot)

    resolved_category: ThemeCategory | None = theme_category
    if resolved_category is None and theme is not None:
        resolved_category = infer_theme_category(theme)

    allow_quote_shot = has_primary_quote if has_primary_quote is not None else bool(_QUOTED_TEXT_RE.search(text or ""))
    allow_chart_shot = has_numeric_data if has_numeric_data is not None else has_real_numeric_data(text or "")

    if resolved_category is not None:
        allowed_cycle = get_compatible_shot_types(
            resolved_category,
            has_primary_quote=allow_quote_shot,
            distinct_date_count=distinct_date_count,
            has_numeric_data=allow_chart_shot,
        )
    else:
        allowed_cycle = tuple(
            s
            for s in SHOT_CYCLE
            if (s != "transmission_excerpt" or allow_quote_shot)
            and (s != "timeline_card" or distinct_date_count is None or distinct_date_count >= 3)
            and (s != "atmospheric_chart" or allow_chart_shot)
        )

    counts = scene_shot_counts or {}
    # Tope <= 30% por escena para cualquier template de B-roll (mínimo 1 uso permitido en escenas de 1..3 clips)
    max_broll_uses = max(1, int(math.floor(max(1, scene_total_clips) * MAX_BROLL_SCENE_SHARE)))

    def _under_scene_cap(cand: DocumentaryShotType) -> bool:
        if cand in BROLL_PROCEDURAL_SHOT_TYPES:
            return counts.get(cand, 0) < max_broll_uses
        return True

    eligible = [s for s in allowed_cycle if s != prev_shot and _under_scene_cap(s)]
    if not eligible:
        eligible = [s for s in allowed_cycle if s != prev_shot]
    if not eligible:
        return allowed_cycle[0]

    # Alternancia entre tarjetas de datos (`evidence_dossier`, `timeline_card`, `archival_ledger`) y B-rolls procedurales
    consecutive_brolls = 0
    for past in reversed(recent_list):
        if past in BROLL_PROCEDURAL_SHOT_TYPES:
            consecutive_brolls += 1
        else:
            break

    prefer_data_card = prev_shot in BROLL_PROCEDURAL_SHOT_TYPES and consecutive_brolls >= 1
    prefer_broll = prev_shot in DATA_CARD_SHOT_TYPES

    if prefer_data_card:
        preferred = [s for s in eligible if s in DATA_CARD_SHOT_TYPES and s not in recent_list[-2:]]
        if not preferred:
            preferred = [s for s in eligible if s in DATA_CARD_SHOT_TYPES]
    elif prefer_broll:
        preferred = [s for s in eligible if s in BROLL_PROCEDURAL_SHOT_TYPES]
    else:
        preferred = list(eligible)

    pool = preferred or eligible

    # Ordenar por: (1) hits semánticos en `_SHOT_KEYWORDS`, (2) no repetido recientemente, (3) menor uso en la escena, (4) rotación
    def _rank(cand: DocumentaryShotType) -> tuple[int, int, int, int]:
        kws = _SHOT_KEYWORDS.get(cand, ())
        hits = sum(1 for kw in kws if kw in lowered)
        not_recent = 1 if cand not in avoid_recent else 0
        used_count = counts.get(cand, 0)
        rot_idx = (allowed_cycle.index(cand) - segment_index) % len(allowed_cycle)
        return (-hits, -not_recent, used_count, rot_idx)

    pool.sort(key=_rank)
    return pool[0]


def classify_documentary_shot(
    text: str,
    *,
    segment_index: int,
    prev_shot: DocumentaryShotType | None = None,
    recent_shots: tuple[DocumentaryShotType, ...] | list[DocumentaryShotType] | None = None,
    theme: str | None = None,
    theme_category: ThemeCategory | None = None,
    has_primary_quote: bool | None = None,
    distinct_date_count: int | None = None,
    has_numeric_data: bool | None = None,
) -> DocumentaryShotType:
    """Elige el tipo de plano documental acorde al párrafo, categoría temática, citas, fechas y datos numéricos."""
    lowered = text.lower()
    avoid_recent = set(recent_shots or ())
    if prev_shot is not None:
        avoid_recent.add(prev_shot)

    resolved_category: ThemeCategory | None = theme_category
    if resolved_category is None and theme is not None:
        resolved_category = infer_theme_category(theme)

    allow_quote_shot = has_primary_quote if has_primary_quote is not None else bool(_QUOTED_TEXT_RE.search(text))
    allow_chart_shot = has_numeric_data if has_numeric_data is not None else has_real_numeric_data(text)

    if resolved_category is not None:
        allowed_cycle = get_compatible_shot_types(
            resolved_category,
            has_primary_quote=allow_quote_shot,
            distinct_date_count=distinct_date_count,
            has_numeric_data=allow_chart_shot,
        )
    else:
        allowed_cycle = tuple(
            s
            for s in SHOT_CYCLE
            if (s != "transmission_excerpt" or allow_quote_shot)
            and (s != "timeline_card" or distinct_date_count is None or distinct_date_count >= 3)
            and (s != "atmospheric_chart" or allow_chart_shot)
        )
    allowed_set = set(allowed_cycle)

    scores: list[tuple[int, DocumentaryShotType]] = []
    for shot_type, keywords in _SHOT_KEYWORDS.items():
        if shot_type not in allowed_set:
            continue
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > 0:
            scores.append((hits, shot_type))

    if scores:
        scores.sort(key=lambda item: (-item[0], item[1]))
        for _, candidate in scores:
            if candidate not in avoid_recent:
                return candidate

    # Rotación sobre los planos compatibles priorizando los que no aparecieron en la ventana reciente.
    for offset in range(len(allowed_cycle)):
        candidate = allowed_cycle[(segment_index + offset) % len(allowed_cycle)]
        if candidate not in avoid_recent:
            return candidate
    chosen = allowed_cycle[segment_index % len(allowed_cycle)]
    if chosen == prev_shot and len(allowed_cycle) > 1:
        chosen = allowed_cycle[(segment_index + 1) % len(allowed_cycle)]
    return chosen


def extract_documentary_overlay(
    narration_text: str,
    *,
    scene: Scene | None = None,
    canonical_date_override: str | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    used_overlays: set[str] | None = None,
    used_excerpts: set[str] | None = None,
    chapter_title: str | None = None,
    chapter_changed: bool = False,
    theme: str = "generic_archive",
    segment_index: int = 0,
    language: str = "en",
) -> DocumentaryOverlay | None:
    """Extrae una placa minimalista para el HUD `ARCHIVE LOG` / `REGISTRO DE ARCHIVO` desde la misma fuente temporal."""
    cleaned = sanitize_display_text(" ".join(narration_text.strip().split()), language=language, drop_heading_lines=False)
    seen = used_overlays if used_overlays is not None else set()
    seen_excerpts = used_excerpts if used_excerpts is not None else set()
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    archive_log_lbl = t("labels.archive_log", language)
    archival_record_lbl = t("labels.archival_record", language)
    radio_tx_lbl = t("labels.radio_transmission", language)

    location = resolve_scene_location(
        scene=scene,
        scene_text=cleaned or None,
        chapter_title=chapter_title,
        evidence_bullets=scene.evidence_bullets if scene is not None else None,
        story_bible=effective_bible,
        historical_card=historical_card,
        blueprint=blueprint,
        theme=theme,
        language=language,
        max_chars=MAX_CARD_LOCATION_CHARS,
    ).upper()

    # Fuente única de verdad temporal para el HUD (coincide 100% con la tarjeta y la narración)
    explicit_scene_date = (
        sanitize_archival_date(canonical_date_override, language=language)
        if canonical_date_override and canonical_date_override.strip()
        else (
            sanitize_archival_date(scene.date_label or scene.primary_year, language=language)
            if scene is not None and (scene.date_label or scene.primary_year)
            else ""
        )
    )
    unified_date = explicit_scene_date or resolve_scene_date_truth(
        scene=scene,
        scene_text=cleaned or None,
        chapter_title=chapter_title,
        evidence_bullets=scene.evidence_bullets if scene is not None else None,
        historical_card=historical_card,
        blueprint=blueprint,
        story_bible=effective_bible,
        segment_index=segment_index,
        language=language,
    )[1]
    if unified_date.upper() in {"ARCHIVAL RECORD", archival_record_lbl.upper()}:
        unified_date = ""

    if cleaned:
        quote_match = _QUOTED_TEXT_RE.search(cleaned)
        if quote_match:
            quote_raw = " ".join(quote_match.group(1).strip().split())
            q_norm = quote_raw.casefold()
            key = f"quote:{q_norm}"
            if key not in seen and q_norm not in seen_excerpts:
                seen.add(key)
                seen_excerpts.add(q_norm)
                label = radio_tx_lbl if _RADIO_HINT_RE.search(cleaned) else archival_record_lbl
                return DocumentaryOverlay(
                    kind="quote",
                    primary_text=f'"{quote_raw}"',
                    secondary_text=label,
                )

    # En cada cambio de capítulo o ubicación, refrescar el HUD con título diegético real y completo
    if chapter_changed:
        diegetic_chapter = clean_diegetic_chapter_title(chapter_title)
        if diegetic_chapter and is_truncated_or_broken_title(diegetic_chapter, max_words=5) is None:
            primary = diegetic_chapter.upper()[:52]
        else:
            primary = build_diegetic_card_title(
                scene_text=cleaned,
                chapter_title=None,
                historical_card=historical_card,
                blueprint=blueprint,
                story_bible=effective_bible,
                canonical_date=unified_date or None,
                theme=theme,
                card_index=segment_index,
                language=language,
            )[:52]

        date_badge = unified_date
        secondary = archive_log_lbl
        if date_badge and location:
            secondary = f"{archive_log_lbl} · {date_badge} · {location}"
        elif location:
            secondary = f"{archive_log_lbl} · {location}"
        elif date_badge:
            secondary = f"{archive_log_lbl} · {date_badge}"

        key = f"chapter:{primary.casefold()}"
        if key not in seen:
            seen.add(key)
            return DocumentaryOverlay(
                kind="dateline",
                primary_text=primary,
                secondary_text=secondary[:64],
            )

    # Sin cambio de capítulo: emitir placa de fecha solo si existe fecha explícita/verificada en el segmento
    if cleaned:
        verified_dates = _collect_verified_dates(
            historical_card=historical_card,
            blueprint=blueprint,
            story_bible=effective_bible,
            language=language,
        )
        text_has_date = bool(
            _DATE_MONTH_RE.search(cleaned)
            or extract_chronological_years(cleaned, exclude_contextual_mentions=True)
        )
        date_str = ""
        if explicit_scene_date:
            date_str = explicit_scene_date
        elif text_has_date:
            if verified_dates:
                # Validar que al menos un año de la fecha unificada pertenezca al rango/lista verificada del episodio
                verified_years: list[int] = []
                for vd in verified_dates:
                    vb = _extract_year_bounds(vd)
                    if vb is not None:
                        verified_years.extend([vb[0], vb[1]])
                u_bounds = _extract_year_bounds(unified_date)
                if verified_years and u_bounds is not None:
                    v_lo, v_hi = min(verified_years), max(verified_years)
                    if v_lo <= u_bounds[0] <= v_hi or v_lo <= u_bounds[1] <= v_hi:
                        date_str = unified_date
                else:
                    date_str = _resolve_verified_date_from_text(
                        cleaned,
                        historical_card=historical_card,
                        blueprint=blueprint,
                        story_bible=effective_bible,
                        language=language,
                    )
            else:
                date_str = unified_date

        if date_str:
            primary = f"{date_str} · {location}" if location and location not in date_str else date_str
            key = f"date:{primary.casefold()}"
            if key not in seen:
                seen.add(key)
                return DocumentaryOverlay(
                    kind="dateline",
                    primary_text=primary,
                    secondary_text=archive_log_lbl,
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

    elif theme == "volcanic_climate":
        # Silueta volcánica / caldera con columna de ceniza estratosférica y resplandor cálido en la cumbre
        _draw_radial_glow(canvas, fx, hy - int(h * 0.28), w * 0.30, rim_rgb, glow_strength)
        # Columna / nube de ceniza estratosférica
        plume_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(plume_layer)
        plume_blobs = (
            (0.0, -0.34, 0.08, 0.06),
            (-0.04, -0.42, 0.14, 0.07),
            (0.06, -0.45, 0.18, 0.08),
            (-0.08, -0.50, 0.22, 0.07),
            (0.10, -0.52, 0.24, 0.07),
        )
        for ox, oy, rx_r, ry_r in plume_blobs:
            bx = fx + int(w * ox)
            by = hy + int(h * oy)
            rx = int(w * rx_r)
            ry = int(h * ry_r)
            pdraw.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=(28, 30, 36, 145))
        canvas.alpha_composite(plume_layer.filter(ImageFilter.GaussianBlur(radius=max(10, w // 64))))

        # Cono volcánico / caldera principal
        caldera_pts = [
            (0, hy),
            (fx - int(w * 0.28), hy - int(h * 0.09)),
            (fx - int(w * 0.14), hy - int(h * 0.21)),
            (fx - int(w * 0.045), hy - int(h * 0.30)),
            (fx, hy - int(h * 0.275)),
            (fx + int(w * 0.048), hy - int(h * 0.30)),
            (fx + int(w * 0.16), hy - int(h * 0.19)),
            (fx + int(w * 0.30), hy - int(h * 0.08)),
            (w, hy),
        ]
        draw.polygon(caldera_pts, fill=sil)
        draw.line(caldera_pts[2:7], fill=rim, width=2)
        # Borde de caldera incandescente tenue
        draw.arc(
            [fx - int(w * 0.055), hy - int(h * 0.32), fx + int(w * 0.055), hy - int(h * 0.26)],
            195,
            345,
            fill=(242, 146, 56, min(230, glow_strength + 40)),
            width=3,
        )
        # Partículas de ceniza en suspensión
        ash_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        adraw = ImageDraw.Draw(ash_layer)
        rng_a = random.Random(variant * 83 + 19)
        for _ in range(65):
            ax = rng_a.randint(0, w - 1)
            ay = rng_a.randint(0, hy)
            ar = rng_a.choice((1, 1, 2))
            adraw.ellipse([ax - ar, ay - ar, ax + ar, ay + ar], fill=(210, 198, 182, rng_a.randint(35, 95)))
        canvas.alpha_composite(ash_layer)

    elif theme == "cabin_woods":
        # Cabaña de madera entre pinos nocturnos con ventana cálida de brasas y humo suave
        _draw_radial_glow(canvas, fx, hy - int(h * 0.12), w * 0.26, rim_rgb, glow_strength)
        # Colina suave + pinos de fondo
        rng_c = random.Random(variant * 67 + 23)
        for i in range(16):
            tx = int(w * (0.03 + i * 0.064))
            if abs(tx - fx) < int(w * 0.10):
                continue
            th = int(h * rng_c.uniform(0.14, 0.30))
            tw = int(w * rng_c.uniform(0.022, 0.038))
            draw.polygon([(tx - tw, hy), (tx, hy - th), (tx + tw, hy)], fill=sil)

        # Cuerpo de la cabaña y techo a dos aguas
        cw = int(w * 0.14)
        ch = int(h * 0.115)
        cx0 = fx - cw // 2
        cx1 = fx + cw // 2
        roof_y = hy - ch
        peak_y = roof_y - int(h * 0.075)
        draw.rectangle([cx0, roof_y, cx1, hy], fill=sil, outline=rim)
        draw.polygon(
            [(cx0 - int(w * 0.018), roof_y + 2), (fx, peak_y), (cx1 + int(w * 0.018), roof_y + 2)],
            fill=sil,
            outline=rim,
        )
        # Chimenea y voluta suave de humo
        chim_x = fx + int(cw * 0.24)
        chim_w = max(8, int(w * 0.015))
        draw.rectangle([chim_x, peak_y - int(h * 0.02), chim_x + chim_w, roof_y], fill=sil)
        smoke_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(smoke_layer)
        for s_i in range(4):
            sx = chim_x + chim_w // 2 + int(w * (0.012 * s_i))
            sy = peak_y - int(h * (0.04 + s_i * 0.038))
            sr = int(w * (0.012 + s_i * 0.008))
            sdraw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(168, 178, 194, max(16, 48 - s_i * 9)))
        canvas.alpha_composite(smoke_layer.filter(ImageFilter.GaussianBlur(radius=max(6, w // 90))))

        # Ventana cálida dividida en 4 paneles (luz de hogar/brasas)
        win_w = int(cw * 0.28)
        win_h = int(ch * 0.42)
        wx0 = fx - win_w // 2
        wy0 = roof_y + int(ch * 0.28)
        draw.rectangle([wx0, wy0, wx0 + win_w, wy0 + win_h], fill=(246, 186, 98, 232))
        draw.line([(wx0 + win_w // 2, wy0), (wx0 + win_w // 2, wy0 + win_h)], fill=sil, width=2)
        draw.line([(wx0, wy0 + win_h // 2), (wx0 + win_w, wy0 + win_h // 2)], fill=sil, width=2)
        _draw_mist_bands(canvas, y_ratios=(horizon_ratio - 0.02, horizon_ratio + 0.04), color=(138, 158, 184), alpha=32)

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
        if channel_mode != "sleep_history":
            # Silueta sobria de archivo documental para entornos boscosos (sin árbol/linterna de Sleep History)
            _draw_radial_glow(canvas, fx, hy - int(h * 0.18), w * 0.26, rim_rgb, glow_strength)
            ridge_pts = [
                (0, hy + int(h * 0.02)),
                (int(w * 0.16), hy - int(h * 0.07)),
                (int(w * 0.36), hy - int(h * 0.11)),
                (fx, hy - int(h * 0.08)),
                (int(w * 0.78), hy - int(h * 0.13)),
                (w, hy - int(h * 0.05)),
                (w, h),
                (0, h),
            ]
            draw.polygon(ridge_pts, fill=sil)
            draw.line(ridge_pts[1:-2], fill=(*rim_rgb, max(50, glow_strength // 2)), width=2)
            # Curvas topográficas sutiles de mapa archivístico
            for k in range(3):
                off_y = int(h * (0.04 + k * 0.035))
                contour = [(px, py + off_y) for px, py in ridge_pts[1:-2]]
                draw.line(contour, fill=(*rim_rgb, max(28, 64 - k * 14)), width=1)
            _draw_mist_bands(canvas, y_ratios=(horizon_ratio - 0.02, horizon_ratio + 0.04), color=(140, 168, 198), alpha=32)
        else:
            # Bosque/isla brumosa nocturna exclusiva de Sleep History: colina suave, árboles orgánicos y linterna cálida
            _draw_radial_glow(canvas, fx, hy - int(h * 0.18), w * 0.28, rim_rgb, glow_strength)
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

            # Arboleda orgánica en segundo plano (sin triángulos idénticos)
            rng_f = random.Random(variant * 71 + 29)
            for i in range(15):
                tx = int(w * (0.04 + i * 0.068)) + rng_f.randint(-int(w * 0.012), int(w * 0.012))
                if abs(tx - fx) < int(w * 0.09):
                    continue
                th = int(h * rng_f.uniform(0.12, 0.27))
                tw = int(w * rng_f.uniform(0.022, 0.040))
                _draw_organic_tree_silhouette(draw, tx, hy, th, tw, fill=sil, rng=rng_f)

            # Gran árbol roble / copa orgánica en el punto focal (SIN borde/stroke claro en el tronco)
            trunk_w = max(8, int(w * 0.022))
            trunk_top = hy - int(h * 0.24)
            draw.polygon(
                [
                    (fx - int(trunk_w * 0.95), hy),
                    (fx - int(trunk_w * 0.52), hy - int(h * 0.11)),
                    (fx - int(trunk_w * 0.42), trunk_top),
                    (fx + int(trunk_w * 0.42), trunk_top),
                    (fx + int(trunk_w * 0.56), hy - int(h * 0.10)),
                    (fx + int(trunk_w * 0.95), hy),
                ],
                fill=sil,
            )
            # Ramas principales
            draw.line([(fx, trunk_top + int(h * 0.04)), (fx - int(w * 0.07), trunk_top - int(h * 0.06))], fill=sil, width=max(4, trunk_w // 2))
            draw.line([(fx, trunk_top + int(h * 0.03)), (fx + int(w * 0.075), trunk_top - int(h * 0.05))], fill=sil, width=max(4, trunk_w // 2))
            # Copa frondosa en capas sin bordes duros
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
        # Fallback sereno para Sleep History: colinas nocturnas con arboleda orgánica y luz cálida de hogar
        _draw_radial_glow(canvas, fx, hy - int(h * 0.16), w * 0.28, rim_rgb, glow_strength)
        ridge = [
            (0, hy),
            (int(w * 0.20), hy - int(h * 0.09)),
            (fx - int(w * 0.14), hy - int(h * 0.14)),
            (fx + int(w * 0.08), hy - int(h * 0.08)),
            (w, hy - int(h * 0.11)),
            (w, hy),
        ]
        draw.polygon(ridge, fill=sil)
        rng_sh = random.Random(variant * 43 + 7)
        for i in range(12):
            tx = int(w * (0.06 + i * 0.082)) + rng_sh.randint(-int(w * 0.015), int(w * 0.015))
            th = int(h * rng_sh.uniform(0.08, 0.20))
            tw = int(w * rng_sh.uniform(0.020, 0.034))
            _draw_organic_tree_silhouette(draw, tx, hy, th, tw, fill=sil, rng=rng_sh)
        _draw_mist_bands(canvas, y_ratios=(horizon_ratio - 0.03, horizon_ratio + 0.03), color=(132, 154, 186), alpha=30)

    else:
        # Fallback sobrio de archivo documental: astrolabio/rosa de los vientos + horizonte nocturno
        # (nunca rectángulo vacío con líneas placeholder sin texto)
        _draw_radial_glow(canvas, fx, hy - int(h * 0.22), w * 0.26, rim_rgb, glow_strength)
        ridge = [
            (0, hy),
            (int(w * 0.22), hy - int(h * 0.08)),
            (fx - int(w * 0.10), hy - int(h * 0.15)),
            (fx + int(w * 0.14), hy - int(h * 0.10)),
            (w, hy - int(h * 0.06)),
            (w, hy),
        ]
        draw.polygon(ridge, fill=sil)
        draw.line(ridge[1:-1], fill=(*rim_rgb, max(55, glow_strength // 2)), width=2)
        cy_c = hy - int(h * 0.25)
        cr = int(min(w, h) * 0.16)
        draw.ellipse([fx - cr, cy_c - cr, fx + cr, cy_c + cr], outline=rim, width=2)
        draw.ellipse([fx - int(cr * 0.72), cy_c - int(cr * 0.72), fx + int(cr * 0.72), cy_c + int(cr * 0.72)], outline=(*rim_rgb, 95), width=1)
        draw.line([(fx - cr, cy_c), (fx + cr, cy_c)], fill=(*rim_rgb, 110), width=1)
        draw.line([(fx, cy_c - cr), (fx, cy_c + cr)], fill=(*rim_rgb, 110), width=1)
        draw.polygon([(fx, cy_c - cr), (fx - 8, cy_c), (fx + 8, cy_c)], fill=rim)
        draw.polygon([(fx, cy_c + cr), (fx - 6, cy_c), (fx + 6, cy_c)], fill=(*rim_rgb, 95))

    canvas.alpha_composite(layer)


def _draw_organic_tree_silhouette(
    draw: ImageDraw.ImageDraw,
    tx: int,
    hy: int,
    tree_h: int,
    tree_w: int,
    *,
    fill: tuple[int, int, int, int],
    rng: random.Random,
) -> None:
    """Dibuja una silueta orgánica de árbol con follaje multicapa asimétrico (sin triángulos idénticos)."""
    # Tronco delgado natural sin contorno blanco
    trunk_w = max(2, int(tree_w * 0.18))
    trunk_h = max(4, int(tree_h * 0.24))
    draw.rectangle([tx - trunk_w // 2, hy - trunk_h, tx + max(1, trunk_w // 2), hy + 2], fill=fill)

    # Capas irregulares de copa/ramaje con variaciones de ancho, inclinación y redondeo
    lean = rng.uniform(-0.14, 0.14)
    tiers = rng.randint(4, 6)
    for t in range(tiers):
        frac = t / float(max(1, tiers - 1))
        cy = hy - int(tree_h * (0.20 + frac * 0.72))
        cx = tx + int(tree_w * lean * frac) + rng.randint(-max(1, tree_w // 10), max(1, tree_w // 10))
        rx = max(4, int(tree_w * (1.05 - frac * 0.68) * rng.uniform(0.84, 1.18)))
        ry = max(4, int(tree_h * (0.19 - frac * 0.06) * rng.uniform(0.85, 1.20)))
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)
        # Brote lateral asimétrico para romper simetría geométrica
        side_x = cx + int(rx * rng.uniform(-0.55, 0.55))
        side_y = cy + int(ry * rng.uniform(-0.25, 0.35))
        srx = max(3, int(rx * rng.uniform(0.45, 0.72)))
        sry = max(3, int(ry * rng.uniform(0.50, 0.80)))
        draw.ellipse([side_x - srx, side_y - sry, side_x + srx, side_y + sry], fill=fill)


# ---------------------------------------------------------------------------
# 1. Placas documentales variadas (archive_documentary)
# ---------------------------------------------------------------------------


def _wrap_text_lines(text: str, max_chars: int, max_lines: int = 3) -> list[str]:
    """Envuelve texto por palabras sin truncarlo con `...`."""
    words = " ".join(text.strip().split()).split()
    if not words:
        return []
    limit = max(8, max_chars)
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= limit or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) <= max_lines:
        return lines
    # Si supera `max_lines`, re-distribuir equilibradamente sin truncar ni agregar "..."
    total_len = len(" ".join(words))
    target_chars = max(limit, math.ceil(total_len / float(max(1, max_lines))) + 4)
    balanced: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= target_chars or not cur or len(balanced) >= max_lines - 1:
            cur = cand
        else:
            balanced.append(cur)
            cur = w
    if cur:
        balanced.append(cur)
    return balanced


def _fit_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_candidates: tuple[str, ...],
    *,
    start_size: int,
    min_size: int,
    max_width_px: int,
    max_height_px: int,
    line_spacing_ratio: float = 1.28,
) -> tuple[list[str], ImageFont.ImageFont | ImageFont.FreeTypeFont, int]:
    """Ajusta tamaño de fuente y word-wrap por píxeles para que todo el texto quepa sin truncar."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        font = _load_ttf(font_candidates, start_size)
        return [], font, int(round(start_size * line_spacing_ratio))

    words = cleaned.split()
    best_lines: list[str] = [cleaned]
    best_font = _load_ttf(font_candidates, min_size)
    best_step = max(12, int(round(min_size * line_spacing_ratio)))

    size = start_size
    while size >= min_size:
        font = _load_ttf(font_candidates, size)
        lines: list[str] = []
        cur = ""
        for word in words:
            cand = f"{cur} {word}".strip()
            bbox = draw.textbbox((0, 0), cand, font=font)
            if (bbox[2] - bbox[0]) <= max_width_px or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)

        line_h = max(10, int(round(size * line_spacing_ratio)))
        total_h = line_h * len(lines)
        widest = max((draw.textbbox((0, 0), ln, font=font)[2] for ln in lines), default=0)
        best_lines, best_font, best_step = lines, font, line_h
        if total_h <= max_height_px and widest <= max_width_px:
            return lines, font, line_h
        size -= max(1, (start_size - min_size) // 6 or 1)

    return best_lines, best_font, best_step


def _build_dynamic_card_header(
    *,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    chapter_title: str | None = None,
    theme: str = "generic_archive",
    fallback_suffix: str = "",
    scene_date_override: str | None = None,
    language: str = "en",
) -> str:
    """Construye un encabezado/subtítulo dinámico exclusivamente desde el JSON del guion/blueprint."""
    parts: list[str] = []
    if blueprint is not None and blueprint.working_topic.strip():
        parts.append(blueprint.working_topic.strip().upper())
    elif historical_card is not None and historical_card.specific_location.strip():
        parts.append(historical_card.specific_location.strip().upper())
    else:
        diegetic = clean_diegetic_chapter_title(chapter_title)
        if diegetic:
            parts.append(diegetic.upper())
        else:
            parts.append(
                t("labels.archival_field", language)
                if is_spanish_language(language)
                else theme.replace("_", " ").upper()
            )

    period_or_loc = ""
    if scene_date_override and scene_date_override.strip():
        period_or_loc = sanitize_archival_date(scene_date_override, language=language).upper()
    elif historical_card is not None and historical_card.thumbnail_date_label.strip():
        period_or_loc = sanitize_archival_date(historical_card.thumbnail_date_label, language=language).upper()
    elif historical_card is not None and historical_card.exact_period.strip():
        period_or_loc = sanitize_archival_date(historical_card.exact_period, language=language).upper()
    elif blueprint is not None and blueprint.era_and_setting.strip():
        period_or_loc = blueprint.era_and_setting.strip().upper()

    if period_or_loc and period_or_loc not in parts[0]:
        parts.append(period_or_loc)
    elif fallback_suffix and fallback_suffix.upper() not in parts[0]:
        parts.append(fallback_suffix.upper())

    return "  ·  ".join(parts)


_ARCHIVAL_ISO_JAN1_RE = re.compile(r"\b(\d{4})-01-01\b")
_ARCHIVAL_ISO_FULL_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_ARCHIVAL_ISO_YM_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])(?:-00)?$")
_ARCHIVAL_EN_MDY_RE = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),?\s+(\d{3,4})$",
    re.IGNORECASE,
)
_ARCHIVAL_EN_DMY_RE = re.compile(
    r"^(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)"
    r",?\s+(\d{3,4})$",
    re.IGNORECASE,
)
_ARCHIVAL_EN_MY_RE = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December)"
    r",?\s+(\d{3,4})$",
    re.IGNORECASE,
)
_ARCHIVAL_MONTHS: dict[str, str] = {
    "01": "JANUARY",
    "02": "FEBRUARY",
    "03": "MARCH",
    "04": "APRIL",
    "05": "MAY",
    "06": "JUNE",
    "07": "JULY",
    "08": "AUGUST",
    "09": "SEPTEMBER",
    "10": "OCTOBER",
    "11": "NOVEMBER",
    "12": "DECEMBER",
}
_EN_MONTH_TO_NUM: dict[str, int] = {v.lower(): int(k) for k, v in _ARCHIVAL_MONTHS.items()}
DEFAULT_EVIDENCE_CARD_TEMPLATE = Path(__file__).resolve().parent.parent / "templates" / "cards" / "evidence_card.html"


def sanitize_archival_date(raw_date: str | None, *, language: str = "en") -> str:
    """Formatea fechas documentales localizadas eliminando placeholders `YYYY-01-01`.

    - En inglés (`en`): `"1966-08-20"` -> `"AUGUST 20, 1966"`, `"1966-08-01"` / `"1966-08"` -> `"AUGUST 1966"`.
    - En español (`es` / `es-419` / `es-AR`): `"1948-12-01"` -> `"1 DE DICIEMBRE DE 1948"`,
      `"1966-08"` -> `"AGOSTO DE 1966"`, `"December 1, 1948"` -> `"1 DE DICIEMBRE DE 1948"`.
    """
    if not raw_date or not raw_date.strip():
        return ""
    cleaned = " ".join(raw_date.strip().split())
    cleaned = _ARCHIVAL_ISO_JAN1_RE.sub(r"\1", cleaned)
    is_es = is_spanish_language(language)

    m_full = _ARCHIVAL_ISO_FULL_RE.match(cleaned)
    if m_full:
        year, month, day = m_full.group(1), m_full.group(2), m_full.group(3)
        if not is_es and day == "01":
            return format_localized_date(year, int(month), None, language=language, uppercase=True)
        return format_localized_date(year, int(month), int(day), language=language, uppercase=True)

    m_ym = _ARCHIVAL_ISO_YM_RE.match(cleaned)
    if m_ym:
        year, month = m_ym.group(1), m_ym.group(2)
        return format_localized_date(year, int(month), None, language=language, uppercase=True)

    if is_es:
        m_en_mdy = _ARCHIVAL_EN_MDY_RE.match(cleaned)
        if m_en_mdy:
            m_num = _EN_MONTH_TO_NUM.get(m_en_mdy.group(1).lower())
            if m_num:
                return format_localized_date(m_en_mdy.group(3), m_num, int(m_en_mdy.group(2)), language="es", uppercase=True)
        m_en_dmy = _ARCHIVAL_EN_DMY_RE.match(cleaned)
        if m_en_dmy:
            m_num = _EN_MONTH_TO_NUM.get(m_en_dmy.group(2).lower())
            if m_num:
                return format_localized_date(m_en_dmy.group(3), m_num, int(m_en_dmy.group(1)), language="es", uppercase=True)
        m_en_my = _ARCHIVAL_EN_MY_RE.match(cleaned)
        if m_en_my:
            m_num = _EN_MONTH_TO_NUM.get(m_en_my.group(1).lower())
            if m_num:
                return format_localized_date(m_en_my.group(2), m_num, None, language="es", uppercase=True)
        cleaned = re.sub(r"\b(\d{1,4})\s*(?:B\.?C\.?E?\.?)\b", r"\1 A. C.", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(\d{1,4})\s*(?:A\.?D\.?|C\.?E\.?)\b", r"\1 D. C.", cleaned, flags=re.IGNORECASE)

    return cleaned.upper()


@dataclass(slots=True)
class EvidenceCardData:
    """Datos estructurados y verificados de una Evidence Card sincronizados con el Fact Sheet y el párrafo."""

    file_number: int
    subject_header: str
    title: str
    date: str
    location: str
    subjects: str
    status: str
    key_evidence: list[str]
    excerpt_label: str
    excerpt_text: str


_LEADING_CONNECTOR_RE = re.compile(
    r"^(?:on\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{3,4})?\s*,\s*"
    r"|in\s+(?:(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+)?\d{3,4}\s*,\s*"
    r"|el\s+\d{1,2}(?:°|º)?\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)(?:\s+de\s+\d{3,4})?\s*,\s*"
    r"|en\s+(?:(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+de\s+)?\d{3,4}\s*,\s*"
    r"|(?:however|meanwhile|later|soon|shortly\s+after|days\s+later|months\s+later|years\s+later|according\s+to\s+records|by\s+contrast|furthermore|in\s+addition|"
    r"sin\s+embargo|mientras\s+tanto|m[aá]s\s+tarde|poco\s+despu[eé]s|d[ií]as\s+despu[eé]s|meses\s+despu[eé]s|a[ñn]os\s+despu[eé]s|seg[uú]n\s+los\s+registros|adem[aá]s)\s*,\s*)",
    re.IGNORECASE,
)


_INCOMPLETE_LIST_TAIL_RE = re.compile(
    r"(?:"
    r",\s*(?:and|or|including|such\s+as|like|etc\.?|and\s+more|among\s+others|y|o|incluyendo|tales\s+como|como|entre\s+otros|entre\s+otras)\s*[.!?]?$"
    r"|\b(?:including|such\s+as|for\s+example|e\.g\.|i\.e\.|consisting\s+of|composed\s+of|incluyendo|tales\s+como|por\s+ejemplo|compuesto\s+por)\s*[:,-]?\s*$"
    r"|,\s*$"
    r"|;\s*$"
    r"|:\s*$"
    r"|(?:--|—|–|-)\s*$"
    r"|(?:\.\.\.|…)\s*$"
    r"|(?:^|[;,\n]\s*)\d{1,2}\.\s*$"
    r")",
    re.IGNORECASE,
)
_BROKEN_PUNCT_RE = re.compile(
    r"(?:,\.|;\.|:\.|!\.|\?\.|-\.|,,|;;|::|\.\.|^[.,;:!?)\]])"
)


def is_broken_or_incomplete_bullet(bullet: str) -> str | None:
    """Devuelve el motivo si un bullet está truncado, sin verbo, con prefijo basura o puntuación rota; `None` si es válido."""
    raw = " ".join((bullet or "").strip().lstrip("-•* ").split())
    if not raw:
        return "empty bullet"
    if _GARBAGE_PREFIX_RE.match(raw):
        return f"garbage prefix in bullet: {raw!r}"
    if _BROKEN_PUNCT_RE.search(raw):
        return f"broken punctuation in bullet: {raw!r}"
    if _INCOMPLETE_LIST_TAIL_RE.search(raw):
        return f"incomplete list or trailing separator in bullet: {raw!r}"
    if raw.count("(") != raw.count(")"):
        return f"unbalanced parentheses in bullet: {raw!r}"
    if raw.count('"') % 2 != 0:
        return f"unbalanced double quotes in bullet: {raw!r}"
    if raw.count("“") != raw.count("”"):
        return f"unbalanced typographic quotes in bullet: {raw!r}"
    if _ends_with_dangling_word(raw):
        return f"dangling final word in bullet: {raw!r}"
    if not _has_finite_verb_or_predicate(raw):
        return f"verbless/incomplete sentence fragment in bullet: {raw!r}"
    return None


def _ends_with_dangling_word(text: str) -> bool:
    words = text.strip().rstrip(".!?,;:").split()
    if not words:
        return True
    last = re.sub(r"[^A-Za-zÀ-ÿ0-9]+$", "", words[-1]).casefold()
    return not last or last in _DANGLING_END_WORDS


def sanitize_evidence_bullet(
    raw: str,
    *,
    min_words: int = 8,
    max_words: int = 18,
) -> str | None:
    """Valida y limpia un bullet de `KEY EVIDENCE` (1 oración completa de 8–18 palabras, sin cortes ni fragmentos rotos)."""
    display_raw = sanitize_display_text(raw or "", drop_heading_lines=False)
    cleaned = " ".join(display_raw.strip().lstrip("-•* ").split())
    if not cleaned:
        return None
    if _INTRO_NARRATIVE_BULLET_RE.search(cleaned):
        return None
    # Rechazar de entrada prefijos basura, listas incompletas, fragmentos sin verbo y puntuación rota
    if is_broken_or_incomplete_bullet(cleaned) is not None:
        return None
    stripped = _LEADING_CONNECTOR_RE.sub("", cleaned).strip()
    if stripped and min_words <= len(stripped.split()) <= max_words and is_broken_or_incomplete_bullet(stripped) is None:
        cleaned = stripped[0].upper() + stripped[1:]

    # Separar solo en fronteras naturales de cláusula independiente CON verbo finito (nunca cortar a mitad de frase)
    clauses = [
        c.strip().rstrip(",;:-")
        for c in re.split(r"[;—–]|,\s+(?:while|although|though|before|after|where|which|leaving|that|and|but)\b", cleaned)
        if c.strip()
    ]
    chosen: str | None = None
    for cand in [cleaned, *clauses]:
        cand_clean = cand.strip().rstrip(",;:-")
        wc = len(cand_clean.split())
        if min_words <= wc <= max_words and is_broken_or_incomplete_bullet(cand_clean) is None:
            chosen = cand_clean
            break

    if chosen is None:
        return None

    chosen = chosen[0].upper() + chosen[1:]
    chosen = chosen.rstrip(".") + "."
    if is_broken_or_incomplete_bullet(chosen) is not None:
        return None
    return chosen


def validate_evidence_bullets(
    bullets: Sequence[str],
    *,
    min_words: int = 8,
    max_words: int = 18,
) -> list[str]:
    """Filtra y deduplica bullets de `KEY EVIDENCE`, rechazando fragmentos incompletos o con final colgante."""
    valid: list[str] = []
    for item in bullets:
        cleaned = sanitize_evidence_bullet(item, min_words=min_words, max_words=max_words)
        if not cleaned:
            continue
        if any(_bullet_token_overlap(cleaned, existing) >= 0.55 for existing in valid):
            continue
        valid.append(cleaned)
    return valid


def _compact_scene_clause(sentence: str, *, is_opening_sentence: bool = False) -> str:
    """Devuelve una cláusula breve y completa (8–18 palabras con verbo; nunca corta a mitad de frase ni deja fragmentos)."""
    cleaned = " ".join(sentence.strip().split())
    if not cleaned:
        return ""
    if is_opening_sentence:
        clauses = [
            c.strip().rstrip(",;:-")
            for c in re.split(r"[;—–]|,\s+(?:while|although|though|before|after|where|which|leaving)\b", cleaned)
            if c.strip()
        ]
        for clause in clauses:
            if clause.casefold() != cleaned.rstrip(".").casefold():
                sanitized = sanitize_evidence_bullet(clause, min_words=8, max_words=18)
                if sanitized:
                    return sanitized
        return ""
    return sanitize_evidence_bullet(cleaned, min_words=8, max_words=18) or ""


def _bullet_token_overlap(a: str, b: str) -> float:
    toks_a = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", a)}
    toks_b = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", b)}
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / float(min(len(toks_a), len(toks_b)))


def _contains_conflicting_date(text: str, canonical_date: str) -> bool:
    """Devuelve True si `text` contiene una fecha explícita fuera del año o rango de `canonical_date`."""
    if not text or not canonical_date:
        return False
    canon_norm = sanitize_archival_date(canonical_date).casefold()
    canon_bounds = _extract_year_bounds(canonical_date)
    for match in _DATE_MONTH_RE.finditer(text):
        found_norm = sanitize_archival_date(match.group(1)).casefold()
        if not found_norm or found_norm == canon_norm:
            continue
        found_bounds = _extract_year_bounds(found_norm)
        if found_bounds is not None and canon_bounds is not None:
            # Si `canonical_date` es un rango (ej. 1940–1947), cualquier fecha dentro del rango es coherente
            if not (canon_bounds[0] <= found_bounds[0] <= canon_bounds[1] and canon_bounds[0] <= found_bounds[1] <= canon_bounds[1]):
                return True
            if canon_bounds[0] == canon_bounds[1]:
                if any(m in found_norm for m in _ARCHIVAL_MONTHS.values()) and any(m in canon_norm for m in _ARCHIVAL_MONTHS.values()):
                    return True
    return False


def _best_matching_sentence_or_fact(
    scene_text: str | None,
    candidates: list[str],
    fallback_index: int,
    *,
    canonical_date: str = "",
) -> list[str]:
    """Deriva 2–3 bullets breves y distintos del texto real de ESA escena (sin pegar verbatim la 1.ª oración ni fechas contradictorias)."""
    bullets: list[str] = []
    first_sentence_norm = ""

    def _add(item: str, *, allow_date_mismatch: bool = False) -> None:
        cleaned = " ".join(item.strip().split())
        if len(cleaned) < 14:
            return
        if not allow_date_mismatch and canonical_date and _contains_conflicting_date(cleaned, canonical_date):
            return
        if first_sentence_norm and cleaned.casefold().rstrip(".") == first_sentence_norm.rstrip("."):
            return
        if any(_bullet_token_overlap(cleaned, existing) >= 0.55 for existing in bullets):
            return
        bullets.append(cleaned)

    if scene_text and scene_text.strip():
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", scene_text.strip()) if len(s.strip().split()) >= 5]
        if sentences:
            first_sentence_norm = " ".join(sentences[0].split()).casefold()
            # Priorizar oraciones distintas de la escena actual compactadas en bullets breves
            for s_idx, sent in enumerate(sentences[:5]):
                compact = _compact_scene_clause(sent, is_opening_sentence=(s_idx == 0))
                _add(compact)
                if len(bullets) >= 3:
                    break

    # Completar hasta 2–3 bullets con hechos del Fact Sheet afines a la escena y sin contradecir `canonical_date`
    if len(bullets) < 3 and candidates:
        scene_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", scene_text or "")}
        scored: list[tuple[int, int, str]] = []
        for idx, fact in enumerate(candidates):
            if not fact or not fact.strip():
                continue
            fact_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", fact)}
            overlap = len(scene_words & fact_words) if scene_words else 0
            scored.append((overlap, -abs(idx - (fallback_index % max(1, len(candidates)))), fact.strip()))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        for _, _, fact in scored:
            _add(_compact_scene_clause(fact, is_opening_sentence=False))
            if len(bullets) >= 3:
                break

    return bullets[:3]


_FORBIDDEN_TEMPLATE_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\blast\s+confirmed\s+sighting\s+near\s+the\s+catacombs\b",
        r"\bunmade\s+bed\b",
        r"\bmissing\s+horse\b",
        r"\bverified\s+archival\s+record\s+logged\s+at\b",
    )
)


def contains_hardcoded_evidence_placeholder(bullet: str, scene_text: str | None = None) -> bool:
    """Detecta bullets placeholder hardcodeados de plantillas ajenas (ej. 'unmade bed', 'missing horse', 'catacombs')."""
    if not bullet or not bullet.strip():
        return True
    scene_low = (scene_text or "").casefold()
    for pat in _FORBIDDEN_TEMPLATE_PLACEHOLDER_PATTERNS:
        m = pat.search(bullet)
        if m and m.group(0).casefold() not in scene_low:
            return True
    return False


def sanitize_card_subject(raw: str, *, max_words: int = 6) -> str:
    """Limpia el sujeto de una Evidence Card (máx. 6 palabras, sin subtítulos de YouTube ni tags separados por comas)."""
    cleaned = " ".join((raw or "").strip().split())
    if not cleaned:
        return ""
    # Quitar subtítulos clickbait de YouTube después de `:`, `|`, `—`, `–` o ` - `
    head = re.split(r"\s*(?::|\||—|–|\s-\s)\s*", cleaned, maxsplit=1)[0].strip()
    if head:
        cleaned = head
    # Quitar listas de tags separadas por comas (quedarse con el sujeto principal previo a la primera coma)
    if "," in cleaned:
        first_part = cleaned.split(",", 1)[0].strip()
        if first_part:
            cleaned = first_part
    words = cleaned.split()[:max_words]
    while len(words) > 1 and _ends_with_dangling_word(" ".join(words)):
        words.pop()
    return " ".join(words).upper()


def _matches_full_video_title(candidate: str, video_title: str | None) -> bool:
    """Devuelve True si `candidate` pega el `video_title` completo (o un título clickbait con subtítulo de >= 5 palabras)."""
    if not candidate or not candidate.strip():
        return False
    cand_norm = re.sub(r"[^a-z0-9]+", " ", candidate.casefold()).strip()
    if video_title and video_title.strip():
        vt_norm = re.sub(r"[^a-z0-9]+", " ", video_title.casefold()).strip()
        if len(vt_norm.split()) >= 4 and (cand_norm == vt_norm or vt_norm in cand_norm):
            return True
    # También bloquear si contiene subtítulo completo estilo YouTube (':' o '|' seguido de >= 3 palabras)
    if re.search(r"[:|]\s*\S+(?:\s+\S+){2,}", candidate):
        return True
    return False


def validate_card_year_consistency(
    card: EvidenceCardData,
    *,
    hud_overlay: DocumentaryOverlay | None = None,
    scene_text: str | None = None,
) -> list[str]:
    """Bloquea discrepancias de año dentro de una misma ficha (header/date vs bullets/excerpt/HUD/narración)."""
    reasons: list[str] = []
    card_era = infer_default_era(card.date, card.title, scene_text)
    date_bounds = _extract_year_bounds(card.date, default_era=card_era)
    if date_bounds is None:
        return reasons
    lo, hi = date_bounds

    def _check_text_years(label: str, text: str) -> None:
        if not text or not text.strip():
            return
        norm = sanitize_display_text(text, drop_heading_lines=False)
        found_years = parse_year_mentions(norm, default_era=card_era, exclude_contextual_mentions=True)
        for yr in sorted(set(found_years)):
            if not (lo <= yr <= hi):
                yr_disp = format_signed_year(yr)
                reasons.append(
                    f"year discrepancy inside evidence_card: card.date={card.date!r} conflicts with {label} year {yr_disp}"
                )

    _check_text_years("title", card.title)
    for idx, bullet in enumerate(card.key_evidence, start=1):
        _check_text_years(f"bullet[{idx}]", bullet)
    if card.excerpt_text:
        _check_text_years("excerpt_text", card.excerpt_text)
    if hud_overlay is not None:
        _check_text_years("hud.primary_text", hud_overlay.primary_text)
        _check_text_years("hud.secondary_text", hud_overlay.secondary_text)
    if scene_text and scene_text.strip():
        scene_bounds = _extract_year_bounds(scene_text, default_era=card_era)
        if scene_bounds is not None and not (lo <= scene_bounds[0] <= hi and lo <= scene_bounds[1] <= hi):
            reasons.append(
                f"year discrepancy between evidence_card ({card.date!r}) and scene narration "
                f"({format_signed_year_range(scene_bounds[0], scene_bounds[1])})"
            )
    return reasons


def validate_hud_card_date_consistency(
    hud_overlay: DocumentaryOverlay | None,
    *,
    canonical_date: str | None = None,
    scene_text: str | None = None,
) -> tuple[bool, list[str]]:
    """Valida determinísticamente que el HUD no contradiga el año/rango canónico ni la narración del segmento."""
    reasons: list[str] = []
    if hud_overlay is None:
        return True, reasons
    eff_era = infer_default_era(canonical_date, scene_text)
    ref_bounds = _extract_year_bounds(canonical_date, default_era=eff_era) or _extract_year_bounds(
        scene_text, default_era=eff_era
    )
    if ref_bounds is None:
        return True, reasons
    lo, hi = ref_bounds
    for label, text in (("hud.primary_text", hud_overlay.primary_text), ("hud.secondary_text", hud_overlay.secondary_text)):
        norm = sanitize_display_text(text or "", drop_heading_lines=False)
        for yr in parse_year_mentions(norm, default_era=eff_era, exclude_contextual_mentions=True):
            if not (lo <= yr <= hi):
                reasons.append(
                    f"HUD year discrepancy: {label} cites {format_signed_year(yr)}, "
                    f"outside segment date range {format_signed_year_range(lo, hi)}"
                )
    return (len(reasons) == 0), reasons


def _resolve_scene_outline_bounds(
    scene: Scene,
    pos_0based: int,
    *,
    story_bible: StoryBible | None = None,
    blueprint: ScriptBlueprint | None = None,
    default_era: str | None = None,
) -> tuple[tuple[int, int] | None, str | None, bool]:
    """Devuelve `(bounds, label, is_intro_or_epilogue_from_blueprint)` para la escena según outline/blueprint."""
    is_intro_or_epilogue = False
    if blueprint is not None and 0 <= pos_0based < len(blueprint.blocks):
        purpose = str(getattr(blueprint.blocks[pos_0based], "purpose", "") or "").lower()
        if purpose in {"hook", "hook_paradox", "conclusion", "epilogue", "legacy", "reflection_outro"}:
            is_intro_or_epilogue = True

    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    if effective_bible is not None and effective_bible.scene_outline:
        matched_item = None
        for item in effective_bible.scene_outline:
            if item.scene_index == scene.scene_id:
                matched_item = item
                break
        if matched_item is None and 0 <= pos_0based < len(effective_bible.scene_outline):
            matched_item = effective_bible.scene_outline[pos_0based]
        if matched_item is not None:
            raw_win = getattr(matched_item, "time_window", None) or getattr(
                matched_item, "primary_milestone_date", None
            )
            if raw_win:
                b = parse_time_window(raw_win, default_era=default_era)
                if b is not None:
                    return b, raw_win, is_intro_or_epilogue
    return None, None, is_intro_or_epilogue


def _has_fake_code_year_in_date_field(date_val: str | None, narration_text: str | None = None) -> str | None:
    """Detecta códigos falsos tipo `1171/7` o rangos contaminados con números de código (ej. `1171-1948`
    cuando `1171/7` aparece en `narration_text`) dentro de `date_label`/`primary_year`.
    """
    if not date_val or not date_val.strip():
        return None
    if re.search(r"\b\d{3,4}/\d+\b", date_val):
        return f"date metadata {date_val!r} contains code-like fake year"
    if narration_text:
        code_nums = set(re.findall(r"\b(\d{3,4})/\d+\b", narration_text))
        if code_nums:
            for num in code_nums:
                if re.search(rf"(?<!\d){re.escape(num)}(?!\d)", date_val):
                    return (
                        f"date metadata {date_val!r} uses code identifier '{num}' "
                        f"from slash code in narration_text"
                    )
    return None


def _is_epilogue_scene_from_outline(
    scene: Scene,
    pos_0based: int,
    *,
    story_bible: StoryBible | None = None,
    blueprint: ScriptBlueprint | None = None,
) -> bool:
    """Devuelve True si la escena está marcada explícitamente como epílogo/legado (`is_epilogue`/`open_end`)."""
    if blueprint is not None and 0 <= pos_0based < len(blueprint.blocks):
        purpose = str(getattr(blueprint.blocks[pos_0based], "purpose", "") or "").lower()
        if purpose in {"epilogue", "legacy", "reflection_outro", "conclusion"}:
            return True
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    if effective_bible is not None and effective_bible.scene_outline:
        matched_item = next(
            (item for item in effective_bible.scene_outline if item.scene_index == scene.scene_id),
            None,
        )
        if matched_item is None and 0 <= pos_0based < len(effective_bible.scene_outline):
            matched_item = effective_bible.scene_outline[pos_0based]
        if matched_item is not None and (
            bool(getattr(matched_item, "is_epilogue", False))
            or bool(getattr(matched_item, "open_end", False))
        ):
            return True
    return False


def validate_scenes_visual_payload(
    script: ScriptDocument,
    *,
    channel_mode: str = "archive_documentary",
    map_nodes: list[dict[str, Any]] | None = None,
    brief_corpus: str = "",
    timeline_years: Sequence[int] = (),
    story_bible: StoryBible | None = None,
    blueprint: ScriptBlueprint | None = None,
    requested_topic: str | None = None,
) -> list[str]:
    """Validador determinístico único compartido entre `01_script` y `03_video`.

    Bloquea:
    - Títulos truncados, genéricos vacíos (`Events of 1874`) o contaminados de subgénero (`Disappearance Investigation`).
    - Nodos de mapa inválidos.
    - Discrepancias temporales entre `primary_year`/`date_label`, `chapter_title`, `visual_prompt`,
      `evidence_bullets` y `narration_text` (excluyendo falsos años como `1171/7`).
    - Escenas no intro/epílogo que mezclen dos épocas distantes (`span > 5` años sin rango asignado).
    - Saltos cronológicos fuertes hacia atrás o rebobinados de eventos ya resueltos entre escenas consecutivas
      (salvo `is_flashback: true` en el outline).
    - Anacronismos o inconsistencias históricas contra el brief verificado.
    """
    errors: list[str] = []

    if map_nodes is not None:
        ok_map, _valid_nodes, map_reasons = validate_map_route_node_specs(map_nodes)
        if not ok_map:
            errors.extend(f"map_nodes: {r}" for r in map_reasons)

    if channel_mode != "archive_documentary":
        return errors

    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    topic_ctx = " ".join(p for p in (requested_topic, script.title) if p).strip()
    total_scenes = len(script.scenes)
    story_default_era = infer_default_era(
        getattr(effective_bible, "canonical_timeframe", None) if effective_bible is not None else None,
        getattr(blueprint, "era_and_setting", None) if blueprint is not None else None,
        *(str(sc.date_label or sc.primary_year or "") for sc in script.scenes),
    )

    for pos, scene in enumerate(script.scenes):
        outline_bounds, outline_label, bp_intro_or_epilogue = _resolve_scene_outline_bounds(
            scene,
            pos,
            story_bible=effective_bible,
            blueprint=blueprint,
            default_era=story_default_era,
        )
        is_intro_or_epilogue = bp_intro_or_epilogue or (pos == 0) or (pos == total_scenes - 1)
        is_epilogue_scene = _is_epilogue_scene_from_outline(
            scene,
            pos,
            story_bible=effective_bible,
            blueprint=blueprint,
        )

        if scene.chapter_title:
            title_err = is_truncated_or_broken_title(scene.chapter_title, max_words=5)
            if title_err is not None:
                errors.append(f"scene {scene.scene_id} chapter_title: {title_err}")
            else:
                unnatural_err = is_unnatural_or_ungrammatical_chapter_title(
                    scene.chapter_title,
                    topic=topic_ctx or None,
                    brief_text=brief_corpus or None,
                )
                if unnatural_err is not None:
                    errors.append(f"scene {scene.scene_id} chapter_title: {unnatural_err}")

        ref_date = scene.date_label or scene.primary_year
        for df_val in (scene.date_label, scene.primary_year):
            fake_code_err = _has_fake_code_year_in_date_field(df_val, scene.narration_text)
            if fake_code_err is not None:
                errors.append(f"scene {scene.scene_id} fake_code_date: {fake_code_err}")
        scene_era = infer_default_era(ref_date, outline_label, scene.chapter_title) or story_default_era
        ref_bounds = _extract_year_bounds(ref_date, default_era=scene_era) if ref_date else None
        if ref_bounds is not None and ref_bounds[0] < 0 < ref_bounds[1]:
            errors.append(
                f"scene {scene.scene_id} cross_era_range: scene date {ref_date!r} "
                f"forms an invalid cross-millennium BC–AD range ({format_signed_year_range(*ref_bounds)})"
            )
        chapter_bounds = (
            _extract_year_bounds(scene.chapter_title, default_era=scene_era) if scene.chapter_title else None
        )
        ref_years = list(ref_bounds) if ref_bounds is not None else []

        effective_ref_bounds = ref_bounds or chapter_bounds or outline_bounds
        effective_ref_label = (
            ref_date
            or (scene.chapter_title if chapter_bounds is not None else None)
            or outline_label
        )

        # 1) Consistencia de año en `chapter_title` vs `primary_year`/`date_label`
        if ref_bounds is not None and chapter_bounds is not None:
            if not (
                ref_bounds[0] <= chapter_bounds[0] <= ref_bounds[1]
                and ref_bounds[0] <= chapter_bounds[1] <= ref_bounds[1]
            ):
                errors.append(
                    f"scene {scene.scene_id} year discrepancy: scene date {ref_date!r} "
                    f"conflicts with chapter_title ({format_signed_year_range(*chapter_bounds)})"
                )

        # 2) Consistencia de año en `visual_prompt` vs `primary_year`/`date_label`/`chapter_title`/`narration_text`
        vp_bounds = (
            _extract_year_bounds(scene.visual_prompt, default_era=scene_era) if scene.visual_prompt else None
        )
        narr_years = parse_year_mentions(
            scene.narration_text or "", default_era=scene_era, exclude_contextual_mentions=True
        )
        if vp_bounds is not None:
            if effective_ref_bounds is not None:
                if not (
                    effective_ref_bounds[0] <= vp_bounds[0] <= effective_ref_bounds[1]
                    and effective_ref_bounds[0] <= vp_bounds[1] <= effective_ref_bounds[1]
                ):
                    errors.append(
                        f"scene {scene.scene_id} year discrepancy: scene date {effective_ref_label!r} "
                        f"conflicts with visual_prompt ({format_signed_year_range(*vp_bounds)})"
                    )
            elif narr_years:
                narr_lo, narr_hi = min(narr_years), max(narr_years)
                if vp_bounds[1] < narr_lo - 2 or vp_bounds[0] > narr_hi + 2:
                    errors.append(
                        f"scene {scene.scene_id} year discrepancy: visual_prompt "
                        f"({format_signed_year_range(*vp_bounds)}) conflicts with narration_text "
                        f"({format_signed_year_range(narr_lo, narr_hi)})"
                    )

        # 3) Coherencia de span temporal en `narration_text` (bloquear mezcla de épocas distantes > 5 años
        #    en escenas no intro/epílogo cuando la escena tiene año único o sin rango multi-año asignado)
        if narr_years and not is_intro_or_epilogue and total_scenes >= 3:
            narr_min, narr_max = min(narr_years), max(narr_years)
            narr_span = narr_max - narr_min
            has_assigned_range = (
                (ref_bounds is not None and ref_bounds[1] > ref_bounds[0])
                or (outline_bounds is not None and outline_bounds[1] > outline_bounds[0])
            )
            if ref_bounds is not None and ref_bounds[0] == ref_bounds[1] and narr_span > 5:
                errors.append(
                    f"scene {scene.scene_id} temporal span discrepancy: scene date {ref_date!r} "
                    f"is a single year but narration_text spans {format_signed_year_range(narr_min, narr_max)} "
                    f"({narr_span} years > 5)"
                )
            elif ref_bounds is None and not has_assigned_range and narr_span > 5:
                errors.append(
                    f"scene {scene.scene_id} temporal span discrepancy: narration_text mixes distant eras "
                    f"{format_signed_year_range(narr_min, narr_max)} ({narr_span} years > 5) without an assigned multi-year range"
                )

        # 4) Consistencia de `evidence_bullets` (excluyendo falsos años como `1171/7`)
        for b_idx, bullet in enumerate(scene.evidence_bullets, start=1):
            b_err = is_broken_or_incomplete_bullet(bullet)
            if b_err is not None:
                errors.append(f"scene {scene.scene_id} evidence_bullets[{b_idx}]: {b_err}")
            b_bounds = _extract_year_bounds(bullet, default_era=scene_era)
            if b_bounds is not None and not is_epilogue_scene:
                if b_bounds[0] < 0 < b_bounds[1]:
                    errors.append(
                        f"scene {scene.scene_id} cross_era_range: evidence_bullets[{b_idx}] "
                        f"mixes BC and AD eras ({format_signed_year_range(*b_bounds)})"
                    )
                elif ref_bounds is not None and not (
                    ref_bounds[0] <= b_bounds[0] <= ref_bounds[1]
                    and ref_bounds[0] <= b_bounds[1] <= ref_bounds[1]
                ):
                    errors.append(
                        f"scene {scene.scene_id} year discrepancy: scene date {ref_date!r} "
                        f"conflicts with evidence_bullets[{b_idx}] ({format_signed_year_range(*b_bounds)})"
                    )
                elif ref_bounds is None and chapter_bounds is not None:
                    if b_bounds[1] < chapter_bounds[0] - 5 or b_bounds[0] > chapter_bounds[1] + 5:
                        errors.append(
                            f"scene {scene.scene_id} year discrepancy: chapter_title {scene.chapter_title!r} "
                            f"conflicts with evidence_bullets[{b_idx}] ({format_signed_year_range(*b_bounds)})"
                        )
            for hc_issue in check_historical_temporal_consistency(
                bullet,
                scene_id=scene.scene_id,
                source="evidence_bullet",
                reference_years=ref_years,
                brief_corpus=brief_corpus,
                timeline_years=timeline_years,
            ):
                errors.append(
                    f"scene {scene.scene_id} evidence_bullets[{b_idx}] ({hc_issue.kind}): {hc_issue.reason}"
                )

    # 5) Progresión cronológica entre escenas consecutivas (solo bloquea HARD FAIL `severity == "error"`)
    if total_scenes >= 3:
        for prog_issue in detect_consecutive_chronological_progression_issues(
            script.scenes,
            story_bible=effective_bible,
            blueprint=blueprint,
        ):
            if prog_issue.severity == "error":
                errors.append(
                    f"scene {prog_issue.scene_index} chronological_progression ({prog_issue.kind}): {prog_issue.reason}"
                )

    return errors


def evidence_card_content_signature(card: EvidenceCardData) -> str:
    """Firma determinística del contenido real de una Evidence Card (título + bullets normalizados)."""
    norm_title = re.sub(r"[^a-z0-9]+", " ", (card.title or "").casefold()).strip()
    norm_bullets = sorted(
        re.sub(r"[^a-z0-9]+", " ", (b or "").casefold()).strip()
        for b in (card.key_evidence or ())
        if b and b.strip()
    )
    return f"{norm_title}||{'|'.join(norm_bullets)}"


def validate_evidence_card(
    card: EvidenceCardData,
    *,
    video_title: str | None = None,
    prev_card: EvidenceCardData | None = None,
    seen_signatures: set[str] | None = None,
    hud_overlay: DocumentaryOverlay | None = None,
    scene_text: str | None = None,
    brief_corpus: str = "",
    timeline_years: Sequence[int] = (),
) -> tuple[bool, list[str]]:
    """Valida una Evidence Card contra grounding, títulos truncados, bullets rotos, anacronismos y discrepancias de año."""
    reasons: list[str] = []

    # 0) Prohibir sintaxis Markdown (`*`, `_palabra_`, `` ` ``, `#`, `>`, `[t](url)`) en cualquier campo visible
    for field_name, field_val in (
        ("subject_header", card.subject_header),
        ("title", card.title),
        ("date", card.date),
        ("location", card.location),
        ("subjects", card.subjects),
        ("status", card.status),
        ("excerpt_label", card.excerpt_label),
        ("excerpt_text", card.excerpt_text),
    ):
        md_hits = detect_markdown_syntax(field_val or "")
        if md_hits:
            reasons.append(
                f"evidence_card {field_name} contains forbidden Markdown syntax ({', '.join(md_hits[:4])})"
            )
    for bullet in card.key_evidence:
        md_hits = detect_markdown_syntax(bullet or "")
        if md_hits:
            reasons.append(
                f"evidence_card key_evidence contains forbidden Markdown syntax ({', '.join(md_hits[:4])})"
            )

    # 0b) Bloquear títulos truncados, con prefijos basura o palabras colgantes
    title_err = is_truncated_or_broken_title(card.title, max_words=5)
    if title_err is not None:
        reasons.append(f"evidence_card truncated/broken title: {title_err}")

    # 1) Prohibir pegar `video_title` completo en `subject_header` o `subjects`
    if _matches_full_video_title(card.subject_header, video_title):
        reasons.append(f"evidence_card subject_header pastes full video_title: {card.subject_header!r}")
    if _matches_full_video_title(card.subjects, video_title):
        reasons.append(f"evidence_card subjects pastes full video_title: {card.subjects!r}")

    # 2) Prohibir repetir el mismo header/title o la misma date en tarjetas consecutivas
    if prev_card is not None:
        curr_hdr = re.sub(r"[^a-z0-9]+", " ", (card.title or "").casefold()).strip()
        prev_hdr = re.sub(r"[^a-z0-9]+", " ", (prev_card.title or "").casefold()).strip()
        if curr_hdr and curr_hdr == prev_hdr:
            reasons.append(f"consecutive evidence_card repeats the same header/title: {card.title!r}")
        curr_dt = re.sub(r"[^a-z0-9]+", " ", (card.date or "").casefold()).strip()
        prev_dt = re.sub(r"[^a-z0-9]+", " ", (prev_card.date or "").casefold()).strip()
        if curr_dt and curr_dt == prev_dt:
            reasons.append(f"consecutive evidence_card repeats the same date: {card.date!r}")

    # 3) Rechazar lista vacía, bullets de intro narrativa o bullets incompletos/rotos
    if not card.key_evidence:
        reasons.append("evidence_card has no valid key_evidence bullets")
    for bullet in card.key_evidence:
        if _INTRO_NARRATIVE_BULLET_RE.search(bullet or ""):
            reasons.append(f"evidence_card key_evidence uses forbidden narrative intro sentence: {bullet!r}")
        err = is_broken_or_incomplete_bullet(bullet)
        if err is not None:
            reasons.append(err)

    # 3b) Impedir renderizar la misma ficha con contenido idéntico más de una vez en el mismo video
    if seen_signatures is not None:
        content_sig = evidence_card_content_signature(card)
        if content_sig in seen_signatures:
            reasons.append(f"duplicate evidence_card content already rendered in video: {card.title!r}")

    # 4) Validar rango de fechas en encabezado (bloquear años futuros o rangos alucinados tipo 1895–2025)
    date_range_err = validate_archival_date_range(card.date, reference_years=timeline_years)
    if date_range_err is not None:
        reasons.append(f"evidence_card invalid header date: {date_range_err}")

    # 4b) Bloquear discrepancias de año dentro de la misma ficha (y opcionalmente contra HUD/narración)
    reasons.extend(
        validate_card_year_consistency(
            card,
            hud_overlay=hud_overlay,
            scene_text=scene_text,
        )
    )

    # 5) Chequeo rápido de consistencia histórica/temporal en la ficha (anacronismos, actores no verificados, timeline)
    from src.script_guards import check_historical_temporal_consistency

    card_bounds = _extract_year_bounds(card.date)
    card_ref_years = list(card_bounds) if card_bounds is not None else []
    for label, text_val in (
        ("title", card.title),
        *[(f"key_evidence[{idx}]", b) for idx, b in enumerate(card.key_evidence, start=1)],
        ("excerpt_text", card.excerpt_text or ""),
    ):
        if not text_val:
            continue
        for hc_issue in check_historical_temporal_consistency(
            text_val,
            source="evidence_card",
            reference_years=card_ref_years,
            brief_corpus=brief_corpus,
            timeline_years=timeline_years,
        ):
            reasons.append(f"evidence_card {label} ({hc_issue.kind}): {hc_issue.reason}")

    return (len(reasons) == 0), reasons


_PROPER_PHRASE_SPOILER_RE = re.compile(
    r'(?:"([^"\n]{3,48})"|“([^”\n]{3,48})”|\b([A-ZÀ-Ý][a-zà-ÿ]{2,}(?:\s+[A-ZÀ-Ý][a-zà-ÿ]{2,}){1,3})\b|\b([A-Z]{5,})\b)'
)


def collect_future_only_spoiler_terms(
    *,
    all_scenes: Sequence[Scene],
    current_scene_id: int,
) -> set[str]:
    """Recopila términos/entidades/frases citadas que solo aparecen en escenas futuras (`scene_id > current_scene_id`).

    Evita spoilers (ej. `"Tamám Shud"`, `"Rubáiyát"`, `"ITTMTSAMSTGAB"`) en tarjetas o timelines
    renderizados antes del timestamp en que el guion los menciona por primera vez.
    """
    if not all_scenes:
        return set()
    revealed_text = " ".join(
        sanitize_display_text(s.narration_text, drop_heading_lines=False)
        for s in all_scenes
        if s.scene_id <= current_scene_id
    )
    revealed_low = revealed_text.casefold()
    future_scenes = [s for s in all_scenes if s.scene_id > current_scene_id]
    if not future_scenes:
        return set()

    future_terms: set[str] = set()
    _GENERIC_PHRASE_STOP = frozenset(
        {
            "the", "this", "that", "these", "those", "following", "despite", "however",
            "initial", "police", "south australia", "adelaide", "somerton park",
            "somerton man", "december", "january", "february", "march", "april",
            "may", "june", "july", "august", "september", "october", "november",
        }
    )

    for sc in future_scenes:
        txt = sanitize_display_text(sc.narration_text, drop_heading_lines=False)
        for m in _PROPER_PHRASE_SPOILER_RE.finditer(txt):
            cand = next((g for g in m.groups() if g), "").strip(" ,.;:!?\"'“”()")
            if len(cand) < 4:
                continue
            low = cand.casefold()
            if low in _GENERIC_PHRASE_STOP:
                continue
            if low not in revealed_low:
                future_terms.add(low)
    return future_terms


def _contains_spoiler_term(text: str, future_spoiler_terms: set[str] | None) -> bool:
    """Devuelve True si `text` contiene algún término exclusivo de escenas futuras."""
    if not text or not future_spoiler_terms:
        return False
    low = text.casefold()
    for term in future_spoiler_terms:
        if len(term) >= 4 and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", low):
            return True
    return False


def filter_timeline_entries_without_spoilers(
    entries: Sequence[tuple[str, str]],
    *,
    all_scenes: Sequence[Scene] | None = None,
    current_scene_id: int | None = None,
    future_spoiler_terms: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Filtra hitos de línea de tiempo para no mostrar años ni revelaciones futuras antes de su timestamp."""
    if not entries:
        return []
    if not all_scenes or current_scene_id is None:
        return list(entries)

    revealed_text = " ".join(
        sanitize_display_text(s.narration_text, drop_heading_lines=False)
        for s in all_scenes
        if s.scene_id <= current_scene_id
    )
    revealed_years = extract_chronological_years(revealed_text, exclude_contextual_mentions=True)
    max_revealed_year = max(revealed_years) if revealed_years else None
    spoilers = (
        future_spoiler_terms
        if future_spoiler_terms is not None
        else collect_future_only_spoiler_terms(all_scenes=all_scenes, current_scene_id=current_scene_id)
    )

    kept: list[tuple[str, str]] = []
    for dt_label, ev_text in entries:
        if _contains_spoiler_term(ev_text, spoilers):
            continue
        norm_dt = normalize_timeline_date_label(dt_label) or dt_label
        sy, _sm, _sd, _ey = _parse_timeline_date_span(norm_dt)
        if sy == 999999:
            bounds = _extract_year_bounds(norm_dt)
            if bounds is not None:
                sy = bounds[0]
        if max_revealed_year is not None and sy != 999999 and sy > 0 and sy > max_revealed_year:
            continue
        kept.append((dt_label, ev_text))
    return kept


def compute_timeline_node_layout(
    n_pts: int,
    width: int = 1920,
    height: int = 1080,
) -> tuple[int, int, list[tuple[int, int, int]]]:
    """Calcula `(safe_margin_x, col_w, [(col_left, px, col_right), ...])` asegurando que ningún nodo se recorte.

    Mantiene un margen horizontal seguro del 8% a izquierda y derecha (154 px en 1920x1080),
    incluso bajo zoom suave de cámara en FFmpeg.
    """
    count = max(1, int(n_pts))
    scale = height / 1080.0
    safe_margin_x = max(int(round(width * 0.08)), int(round(120 * scale)))
    inner_w = max(int(round(200 * scale)), width - 2 * safe_margin_x)
    col_gap = int(round(20 * scale)) if count > 1 else 0
    col_w = max(int(round(120 * scale)), (inner_w - col_gap * max(0, count - 1)) // count)
    total_used = col_w * count + col_gap * max(0, count - 1)
    start_x = max(safe_margin_x, (width - total_used) // 2)
    nodes: list[tuple[int, int, int]] = []
    for i in range(count):
        col_left = start_x + i * (col_w + col_gap)
        col_right = col_left + col_w
        px = col_left + col_w // 2
        nodes.append((col_left, px, col_right))
    return safe_margin_x, col_w, nodes


MAX_CARD_LOCATION_CHARS = 38
MAX_CARD_RECORD_CHARS = 140

_KNOWN_HISTORICAL_PLACE_PARENTS: dict[str, str] = {
    "mycenae": "Peloponnese",
    "tiryns": "Peloponnese",
    "pylos": "Peloponnese",
    "sparta": "Peloponnese",
    "cyprus": "Eastern Mediterranean",
    "alashiya": "Eastern Mediterranean",
    "ugarit": "Northern Levant",
    "hattusa": "Central Anatolia",
    "troy": "Western Anatolia",
    "knossos": "Crete",
    "crete": "Aegean Sea",
    "athens": "Attica",
    "thebes": "Boeotia",
    "kadesh": "Levant",
    "megiddo": "Levant",
    "nile delta": "Lower Egypt",
    "alexandria": "Egypt",
    "adelaide": "South Australia",
    "somerton beach": "Adelaide",
    "roanoke island": "North Carolina",
    "nuremberg": "Bavaria",
    "rio de janeiro": "Brazil",
}

_SCENE_ENTITY_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "onto", "that", "this", "these", "those",
        "was", "were", "are", "been", "being", "have", "has", "had", "not", "but", "about",
        "over", "under", "between", "through", "during", "before", "after", "around", "near",
        "across", "within", "without", "among", "against", "toward", "towards", "their", "there",
        "where", "when", "what", "which", "while", "then", "than", "also", "still", "only",
        "first", "second", "third", "last", "early", "late", "mid", "century", "year", "years",
        "archive", "archival", "record", "dossier", "evidence", "file", "field", "log", "chapter",
        "scene", "target", "fall", "rise", "collapse", "crisis", "mystery", "history", "story",
        "los", "las", "del", "con", "por", "para", "sin", "sobre", "entre", "hacia", "desde",
        "registro", "expediente", "archivo", "historia", "siglo", "año", "años",
    }
)

_LOCATION_DANGLING_WORDS = frozenset(
    {"of", "the", "in", "on", "at", "to", "for", "and", "or", "de", "del", "la", "el", "en", "y"}
)


@dataclass(frozen=True)
class ArchivalLedgerData:
    """Payload estrictamente acotado por escena para la tarjeta `RECORD` / `DOSSIER` (`archival_ledger`)."""

    eyebrow: str
    title: str
    date: str
    location: str
    subject: str
    record: str


def _compact_single_location(raw: str, *, max_chars: int = MAX_CARD_LOCATION_CHARS) -> str:
    """Acota una ubicación a 1 lugar concreto (máx. `max_chars`, por defecto 38), sin listas macro."""
    cleaned = " ".join((raw or "").strip().split())
    if not cleaned:
        return ""
    # Si contiene separadores de lista múltiple (`;`, `/`, `|`, `·`, `•`), tomar SOLO el primer segmento concreto.
    first_chunk = re.split(r"\s*[;/|·•]\s*", cleaned)[0].strip(" ,:-—–")
    comma_parts = [p.strip(" :-—–") for p in first_chunk.split(",") if p.strip(" :-—–")]
    if not comma_parts:
        return ""
    # Nunca pegar listas macro de 3+ regiones; como máximo "Lugar, Región" si entra en `max_chars`.
    if len(comma_parts) >= 2:
        pair = f"{comma_parts[0]}, {comma_parts[1]}"
        if len(pair) <= max_chars and not any(tok in pair.lower() for tok in (" and ", " & ")):
            return pair
    primary = comma_parts[0]
    if len(primary) <= max_chars:
        return primary
    words = primary.split()
    kept: list[str] = []
    for word in words:
        trial = " ".join([*kept, word])
        if len(trial) > max_chars:
            break
        kept.append(word)
    while len(kept) > 1 and kept[-1].rstrip(",.:;").casefold() in _LOCATION_DANGLING_WORDS:
        kept.pop()
    return " ".join(kept).rstrip(",.:;-—–") if kept else primary[:max_chars].rstrip(" ,.:;-—–")


def resolve_scene_location(
    *,
    scene: Scene | None = None,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    evidence_bullets: Sequence[str] | None = None,
    story_bible: StoryBible | None = None,
    historical_card: HistoricalCard | None = None,
    fact_sheet: FactSheet | None = None,
    blueprint: ScriptBlueprint | None = None,
    theme: str = "generic_archive",
    language: str = "en",
    max_chars: int = MAX_CARD_LOCATION_CHARS,
) -> str:
    """Resuelve 1 ubicación concreta perteneciente a la escena actual (<= 38 chars), sin pegar listas macro."""
    explicit_scene_loc = getattr(scene, "location", None) if scene is not None else None
    if isinstance(explicit_scene_loc, str) and explicit_scene_loc.strip():
        return _compact_single_location(explicit_scene_loc, max_chars=max_chars)

    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    fs = fact_sheet or (blueprint.fact_sheet if blueprint is not None else None)
    eff_title = chapter_title if chapter_title is not None else (scene.chapter_title if scene is not None else "")
    eff_text = scene_text if scene_text is not None else (scene.narration_text if scene is not None else "")
    eff_bullets = evidence_bullets if evidence_bullets is not None else (scene.evidence_bullets if scene is not None else ())

    title_lower = (eff_title or "").casefold()
    body_lower = " ".join([eff_text or "", *(b for b in (eff_bullets or ()) if b)]).casefold()
    combined_lower = f"{title_lower} {body_lower}".strip()

    # Pool de nombres de lugar candidatos (individuales, nunca listas macro completas)
    candidate_places: list[str] = []
    seen_places: set[str] = set()

    def _add_place(raw_place: str) -> None:
        cleaned_p = " ".join(raw_place.strip(" ,.;:()-—–").split())
        if not cleaned_p or len(cleaned_p) < 3 or any(ch.isdigit() for ch in cleaned_p):
            return
        key = cleaned_p.casefold()
        if key in _SCENE_ENTITY_STOPWORDS or key in seen_places:
            return
        seen_places.add(key)
        candidate_places.append(cleaned_p)

    for raw_loc in (
        effective_bible.canonical_location if effective_bible is not None else "",
        fs.real_location if fs is not None and fs.real_location else "",
        fs.exact_location if fs is not None and fs.exact_location else "",
        historical_card.real_location if historical_card is not None and historical_card.real_location else "",
        historical_card.specific_location if historical_card is not None else "",
    ):
        if raw_loc:
            for seg in re.split(r"[,;/|·•]+|\band\b", raw_loc, flags=re.IGNORECASE):
                _add_place(seg)

    for place_key in _KNOWN_HISTORICAL_PLACE_PARENTS:
        _add_place(place_key.title())
    for parent_val in _KNOWN_HISTORICAL_PLACE_PARENTS.values():
        _add_place(parent_val)
    for geo_key in VERIFIED_GEOGRAPHIC_LOCATIONS:
        _add_place(geo_key.title())

    # Buscar lugares que aparezcan explícitamente en ESTA escena (priorizando `chapter_title`, luego `narration_text`)
    matched: list[tuple[int, int, str]] = []
    if combined_lower:
        for place in candidate_places:
            pat = re.compile(rf"\b{re.escape(place.casefold())}\b")
            in_title = pat.search(title_lower) if title_lower else None
            in_body = pat.search(body_lower) if body_lower else None
            if in_title or in_body:
                score = (3 if in_title else 0) + (1 if in_body else 0)
                pos = in_title.start() if in_title else (in_body.start() if in_body else 99999)
                # Preferir topónimos más específicos sobre macro-regiones genéricas
                specificity = 0 if place.casefold() in {"eastern mediterranean", "mediterranean", "mediterranean sea"} else 1
                matched.append((score + specificity, -pos, place))

    if matched:
        matched.sort(key=lambda item: (-item[0], -item[1], -len(item[2])))
        primary_place = matched[0][2]
        # Si existe una región padre conocida (ej. Mycenae -> Peloponnese, Cyprus -> Eastern Mediterranean) y cabe en 38 chars:
        parent = _KNOWN_HISTORICAL_PLACE_PARENTS.get(primary_place.casefold())
        if parent and parent.casefold() != primary_place.casefold():
            pair = f"{primary_place}, {parent}"
            if len(pair) <= max_chars:
                return pair
        # O si hay una segunda ubicación más amplia en la misma escena que quepa en `max_chars`
        for _sc, _neg_pos, other in matched[1:]:
            if other.casefold() == primary_place.casefold():
                continue
            if primary_place.casefold() in other.casefold() or other.casefold() in primary_place.casefold():
                continue
            pair = f"{primary_place}, {other}"
            if len(pair) <= max_chars:
                return pair
            break
        return _compact_single_location(primary_place, max_chars=max_chars)

    # Fallback acotado: tomar SOLO 1 segmento de `canonical_location` / `historical_card` (<= 38 chars), nunca lista macro
    for fallback_raw in (
        effective_bible.canonical_location if effective_bible is not None else "",
        fs.real_location if fs is not None and fs.real_location else "",
        fs.exact_location if fs is not None and fs.exact_location else "",
        historical_card.real_location if historical_card is not None and historical_card.real_location else "",
        historical_card.specific_location if historical_card is not None else "",
        blueprint.era_and_setting if blueprint is not None else "",
    ):
        if fallback_raw and fallback_raw.strip():
            compacted = _compact_single_location(fallback_raw, max_chars=max_chars)
            if compacted:
                return compacted

    return _compact_single_location(
        t("labels.archival_field", language).title() if is_spanish_language(language) else theme.replace("_", " ").title(),
        max_chars=max_chars,
    )


def extract_scene_key_entities(
    chapter_title: str | None,
    narration_text: str | None,
) -> list[str]:
    """Extrae entidades clave / palabras temáticas concretas del título o narración de la escena actual."""
    entities: list[str] = []
    seen: set[str] = set()

    def _push(tok: str) -> None:
        cleaned = tok.strip(" ,.;:!?\"'()[]—–-·•")
        if not cleaned or len(cleaned) < 4 or cleaned.isdigit():
            return
        key = cleaned.casefold()
        if key in _SCENE_ENTITY_STOPWORDS or key in seen:
            return
        seen.add(key)
        entities.append(cleaned)

    if chapter_title and chapter_title.strip():
        clean_title = clean_diegetic_chapter_title(chapter_title) or chapter_title
        for word in re.findall(r"[A-Za-zÀ-ÿ]+", clean_title):
            _push(word)

    if narration_text and narration_text.strip():
        # Priorizar sustantivos propios capitalizados dentro de la oración
        for match in re.finditer(r"\b[A-ZÁÉÍÓÚÑ][a-zà-ÿ]{3,}\b", narration_text):
            _push(match.group(0))
        if len(entities) < 3:
            for word in re.findall(r"[A-Za-zÀ-ÿ]{5,}", narration_text):
                _push(word)
                if len(entities) >= 8:
                    break

    return entities


def derive_scene_factual_record(
    narration_text: str | None,
    *,
    max_chars: int = MAX_CARD_RECORD_CHARS,
    language: str = "en",
) -> str:
    """Deriva un registro factual limpio desde la primera oración factual de la escena (<= 140 caracteres)."""
    cleaned = sanitize_display_text(
        " ".join((narration_text or "").strip().split()),
        language=language,
        drop_heading_lines=False,
    )
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    chosen = ""
    for sent in sentences:
        if not sent.endswith("?") and len(sent.split()) >= 5:
            chosen = sent
            break
    if not chosen:
        chosen = sentences[0] if sentences else cleaned

    if len(chosen) <= max_chars:
        return chosen.rstrip(" ,;:-—–") + ("" if chosen.rstrip().endswith((".", "!", "?")) else ".")

    # Intentar primera cláusula natural completa dentro de `max_chars`
    for clause in re.split(r"[;—–]|,\s+(?:while|although|though|before|after|where|which|leaving)\b", chosen, flags=re.IGNORECASE):
        c = clause.strip().rstrip(",;:-—–")
        if 24 <= len(c) <= max_chars - 1 and not _ends_with_dangling_word(c):
            return c.rstrip(".") + "."

    # Recorte limpio por palabra sin cortar palabras ni dejar preposiciones colgantes
    words = chosen.split()
    kept: list[str] = []
    for word in words:
        trial = " ".join([*kept, word])
        if len(trial) > max_chars - 1:
            break
        kept.append(word)
    while len(kept) > 3 and kept[-1].rstrip(",.;:!?—–-").casefold() in _LOCATION_DANGLING_WORDS:
        kept.pop()
    result = " ".join(kept).rstrip(" ,;:-—–")
    if not result:
        result = chosen[: max_chars - 1].rstrip(" ,;:-—–")
    return result.rstrip(".") + "."


def _text_mentions_any_scene_entity(text: str, entities: Sequence[str]) -> bool:
    if not text or not entities:
        return False
    lowered = text.casefold()
    text_tokens = [tok.casefold() for tok in re.findall(r"[A-Za-zÀ-ÿ]{4,}", lowered)]
    for ent in entities:
        ek = ent.casefold()
        if re.search(rf"\b{re.escape(ek)}\b", lowered):
            return True
        # Soportar variantes morfológicas directas (ej. Mycenae/Mycenaean, Hittite/Hittites, Cyprus/Cypriot)
        stem = ek[:5] if len(ek) >= 6 else ek
        if len(stem) >= 5 and any(tok.startswith(stem) or ek.startswith(tok[:5]) for tok in text_tokens if len(tok) >= 5):
            return True
    return False


def ensure_scene_card_coherence(
    *,
    subject: str,
    record: str,
    chapter_title: str | None,
    narration_text: str | None,
    max_record_chars: int = MAX_CARD_RECORD_CHARS,
    language: str = "en",
) -> tuple[str, str, bool]:
    """Verifica que al menos una entidad clave de la escena aparezca en `subject` o `record`.

    Si no coincide, deriva el `record` directamente de la primera oración factual de esa escena
    (truncada limpiamente a <= 140 caracteres) y alinea `subject` al título/entidades de la escena.
    """
    scene_entities = extract_scene_key_entities(chapter_title, narration_text)
    if not scene_entities:
        return subject, record, True

    combined_card = f"{subject} {record}".strip()
    if _text_mentions_any_scene_entity(combined_card, scene_entities):
        return subject, record, True

    from src.utils import get_logger

    logger = get_logger(__name__)
    fallback_record = derive_scene_factual_record(
        narration_text,
        max_chars=max_record_chars,
        language=language,
    )
    fixed_subject = subject
    if not _text_mentions_any_scene_entity(subject, scene_entities):
        clean_title = clean_diegetic_chapter_title(chapter_title)
        if clean_title:
            fixed_subject = clean_title
        else:
            fixed_subject = ", ".join(scene_entities[:2])
    logger.warning(
        "Coherencia escena-tarjeta corregida: subject=%r -> %r, record=%r -> %r",
        subject,
        fixed_subject,
        record[:80],
        fallback_record[:80],
    )
    return fixed_subject, (fallback_record or record), False


def build_archival_ledger_data(
    *,
    scene: Scene | None = None,
    canonical_date_override: str | None = None,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    evidence_bullets: Sequence[str] | None = None,
    fact_sheet: FactSheet | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    future_spoiler_terms: set[str] | None = None,
    theme: str = "generic_archive",
    segment_index: int = 0,
    language: str = "en",
) -> ArchivalLedgerData:
    """Construye los campos de la tarjeta `RECORD` / `DOSSIER` (`archival_ledger`) con binding estricto por escena."""
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    fs = fact_sheet or (blueprint.fact_sheet if blueprint is not None else None)
    eff_scene_text = scene_text if scene_text is not None else (scene.narration_text if scene is not None else None)
    eff_chapter_title = chapter_title if chapter_title is not None else (scene.chapter_title if scene is not None else None)
    eff_bullets = evidence_bullets if evidence_bullets is not None else (scene.evidence_bullets if scene is not None else None)
    archival_record_lbl = t("labels.archival_record", language)

    # 1) Fecha unificada idéntica a `EVIDENCE FILE` y `ARCHIVE LOG`
    if canonical_date_override and canonical_date_override.strip():
        matched_date = sanitize_archival_date(canonical_date_override, language=language) or archival_record_lbl
    else:
        _primary_yr, matched_date = resolve_scene_date_truth(
            scene=scene,
            scene_text=eff_scene_text,
            chapter_title=eff_chapter_title,
            evidence_bullets=eff_bullets,
            historical_card=historical_card,
            blueprint=blueprint,
            story_bible=effective_bible,
            segment_index=segment_index,
            language=language,
        )

    # 2) Ubicación concreta acotada a 1 lugar de ESTA escena (<= 38 chars)
    location = resolve_scene_location(
        scene=scene,
        scene_text=eff_scene_text,
        chapter_title=eff_chapter_title,
        evidence_bullets=eff_bullets,
        story_bible=effective_bible,
        historical_card=historical_card,
        fact_sheet=fs,
        blueprint=blueprint,
        theme=theme,
        language=language,
        max_chars=MAX_CARD_LOCATION_CHARS,
    )

    # 3) Subject estrictamente vinculado a ESTA escena (NUNCA `entities[segment_index % len]`)
    scene_entities = extract_scene_key_entities(eff_chapter_title, eff_scene_text)
    explicit_subject = getattr(scene, "primary_subject", None) if scene is not None else None
    subject = ""
    if isinstance(explicit_subject, str) and explicit_subject.strip():
        subject = " ".join(explicit_subject.strip().split())
    else:
        entity_candidates: list[tuple[str, str]] = []
        if fs is not None:
            for ent in fs.entities:
                if ent.name and ent.name.strip():
                    entity_candidates.append((ent.name.strip(), (ent.verified_role_or_detail or "").strip()))
        if historical_card is not None:
            for ent in historical_card.real_entities:
                if ent.name and ent.name.strip():
                    entity_candidates.append((ent.name.strip(), (ent.verified_role_or_detail or "").strip()))
        if effective_bible is not None:
            for ent_name in effective_bible.canonical_entities:
                if ent_name and ent_name.strip():
                    entity_candidates.append((ent_name.strip(), ""))

        scene_haystack = f"{eff_chapter_title or ''} {eff_scene_text or ''}".casefold()
        for ent_name, ent_role in entity_candidates:
            if _contains_spoiler_term(ent_name, future_spoiler_terms):
                continue
            if (
                ent_name.casefold() in scene_haystack
                or _text_mentions_any_scene_entity(ent_name, scene_entities)
            ):
                subject = f"{ent_name} — {ent_role}" if ent_role and len(ent_name) + len(ent_role) <= 68 else ent_name
                break

    if not subject:
        clean_ch = clean_diegetic_chapter_title(eff_chapter_title)
        subject = clean_ch or (", ".join(scene_entities[:2]) if scene_entities else location)

    # 4) Record estrictamente vinculado a ESTA escena (facts / evidence_bullets / outline[scene_id] / 1.ª oración factual <= 140 chars)
    record = ""
    explicit_facts = getattr(scene, "facts", None) if scene is not None else None
    scene_fact_pool: list[str] = []
    if isinstance(explicit_facts, (list, tuple)):
        scene_fact_pool.extend(str(f).strip() for f in explicit_facts if str(f).strip())
    if eff_bullets:
        scene_fact_pool.extend(str(b).strip() for b in eff_bullets if str(b).strip())
    if effective_bible is not None and scene is not None:
        for outline_item in effective_bible.scene_outline:
            if outline_item.scene_index == scene.scene_id:
                scene_fact_pool.extend(ev.strip() for ev in outline_item.events_covered if ev and ev.strip())
                break

    for cand_fact in scene_fact_pool:
        if _contains_spoiler_term(cand_fact, future_spoiler_terms):
            continue
        if matched_date and _contains_conflicting_date(cand_fact, matched_date):
            continue
        if not scene_entities or _text_mentions_any_scene_entity(cand_fact, scene_entities):
            record = (
                cand_fact
                if len(cand_fact) <= MAX_CARD_RECORD_CHARS
                else derive_scene_factual_record(cand_fact, max_chars=MAX_CARD_RECORD_CHARS, language=language)
            )
            break

    if not record:
        record = derive_scene_factual_record(
            eff_scene_text,
            max_chars=MAX_CARD_RECORD_CHARS,
            language=language,
        )

    # 5) Check obligatorio de coherencia escena-tarjeta antes de renderizar
    subject, record, _coherent = ensure_scene_card_coherence(
        subject=subject,
        record=record,
        chapter_title=eff_chapter_title,
        narration_text=eff_scene_text,
        max_record_chars=MAX_CARD_RECORD_CHARS,
        language=language,
    )

    eyebrow = _build_dynamic_card_header(
        historical_card=historical_card,
        blueprint=blueprint,
        chapter_title=eff_chapter_title,
        theme=theme,
        language=language,
    )
    title = build_diegetic_card_title(
        scene_text=eff_scene_text,
        chapter_title=eff_chapter_title,
        historical_card=historical_card,
        blueprint=blueprint,
        story_bible=effective_bible,
        canonical_date=matched_date,
        theme=theme,
        card_index=segment_index,
        language=language,
    )
    title = _ARCHIVAL_ISO_JAN1_RE.sub(r"\1", title)

    return ArchivalLedgerData(
        eyebrow=sanitize_display_text(eyebrow, language=language, drop_heading_lines=False) or eyebrow,
        title=sanitize_display_text(title, language=language, drop_heading_lines=False) or title,
        date=sanitize_display_text(matched_date, language=language, drop_heading_lines=False) or matched_date,
        location=sanitize_display_text(location, language=language, drop_heading_lines=False) or location,
        subject=sanitize_display_text(subject, language=language, drop_heading_lines=False) or subject,
        record=sanitize_display_text(record, language=language, drop_heading_lines=False) or record,
    )


def build_evidence_card_data(
    *,
    file_number: int,
    scene: Scene | None = None,
    canonical_date_override: str | None = None,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    evidence_bullets: Sequence[str] | None = None,
    fact_sheet: FactSheet | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    story_bible: StoryBible | None = None,
    used_excerpts: set[str] | None = None,
    used_evidence_bullets: set[str] | None = None,
    used_quote_highlights: set[str] | None = None,
    future_spoiler_terms: set[str] | None = None,
    video_title: str | None = None,
    theme: str = "generic_archive",
    segment_index: int = 0,
    language: str = "en",
) -> EvidenceCardData:
    """Construye los campos estructurados de una Evidence Card sincronizados con `story_bible` y la escena actual."""
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    fs = fact_sheet or (blueprint.fact_sheet if blueprint is not None else None)
    eff_scene_text = scene_text if scene_text is not None else (scene.narration_text if scene is not None else None)
    eff_chapter_title = chapter_title if chapter_title is not None else (scene.chapter_title if scene is not None else None)
    eff_bullets = evidence_bullets if evidence_bullets is not None else (scene.evidence_bullets if scene is not None else None)
    scene_lower = (eff_scene_text or "").casefold()
    archival_record_lbl = t("labels.archival_record", language)

    # 1) Subject header (máx. 6 palabras, sin subtítulos de YouTube ni tags con comas)
    raw_subject = (
        (effective_bible.canonical_subject.strip() if effective_bible is not None else "")
        or (fs.canonical_subject.strip() if fs is not None and fs.canonical_subject else "")
        or (historical_card.canonical_subject.strip() if historical_card is not None and historical_card.canonical_subject else "")
        or (blueprint.working_topic.strip() if blueprint is not None and blueprint.working_topic.strip() else "")
        or (t("labels.archival_field", language) if is_spanish_language(language) else theme.replace("_", " "))
    )
    subject_header = sanitize_card_subject(raw_subject, max_words=6) or (
        t("labels.archival_field", language) if is_spanish_language(language) else theme.replace("_", " ").upper()
    )

    # 2) Date canónica única (fuente única de verdad compartida por HUD, DATE, título y filtro de KEY EVIDENCE)
    timeline_entries = extract_distinct_timeline_entries(
        blueprint=blueprint,
        historical_card=historical_card,
        story_bible=effective_bible,
        language=language,
    )
    if canonical_date_override and canonical_date_override.strip():
        matched_date = sanitize_archival_date(canonical_date_override, language=language) or archival_record_lbl
    else:
        _primary_yr, matched_date = resolve_scene_date_truth(
            scene=scene,
            scene_text=eff_scene_text,
            chapter_title=eff_chapter_title,
            evidence_bullets=eff_bullets,
            historical_card=historical_card,
            blueprint=blueprint,
            story_bible=effective_bible,
            segment_index=segment_index,
            language=language,
        )

    # 3) Location: acotada a 1 ubicación concreta de ESTA escena (<= 38 chars), sin listas macro del episodio
    location = resolve_scene_location(
        scene=scene,
        scene_text=eff_scene_text,
        chapter_title=eff_chapter_title,
        evidence_bullets=eff_bullets,
        story_bible=effective_bible,
        historical_card=historical_card,
        fact_sheet=fs,
        blueprint=blueprint,
        theme=theme,
        language=language,
        max_chars=MAX_CARD_LOCATION_CHARS,
    )

    # 4) Subjects / Key People: binding estricto a entidades presentes en ESTA escena (prohibido rellenar con entidades ajenas)
    explicit_subject = getattr(scene, "primary_subject", None) if scene is not None else None
    scene_entities = extract_scene_key_entities(eff_chapter_title, eff_scene_text)
    if isinstance(explicit_subject, str) and explicit_subject.strip():
        subjects = " ".join(explicit_subject.strip().split())
    else:
        people_pool: list[str] = []
        if effective_bible is not None:
            people_pool.extend(effective_bible.canonical_entities)
            if effective_bible.canonical_subject and not _matches_full_video_title(
                effective_bible.canonical_subject, video_title
            ):
                people_pool.append(effective_bible.canonical_subject)
        if fs is not None:
            people_pool.extend(fs.key_people)
            people_pool.extend(e.name for e in fs.entities)
        if historical_card is not None:
            people_pool.extend(historical_card.key_people)
            people_pool.extend(e.name for e in historical_card.real_entities)
        dedup_people: list[str] = []
        seen_p: set[str] = set()
        for p in people_pool:
            cleaned_p = p.strip()
            if not cleaned_p or _matches_full_video_title(cleaned_p, video_title):
                continue
            if _contains_spoiler_term(cleaned_p, future_spoiler_terms):
                continue
            if cleaned_p.casefold() not in seen_p:
                seen_p.add(cleaned_p.casefold())
                dedup_people.append(cleaned_p)
        scene_scope_lower = f"{(eff_chapter_title or '').casefold()} {scene_lower}".strip()
        in_scene = [
            p
            for p in dedup_people
            if p.casefold() in scene_scope_lower
            or any(tok.casefold() in scene_scope_lower for tok in p.split() if len(tok) >= 4)
        ]
        if in_scene:
            subjects = ", ".join(in_scene[:2])
        elif eff_scene_text and eff_scene_text.strip():
            clean_ch = clean_diegetic_chapter_title(eff_chapter_title)
            subjects = clean_ch or (", ".join(scene_entities[:2]) if scene_entities else subject_header.title())
        else:
            chosen_people = dedup_people[:2]
            subjects = ", ".join(chosen_people) if chosen_people else subject_header.title()

    # 5) Status (localizado según `language`)
    if fs is not None and (fs.core_mysteries or fs.disputed_or_unknown):
        status = (
            t("labels.unresolved", language)
            if any(
                k in scene_lower
                for k in (
                    "mystery", "unknown", "unexplained", "theory", "theories", "disputed", "unresolved",
                    "misterio", "desconocido", "inexplicable", "teoría", "teorías", "disputado", "sin resolver", "incógnita",
                )
            )
            else t("labels.open_dossier", language)
        )
    elif historical_card is not None and historical_card.legend_or_unconfirmed:
        status = t("labels.under_review", language)
    else:
        status = t("labels.confirmed_record", language)

    # 6) Title (diegético, completo <= 5 palabras y estrictamente consistente con `matched_date`)
    title = build_diegetic_card_title(
        scene_text=eff_scene_text,
        chapter_title=eff_chapter_title,
        historical_card=historical_card,
        blueprint=blueprint,
        story_bible=effective_bible,
        canonical_date=matched_date,
        theme=theme,
        card_index=max(0, file_number - 1),
        language=language,
    )
    title = _ARCHIVAL_ISO_JAN1_RE.sub(r"\1", title)

    # 7) Key Evidence bullets: derivados EXCLUSIVAMENTE de esta escena (8–18 palabras completas, sin placeholders ni cortes)
    prior_bullets = used_evidence_bullets if used_evidence_bullets is not None else set()

    def _is_bullet_already_used(candidate: str) -> bool:
        norm = candidate.casefold().strip()
        if norm in prior_bullets:
            return True
        return any(_bullet_token_overlap(candidate, prev) >= 0.65 for prev in prior_bullets)

    key_evidence: list[str] = []
    if eff_bullets:
        for bullet in validate_evidence_bullets(eff_bullets, min_words=8, max_words=18):
            if contains_hardcoded_evidence_placeholder(bullet, eff_scene_text):
                continue
            if _contains_spoiler_term(bullet, future_spoiler_terms):
                continue
            if matched_date and _contains_conflicting_date(bullet, matched_date):
                continue
            if _is_bullet_already_used(bullet):
                continue
            key_evidence.append(bullet)
            if len(key_evidence) >= 3:
                break

    if len(key_evidence) < 3 and (eff_scene_text is None or eff_scene_text.strip()):
        # Si hay `eff_scene_text`, solo usar hechos de fact_sheet que coincidan léxicamente con ESTA escena (>= 2 palabras en común).
        raw_facts_pool: list[str] = []
        if fs is not None:
            raw_facts_pool.extend(fs.confirmed_facts)
        if historical_card is not None:
            raw_facts_pool.extend(historical_card.verifiable_facts)
        if timeline_entries:
            raw_facts_pool.extend(
                ev for dt, ev in timeline_entries if dt.casefold() == matched_date.casefold()
            )
        if eff_scene_text and eff_scene_text.strip():
            scene_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", eff_scene_text)}
            scene_matched_facts = [
                f
                for f in raw_facts_pool
                if f
                and f.strip()
                and not contains_hardcoded_evidence_placeholder(f, eff_scene_text)
                and len(scene_words & {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", f)}) >= 2
            ]
        elif not eff_bullets:
            scene_matched_facts = [
                f
                for f in raw_facts_pool
                if f and f.strip() and not contains_hardcoded_evidence_placeholder(f, None)
            ]
        else:
            scene_matched_facts = []
        fallback_bullets = _best_matching_sentence_or_fact(
            eff_scene_text,
            scene_matched_facts,
            segment_index,
            canonical_date=matched_date,
        )
        for fb in validate_evidence_bullets(fallback_bullets, min_words=8, max_words=18):
            if contains_hardcoded_evidence_placeholder(fb, eff_scene_text):
                continue
            if _contains_spoiler_term(fb, future_spoiler_terms):
                continue
            if _is_bullet_already_used(fb):
                continue
            if any(_bullet_token_overlap(fb, existing) >= 0.55 for existing in key_evidence):
                continue
            key_evidence.append(fb)
            if len(key_evidence) >= 3:
                break

    # Nunca rellenar con texto genérico/placeholder hardcodeado si esta escena no tiene evidencia nueva válida.
    # Validación de coherencia escena-tarjeta antes de renderizar:
    if eff_scene_text and eff_scene_text.strip() and key_evidence:
        subjects, coherent_record, was_coherent = ensure_scene_card_coherence(
            subject=subjects,
            record=" ".join(key_evidence),
            chapter_title=eff_chapter_title,
            narration_text=eff_scene_text,
            max_record_chars=MAX_CARD_RECORD_CHARS,
            language=language,
        )
        if not was_coherent and coherent_record:
            key_evidence = [coherent_record]

    if used_evidence_bullets is not None:
        for b in key_evidence:
            used_evidence_bullets.add(b.casefold().strip())

    # 8) Excerpt anti-repetición: usar SOLO una cita nueva no vista en `used_excerpts`; si no hay, ocultar el bloque.
    excerpt_label = ""
    excerpt_text = ""
    fresh_quote = extract_primary_quote(
        scene_text,
        blueprint=blueprint,
        historical_card=historical_card,
        fact_sheet=fs,
        used_quotes=used_excerpts,
        segment_index=segment_index,
    )
    if fresh_quote and not _contains_spoiler_term(fresh_quote, future_spoiler_terms):
        if used_excerpts is not None:
            used_excerpts.add(fresh_quote.casefold())
        excerpt_label = t("labels.archive_excerpt", language)
        excerpt_text = f'"{fresh_quote}"'

    return EvidenceCardData(
        file_number=file_number,
        subject_header=sanitize_display_text(subject_header, language=language, drop_heading_lines=False) or subject_header,
        title=sanitize_display_text(title, language=language, drop_heading_lines=False) or title,
        date=sanitize_display_text(matched_date, language=language, drop_heading_lines=False) or matched_date,
        location=sanitize_display_text(location, language=language, drop_heading_lines=False) or location,
        subjects=sanitize_display_text(subjects, language=language, drop_heading_lines=False) or subjects,
        status=sanitize_display_text(status, language=language, drop_heading_lines=False) or status,
        key_evidence=[
            sanitize_display_text(b, language=language, drop_heading_lines=False) or b for b in key_evidence
        ],
        excerpt_label=sanitize_display_text(excerpt_label, language=language, drop_heading_lines=False) if excerpt_label else "",
        excerpt_text=sanitize_display_text(excerpt_text, language=language, drop_heading_lines=False) if excerpt_text else "",
    )


def render_evidence_card_html(
    card: EvidenceCardData,
    *,
    template_path: str | Path | None = None,
    language: str = "en",
) -> str:
    """Renderiza el HTML/CSS proporcional de una Evidence Card desde `templates/cards/evidence_card.html`."""
    tpl_path = Path(template_path) if template_path is not None else DEFAULT_EVIDENCE_CARD_TEMPLATE
    template_html = tpl_path.read_text(encoding="utf-8")
    evidence_items_html = "\n          ".join(
        f"<li>{html.escape(item)}</li>" for item in card.key_evidence
    )
    rendered = template_html
    if not card.excerpt_text.strip():
        rendered = re.sub(
            r"\s*<footer class=\"excerpt-box\">.*?</footer>",
            "",
            rendered,
            flags=re.DOTALL,
        )
    replacements = {
        "{{html_lang}}": html.escape(t("html_lang", language)),
        "{{page_title}}": html.escape(t("labels.evidence_card_page_title", language)),
        "{{evidence_file_prefix}}": html.escape(t("labels.evidence_file_prefix", language)),
        "{{label_date}}": html.escape(t("labels.date", language)),
        "{{label_location}}": html.escape(t("labels.location", language)),
        "{{label_subjects}}": html.escape(t("labels.subjects", language)),
        "{{label_status}}": html.escape(t("labels.status", language)),
        "{{label_key_evidence}}": html.escape(t("labels.key_evidence", language)),
        "{{file_number}}": f"{card.file_number:02d}",
        "{{subject_header}}": html.escape(card.subject_header),
        "{{title}}": html.escape(card.title),
        "{{date}}": html.escape(card.date),
        "{{location}}": html.escape(card.location),
        "{{subjects}}": html.escape(card.subjects),
        "{{status}}": html.escape(card.status),
        "{{key_evidence_items}}": evidence_items_html,
        "{{excerpt_label}}": html.escape(card.excerpt_label),
        "{{excerpt_text}}": html.escape(card.excerpt_text),
    }
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    return rendered


def render_documentary_plate(
    output_path: str | Path,
    *,
    shot_type: DocumentaryShotType,
    theme: str,
    segment_index: int,
    width: int = 1920,
    height: int = 1080,
    modern_era: bool = False,
    scene: Scene | None = None,
    canonical_date_override: str | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    fact_sheet: FactSheet | None = None,
    story_bible: StoryBible | None = None,
    scene_text: str | None = None,
    chapter_title: str | None = None,
    evidence_bullets: Sequence[str] | None = None,
    evidence_card_number: int | None = None,
    primary_quote: str | None = None,
    used_excerpts: set[str] | None = None,
    used_evidence_bullets: set[str] | None = None,
    used_quote_highlights: set[str] | None = None,
    future_spoiler_terms: set[str] | None = None,
    timeline_entries_override: Sequence[tuple[str, str]] | None = None,
    video_title: str | None = None,
    prev_evidence_card: EvidenceCardData | None = None,
    active_timeline_index: int | None = None,
    total_segments: int = 1,
    language: str = "en",
) -> Path:
    """Genera una escena documental 16:9 variada acorde al plano, `story_bible` y escena actual."""
    validate_visual_template_for_channel("archive_documentary", shot_type)
    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    rng = random.Random(segment_index * 7919 + hash(theme) % 997)
    scale = height / 1080.0

    # Solo permitir `timeline_card` cuando hay >= 3 fechas distintas Y pasan validación cronológica/story_bible; si no, fallback.
    distinct_timeline_entries = (
        list(timeline_entries_override)
        if timeline_entries_override is not None
        else extract_distinct_timeline_entries(
            blueprint,
            historical_card,
            story_bible=effective_bible,
            language=language,
        )
    )
    if shot_type == "timeline_card":
        tl_valid, _tl_reasons = validate_timeline_entries(
            distinct_timeline_entries,
            story_bible=effective_bible,
        )
        if not tl_valid or len(distinct_timeline_entries) < 3:
            shot_type = "evidence_dossier"

    # Nunca usar texto de narración del propio guion ni reciclar citas ya mostradas en `transmission_excerpt`.
    resolved_quote: str | None = None
    if shot_type == "transmission_excerpt":
        if primary_quote and primary_quote.strip():
            cand_q = " ".join(primary_quote.strip().split()).strip('"“”')
            if (
                is_valid_archival_quote(cand_q)
                and not _quote_contradicts_scene(cand_q, scene_text)
                and (used_excerpts is None or cand_q.casefold() not in used_excerpts)
            ):
                resolved_quote = cand_q
        else:
            resolved_quote = extract_primary_quote(
                scene_text,
                blueprint=blueprint,
                historical_card=historical_card,
                fact_sheet=fact_sheet,
                used_quotes=used_excerpts,
                segment_index=segment_index,
                require_scene_match=True,
            )
        if not resolved_quote:
            shot_type = "evidence_dossier"
        elif used_excerpts is not None:
            used_excerpts.add(resolved_quote.casefold())

    # Validar waypoints de `map_route` antes de renderizar (origen != destino y >= 2 lugares distintos)
    validated_map_labels: list[str] = []
    if shot_type == "map_route":
        validated_map_labels = extract_map_place_labels(
            scene_text,
            story_bible=effective_bible,
            blueprint=blueprint,
            historical_card=historical_card,
            fact_sheet=fact_sheet,
            max_labels=3,
        )
        if len(validated_map_labels) < 2:
            shot_type = "evidence_dossier"

    # Validar que `evidence_dossier` tenga bullets reales y pase el grounding de Evidence Card;
    # si falla, hacer fallback automático a un template visual compatible (`archival_landscape`).
    prepared_evidence_card: EvidenceCardData | None = None
    if shot_type == "evidence_dossier":
        card_num = (
            evidence_card_number
            if evidence_card_number is not None and evidence_card_number >= 1
            else (segment_index + 1)
        )
        preview_excerpts = set(used_excerpts) if used_excerpts is not None else None
        preview_bullets = set(used_evidence_bullets) if used_evidence_bullets is not None else None
        candidate_card = build_evidence_card_data(
            file_number=card_num,
            scene=scene,
            canonical_date_override=canonical_date_override,
            scene_text=scene_text,
            chapter_title=chapter_title,
            evidence_bullets=evidence_bullets,
            fact_sheet=fact_sheet,
            historical_card=historical_card,
            blueprint=blueprint,
            story_bible=effective_bible,
            used_excerpts=preview_excerpts,
            used_evidence_bullets=preview_bullets,
            future_spoiler_terms=future_spoiler_terms,
            video_title=video_title,
            theme=theme,
            segment_index=segment_index,
            language=language,
        )
        card_valid, _card_reasons = validate_evidence_card(
            candidate_card,
            video_title=video_title,
            prev_card=prev_evidence_card,
        )
        if not candidate_card.key_evidence or not card_valid:
            shot_type = "archival_landscape"
        else:
            prepared_evidence_card = candidate_card
            if used_excerpts is not None and preview_excerpts is not None:
                used_excerpts.update(preview_excerpts)
            if used_evidence_bullets is not None and preview_bullets is not None:
                used_evidence_bullets.update(preview_bullets)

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

        p0 = (int(width * 0.16), int(height * (0.66 if segment_index % 2 == 0 else 0.36)))
        p1 = (int(width * 0.48), int(height * 0.46))
        p2 = (int(width * 0.78), int(height * (0.36 if segment_index % 2 == 0 else 0.64)))
        route_pts = []
        for t_i in range(41):
            bezier_t = t_i / 40.0
            rx = (1 - bezier_t) ** 2 * p0[0] + 2 * (1 - bezier_t) * bezier_t * p1[0] + bezier_t**2 * p2[0]
            ry = (1 - bezier_t) ** 2 * p0[1] + 2 * (1 - bezier_t) * bezier_t * p1[1] + bezier_t**2 * p2[1]
            route_pts.append((rx, ry))
        for i in range(0, len(route_pts) - 1, 2):
            draw.line([route_pts[i], route_pts[i + 1]], fill=(232, 162, 62, 225), width=max(2, width // 360))

        # Brújula dibujada ANTES de las etiquetas y en esquina superior derecha libre para no tapar el destino
        rcx, rcy, rr = int(width * 0.90), int(height * 0.14), int(min(width, height) * 0.055)
        draw.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=(212, 182, 128, 120), width=2)
        draw.line([(rcx - rr, rcy), (rcx + rr, rcy)], fill=(212, 182, 128, 120), width=1)
        draw.line([(rcx, rcy - rr), (rcx, rcy + rr)], fill=(212, 182, 128, 120), width=1)
        draw.polygon([(rcx, rcy - rr), (rcx - 6, rcy), (rcx + 6, rcy)], fill=(232, 162, 62, 190))

        # Mapear 2 etiquetas a (origen, destino) y 3 etiquetas a (origen, tránsito, destino)
        # para que TODOS los waypoints visibles tengan su etiqueta sin dejar ninguno en blanco.
        place_labels = validated_map_labels
        active_waypoints = (p0, p2) if len(place_labels) == 2 else (p0, p1, p2)
        for wp in active_waypoints:
            r = max(5, width // 170)
            draw.ellipse([wp[0] - r * 2, wp[1] - r * 2, wp[0] + r * 2, wp[1] + r * 2], outline=(232, 162, 62, 160), width=2)
            draw.ellipse([wp[0] - r, wp[1] - r, wp[0] + r, wp[1] + r], fill=(248, 212, 130, 240))

        if place_labels:
            lbl_font = _load_ttf(_FONT_CANDIDATES_MONO, max(11, int(round(16 * scale))))
            for idx_lbl, place_name in enumerate(place_labels[: len(active_waypoints)]):
                wx, wy = active_waypoints[idx_lbl]
                tb = draw.textbbox((0, 0), place_name, font=lbl_font)
                tw = tb[2] - tb[0]
                th = tb[3] - tb[1]
                pad_lx = int(12 * scale)
                pad_ly = int(6 * scale)
                pill_w = tw + pad_lx * 2
                pill_h = th + pad_ly * 2
                # Posicionar de forma limpia sin chocar con bordes, brújula ni subtítulos inferiores
                lx0 = max(int(width * 0.06), min(width - pill_w - int(width * 0.06), wx - pill_w // 2))
                ly0 = wy - pill_h - int(22 * scale) if wy > int(height * 0.45) else wy + int(24 * scale)
                ly0 = max(int(height * 0.22), min(int(height * 0.72) - pill_h, ly0))
                draw.rectangle(
                    [lx0, ly0, lx0 + pill_w, ly0 + pill_h],
                    fill=(12, 18, 26, 232),
                    outline=(217, 155, 68, 165),
                    width=1,
                )
                draw.text((lx0 + pad_lx, ly0 + pad_ly - 1), place_name, fill=(244, 226, 190, 245), font=lbl_font)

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
        # Tarjeta de evidencia proporcional sincronizada con Fact Sheet + párrafo exacto (sin 60% vacío)
        canvas = _vertical_gradient(width, height, (12, 16, 22), (22, 27, 36))
        _draw_radial_glow(canvas, width * 0.50, height * 0.44, width * 0.38, (217, 145, 58), 64)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        assert prepared_evidence_card is not None
        card_data = prepared_evidence_card

        # Marco proporcional ocupando 10%..80% vertical (dejando tercio inferior limpio para subtítulos)
        card_x0, card_y0 = int(width * 0.10), int(height * 0.08)
        card_x1, card_y1 = int(width * 0.90), int(height * 0.80)
        draw.rectangle([card_x0, card_y0, card_x1, card_y1], fill=(15, 20, 29, 238), outline=(217, 155, 68, 130), width=2)
        draw.rectangle([card_x0, card_y0, card_x0 + max(6, int(8 * scale)), card_y1], fill=(217, 119, 6, 240))

        pad_x = int(46 * scale)
        tx = card_x0 + pad_x
        right_x = card_x1 - pad_x
        inner_w = right_x - tx
        ty = card_y0 + int(30 * scale)

        # 1) Header + Date Stamp (nunca YYYY-01-01)
        stamp_w, stamp_h = int(230 * scale), int(42 * scale)
        sx0, sy0 = right_x - stamp_w, ty - int(4 * scale)
        draw.rectangle([sx0, sy0, right_x, sy0 + stamp_h], fill=(217, 119, 6, 32), outline=(217, 155, 68, 165), width=2)
        st_lines, st_font, _ = _fit_wrapped_text(
            draw,
            card_data.date,
            _FONT_CANDIDATES_MONO,
            start_size=max(11, int(round(17 * scale))),
            min_size=max(9, int(round(11 * scale))),
            max_width_px=stamp_w - int(18 * scale),
            max_height_px=stamp_h - int(8 * scale),
        )
        if st_lines:
            draw.text((sx0 + int(12 * scale), sy0 + int(11 * scale)), st_lines[0], fill=(245, 185, 91, 240), font=st_font)

        hdr_lines, hdr_font, hdr_step = _fit_wrapped_text(
            draw,
            f"{t('labels.evidence_file_prefix', language)}{card_data.file_number:02d}  ·  {card_data.subject_header}",
            _FONT_CANDIDATES_MONO,
            start_size=max(12, int(round(19 * scale))),
            min_size=max(10, int(round(13 * scale))),
            max_width_px=inner_w - stamp_w - int(24 * scale),
            max_height_px=int(44 * scale),
        )
        for hln in hdr_lines:
            draw.text((tx, ty), hln, fill=(232, 178, 96, 240), font=hdr_font)
            ty += hdr_step
        ty = max(ty + int(8 * scale), sy0 + stamp_h + int(10 * scale))
        draw.line([(tx, ty), (right_x, ty)], fill=(217, 155, 68, 85), width=1)
        ty += int(16 * scale)

        # 2) Main Title
        title_lines, title_font, title_step = _fit_wrapped_text(
            draw,
            card_data.title,
            _FONT_CANDIDATES_BOLD,
            start_size=max(18, int(round(34 * scale))),
            min_size=max(14, int(round(20 * scale))),
            max_width_px=inner_w,
            max_height_px=int(84 * scale),
        )
        for tln in title_lines:
            draw.text((tx, ty), tln, fill=(248, 250, 252, 248), font=title_font)
            ty += title_step
        ty += int(18 * scale)

        # 3) 4-column Structured Metadata Grid (DATE | LOCATION | SUBJECTS | STATUS)
        grid_gap = int(14 * scale)
        cell_w = (inner_w - grid_gap * 3) // 4
        cell_h = int(96 * scale)
        meta_fields = (
            (t("labels.date", language), card_data.date, False),
            (t("labels.location", language), card_data.location, False),
            (t("labels.subjects", language), card_data.subjects, False),
            (t("labels.status", language), card_data.status, True),
        )
        label_font = _load_ttf(_FONT_CANDIDATES_MONO, max(10, int(round(13 * scale))))
        for col_i, (label, val, is_status) in enumerate(meta_fields):
            cx0 = tx + col_i * (cell_w + grid_gap)
            cx1 = cx0 + cell_w
            cy0 = ty
            cy1 = ty + cell_h
            draw.rectangle([cx0, cy0, cx1, cy1], fill=(24, 32, 46, 220), outline=(148, 163, 184, 65), width=1)
            draw.line([(cx0, cy0), (cx1, cy0)], fill=(217, 155, 68, 150), width=2)
            draw.text((cx0 + int(14 * scale), cy0 + int(12 * scale)), label, fill=(217, 160, 91, 235), font=label_font)
            val_lines, val_font, val_step = _fit_wrapped_text(
                draw,
                val,
                _FONT_CANDIDATES_MONO if is_status else _FONT_CANDIDATES_BOLD,
                start_size=max(11, int(round(17 * scale))),
                min_size=max(9, int(round(12 * scale))),
                max_width_px=cell_w - int(28 * scale),
                max_height_px=cell_h - int(42 * scale),
            )
            vy = cy0 + int(36 * scale)
            val_color = (251, 191, 36, 245) if is_status else (226, 232, 240, 238)
            for vln in val_lines[:2]:
                draw.text((cx0 + int(14 * scale), vy), vln, fill=val_color, font=val_font)
                vy += val_step
        ty += cell_h + int(20 * scale)

        # 4) Bottom Excerpt box solo si hay una cita nueva relevante (nunca reciclar citas viejas)
        has_excerpt = bool(card_data.excerpt_text.strip())
        excerpt_h = int(112 * scale) if has_excerpt else 0
        ex_y1 = card_y1 - int(24 * scale)
        ex_y0 = ex_y1 - excerpt_h

        # 5) KEY EVIDENCE section fills middle proportionally (y aprovecha el espacio si no hay excerpt)
        ev_y0 = ty
        ev_y1 = max(ev_y0 + int(90 * scale), (ex_y0 - int(18 * scale)) if has_excerpt else (card_y1 - int(24 * scale)))
        draw.rectangle([tx, ev_y0, right_x, ev_y1], fill=(19, 26, 38, 208), outline=(148, 163, 184, 58), width=1)
        draw.text((tx + int(20 * scale), ev_y0 + int(14 * scale)), t("labels.key_evidence", language), fill=(232, 178, 96, 240), font=label_font)
        ev_cur_y = ev_y0 + int(42 * scale)
        avail_ev_h = max(int(48 * scale), ev_y1 - ev_cur_y - int(14 * scale))
        per_bullet_h = max(int(26 * scale), avail_ev_h // max(1, len(card_data.key_evidence)))
        for bullet in card_data.key_evidence:
            b_lines, b_font, b_step = _fit_wrapped_text(
                draw,
                f"▪  {bullet}",
                _FONT_CANDIDATES_SERIF,
                start_size=max(13, int(round(21 * scale))),
                min_size=max(10, int(round(14 * scale))),
                max_width_px=inner_w - int(40 * scale),
                max_height_px=per_bullet_h,
            )
            for bln in b_lines:
                if ev_cur_y + b_step <= ev_y1 - int(8 * scale):
                    draw.text((tx + int(20 * scale), ev_cur_y), bln, fill=(219, 228, 240, 238), font=b_font)
                    ev_cur_y += b_step
            ev_cur_y += int(6 * scale)

        # Render bottom Excerpt panel únicamente si hay cita nueva no repetida
        if has_excerpt:
            draw.rectangle([tx, ex_y0, right_x, ex_y1], fill=(12, 16, 24, 230), outline=(217, 155, 68, 70), width=1)
            draw.rectangle([tx, ex_y0, tx + max(4, int(5 * scale)), ex_y1], fill=(232, 178, 96, 240))
            draw.text((tx + int(22 * scale), ex_y0 + int(12 * scale)), card_data.excerpt_label, fill=(232, 178, 96, 235), font=label_font)
            ex_lines, ex_font, ex_step = _fit_wrapped_text(
                draw,
                card_data.excerpt_text,
                _FONT_CANDIDATES_ITALIC,
                start_size=max(12, int(round(20 * scale))),
                min_size=max(10, int(round(14 * scale))),
                max_width_px=inner_w - int(44 * scale),
                max_height_px=excerpt_h - int(42 * scale),
            )
            ex_cur_y = ex_y0 + int(38 * scale)
            for eln in ex_lines[:3]:
                draw.text((tx + int(22 * scale), ex_cur_y), eln, fill=(241, 230, 210, 235), font=ex_font)
                ex_cur_y += ex_step

        canvas.alpha_composite(overlay)

    elif shot_type == "timeline_card":
        # Línea de tiempo histórica limpia con >= 3 hitos verificados y fechas distintas del episodio
        canvas = _vertical_gradient(width, height, (11, 17, 26), (20, 28, 40))
        _draw_radial_glow(canvas, width * 0.50, height * 0.45, width * 0.40, (198, 144, 68), 60)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        entries = distinct_timeline_entries[:5]
        timeline_header = _build_dynamic_card_header(
            historical_card=historical_card,
            blueprint=blueprint,
            chapter_title=chapter_title,
            theme=theme,
            fallback_suffix=f"{entries[0][0]} – {entries[-1][0]}",
            language=language,
        )
        th_lines, th_font, th_step = _fit_wrapped_text(
            draw,
            timeline_header,
            _FONT_CANDIDATES_MONO,
            start_size=max(12, int(round(18 * scale))),
            min_size=max(10, int(round(13 * scale))),
            max_width_px=int(width * 0.76),
            max_height_px=int(48 * scale),
        )
        th_y = int(height * 0.18)
        for th_ln in th_lines:
            draw.text((int(width * 0.12), th_y), th_ln, fill=(232, 178, 96, 225), font=th_font)
            th_y += th_step

        line_y = int(height * 0.44)
        n_pts = len(entries)
        safe_margin_x, col_w, node_boxes = compute_timeline_node_layout(n_pts, width=width, height=height)
        x_start = node_boxes[0][1]
        x_end = node_boxes[-1][1] if n_pts > 1 else (width - safe_margin_x)
        draw.line([(x_start, line_y), (x_end, line_y)], fill=(217, 155, 68, 120), width=max(2, int(3 * scale)))

        active_i = (
            max(0, min(n_pts - 1, active_timeline_index))
            if active_timeline_index is not None
            else resolve_active_timeline_index(
                entries,
                scene_text=scene_text,
                chapter_title=chapter_title,
                story_bible=effective_bible,
                segment_index=segment_index,
                total_segments=total_segments,
            )
        )
        text_pad = int(round(8 * scale))
        text_max_w = max(int(round(80 * scale)), col_w - 2 * text_pad)
        for i, (dt_label, ev_text) in enumerate(entries):
            col_left, px, col_right = node_boxes[i]
            r = int((14 if i == active_i else 9) * scale)
            node_fill = (245, 166, 35, 245) if i == active_i else (150, 170, 195, 200)
            if i == active_i:
                draw.ellipse([px - r * 2, line_y - r * 2, px + r * 2, line_y + r * 2], outline=(245, 166, 35, 120), width=2)
            draw.ellipse([px - r, line_y - r, px + r, line_y + r], fill=node_fill)

            date_txt = dt_label.strip().upper()
            dt_lines, dt_font, dt_step = _fit_wrapped_text(
                draw,
                date_txt,
                _FONT_CANDIDATES_BOLD,
                start_size=max(15, int(round(24 * scale))),
                min_size=max(11, int(round(14 * scale))),
                max_width_px=text_max_w,
                max_height_px=int(64 * scale),
            )
            dt_y = line_y - int(28 * scale) - dt_step * len(dt_lines)
            for dln in dt_lines:
                lw = int(round(draw.textlength(dln, font=dt_font)))
                tx_d = max(safe_margin_x, min(width - safe_margin_x - lw, px - lw // 2))
                draw.text((tx_d, dt_y), dln, fill=(244, 246, 250, 240 if i == active_i else 175), font=dt_font)
                dt_y += dt_step

            ev_lines, ev_font, ev_step = _fit_wrapped_text(
                draw,
                ev_text,
                _FONT_CANDIDATES_SERIF,
                start_size=max(12, int(round(19 * scale))),
                min_size=max(10, int(round(13 * scale))),
                max_width_px=text_max_w,
                max_height_px=int(height * 0.24),
            )
            ev_y = line_y + int(32 * scale)
            for ln in ev_lines:
                lw = int(round(draw.textlength(ln, font=ev_font)))
                tx_e = max(safe_margin_x, min(width - safe_margin_x - lw, px - lw // 2))
                draw.text((tx_e, ev_y), ln, fill=(208, 218, 232, 225 if i == active_i else 160), font=ev_font)
                ev_y += ev_step

        canvas.alpha_composite(overlay)

    elif shot_type == "transmission_excerpt":
        # Tarjeta limpia con extracto de cita primaria o archivo histórico verificado (nunca narración del guion)
        canvas = _vertical_gradient(width, height, (14, 15, 19), (24, 22, 24))
        _draw_radial_glow(canvas, width * 0.48, height * 0.45, width * 0.36, (224, 150, 56), 72)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        excerpt = resolved_quote or ""

        bx0, by0 = int(width * 0.14), int(height * 0.22)
        bx1, by1 = int(width * 0.86), int(height * 0.68)
        draw.rectangle([bx0, by0, bx1, by1], fill=(15, 18, 24, 215), outline=(224, 168, 88, 90), width=1)
        draw.rectangle([bx0, by0, bx0 + max(5, int(6 * scale)), by1], fill=(235, 152, 42, 240))

        tx = bx0 + int(48 * scale)
        ty = by0 + int(34 * scale)
        max_q_w = (bx1 - bx0) - int(96 * scale)
        scene_quote_date = (
            sanitize_archival_date(canonical_date_override, language=language)
            if canonical_date_override and canonical_date_override.strip()
            else resolve_scene_date_truth(
                scene=scene,
                scene_text=scene_text,
                chapter_title=chapter_title,
                evidence_bullets=evidence_bullets,
                historical_card=historical_card,
                blueprint=blueprint,
                story_bible=effective_bible,
                segment_index=segment_index,
                language=language,
            )[1]
        )
        if scene_quote_date.upper() in {"ARCHIVAL RECORD", t("labels.archival_record", language).upper()}:
            scene_quote_date = ""
        excerpt_header = _build_dynamic_card_header(
            historical_card=historical_card,
            blueprint=blueprint,
            chapter_title=chapter_title,
            theme=theme,
            scene_date_override=scene_quote_date or None,
            language=language,
        )
        eh_lines, eh_font, eh_step = _fit_wrapped_text(
            draw,
            excerpt_header,
            _FONT_CANDIDATES_MONO,
            start_size=max(12, int(round(18 * scale))),
            min_size=max(10, int(round(13 * scale))),
            max_width_px=max_q_w,
            max_height_px=int(48 * scale),
        )
        for eln in eh_lines:
            draw.text((tx, ty), eln, fill=(235, 178, 92, 225), font=eh_font)
            ty += eh_step
        ty += int(18 * scale)

        q_lines, q_font, q_step = _fit_wrapped_text(
            draw,
            f'"{excerpt}"',
            _FONT_CANDIDATES_ITALIC,
            start_size=max(18, int(round(34 * scale))),
            min_size=max(13, int(round(18 * scale))),
            max_width_px=max_q_w,
            max_height_px=max(int(80 * scale), (by1 - int(28 * scale)) - ty),
        )
        for ln in q_lines:
            draw.text((tx, ty), ln, fill=(246, 244, 238, 242), font=q_font)
            ty += q_step

        canvas.alpha_composite(overlay)

    elif shot_type == "atmospheric_chart":
        # Gráfico analítico con ejes X/Y etiquetados desde datos numéricos reales del guion/Fact Sheet.
        canvas = _vertical_gradient(width, height, (11, 16, 23), (22, 26, 34))
        _draw_radial_glow(canvas, width * 0.54, height * 0.46, width * 0.38, (212, 138, 62), 66)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        axis_font = _load_ttf(_FONT_CANDIDATES_MONO, max(10, int(round(13 * scale))))

        chart_x0, chart_y0 = int(width * 0.18), int(height * 0.30)
        chart_x1, chart_y1 = int(width * 0.86), int(height * 0.64)
        draw.rectangle([chart_x0, chart_y0, chart_x1, chart_y1], fill=(14, 19, 27, 215), outline=(212, 162, 88, 105), width=2)

        # Ejes explícitos X e Y
        draw.line([(chart_x0, chart_y0), (chart_x0, chart_y1)], fill=(232, 186, 108, 220), width=max(2, int(2 * scale)))
        draw.line([(chart_x0, chart_y1), (chart_x1, chart_y1)], fill=(232, 186, 108, 220), width=max(2, int(2 * scale)))

        numeric_pts = extract_numeric_data_points(
            scene_text,
            blueprint=blueprint,
            historical_card=historical_card,
        )
        timeline_dates = [dt for dt, _ in extract_distinct_timeline_entries(blueprint=blueprint, historical_card=historical_card)]

        if numeric_pts:
            primary_unit = numeric_pts[0][2].upper()
            vals = [p[1] for p in numeric_pts[:6]]
            y_max = max(vals)
            y_min = min(0.0, min(vals))
            if y_max <= y_min:
                y_max = y_min + 1.0
        else:
            primary_unit = t("labels.index", language)
            vals = []
            y_min, y_max = 0.0, 100.0

        for row in range(5):
            frac = row / 4.0
            gy = chart_y1 - int((chart_y1 - chart_y0) * frac)
            if 0 < row < 4:
                draw.line([(chart_x0, gy), (chart_x1, gy)], fill=(190, 174, 146, 38), width=1)
            tick_val = y_min + (y_max - y_min) * frac
            tick_label = f"{tick_val:,.0f}" if abs(tick_val) >= 10 else f"{tick_val:.1f}"
            draw.text((int(width * 0.115), gy - int(7 * scale)), tick_label, fill=(198, 208, 222, 215), font=axis_font)
        draw.text((int(width * 0.115), chart_y0 - int(22 * scale)), primary_unit[:14], fill=(232, 178, 96, 225), font=axis_font)

        x_labels: list[str] = []
        if len(vals) >= 2:
            x_labels = [p[0][:14] for p in numeric_pts[: len(vals)]]
        elif timeline_dates:
            x_labels = [d[:14] for d in timeline_dates[:5]]
        elif historical_card is not None and historical_card.exact_period.strip():
            x_labels = [historical_card.exact_period.strip()[:14]]
        else:
            x_labels = [t("labels.record", language)]

        for col_i, x_lbl in enumerate(x_labels):
            denom = max(1, len(x_labels) - 1)
            gx = chart_x0 + int((chart_x1 - chart_x0) * (col_i / float(denom))) if len(x_labels) > 1 else (chart_x0 + chart_x1) // 2
            if 0 < col_i < len(x_labels) - 1:
                draw.line([(gx, chart_y0), (gx, chart_y1)], fill=(190, 174, 146, 32), width=1)
            draw.line([(gx, chart_y1), (gx, chart_y1 + int(6 * scale))], fill=(232, 186, 108, 220), width=2)
            draw.text((max(chart_x0, gx - int(32 * scale)), chart_y1 + int(10 * scale)), x_lbl, fill=(198, 208, 222, 215), font=axis_font)

        if len(vals) >= 2:
            # Trazar barras/puntos reales con los valores cuantitativos extraídos
            plot_pts: list[tuple[float, float]] = []
            pad_x = int(28 * scale)
            span_x = max(1, (chart_x1 - chart_x0) - 2 * pad_x)
            for idx_v, v in enumerate(vals):
                px = chart_x0 + pad_x + span_x * (idx_v / float(len(vals) - 1))
                norm_v = (v - y_min) / (y_max - y_min)
                py = chart_y1 - int((chart_y1 - chart_y0 - 28) * norm_v) - 14
                plot_pts.append((px, py))
            draw.line(plot_pts, fill=(242, 168, 66, 232), width=max(3, int(4 * scale)))
            mr = max(5, int(6 * scale))
            for mx, my in plot_pts:
                draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(252, 216, 138, 245))
        elif len(vals) == 1:
            # Un único dato cuantitativo real: barra horizontal medida con etiqueta exacta
            bar_y = (chart_y0 + chart_y1) // 2
            bar_h = max(18, int(26 * scale))
            bar_x1 = chart_x0 + int((chart_x1 - chart_x0) * 0.68)
            draw.rectangle([chart_x0 + 4, bar_y - bar_h // 2, bar_x1, bar_y + bar_h // 2], fill=(242, 168, 66, 225))
            draw.text((bar_x1 + int(12 * scale), bar_y - int(8 * scale)), numeric_pts[0][0], fill=(252, 216, 138, 245), font=axis_font)

        chart_w = chart_x1 - chart_x0
        chart_eyebrow = _build_dynamic_card_header(
            historical_card=historical_card,
            blueprint=blueprint,
            chapter_title=chapter_title,
            theme=theme,
            language=language,
        )
        ce_lines, ce_font, ce_step = _fit_wrapped_text(
            draw,
            chart_eyebrow,
            _FONT_CANDIDATES_MONO,
            start_size=max(12, int(round(18 * scale))),
            min_size=max(10, int(round(13 * scale))),
            max_width_px=chart_w,
            max_height_px=int(40 * scale),
        )
        cy_hdr = int(height * 0.145)
        for celn in ce_lines:
            draw.text((chart_x0, cy_hdr), celn, fill=(232, 178, 96, 225), font=ce_font)
            cy_hdr += ce_step

        header_title = build_diegetic_card_title(
            scene_text=scene_text,
            chapter_title=chapter_title,
            historical_card=historical_card,
            blueprint=blueprint,
            theme=theme,
            card_index=segment_index,
            language=language,
        )
        ct_lines, ct_font, ct_step = _fit_wrapped_text(
            draw,
            header_title,
            _FONT_CANDIDATES_BOLD,
            start_size=max(17, int(round(30 * scale))),
            min_size=max(13, int(round(18 * scale))),
            max_width_px=chart_w,
            max_height_px=max(int(40 * scale), chart_y0 - cy_hdr - int(12 * scale)),
        )
        for ctln in ct_lines:
            draw.text((chart_x0, cy_hdr), ctln, fill=(244, 246, 250, 242), font=ct_font)
            cy_hdr += ct_step

        fact_note = ""
        if historical_card is not None and historical_card.verifiable_facts:
            fact_note = historical_card.verifiable_facts[segment_index % len(historical_card.verifiable_facts)]
        elif blueprint is not None and blueprint.fact_sheet.confirmed_facts:
            fact_note = blueprint.fact_sheet.confirmed_facts[segment_index % len(blueprint.fact_sheet.confirmed_facts)]
        if fact_note:
            note_lines, note_font, note_step = _fit_wrapped_text(
                draw,
                fact_note,
                _FONT_CANDIDATES_SERIF,
                start_size=max(13, int(round(21 * scale))),
                min_size=max(10, int(round(14 * scale))),
                max_width_px=chart_w,
                max_height_px=int(height * 0.12),
            )
            ny = chart_y1 + int(36 * scale)
            for ln in note_lines:
                draw.text((chart_x0, ny), ln, fill=(208, 218, 230, 220), font=note_font)
                ny += note_step

        canvas.alpha_composite(overlay)

    elif shot_type == "network_nodes":
        # Nodos minimalistas con líneas punteadas que se iluminan o se cortan (rutas comerciales, alianzas, colapsos)
        canvas = _vertical_gradient(width, height, (10, 15, 23), (18, 24, 34))
        _draw_radial_glow(canvas, width * 0.50, height * 0.46, width * 0.36, (218, 158, 72), 66)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Grilla sutil de fondo
        step = max(72, width // 14)
        for gx in range(step, width, step):
            draw.line([(gx, 0), (gx, height)], fill=(196, 172, 128, 22), width=1)
        for gy in range(step, height, step):
            draw.line([(0, gy), (width, gy)], fill=(196, 172, 128, 22), width=1)

        node_specs = [
            (0.20, 0.34),
            (0.38, 0.24),
            (0.58, 0.30),
            (0.78, 0.36),
            (0.28, 0.62),
            (0.52, 0.58),
            (0.72, 0.64),
        ]
        nodes_px: list[tuple[int, int]] = []
        for nx_r, ny_r in node_specs:
            jx = rng.uniform(-0.025, 0.025)
            jy = rng.uniform(-0.025, 0.025)
            nodes_px.append((int(width * (nx_r + jx)), int(height * (ny_r + jy))))

        edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (1, 5), (2, 6), (2, 5)]
        scene_lower = (scene_text or "").lower()
        is_collapse_scene = any(
            kw in scene_lower for kw in ("collapse", "sever", "disrupt", "fell", "fall", "destroy", "broken", "cut", "colapso")
        )
        severed_indices = {2, 6, 8} if is_collapse_scene else {(segment_index % len(edges))}

        for e_idx, (a_i, b_i) in enumerate(edges):
            x0, y0 = nodes_px[a_i]
            x1, y1 = nodes_px[b_i]
            is_severed = e_idx in severed_indices
            steps_n = 28
            for s_i in range(0, steps_n, 2):
                if is_severed and 10 <= s_i <= 18:
                    continue
                t0 = s_i / steps_n
                t1 = min(1.0, (s_i + 1) / steps_n)
                px0 = x0 + (x1 - x0) * t0
                py0 = y0 + (y1 - y0) * t0
                px1 = x0 + (x1 - x0) * t1
                py1 = y0 + (y1 - y0) * t1
                line_col = (214, 96, 68, 170) if is_severed else (232, 176, 86, 195)
                draw.line([(px0, py0), (px1, py1)], fill=line_col, width=max(2, int(2.5 * scale)))
            if is_severed:
                mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                cr = int(9 * scale)
                draw.line([(mx - cr, my - cr), (mx + cr, my + cr)], fill=(228, 108, 76, 225), width=max(2, int(2 * scale)))
                draw.line([(mx - cr, my + cr), (mx + cr, my - cr)], fill=(228, 108, 76, 225), width=max(2, int(2 * scale)))

        node_labels = extract_network_topology_node_labels(
            chapter_title=chapter_title,
            scene_text=scene_text,
            evidence_bullets=evidence_bullets,
            fact_sheet=fact_sheet,
            story_bible=effective_bible,
            historical_card=historical_card,
            max_nodes=5,
        )
        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(11, int(round(15 * scale))))
        canvas_safe_right = int(width * 0.94)
        canvas_safe_left = int(width * 0.06)
        for idx_n, (nx, ny) in enumerate(nodes_px):
            is_lit = (idx_n + segment_index) % 2 == 0
            outer_r = int((18 if is_lit else 12) * scale)
            inner_r = int((7 if is_lit else 5) * scale)
            halo_col = (244, 194, 98, 110) if is_lit else (196, 152, 86, 65)
            core_col = (252, 214, 132, 245) if is_lit else (210, 166, 94, 210)
            draw.ellipse([nx - outer_r, ny - outer_r, nx + outer_r, ny + outer_r], outline=halo_col, width=max(2, int(2 * scale)))
            draw.ellipse([nx - inner_r, ny - inner_r, nx + inner_r, ny + inner_r], fill=core_col)
            if idx_n < len(node_labels):
                full_lbl = node_labels[idx_n].upper()
                gap_px = int(10 * scale)
                avail_right = canvas_safe_right - (nx + outer_r + gap_px)
                avail_left = (nx - outer_r - gap_px) - canvas_safe_left
                place_right = avail_right >= int(220 * scale) or avail_right >= avail_left
                max_lbl_w = max(int(160 * scale), min(int(360 * scale), avail_right if place_right else avail_left))
                lbl_lines, lbl_font, lbl_step = _fit_wrapped_text(
                    draw,
                    full_lbl,
                    _FONT_CANDIDATES_MONO,
                    start_size=max(11, int(round(15 * scale))),
                    min_size=max(9, int(round(10 * scale))),
                    max_width_px=max_lbl_w,
                    max_height_px=int(48 * scale),
                )
                total_h = max(lbl_step, len(lbl_lines) * lbl_step)
                start_y = int(ny - total_h / 2)
                for l_idx, l_text in enumerate(lbl_lines[:2]):
                    if place_right:
                        lx = nx + outer_r + gap_px
                    else:
                        bbox = draw.textbbox((0, 0), l_text, font=lbl_font)
                        lw = max(0, bbox[2] - bbox[0])
                        lx = max(canvas_safe_left, nx - outer_r - gap_px - lw)
                    draw.text(
                        (lx, start_y + l_idx * lbl_step),
                        l_text,
                        fill=(232, 224, 206, 225),
                        font=lbl_font,
                    )

        # Etiqueta discreta en esquina inferior derecha (sin colisionar con ARCHIVE LOG arriba-izquierda)
        net_date = (
            sanitize_archival_date(canonical_date_override, language=language)
            if canonical_date_override and canonical_date_override.strip()
            else resolve_scene_date_truth(
                scene=scene,
                scene_text=scene_text,
                chapter_title=chapter_title,
                historical_card=historical_card,
                blueprint=blueprint,
                story_bible=effective_bible,
                segment_index=segment_index,
                language=language,
            )[1]
        )
        net_lbl = t("labels.network_topology", language)
        tag_text = f"{net_lbl} · {net_date}" if net_date else net_lbl
        draw.text((int(width * 0.10), int(height * 0.80)), tag_text[:48], fill=(224, 174, 94, 195), font=mono_f)
        canvas.alpha_composite(overlay)

    elif shot_type == "seismic_wave":
        # Onda sísmica / traza analógica minimalista sobre grilla oscura (terremotos, desastres, señales)
        canvas = _vertical_gradient(width, height, (9, 14, 21), (16, 22, 30))
        _draw_radial_glow(canvas, width * 0.52, height * 0.48, width * 0.42, (218, 152, 62), 62)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        gx0, gy0 = int(width * 0.10), int(height * 0.22)
        gx1, gy1 = int(width * 0.90), int(height * 0.74)
        gw = gx1 - gx0
        gh = gy1 - gy0
        mid_y = gy0 + gh // 2

        # Grilla analógica oscura
        cols, rows_n = 16, 8
        for ci in range(cols + 1):
            x = gx0 + int(gw * (ci / cols))
            alpha = 52 if ci % 4 == 0 else 22
            draw.line([(x, gy0), (x, gy1)], fill=(204, 174, 122, alpha), width=1)
        for ri in range(rows_n + 1):
            y = gy0 + int(gh * (ri / rows_n))
            alpha = 65 if ri == rows_n // 2 else (45 if ri % 2 == 0 else 20)
            draw.line([(gx0, y), (gx1, y)], fill=(204, 174, 122, alpha), width=1)

        # Traza sísmica / analógica con envolvente de pico de evento
        peak_center = 0.38 + (segment_index % 4) * 0.11
        wave_pts: list[tuple[float, float]] = []
        ghost_pts: list[tuple[float, float]] = []
        samples = 220
        for s_i in range(samples + 1):
            u = s_i / samples
            x = gx0 + u * gw
            dist = abs(u - peak_center)
            env = math.exp(-((dist / 0.11) ** 2))
            aftershock = 0.42 * math.exp(-(((u - (peak_center + 0.18)) / 0.06) ** 2))
            amp = (0.06 + 0.88 * env + aftershock) * (gh * 0.40)
            osc = (
                math.sin(u * 68.0 + segment_index * 1.3) * 0.55
                + math.sin(u * 142.0 + segment_index * 0.7) * 0.30
                + math.cos(u * 23.0) * 0.15
            )
            y = mid_y + osc * amp
            wave_pts.append((x, y))
            ghost_pts.append((x, mid_y + osc * amp * 0.45 + int(4 * scale)))

        if len(ghost_pts) >= 2:
            draw.line(ghost_pts, fill=(196, 138, 56, 90), width=max(1, int(2 * scale)))
        if len(wave_pts) >= 2:
            draw.line(wave_pts, fill=(246, 196, 98, 240), width=max(2, int(3 * scale)))

        # Marcador del pico principal
        px_peak = gx0 + int(gw * peak_center)
        draw.line([(px_peak, gy0), (px_peak, gy1)], fill=(238, 174, 82, 115), width=1)
        pr = int(7 * scale)
        draw.ellipse([px_peak - pr, mid_y - pr, px_peak + pr, mid_y + pr], outline=(248, 206, 118, 225), width=2)

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(11, int(round(16 * scale))))
        sig_date = (
            sanitize_archival_date(canonical_date_override, language=language)
            if canonical_date_override and canonical_date_override.strip()
            else resolve_scene_date_truth(
                scene=scene,
                scene_text=scene_text,
                chapter_title=chapter_title,
                historical_card=historical_card,
                blueprint=blueprint,
                story_bible=effective_bible,
                segment_index=segment_index,
                language=language,
            )[1]
        )
        is_seismic = any(
            kw in (scene_text or "").lower() for kw in ("earthquake", "seismic", "tremor", "volcano", "terremoto", "sismo")
        )
        trace_lbl = t("labels.seismic_trace", language) if is_seismic else t("labels.signal_trace", language)
        footer_lbl = f"{trace_lbl} · {sig_date}" if sig_date else trace_lbl
        draw.text((gx0, gy1 + int(16 * scale)), footer_lbl[:48], fill=(232, 182, 98, 210), font=mono_f)
        canvas.alpha_composite(overlay)

    elif shot_type == "quote_highlight":
        # Placa oscura minimalista que destaca 1 frase corta o dato numérico clave (máx. 10–12 palabras)
        canvas = _vertical_gradient(width, height, (11, 14, 20), (19, 24, 33))
        _draw_radial_glow(canvas, width * 0.50, height * 0.45, width * 0.36, (216, 156, 70), 58)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        qx0, qy0 = int(width * 0.16), int(height * 0.24)
        qx1, qy1 = int(width * 0.84), int(height * 0.72)
        draw.line([(qx0, qy0), (qx1, qy0)], fill=(218, 164, 82, 120), width=max(1, int(2 * scale)))
        draw.line([(qx0, qy1), (qx1, qy1)], fill=(218, 164, 82, 120), width=max(1, int(2 * scale)))
        draw.rectangle([qx0, qy0 + int(22 * scale), qx0 + int(6 * scale), qy1 - int(22 * scale)], fill=(232, 174, 84, 225))

        qh_date = (
            sanitize_archival_date(canonical_date_override, language=language)
            if canonical_date_override and canonical_date_override.strip()
            else resolve_scene_date_truth(
                scene=scene,
                scene_text=scene_text,
                chapter_title=chapter_title,
                historical_card=historical_card,
                blueprint=blueprint,
                story_bible=effective_bible,
                segment_index=segment_index,
                language=language,
            )[1]
        )
        qh_loc = resolve_scene_location(
            scene=scene,
            scene_text=scene_text,
            chapter_title=chapter_title,
            evidence_bullets=evidence_bullets,
            story_bible=effective_bible,
            historical_card=historical_card,
            fact_sheet=fact_sheet,
            blueprint=blueprint,
            theme=theme,
            language=language,
            max_chars=MAX_CARD_LOCATION_CHARS,
        ).upper()
        kicker = f"{qh_date} · {qh_loc}" if (qh_date and qh_loc) else (qh_date or qh_loc or t("labels.archival_record", language))

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(18 * scale))))
        tx = qx0 + int(38 * scale)
        ty = qy0 + int(30 * scale)
        draw.text((tx, ty), kicker[:60], fill=(232, 180, 96, 225), font=mono_f)
        ty += int(46 * scale)

        highlight_phrase = extract_quote_highlight_phrase(
            scene_text,
            evidence_bullets=evidence_bullets,
            chapter_title=chapter_title,
            max_words=12,
            language=language,
            segment_index=segment_index,
            exclude_phrases=used_quote_highlights,
        )
        if used_quote_highlights is not None and highlight_phrase:
            used_quote_highlights.add(highlight_phrase)
        q_lines, q_font, q_step = _fit_wrapped_text(
            draw,
            highlight_phrase,
            _FONT_CANDIDATES_SERIF,
            start_size=max(22, int(round(44 * scale))),
            min_size=max(16, int(round(26 * scale))),
            max_width_px=(qx1 - tx) - int(28 * scale),
            max_height_px=max(int(120 * scale), (qy1 - ty) - int(28 * scale)),
        )
        for qln in q_lines:
            draw.text((tx, ty), qln, fill=(246, 244, 238, 245), font=q_font)
            ty += q_step

        canvas.alpha_composite(overlay)

    elif shot_type == "archival_ledger":
        # Folio / registro poblado con binding estricto a la escena actual (sin entidades ni hechos globales aleatorios)
        canvas = _vertical_gradient(width, height, (15, 14, 16), (26, 23, 22))
        _draw_radial_glow(canvas, width * 0.50, height * 0.44, width * 0.38, (216, 154, 72), 68)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        mono_f = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(17 * scale))))

        lx0, ly0 = int(width * 0.16), int(height * 0.17)
        lx1, ly1 = int(width * 0.84), int(height * 0.74)
        draw.rectangle([lx0, ly0, lx1, ly1], fill=(22, 20, 22, 232), outline=(214, 166, 94, 125), width=2)

        ledger_data = build_archival_ledger_data(
            scene=scene,
            canonical_date_override=canonical_date_override,
            scene_text=scene_text,
            chapter_title=chapter_title,
            evidence_bullets=evidence_bullets,
            fact_sheet=fact_sheet,
            historical_card=historical_card,
            blueprint=blueprint,
            story_bible=effective_bible,
            future_spoiler_terms=future_spoiler_terms,
            theme=theme,
            segment_index=segment_index,
            language=language,
        )
        tx = lx0 + int(42 * scale)
        ty = ly0 + int(28 * scale)
        max_l_w = (lx1 - lx0) - int(84 * scale)
        le_lines, le_font, le_step = _fit_wrapped_text(
            draw,
            ledger_data.eyebrow,
            _FONT_CANDIDATES_MONO,
            start_size=max(12, int(round(17 * scale))),
            min_size=max(10, int(round(12 * scale))),
            max_width_px=max_l_w,
            max_height_px=int(42 * scale),
        )
        for leln in le_lines:
            draw.text((tx, ty), leln, fill=(232, 178, 96, 225), font=le_font)
            ty += le_step
        ty += int(6 * scale)

        lt_lines, lt_font, lt_step = _fit_wrapped_text(
            draw,
            ledger_data.title,
            _FONT_CANDIDATES_BOLD,
            start_size=max(17, int(round(30 * scale))),
            min_size=max(13, int(round(18 * scale))),
            max_width_px=max_l_w,
            max_height_px=int(72 * scale),
        )
        for ltln in lt_lines:
            draw.text((tx, ty), ltln, fill=(246, 244, 238, 245), font=lt_font)
            ty += lt_step
        ty += int(10 * scale)
        draw.line([(tx, ty), (lx1 - int(42 * scale), ty)], fill=(214, 166, 94, 85), width=1)
        ty += int(18 * scale)

        rows: list[tuple[str, str]] = []
        if ledger_data.location:
            rows.append((t("labels.location", language), ledger_data.location))
        if ledger_data.date:
            rows.append((t("labels.period", language), ledger_data.date))
        if ledger_data.subject:
            rows.append((t("labels.subject", language), ledger_data.subject))
        if ledger_data.record:
            rows.append((t("labels.record", language), ledger_data.record))

        col_val_x = tx + int(170 * scale)
        val_max_w = max(int(200 * scale), (lx1 - int(40 * scale)) - col_val_x)
        row_h_budget = max(int(44 * scale), (ly1 - int(22 * scale) - ty) // max(1, len(rows[:4])))
        for label, value in rows[:4]:
            draw.text((tx, ty), label, fill=(224, 172, 92, 215), font=mono_f)
            wrapped, val_font, val_step = _fit_wrapped_text(
                draw,
                value,
                _FONT_CANDIDATES_SERIF,
                start_size=max(13, int(round(21 * scale))),
                min_size=max(10, int(round(13 * scale))),
                max_width_px=val_max_w,
                max_height_px=max(int(36 * scale), row_h_budget - int(8 * scale)),
            )
            for w_ln in wrapped:
                draw.text((col_val_x, ty - int(2 * scale)), w_ln, fill=(222, 226, 234, 232), font=val_font)
                ty += val_step
            ty += int(10 * scale)

        canvas.alpha_composite(overlay)

    elif shot_type == "chronology_strip":
        # Tarjeta vertical de línea temporal con hitos fechados del caso (distinta del timeline horizontal)
        canvas = _vertical_gradient(width, height, (10, 15, 24), (18, 25, 38))
        _draw_radial_glow(canvas, width * 0.28, height * 0.45, width * 0.36, (214, 156, 70), 54)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        cx0, cy0 = int(width * 0.13), int(height * 0.16)
        cx1, cy1 = int(width * 0.87), int(height * 0.78)
        draw.rectangle([cx0, cy0, cx1, cy1], fill=(15, 21, 32, 230), outline=(214, 166, 94, 120), width=2)

        mono_hdr = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(18 * scale))))
        hdr_label = t("labels.chronology_strip", language)
        subj_short = sanitize_card_subject(
            (effective_bible.canonical_subject if effective_bible is not None else "")
            or (fact_sheet.canonical_subject if fact_sheet is not None and fact_sheet.canonical_subject else "")
            or (historical_card.canonical_subject if historical_card is not None and historical_card.canonical_subject else "")
            or (blueprint.working_topic if blueprint is not None else ""),
            max_words=5,
        )
        hdr_text = f"{hdr_label}  ·  {subj_short}" if subj_short else hdr_label
        draw.text((cx0 + int(32 * scale), cy0 + int(24 * scale)), hdr_text[:68], fill=(236, 184, 98, 240), font=mono_hdr)
        draw.line([(cx0 + int(28 * scale), cy0 + int(58 * scale)), (cx1 - int(28 * scale), cy0 + int(58 * scale))], fill=(214, 166, 94, 85), width=1)

        strip_entries: list[tuple[str, str]] = list(distinct_timeline_entries[:4])
        if len(strip_entries) < 2:
            ev_date = (
                sanitize_archival_date(canonical_date_override, language=language)
                if canonical_date_override and canonical_date_override.strip()
                else resolve_scene_date_truth(
                    scene=scene,
                    scene_text=scene_text,
                    chapter_title=chapter_title,
                    historical_card=historical_card,
                    blueprint=blueprint,
                    story_bible=effective_bible,
                    segment_index=segment_index,
                    language=language,
                )[1]
            )
            scene_pts = [
                b for b in validate_evidence_bullets(evidence_bullets or (), min_words=6, max_words=18)
                if not _INTRO_NARRATIVE_BULLET_RE.search(b)
            ]
            if not scene_pts and scene_text:
                scene_pts = _best_matching_sentence_or_fact(scene_text, [], segment_index, canonical_date=ev_date)
            for pt in scene_pts[:3]:
                strip_entries.append((ev_date or t("labels.archival_record", language), pt))
        if not strip_entries:
            strip_entries = [(t("labels.archival_record", language), clean_diegetic_chapter_title(chapter_title) or t("labels.archival_record", language))]

        rail_x = cx0 + int(230 * scale)
        row_top = cy0 + int(82 * scale)
        row_avail_h = max(int(120 * scale), (cy1 - int(32 * scale)) - row_top)
        row_step = row_avail_h // max(1, len(strip_entries))
        draw.line([(rail_x, row_top + int(16 * scale)), (rail_x, row_top + row_step * max(0, len(strip_entries) - 1) + int(16 * scale))], fill=(214, 166, 94, 130), width=max(2, int(2 * scale)))

        active_row = segment_index % len(strip_entries)
        for r_idx, (dt_val, ev_val) in enumerate(strip_entries):
            ry = row_top + r_idx * row_step
            is_active = r_idx == active_row
            dot_r = int((9 if is_active else 6) * scale)
            dot_col = (248, 200, 104, 245) if is_active else (186, 152, 94, 210)
            draw.ellipse([rail_x - dot_r, ry + int(16 * scale) - dot_r, rail_x + dot_r, ry + int(16 * scale) + dot_r], fill=dot_col)

            dt_lines, dt_font, _ = _fit_wrapped_text(
                draw,
                str(dt_val).upper(),
                _FONT_CANDIDATES_MONO,
                start_size=max(11, int(round(16 * scale))),
                min_size=max(9, int(round(11 * scale))),
                max_width_px=int(180 * scale),
                max_height_px=int(36 * scale),
            )
            if dt_lines:
                draw.text((cx0 + int(32 * scale), ry + int(6 * scale)), dt_lines[0], fill=(244, 194, 102, 240) if is_active else (196, 176, 140, 215), font=dt_font)

            ev_lines, ev_font, ev_step = _fit_wrapped_text(
                draw,
                str(ev_val),
                _FONT_CANDIDATES_SERIF,
                start_size=max(13, int(round(21 * scale))),
                min_size=max(10, int(round(14 * scale))),
                max_width_px=(cx1 - int(32 * scale)) - (rail_x + int(28 * scale)),
                max_height_px=max(int(44 * scale), row_step - int(14 * scale)),
            )
            ey = ry + int(2 * scale)
            for eln in ev_lines[:2]:
                draw.text((rail_x + int(28 * scale), ey), eln, fill=(244, 246, 250, 245) if is_active else (206, 214, 226, 220), font=ev_font)
                ey += ev_step

        canvas.alpha_composite(overlay)

    elif shot_type == "telegram_transcript":
        # Tarjeta de telegrama / despacho tipeado estilo archivo telegráfico (monospace, líneas de folio, sello)
        canvas = _vertical_gradient(width, height, (16, 15, 13), (26, 23, 19))
        _draw_radial_glow(canvas, width * 0.50, height * 0.44, width * 0.40, (214, 166, 92), 55)
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        tx0, ty0 = int(width * 0.14), int(height * 0.16)
        tx1, ty1 = int(width * 0.86), int(height * 0.78)
        draw.rectangle([tx0, ty0, tx1, ty1], fill=(24, 22, 18, 238), outline=(218, 174, 102, 145), width=2)
        draw.rectangle([tx0 + int(8 * scale), ty0 + int(8 * scale), tx1 - int(8 * scale), ty1 - int(8 * scale)], outline=(218, 174, 102, 60), width=1)

        tg_date = (
            sanitize_archival_date(canonical_date_override, language=language)
            if canonical_date_override and canonical_date_override.strip()
            else resolve_scene_date_truth(
                scene=scene,
                scene_text=scene_text,
                chapter_title=chapter_title,
                historical_card=historical_card,
                blueprint=blueprint,
                story_bible=effective_bible,
                segment_index=segment_index,
                language=language,
            )[1]
        )
        tg_loc = resolve_scene_location(
            scene=scene,
            scene_text=scene_text,
            chapter_title=chapter_title,
            evidence_bullets=evidence_bullets,
            story_bible=effective_bible,
            historical_card=historical_card,
            fact_sheet=fact_sheet,
            blueprint=blueprint,
            theme=theme,
            language=language,
            max_chars=MAX_CARD_LOCATION_CHARS,
        ).upper()

        mono_hdr = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(18 * scale))))
        tg_hdr = t("labels.telegram_transcript", language)
        draw.text((tx0 + int(34 * scale), ty0 + int(28 * scale)), f"{tg_hdr}  //  NO. {segment_index + 1:02d}", fill=(238, 186, 98, 240), font=mono_hdr)
        meta_line = f"{tg_date}  ·  {tg_loc}" if (tg_date and tg_loc) else (tg_date or tg_loc or t("labels.archival_record", language))
        draw.text((tx0 + int(34 * scale), ty0 + int(58 * scale)), meta_line[:66], fill=(198, 186, 160, 220), font=_load_ttf(_FONT_CANDIDATES_MONO, max(10, int(round(14 * scale)))))
        draw.line([(tx0 + int(30 * scale), ty0 + int(88 * scale)), (tx1 - int(30 * scale), ty0 + int(88 * scale))], fill=(218, 174, 102, 105), width=2)

        dispatch_text = extract_quote_highlight_phrase(
            scene_text,
            evidence_bullets=evidence_bullets,
            chapter_title=chapter_title,
            max_words=18,
            language=language,
            segment_index=segment_index + 1,
            exclude_phrases=used_quote_highlights,
        )
        if used_quote_highlights is not None and dispatch_text:
            used_quote_highlights.add(dispatch_text)

        # Líneas guía de hoja telegráfica
        for line_i in range(5):
            ly = ty0 + int((145 + line_i * 76) * scale)
            if ly < ty1 - int(40 * scale):
                draw.line([(tx0 + int(34 * scale), ly), (tx1 - int(34 * scale), ly)], fill=(218, 174, 102, 32), width=1)

        body_lines, body_font, body_step = _fit_wrapped_text(
            draw,
            f"> {dispatch_text.upper()} — STOP.",
            _FONT_CANDIDATES_MONO,
            start_size=max(16, int(round(28 * scale))),
            min_size=max(12, int(round(17 * scale))),
            max_width_px=(tx1 - tx0) - int(76 * scale),
            max_height_px=(ty1 - ty0) - int(150 * scale),
        )
        by = ty0 + int(124 * scale)
        for bln in body_lines[:5]:
            draw.text((tx0 + int(38 * scale), by), bln, fill=(242, 236, 218, 245), font=body_font)
            by += body_step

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

        for b_idx in range(3):
            b_ang = math.radians((sweep_deg - 22 - b_idx * 48) % 360)
            b_dist = max_r * (0.34 + b_idx * 0.22)
            bx = cx + math.cos(b_ang) * b_dist
            by = cy + math.sin(b_ang) * b_dist
            br = max(4, int(6 * scale))
            draw.ellipse([bx - br * 2, by - br * 2, bx + br * 2, by + br * 2], outline=(245, 178, 72, 150), width=2)
            draw.ellipse([bx - br, by - br, bx + br, by + br], fill=(252, 210, 118, 240))

        radar_header = _build_dynamic_card_header(
            historical_card=historical_card,
            blueprint=blueprint,
            chapter_title=chapter_title,
            theme=theme,
            language=language,
        )
        rh_lines, rh_font, rh_step = _fit_wrapped_text(
            draw,
            radar_header,
            _FONT_CANDIDATES_MONO,
            start_size=max(12, int(round(17 * scale))),
            min_size=max(10, int(round(12 * scale))),
            max_width_px=int(width * 0.34),
            max_height_px=int(80 * scale),
        )
        ry = int(height * 0.22)
        for rln in rh_lines:
            draw.text((int(width * 0.10), ry), rln, fill=(156, 226, 206, 210), font=rh_font)
            ry += rh_step
        draw.text((int(width * 0.10), ry + int(8 * scale)), f"{t('labels.bearing', language)} {sweep_deg:03d}°", fill=(235, 184, 98, 195), font=rh_font)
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


_RAIN_WEATHER_TOKENS: tuple[str, ...] = ("rain", "drizzle", "storm", "shower", "downpour")
_OVERCAST_WEATHER_TOKENS: tuple[str, ...] = (
    "rain",
    "drizzle",
    "storm",
    "shower",
    "downpour",
    "overcast",
    "cloud",
    "fog",
    "mist",
    "snow",
    "sleet",
)


def is_sleep_sky_obscured(environment_lock: EnvironmentLock | None) -> bool:
    """Devuelve True si el cielo NO debe mostrar estrellas ni luna (lluvia, nublado o `sky_visible=False`)."""
    if environment_lock is None:
        return False
    if environment_lock.sky_visible is False:
        return True
    weather_low = (environment_lock.weather or "").strip().lower()
    return any(tok in weather_low for tok in _OVERCAST_WEATHER_TOKENS)


def is_sleep_rainy_weather(environment_lock: EnvironmentLock | None) -> bool:
    """Devuelve True si el clima bloqueado del guion indica lluvia/llovizna/tormenta."""
    if environment_lock is None:
        return False
    weather_low = (environment_lock.weather or "").strip().lower()
    return any(tok in weather_low for tok in _RAIN_WEATHER_TOKENS)


def _draw_overcast_and_rain_atmosphere(
    canvas: Image.Image,
    *,
    rng: random.Random,
    rainy: bool,
    width: int,
    height: int,
) -> None:
    """Dibuja cielo nublado/niebla suave y, si llueve, estelas/gotas sutiles de lluvia nocturna."""
    clouds = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(clouds)
    for _ in range(14):
        cx = rng.randint(-int(width * 0.05), int(width * 1.05))
        cy = rng.randint(int(height * 0.04), int(height * 0.56))
        rx = rng.randint(int(width * 0.16), int(width * 0.34))
        ry = rng.randint(int(height * 0.05), int(height * 0.12))
        cdraw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(22, 30, 44, rng.randint(85, 145)))
    canvas.alpha_composite(clouds.filter(ImageFilter.GaussianBlur(radius=max(14, width // 42))))

    _draw_mist_bands(canvas, y_ratios=(0.24, 0.44, 0.64, 0.78), color=(112, 134, 158), alpha=34)

    if rainy:
        rain_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rain_layer)
        streak_count = max(140, int((width * height) / 11000))
        slant_x = max(2, int(width * 0.004))
        for _ in range(streak_count):
            rx = rng.randint(0, width)
            ry = rng.randint(0, height)
            length = rng.randint(max(12, height // 55), max(26, height // 24))
            alpha = rng.randint(24, 62)
            rdraw.line(
                [(rx, ry), (rx - slant_x, ry + length)],
                fill=(178, 198, 220, alpha),
                width=1,
            )
        # Gotas muy tenues en primer plano fuera de foco
        for _ in range(28):
            dx = rng.randint(0, width)
            dy = rng.randint(0, height)
            dr = rng.randint(max(2, width // 500), max(4, width // 260))
            rdraw.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(186, 206, 228, rng.randint(18, 42)))
        canvas.alpha_composite(rain_layer.filter(ImageFilter.GaussianBlur(radius=0.6)))


def _resolve_sleep_palette(
    theme: str,
    sleep_scene_bible: SleepSceneBible | None,
    sky_obscured: bool,
    scene_visual_type: str | None = None,
) -> tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    bool,
]:
    """Deriva una paleta nocturna/crepuscular homogénea desde `scene_visual_type`, `sleep_scene_bible` y `theme`."""
    bible_text = ""
    if sleep_scene_bible is not None:
        bible_text = " ".join(
            [
                sleep_scene_bible.historical_setting,
                *sleep_scene_bible.location_progression,
                *sleep_scene_bible.sensory_palette,
            ]
        ).lower()

    is_water = theme in _WATER_SLEEP_THEMES or any(
        tok in bible_text for tok in ("pier", "dock", "harbor", "harbour", "ocean", "sea", "seaside", "waves", "waterfront", "river")
    )
    if scene_visual_type == "dim_bedroom":
        top_rgb = (11, 13, 24)
        bottom_rgb = (24, 22, 32)
        warm_rgb = (192, 142, 86)
        cool_rgb = (78, 90, 128)
        mist_rgb = (106, 108, 134)
        is_water = False
    elif scene_visual_type == "warm_hearth_interior":
        top_rgb = (18, 15, 22)
        bottom_rgb = (44, 28, 26)
        warm_rgb = (242, 156, 74)
        cool_rgb = (98, 102, 128)
        mist_rgb = (162, 124, 102)
        is_water = False
    elif scene_visual_type == "exterior_moon":
        if is_water:
            top_rgb = (10, 18, 36)
            bottom_rgb = (22, 36, 56)
            warm_rgb = (212, 162, 96)
            cool_rgb = (86, 132, 190)
            mist_rgb = (118, 150, 190)
        else:
            top_rgb = (9, 16, 33)
            bottom_rgb = (22, 32, 49)
            warm_rgb = (196, 162, 108)
            cool_rgb = (88, 126, 186)
            mist_rgb = (120, 146, 184)
    else:
        is_warm_interior = (
            theme in {"cabin_woods", "interior_apothecary", "renaissance_city"}
            or any(tok in bible_text for tok in ("hearth", "fireplace", "candle", "lantern", "amber", "cabin", "apothecary"))
        )
        is_snow = theme in {"snow_mountains", "arctic_ice"} or any(
            tok in bible_text for tok in ("snow", "frost", "winter", "glacier", "alpine")
        )

        if is_water:
            top_rgb = (10, 18, 36)
            bottom_rgb = (22, 36, 56)
            warm_rgb = (218, 158, 86)
            cool_rgb = (84, 130, 188)
            mist_rgb = (116, 150, 190)
        elif is_warm_interior:
            top_rgb = (18, 17, 26)
            bottom_rgb = (42, 30, 32)
            warm_rgb = (238, 164, 82)
            cool_rgb = (108, 118, 148)
            mist_rgb = (158, 134, 118)
        elif is_snow:
            top_rgb = (10, 18, 34)
            bottom_rgb = (26, 38, 54)
            warm_rgb = (186, 196, 218)
            cool_rgb = (92, 138, 192)
            mist_rgb = (146, 170, 198)
        else:
            top_rgb = (10, 17, 32)
            bottom_rgb = (25, 33, 49)
            warm_rgb = (214, 160, 90)
            cool_rgb = (94, 128, 182)
            mist_rgb = (124, 148, 182)

    if sky_obscured:
        top_rgb = (max(8, top_rgb[0] - 2), max(12, top_rgb[1] - 2), max(18, top_rgb[2] - 6))
        bottom_rgb = (max(16, bottom_rgb[0] - 2), max(22, bottom_rgb[1] - 4), max(28, bottom_rgb[2] - 8))

    return top_rgb, bottom_rgb, warm_rgb, cool_rgb, mist_rgb, is_water


_SLEEP_BEDROOM_RE = re.compile(
    r"\b(?:bed|bedroom|bedside|mattress|pillow|quilt|blanket|sheets?|cot|bunk|slumber|drift(?:ing)?\s+off|asleep|bedstead)\b",
    re.IGNORECASE,
)
_SLEEP_WARM_INTERIOR_RE = re.compile(
    r"\b(?:fireplace|hearth|hearthside|embers?|chimney|candle|armchair|hearth\s+fire|kettle|teapot|cabin\s+interior|timber\s+walls|study|parlor|parlour|indoors?|wooden\s+chair)\b",
    re.IGNORECASE,
)
_SLEEP_EXTERIOR_MOON_RE = re.compile(
    r"\b(?:moon|moonlight|stars?|starry|night\s+sky|garden|forest|woods|path|trail|porch|veranda|courtyard|pier|dock|harbor|harbour|lake|river|meadow|hills?|outdoor|outside)\b",
    re.IGNORECASE,
)


def classify_sleep_scene_visual_type(
    *,
    scene: Scene | None = None,
    blueprint: ScriptBlueprint | None = None,
    theme: str = "",
    segment_index: int = 0,
    total_segments: int = 1,
) -> Literal["exterior_moon", "warm_hearth_interior", "dim_bedroom"]:
    """Clasifica sutilmente una escena `sleep_history` en `exterior_moon`, `warm_hearth_interior` o `dim_bedroom`."""
    parts: list[str] = []
    if scene is not None:
        if scene.chapter_title:
            parts.append(scene.chapter_title)
        if scene.mood:
            parts.append(scene.mood)
        if scene.visual_prompt:
            parts.append(scene.visual_prompt)
        if scene.narration_text:
            parts.append(scene.narration_text[:450])
    elif blueprint is not None and blueprint.sleep_scene_bible is not None:
        locs = blueprint.sleep_scene_bible.location_progression
        if locs:
            loc_idx = min(len(locs) - 1, int((segment_index / max(1, total_segments)) * len(locs)))
            parts.append(locs[loc_idx])
        parts.append(blueprint.sleep_scene_bible.historical_setting)
    if theme:
        parts.append(theme.replace("_", " "))

    corpus = " ".join(parts)
    bedroom_hits = len(_SLEEP_BEDROOM_RE.findall(corpus))
    hearth_hits = len(_SLEEP_WARM_INTERIOR_RE.findall(corpus))
    exterior_hits = len(_SLEEP_EXTERIOR_MOON_RE.findall(corpus))

    if bedroom_hits >= 2 or (bedroom_hits >= 1 and bedroom_hits >= hearth_hits and bedroom_hits >= exterior_hits):
        return "dim_bedroom"
    if hearth_hits >= 1 and hearth_hits >= exterior_hits:
        return "warm_hearth_interior"
    if exterior_hits >= 1:
        return "exterior_moon"
    if theme in {"cabin_woods", "interior_apothecary"}:
        return "warm_hearth_interior"
    return "exterior_moon"


def _draw_soft_bokeh_layer(
    canvas: Image.Image,
    *,
    rng: random.Random,
    count: int,
    color: tuple[int, int, int],
    max_alpha: int,
    y_min_ratio: float = 0.20,
    y_max_ratio: float = 0.85,
) -> None:
    """Dibuja bokeh atmosférico muy difuminado y de bajo contraste (sin bordes duros)."""
    w, h = canvas.size
    bokeh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(bokeh)
    for _ in range(count):
        bx = rng.randint(int(w * 0.10), int(w * 0.90))
        by = rng.randint(int(h * y_min_ratio), int(h * y_max_ratio))
        br = rng.randint(max(14, w // 64), max(28, w // 24))
        alpha = rng.randint(max(12, max_alpha // 3), max_alpha)
        bdraw.ellipse([bx - br, by - br, bx + br, by + br], fill=(color[0], color[1], color[2], alpha))
    canvas.alpha_composite(bokeh.filter(ImageFilter.GaussianBlur(radius=max(10, w // 72))))


def _draw_soft_water_reflections(
    canvas: Image.Image,
    *,
    rng: random.Random,
    horizon_ratio: float,
    color: tuple[int, int, int],
    cx_ratio: float = 0.50,
    strength: int = 86,
) -> None:
    """Dibuja reflejos horizontales tenues sobre agua nocturna sin siluetas vectoriales duras."""
    w, h = canvas.size
    hy = int(h * horizon_ratio)
    refl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(refl)
    rdraw.rectangle([0, hy, w, h], fill=(8, 15, 28, 165))
    for k in range(14):
        ry = hy + int((h - hy) * (0.05 + k * 0.064))
        rw = int(w * (0.38 - k * 0.018))
        cx = int(w * cx_ratio) + rng.randint(-int(w * 0.03), int(w * 0.03))
        alpha = max(16, strength - k * 5)
        rdraw.ellipse(
            [cx - rw // 2, ry - max(2, h // 220), cx + rw // 2, ry + max(2, h // 220)],
            fill=(color[0], color[1], color[2], alpha),
        )
    canvas.alpha_composite(refl.filter(ImageFilter.GaussianBlur(radius=max(3.0, w / 280.0))))


SleepThematicMode = Literal[
    "space_station",
    "rain_cabin",
    "ocean_night",
    "night_window",
    "nocturnal_landscape",
]

SLEEP_THEMATIC_MODES: tuple[SleepThematicMode, ...] = (
    "space_station",
    "rain_cabin",
    "ocean_night",
    "night_window",
    "nocturnal_landscape",
)

_SLEEP_SPACE_STATION_RE = re.compile(
    r"\b(?:space\s+station|orbital\s+station|orbital|spacecraft|starship|spaceship|viewport|cupola|"
    r"observation\s+deck|zero\s+gravity|airlock|deep\s+space|nebula|lunar\s+base|mars\s+habitat|orbit)\b",
    re.IGNORECASE,
)
_SLEEP_CABIN_RE = re.compile(
    r"\b(?:cabin|cottage|lodge|chalet|hearth|fireplace|woodstove|timber\s+walls|chimney|hearthside)\b",
    re.IGNORECASE,
)
_SLEEP_OCEAN_RE = re.compile(
    r"\b(?:ocean|open\s+water|waves|surf|shoreline|seaside|lighthouse|pier|dock|harbor|harbour|tide|deep\s+sea|coastline|vessel|ship)\b",
    re.IGNORECASE,
)
_SLEEP_NIGHT_WINDOW_RE = re.compile(
    r"\b(?:window|windowpane|apartment|bedroom|sleeper\s+car|train\s+window|balcony|rain\s+on\s+glass|study\s+window|hotel\s+room)\b",
    re.IGNORECASE,
)
_SLEEP_RAIN_TEXT_RE = re.compile(
    r"\b(?:rain|rainy|drizzle|downpour|rainfall|raindrops?|storm)\b",
    re.IGNORECASE,
)


def resolve_sleep_thematic_mode(
    theme: str,
    *,
    scene: Scene | None = None,
    blueprint: ScriptBlueprint | None = None,
    environment_lock: EnvironmentLock | None = None,
    sleep_scene_bible: SleepSceneBible | None = None,
) -> SleepThematicMode:
    """Resuelve el modo temático oscuro de Bedtime Stories (`space_station`, `rain_cabin`, `ocean_night`, `night_window`, `nocturnal_landscape`)."""
    eff_lock = environment_lock or (blueprint.environment_lock if blueprint is not None else None)
    eff_bible = sleep_scene_bible or (blueprint.sleep_scene_bible if blueprint is not None else None)

    parts: list[str] = [theme.replace("_", " ")]
    if eff_bible is not None:
        parts.append(eff_bible.historical_setting)
        parts.extend(eff_bible.location_progression)
        parts.extend(eff_bible.sensory_palette)
    if eff_lock is not None:
        parts.append(eff_lock.weather)
        parts.append(eff_lock.ambient_sound_profile)
    if blueprint is not None:
        parts.append(blueprint.working_topic)
        parts.append(blueprint.era_and_setting)
    if scene is not None:
        if scene.chapter_title:
            parts.append(scene.chapter_title)
        if scene.visual_prompt:
            parts.append(scene.visual_prompt)
        if scene.narration_text:
            parts.append(scene.narration_text[:450])

    corpus = " ".join(p for p in parts if p)
    rainy = is_sleep_rainy_weather(eff_lock) or bool(_SLEEP_RAIN_TEXT_RE.search(corpus))

    if theme == "space_station" or _SLEEP_SPACE_STATION_RE.search(corpus):
        return "space_station"
    if (theme in {"cabin_woods", "interior_apothecary"} or _SLEEP_CABIN_RE.search(corpus)) and rainy:
        return "rain_cabin"
    if theme in _WATER_SLEEP_THEMES or _SLEEP_OCEAN_RE.search(corpus):
        return "ocean_night"
    if theme == "night_window" or _SLEEP_NIGHT_WINDOW_RE.search(corpus):
        return "night_window"
    return "nocturnal_landscape"


def _draw_space_station_viewport_layer(
    canvas: Image.Image,
    *,
    rng: random.Random,
    width: int,
    height: int,
    variant_idx: int,
) -> None:
    """Dibuja una ventana nocturna orbital / estación espacial ultra oscura (paleta baja, cero flashes)."""
    # 1. Horizonte planetario curvo muy tenue en el borde inferior (azul pizarra / teal apagado)
    limb = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(limb)
    arc_top = int(height * (0.72 + (variant_idx % 3) * 0.03))
    ldraw.ellipse(
        [-int(width * 0.35), arc_top, int(width * 1.35), int(height * 2.15)],
        fill=(18, 42, 68, 72),
        outline=(64, 118, 158, 78),
        width=max(4, height // 110),
    )
    canvas.alpha_composite(limb.filter(ImageFilter.GaussianBlur(radius=max(16, width // 46))))

    # 2. Silueta oscura del marco del viewport/ventanal orbital con bordes muy difuminados
    frame = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(frame)
    pad_x = int(width * 0.075)
    pad_y = int(height * 0.085)
    fdraw.rectangle([0, 0, width, pad_y], fill=(5, 7, 13, 185))
    fdraw.rectangle([0, height - pad_y, width, height], fill=(5, 7, 13, 200))
    fdraw.rectangle([0, 0, pad_x, height], fill=(5, 7, 13, 185))
    fdraw.rectangle([width - pad_x, 0, width, height], fill=(5, 7, 13, 185))
    # Refuerzo suave en esquinas como ventanal de cúpula
    corner_r = int(min(width, height) * 0.14)
    for cx, cy in (
        (pad_x, pad_y),
        (width - pad_x, pad_y),
        (pad_x, height - pad_y),
        (width - pad_x, height - pad_y),
    ):
        fdraw.ellipse([cx - corner_r, cy - corner_r, cx + corner_r, cy + corner_r], fill=(5, 7, 13, 125))
    canvas.alpha_composite(frame.filter(ImageFilter.GaussianBlur(radius=max(10, width // 80))))

    # 3. Bokeh instrumental casi imperceptible en la parte inferior (calma absoluta, cero destellos)
    _draw_soft_bokeh_layer(
        canvas,
        rng=rng,
        count=6,
        color=(86, 138, 168),
        max_alpha=28,
        y_min_ratio=0.76,
        y_max_ratio=0.92,
    )


def _draw_rain_cabin_window_layer(
    canvas: Image.Image,
    *,
    rng: random.Random,
    width: int,
    height: int,
    warm_rgb: tuple[int, int, int],
) -> None:
    """Dibuja una atmósfera de cabaña cálida con lluvia suave tras la ventana (paleta baja, cero flashes)."""
    # Lluvia y cielo nublado tenue detrás del cristal
    _draw_overcast_and_rain_atmosphere(canvas, rng=rng, rainy=True, width=width, height=height)

    # Marco interior de madera muy oscuro y difuso
    frame = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(frame)
    border_x = int(width * 0.065)
    border_y = int(height * 0.075)
    wood_rgba = (12, 9, 11, 175)
    fdraw.rectangle([0, 0, width, border_y], fill=wood_rgba)
    fdraw.rectangle([0, height - border_y, width, height], fill=(12, 9, 11, 195))
    fdraw.rectangle([0, 0, border_x, height], fill=wood_rgba)
    fdraw.rectangle([width - border_x, 0, width, height], fill=wood_rgba)
    # Parteluz sutil desenfocado
    mullion_w = max(6, width // 110)
    fdraw.rectangle(
        [width // 2 - mullion_w // 2, border_y, width // 2 + mullion_w // 2, height - border_y],
        fill=(14, 10, 12, 110),
    )
    canvas.alpha_composite(frame.filter(ImageFilter.GaussianBlur(radius=max(8, width // 96))))

    # Resplandor cálido tenue de hogar/lámpara interior en esquina inferior
    _draw_radial_glow(canvas, width * 0.22, height * 0.80, width * 0.28, warm_rgb, 84)
    _draw_soft_bokeh_layer(canvas, rng=rng, count=10, color=warm_rgb, max_alpha=38, y_min_ratio=0.45, y_max_ratio=0.86)


def _draw_night_window_layer(
    canvas: Image.Image,
    *,
    rng: random.Random,
    width: int,
    height: int,
    warm_rgb: tuple[int, int, int],
    rainy: bool,
) -> None:
    """Dibuja una ventana nocturna serena con horizonte lejano desenfocado y paleta baja."""
    if rainy:
        _draw_overcast_and_rain_atmosphere(canvas, rng=rng, rainy=True, width=width, height=height)
    # Luces distantes muy suaves y desenfocadas en la parte inferior
    _draw_soft_bokeh_layer(canvas, rng=rng, count=10, color=warm_rgb, max_alpha=36, y_min_ratio=0.64, y_max_ratio=0.88)
    frame = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(frame)
    bx = int(width * 0.055)
    by = int(height * 0.065)
    fdraw.rectangle([0, 0, width, by], fill=(7, 9, 16, 170))
    fdraw.rectangle([0, height - by, width, height], fill=(7, 9, 16, 190))
    fdraw.rectangle([0, 0, bx, height], fill=(7, 9, 16, 170))
    fdraw.rectangle([width - bx, 0, width, height], fill=(7, 9, 16, 170))
    canvas.alpha_composite(frame.filter(ImageFilter.GaussianBlur(radius=max(9, width // 88))))


SLEEP_INTRO_CARD_DURATION_SEC = 9.0
SLEEP_INTRO_CROSSFADE_SEC = 3.0


def _clean_sleep_intro_title(raw_title: str | None) -> str:
    """Limpia el título del episodio para la placa de apertura (sin sufijos SEO de YouTube)."""
    cleaned = sanitize_display_text(
        " ".join((raw_title or "").strip().split()),
        drop_heading_lines=False,
    )
    if not cleaned:
        return ""
    cleaned = re.sub(
        r"\s*\|\s*(?:sleep\s+history|bedtime\s+history|historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" |-—–:")
    return cleaned


SLEEP_GLOBAL_MOON_XY: tuple[float, float] = (0.20, 0.21)
SLEEP_GLOBAL_MOON_RADIUS_RATIO: float = 0.030
SLEEP_GLOBAL_MOON_ALPHA: int = 114


def render_sleep_intro_title_plate(
    output_path: str | Path,
    *,
    episode_title: str,
    theme: str = "nocturnal_landscape",
    thematic_mode: SleepThematicMode | None = None,
    sleep_scene_bible: SleepSceneBible | None = None,
    subtitle: str | None = None,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Renderiza la placa ultra-tenue de apertura (primeros 8–10s) para Bedtime Stories.

    Estética estricta de baja estimulación:
    - Fondo nocturno muy oscuro sin blancos puros (tonos gris cálido y ámbar apagado).
    - Título del episodio centrado en tipografía serif fina.
    - Silueta ambiental sutil en el tercio inferior acorde al `thematic_mode`.
    """
    scale = height / 1080.0
    resolved_mode: SleepThematicMode = thematic_mode or resolve_sleep_thematic_mode(
        theme,
        sleep_scene_bible=sleep_scene_bible,
    )

    # Lienzo nocturno ultra-tenue (baja luminancia, cero blancos puros)
    canvas = _vertical_gradient(width, height, (7, 9, 14), (14, 16, 22))
    _draw_radial_glow(canvas, width * 0.50, height * 0.66, width * 0.44, (124, 96, 60), 28)

    # Capa de silueta ambiental sutil en el tercio inferior (suavizada con blur para evitar bordes duros)
    sil_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sil_draw = ImageDraw.Draw(sil_layer)
    horizon_y = int(height * 0.76)

    if resolved_mode == "ocean_night":
        # Horizonte marino calmo + promontorio distante y reflejo ámbar muy tenue
        sil_draw.rectangle([0, horizon_y, width, height], fill=(8, 11, 16, 235))
        headland = [
            (0, horizon_y + int(12 * scale)),
            (int(width * 0.16), horizon_y - int(22 * scale)),
            (int(width * 0.34), horizon_y - int(8 * scale)),
            (int(width * 0.50), horizon_y + int(4 * scale)),
            (0, horizon_y + int(24 * scale)),
        ]
        sil_draw.polygon(headland, fill=(10, 12, 17, 240))
        sil_draw.line([(0, horizon_y), (width, horizon_y)], fill=(78, 66, 50, 75), width=max(1, int(2 * scale)))
        for idx_r in range(6):
            ry = horizon_y + int((18 + idx_r * 16) * scale)
            half_w = int(width * (0.14 - idx_r * 0.015))
            sil_draw.line(
                [(width // 2 - half_w, ry), (width // 2 + half_w, ry)],
                fill=(108, 86, 56, max(16, 48 - idx_r * 6)),
                width=max(1, int(2 * scale)),
            )
    elif resolved_mode in {"space_station", "night_window"}:
        # Marco de ventanal nocturno minimalista + curva de horizonte muy sutil
        sil_draw.arc(
            [-int(width * 0.2), int(height * 0.72), int(width * 1.2), int(height * 1.45)],
            start=190,
            end=350,
            fill=(82, 70, 54, 72),
            width=max(2, int(2 * scale)),
        )
        sil_draw.rectangle([0, int(height * 0.84), width, height], fill=(7, 9, 13, 235))
        frame_pad_x = int(width * 0.08)
        frame_pad_y = int(height * 0.08)
        sil_draw.rectangle(
            [frame_pad_x, frame_pad_y, width - frame_pad_x, height - frame_pad_y],
            outline=(72, 64, 52, 48),
            width=max(1, int(2 * scale)),
        )
    else:
        # Colinas nocturnas suaves + silueta ambiental de arboleda distante
        hill_pts = [
            (0, height),
            (0, int(height * 0.80)),
            (int(width * 0.18), int(height * 0.75)),
            (int(width * 0.42), int(height * 0.79)),
            (int(width * 0.68), int(height * 0.74)),
            (int(width * 0.88), int(height * 0.78)),
            (width, int(height * 0.76)),
            (width, height),
        ]
        sil_draw.polygon(hill_pts, fill=(9, 11, 15, 240))
        # Arboleda distante muy sutil en los laterales
        for tx_ratio, h_ratio in ((0.10, 0.13), (0.16, 0.10), (0.23, 0.08), (0.78, 0.09), (0.85, 0.12), (0.91, 0.10)):
            tx = int(width * tx_ratio)
            base_y = int(height * 0.80)
            tree_h = int(height * h_ratio)
            half_w = int(tree_h * 0.34)
            sil_draw.polygon(
                [(tx, base_y - tree_h), (tx - half_w, base_y), (tx + half_w, base_y)],
                fill=(8, 10, 14, 230),
            )
        sil_draw.line([(0, int(height * 0.80)), (width, int(height * 0.80))], fill=(76, 64, 48, 42), width=1)

    sil_layer = sil_layer.filter(ImageFilter.GaussianBlur(radius=max(1.5, 2.2 * scale)))
    canvas.alpha_composite(sil_layer)

    # Capa tipográfica fina (gris cálido / ámbar apagado — sin blancos puros)
    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)

    display_title = _clean_sleep_intro_title(episode_title) or "A Quiet Night"
    sub_raw = (
        subtitle
        or (sleep_scene_bible.historical_setting if sleep_scene_bible is not None else "")
        or ""
    ).strip()
    display_sub = _clean_sleep_intro_title(sub_raw) if sub_raw else ""

    rule_half_w = int(width * 0.14)
    cx = width // 2
    top_rule_y = int(height * 0.36)
    draw.line([(cx - rule_half_w, top_rule_y), (cx + rule_half_w, top_rule_y)], fill=(122, 98, 66, 95), width=max(1, int(scale)))

    # Título en tipografía serif fina, gris cálido apagado (máx. RGB <= 150, nunca blanco puro)
    max_title_w = int(width * 0.68)
    title_lines, title_font, title_step = _fit_wrapped_text(
        draw,
        display_title,
        _FONT_CANDIDATES_SERIF,
        start_size=max(22, int(round(44 * scale))),
        min_size=max(16, int(round(26 * scale))),
        max_width_px=max_title_w,
        max_height_px=int(height * 0.22),
    )
    ty = top_rule_y + int(34 * scale)
    for line in title_lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        lw = bbox[2] - bbox[0]
        draw.text((cx - lw // 2, ty), line, fill=(148, 138, 124, 210), font=title_font)
        ty += title_step

    bottom_rule_y = ty + int(24 * scale)
    draw.line([(cx - rule_half_w, bottom_rule_y), (cx + rule_half_w, bottom_rule_y)], fill=(122, 98, 66, 95), width=max(1, int(scale)))

    if display_sub and display_sub.casefold() != display_title.casefold():
        # Nunca truncar por slice `[:48]`: ajustar tamaño de fuente y envolver limpiamente en 1–2 líneas
        sub_lines, sub_font, sub_step = _fit_wrapped_text(
            draw,
            display_sub,
            _FONT_CANDIDATES_SERIF,
            start_size=max(13, int(round(21 * scale))),
            min_size=max(11, int(round(14 * scale))),
            max_width_px=int(width * 0.72),
            max_height_px=int(height * 0.14),
        )
        sy = bottom_rule_y + int(20 * scale)
        for sline in sub_lines[:2]:
            sbbox = draw.textbbox((0, 0), sline, font=sub_font)
            sw = sbbox[2] - sbbox[0]
            draw.text(
                (cx - sw // 2, sy),
                sline,
                fill=(136, 112, 78, 175),
                font=sub_font,
            )
            sy += sub_step

    canvas.alpha_composite(text_layer)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG")
    return out_path


def _draw_sleep_thematic_texture_layer(
    canvas: Image.Image,
    *,
    resolved_mode: SleepThematicMode,
    theme: str,
    scene_index: int,
    rng: random.Random,
) -> None:
    """Dibuja una capa temática ultra-tenue (opacidad 12–18%, alpha 32–46) detrás del bokeh en Bedtime Stories."""
    width, height = canvas.size
    scale = height / 1080.0
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    # Opacidad estricta 12–18% (alpha 32..46 sobre 255)
    base_alpha = 38

    if resolved_mode == "rain_cabin" or resolved_mode == "night_window":
        # Retícula sutil de ventanal de madera + gotas muy tenues
        pad_x = int(width * 0.12)
        pad_y = int(height * 0.10)
        draw.rectangle(
            [pad_x, pad_y, width - pad_x, height - pad_y],
            outline=(150, 140, 126, base_alpha),
            width=max(2, int(4 * scale)),
        )
        draw.line([(width // 2, pad_y), (width // 2, height - pad_y)], fill=(140, 132, 120, base_alpha - 4), width=max(2, int(3 * scale)))
        draw.line([(pad_x, int(height * 0.52)), (width - pad_x, int(height * 0.52))], fill=(140, 132, 120, base_alpha - 4), width=max(2, int(3 * scale)))
        for _ in range(28):
            rx = rng.randint(pad_x + 12, width - pad_x - 12)
            ry = rng.randint(pad_y + 12, height - pad_y - 40)
            rlen = rng.randint(int(18 * scale), int(48 * scale))
            draw.line([(rx, ry), (rx - int(3 * scale), ry + rlen)], fill=(156, 174, 198, base_alpha - 6), width=max(1, int(1.5 * scale)))
    elif resolved_mode == "ocean_night":
        # Arcos suaves de oleaje nocturno y silueta lejana de promontorio
        horizon_y = int(height * 0.68)
        for wave_i in range(7):
            wy = horizon_y + int((18 + wave_i * 34) * scale)
            amp = int((6 + wave_i * 2) * scale)
            pts = [
                (x, wy + int(math.sin((x / max(1, width)) * math.pi * (4 + wave_i % 3) + scene_index) * amp))
                for x in range(0, width + 40, 40)
            ]
            draw.line(pts, fill=(120, 152, 188, max(28, base_alpha - wave_i * 2)), width=max(1, int(2 * scale)))
    elif resolved_mode == "space_station":
        # Costillas curvas sutiles de mirador orbital + arco planetario tenue
        draw.arc(
            [-int(width * 0.25), int(height * 0.64), int(width * 1.25), int(height * 1.48)],
            start=190,
            end=350,
            fill=(128, 160, 196, base_alpha),
            width=max(2, int(4 * scale)),
        )
        for rx_ratio in (0.18, 0.82):
            rx = int(width * rx_ratio)
            draw.line([(rx, 0), (rx, height)], fill=(104, 130, 164, base_alpha - 6), width=max(2, int(3 * scale)))
    else:
        # Silueta arquitectónica o paisajística ultra-tenue diferenciada por tema
        if theme in {"renaissance_city", "ancient_city", "medieval_town", "interior_apothecary"}:
            # Arcos clásicos / bóveda nocturna suave
            arch_count = 4
            arch_w = width // arch_count
            for ai in range(arch_count):
                x0 = ai * arch_w + int(24 * scale)
                x1 = (ai + 1) * arch_w - int(24 * scale)
                draw.arc(
                    [x0, int(height * 0.24), x1, int(height * 0.78)],
                    start=180,
                    end=360,
                    fill=(152, 136, 114, base_alpha),
                    width=max(2, int(4 * scale)),
                )
        else:
            # Capas suaves de colinas/pinos distantes
            hill_y = int(height * (0.66 + (scene_index % 3) * 0.03))
            hill_pts = [(0, height), (0, hill_y)]
            for step in range(1, 9):
                hx = int(width * step / 8)
                hy = hill_y + int(math.sin(step * 1.1 + scene_index * 0.8) * 34 * scale)
                hill_pts.append((hx, hy))
            hill_pts.append((width, height))
            draw.polygon(hill_pts, fill=(96, 112, 134, base_alpha))

    # Textura sutil de grano fino (papel/lienzo) para diferenciar orgánicamente cada cuadro
    for _ in range(90):
        gx = rng.randint(0, width - 1)
        gy = rng.randint(0, height - 1)
        gr = rng.randint(max(1, int(1 * scale)), max(2, int(3 * scale)))
        draw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(170, 162, 148, 32))

    layer = layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, 3.2 * scale)))
    canvas.alpha_composite(layer)


# ---------------------------------------------------------------------------
# Placas visuales para canales narrativos en español:
# - Relatos Nocturnos (`relatos_nocturnos`)
# - Confesiones de Venganza (`confesiones_venganza`)
# ---------------------------------------------------------------------------

RELATOS_INTRO_CARD_DURATION_SEC = 5.0
RELATOS_INTRO_CROSSFADE_SEC = 1.5
CONFESIONES_INTRO_CARD_DURATION_SEC = 6.0
CONFESIONES_INTRO_CROSSFADE_SEC = 1.0

_CONFESSION_CHAT_TRIGGER_RE = re.compile(
    r"\b(?:mensaje|mensajes|whatsapp|chat|chats|correo|correos|email|texto|pantalla|notificaci[oó]n)\b",
    re.IGNORECASE,
)


def render_relatos_intro_title_plate(
    output_path: str | Path,
    *,
    episode_title: str,
    location_subtitle: str | None = None,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Renderiza placa de título inicial atmosférica (00:00–00:05) para Relatos Nocturnos (ES)."""
    scale = height / 1080.0
    canvas = _vertical_gradient(width, height, (5, 9, 17), (12, 20, 33))
    _draw_radial_glow(canvas, width * 0.50, height * 0.34, width * 0.42, (56, 108, 152), 42)
    _draw_radial_glow(canvas, width * 0.50, height * 0.78, width * 0.48, (34, 62, 92), 36)

    # Silueta nocturna con niebla fría en el tercio inferior
    sil_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sil_draw = ImageDraw.Draw(sil_layer)
    horizon_y = int(height * 0.78)
    hill_pts = [
        (0, height),
        (0, horizon_y),
        (int(width * 0.22), horizon_y - int(28 * scale)),
        (int(width * 0.50), horizon_y + int(8 * scale)),
        (int(width * 0.78), horizon_y - int(32 * scale)),
        (width, horizon_y - int(10 * scale)),
        (width, height),
    ]
    sil_draw.polygon(hill_pts, fill=(6, 10, 18, 240))
    for tx_ratio, h_ratio in ((0.08, 0.16), (0.14, 0.12), (0.20, 0.10), (0.80, 0.11), (0.86, 0.15), (0.93, 0.12)):
        tx = int(width * tx_ratio)
        tree_h = int(height * h_ratio)
        half_w = int(tree_h * 0.28)
        sil_draw.polygon(
            [(tx, horizon_y - tree_h), (tx - half_w, horizon_y + 10), (tx + half_w, horizon_y + 10)],
            fill=(5, 8, 15, 235),
        )
    sil_layer = sil_layer.filter(ImageFilter.GaussianBlur(radius=max(1.5, 2.5 * scale)))
    canvas.alpha_composite(sil_layer)
    _draw_mist_bands(canvas, y_ratios=(0.72, 0.80, 0.88), color=(96, 134, 168), alpha=34)

    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_layer)

    display_title = sanitize_display_text(episode_title, language="es", drop_heading_lines=False).strip() or "Relato Nocturno"
    display_sub = sanitize_display_text(location_subtitle or "", language="es", drop_heading_lines=False).strip()

    cx = width // 2
    rule_half_w = int(width * 0.16)
    top_rule_y = int(height * 0.34)
    draw.line([(cx - rule_half_w, top_rule_y), (cx + rule_half_w, top_rule_y)], fill=(104, 152, 192, 115), width=max(1, int(scale)))

    # Eyebrow sutil
    eye_font = _load_ttf(_FONT_CANDIDATES_MONO, max(12, int(round(17 * scale))))
    eyebrow = "RELATOS NOCTURNOS"
    ebbox = draw.textbbox((0, 0), eyebrow, font=eye_font)
    ew = ebbox[2] - ebbox[0]
    draw.text((cx - ew // 2, top_rule_y - int(34 * scale)), eyebrow, fill=(130, 174, 212, 175), font=eye_font)

    # Título en tipografía serif oscura/fría
    title_lines, title_font, title_step = _fit_wrapped_text(
        draw,
        display_title,
        _FONT_CANDIDATES_SERIF,
        start_size=max(24, int(round(48 * scale))),
        min_size=max(18, int(round(28 * scale))),
        max_width_px=int(width * 0.70),
        max_height_px=int(height * 0.24),
    )
    ty = top_rule_y + int(30 * scale)
    for line in title_lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        lw = bbox[2] - bbox[0]
        draw.text((cx - lw // 2, ty), line, fill=(214, 224, 236, 228), font=title_font)
        ty += title_step

    bottom_rule_y = ty + int(22 * scale)
    draw.line([(cx - rule_half_w, bottom_rule_y), (cx + rule_half_w, bottom_rule_y)], fill=(104, 152, 192, 115), width=max(1, int(scale)))

    if display_sub and display_sub.casefold() != display_title.casefold():
        sub_lines, sub_font, sub_step = _fit_wrapped_text(
            draw,
            display_sub,
            _FONT_CANDIDATES_SERIF,
            start_size=max(14, int(round(22 * scale))),
            min_size=max(11, int(round(14 * scale))),
            max_width_px=int(width * 0.78),
            max_height_px=int(height * 0.12),
        )
        sy = bottom_rule_y + int(18 * scale)
        for s_line in sub_lines[:2]:
            sbbox = draw.textbbox((0, 0), s_line, font=sub_font)
            sw = sbbox[2] - sbbox[0]
            draw.text((cx - sw // 2, sy), s_line, fill=(154, 184, 212, 195), font=sub_font)
            sy += sub_step

    canvas.alpha_composite(text_layer)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG")
    return out_path


def render_relatos_atmosphere_plate(
    output_path: str | Path,
    *,
    scene_index: int,
    theme: str = "forest",
    scene_text: str = "",
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Fondo atmosférico nocturno con progresión sutil por escena (paleta, luz lunar, niebla y siluetas reactivas)."""
    scale = height / 1080.0
    rng = random.Random(scene_index * 7919 + hash(theme) % 997)

    # 6 paletas nocturnas cohesivas pero distinguibles entre escenas (crepuscular -> niebla fría ->
    # luna plateada -> monte azul-petróleo -> bruma ámbar tenue de farol/ruta -> medianoche violeta).
    palettes = (
        ((6, 12, 24), (18, 30, 50), (84, 140, 192), (44, 82, 128), (118, 162, 204)),
        ((9, 14, 22), (24, 34, 46), (112, 152, 184), (62, 94, 122), (132, 164, 190)),
        ((5, 14, 20), (14, 32, 42), (74, 148, 158), (38, 86, 98), (104, 166, 174)),
        ((10, 12, 26), (24, 26, 48), (116, 128, 186), (62, 68, 118), (136, 144, 196)),
        ((12, 12, 18), (28, 24, 32), (148, 118, 82), (74, 62, 54), (156, 134, 108)),
        ((6, 10, 18), (16, 24, 38), (96, 136, 178), (48, 74, 108), (120, 152, 188)),
    )
    top_rgb, bot_rgb, glow_rgb, cool_rgb, mist_rgb = palettes[scene_index % len(palettes)]
    canvas = _vertical_gradient(width, height, top_rgb, bot_rgb)

    gx = 0.20 + ((scene_index * 0.29) % 0.62)
    gy = 0.22 + ((scene_index * 0.19) % 0.34)
    _draw_radial_glow(canvas, width * gx, height * gy, width * 0.44, glow_rgb, 76)
    _draw_radial_glow(canvas, width * (1.0 - gx), height * 0.74, width * 0.38, cool_rgb, 58)

    # Luna tenue desplazándose sutilmente en escenas alternas
    if scene_index % 2 == 0:
        moon_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        moon_draw = ImageDraw.Draw(moon_layer)
        mx = int(width * (0.22 + ((scene_index * 0.17) % 0.56)))
        my = int(height * (0.18 + ((scene_index * 0.09) % 0.16)))
        mr = int((26 + (scene_index % 3) * 6) * scale)
        moon_draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(214, 226, 242, 72))
        moon_layer = moon_layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, 4.5 * scale)))
        canvas.alpha_composite(moon_layer)

    # Capa de silueta oscura temática reactiva al texto de la escena (opacidad ~25–32%)
    sil_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sil_draw = ImageDraw.Draw(sil_layer)
    txt_low = scene_text.lower()
    horizon_y = int(height * (0.70 + (scene_index % 3) * 0.03))

    if any(k in txt_low for k in ("tren", "estación", "andén", "vía", "vagón")):
        sil_draw.rectangle([0, horizon_y, width, height], fill=(10, 16, 26, 78))
        for px_ratio in (0.14, 0.38, 0.62, 0.86):
            px = int(width * px_ratio)
            sil_draw.rectangle([px - int(5 * scale), int(height * 0.35), px + int(5 * scale), horizon_y], fill=(18, 28, 44, 76))
            sil_draw.ellipse([px - int(14 * scale), int(height * 0.33), px + int(14 * scale), int(height * 0.37)], fill=(138, 178, 214, 72))
        sil_draw.line([(0, int(height * 0.42)), (width, int(height * 0.46))], fill=(88, 120, 156, 62), width=max(1, int(2 * scale)))
    elif any(k in txt_low for k in ("ruta", "carretera", "camino", "auto", "camioneta", "faro", "asfalto", "volante")):
        # Ruta solitaria en perspectiva con postes laterales y resplandor lejano
        sil_draw.rectangle([0, horizon_y, width, height], fill=(9, 14, 22, 82))
        vanish_x = int(width * (0.46 + ((scene_index % 3) - 1) * 0.05))
        sil_draw.polygon(
            [(vanish_x - int(18 * scale), horizon_y), (vanish_x + int(18 * scale), horizon_y),
             (int(width * 0.72), height), (int(width * 0.28), height)],
            fill=(24, 34, 48, 84),
        )
        for side in (-1, 1):
            for step in range(1, 5):
                frac = step / 5.0
                px = int(vanish_x + side * (width * (0.04 + 0.30 * frac)))
                py_bot = int(horizon_y + (height - horizon_y) * frac)
                post_h = int((34 + 90 * frac) * scale)
                sil_draw.rectangle([px - int(3 * scale), py_bot - post_h, px + int(3 * scale), py_bot], fill=(16, 24, 36, 78))
    elif any(k in txt_low for k in ("casa", "cabaña", "ventana", "puerta", "techo", "habitación", "pasillo", "pueblo")):
        # Compositor por capas con fade sincronizado de grupo (casa + tejado + chimenea + ventana como 1 solo layer)
        sil_draw.rectangle([0, horizon_y, width, height], fill=(8, 13, 22, 140))
        house_group = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(house_group)
        cx = int(width * (0.58 if scene_index % 2 == 0 else 0.36))
        cw = int(280 * scale)
        ch = int(156 * scale)
        # Cuerpo principal, chimenea y techo a dos aguas con alero
        hdraw.rectangle([cx - cw // 2, horizon_y - ch, cx + cw // 2, horizon_y], fill=(10, 15, 24, 235))
        chim_x = cx - int(cw * 0.28)
        hdraw.rectangle([chim_x, horizon_y - ch - int(94 * scale), chim_x + int(28 * scale), horizon_y - ch - int(18 * scale)], fill=(9, 14, 22, 235))
        hdraw.polygon(
            [
                (cx - cw // 2 - int(32 * scale), horizon_y - ch + int(6 * scale)),
                (cx, horizon_y - ch - int(86 * scale)),
                (cx + cw // 2 + int(32 * scale), horizon_y - ch + int(6 * scale)),
            ],
            fill=(8, 12, 20, 242),
        )
        # Ventana integrada al mismo layer con marco y parteluces (nunca flota sola en el fade-out)
        wx = cx + int(34 * scale)
        wy = horizon_y - int(94 * scale)
        ww, wh = int(38 * scale), int(48 * scale)
        hdraw.rectangle([wx - int(3 * scale), wy - int(3 * scale), wx + ww + int(3 * scale), wy + wh + int(3 * scale)], fill=(6, 9, 16, 240))
        hdraw.rectangle([wx, wy, wx + ww, wy + wh], fill=(196, 152, 86, 215))
        hdraw.line([(wx + ww // 2, wy), (wx + ww // 2, wy + wh)], fill=(10, 15, 24, 235), width=max(1, int(2 * scale)))
        hdraw.line([(wx, wy + wh // 2), (wx + ww, wy + wh // 2)], fill=(10, 15, 24, 235), width=max(1, int(2 * scale)))
        # Árboles oscuros flanqueando la casa en el mismo grupo
        for side_dx, th in ((-cw // 2 - int(68 * scale), int(180 * scale)), (cw // 2 + int(64 * scale), int(155 * scale))):
            tx = cx + side_dx
            hdraw.polygon([(tx, horizon_y - th), (tx - int(42 * scale), horizon_y + int(6 * scale)), (tx + int(42 * scale), horizon_y + int(6 * scale))], fill=(7, 11, 19, 228))
        # Aplicar opacidad uniforme a todo el grupo sincronizado
        r_g, g_g, b_g, a_g = house_group.split()
        a_g = a_g.point(lambda p: int(p * 0.52))
        house_group = Image.merge("RGBA", (r_g, g_g, b_g, a_g))
        sil_layer.alpha_composite(house_group)
    else:
        # Monte / bosque / colinas nocturnas con densidad y perfil variables por escena
        hill_pts = [(0, height), (0, horizon_y)]
        for step in range(1, 10):
            hx = int(width * step / 9)
            hy = horizon_y + int(math.sin(step * 0.85 + scene_index * 1.3) * 38 * scale)
            hill_pts.append((hx, hy))
        hill_pts.append((width, height))
        sil_draw.polygon(hill_pts, fill=(10, 15, 25, 80))
        tree_count = 10 + (scene_index % 4) * 4
        for _ in range(tree_count):
            tx = rng.randint(int(width * 0.03), int(width * 0.97))
            th = rng.randint(int(height * 0.10), int(height * 0.28))
            tw = int(th * 0.24)
            sil_draw.polygon([(tx, horizon_y - th), (tx - tw, horizon_y + 22), (tx + tw, horizon_y + 22)], fill=(12, 18, 30, 74))

    sil_layer = sil_layer.filter(ImageFilter.GaussianBlur(radius=max(1.8, 2.8 * scale)))
    canvas.alpha_composite(sil_layer)

    # Niebla fría con altura e intensidad variables entre escenas
    mist_shift = ((scene_index % 3) - 1) * 0.04
    _draw_mist_bands(
        canvas,
        y_ratios=(0.54 + mist_shift, 0.68 + mist_shift, 0.83),
        color=mist_rgb,
        alpha=34 + (scene_index % 3) * 8,
    )
    _draw_stars_and_particles(
        canvas,
        rng=rng,
        count=44 + (scene_index % 3) * 14,
        color=(186, 216, 244),
        max_alpha=92,
        y_max_ratio=0.90,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG")
    return out_path


# Lo que le hicieron a quien narra, en orden de prioridad. Se pinta solo esa frase, nunca `mi cumpleaños` o `así respondí`.
_CONFESIONES_CONFLICT_STEMS = (
    r"humill|ech[óa]|corri[óe]|rob|traicion|engañ|minti|insult|golpe|despid|abandon|arruin|estaf|burl|acus|difam|amenaz|"
    r"expuls|destru|exclu|rechaz|manipul|chantaje|extorsion|escupi|hundi|sabote|falsific|desalo|deshered|demand|ocult|"
    r"ridiculiz|maltrat"
)
_CONFESIONES_OBJECT = r"(?:\s+(?:con\s+)?(?:mis?|mi|nuestr[oa]s?|l[oa]s?|el|todos?)\b(?:\s+(?:mis?|l[oa]s?))?\s+[\wáéíóúñ]+)?"
_CONFESIONES_CONFLICT_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # `me humilló`, `me había robado`, `nos echó de casa`
        rf"\b(?:me|nos)\s+(?:ha\s+|hab[ií]an?\s+|quiso\s+|intentó\s+)?(?:{_CONFESIONES_CONFLICT_STEMS})\w*(?:\s+de\s+(?:mi\s+)?casa\b)?",
        r"\b(?:me|nos)\s+dej(?:ó|aron|aba)\s+(?:en\s+la\s+calle|sin\s+\w+|fuera|plantad[oa]|sol[oa])",
        # `intentó quedarse con mi negocio`, `se quedó con la casa`
        rf"\b(?:(?:intent|quis|trat)\w+\s+(?:de\s+)?(?:quedarse|\w+me)|se\s+qued(?:ó|aron))\b{_CONFESIONES_OBJECT}",
        rf"\b(?:{_CONFESIONES_CONFLICT_STEMS})(?:\w*(?:ó|aron|ieron|aba|aban|ía|ían|o|arme|irme|erme))\b{_CONFESIONES_OBJECT}",
        rf"\bus(?:ó|aron|aba|aban)\b{_CONFESIONES_OBJECT}",
        r"\bno\s+(?:es|son|era|eran)\s+m[ií][oa]s?\b",
        r"\b(?:traición|infidelidad|engaño|estafa|mentira|robo|amante)\b",
        # Cualquier otra cosa que le hicieron: `me escondió`, `me quitaron`
        r"\b(?:me|nos)\s+(?!dij|cont|pregunt|pidi|llam|invit|respond|gust|qued|d[ií][oó]|sent|arrep)\w+(?:ó|aron|ieron|aban?)\b",
    )
)


def _select_confesiones_highlight_word_indices(words: list[str]) -> set[int]:
    """Índices de la frase del conflicto principal (`me humilló`, `me robó`), que va en rojo en la tarjeta inicial.

    Sin un conflicto reconocible, resalta la oración que sigue al primer corte o el final del título.
    """
    if not words:
        return set()
    text = " ".join(words)
    for pattern in _CONFESIONES_CONFLICT_RES:
        if match := pattern.search(text):
            first = text[: match.start()].count(" ")
            return set(range(first, first + len(match.group(0).split())))
    # Priorizar la segunda mitad tras `…` / `,` / `.` (donde vive la traición o el golpe de karma)
    split_idx = None
    for idx, w in enumerate(words):
        if "…" in w or "..." in w or w.endswith((":", ".", "—")):
            if idx + 1 < len(words):
                split_idx = idx + 1
                break
    if split_idx is not None:
        tail_indices = list(range(split_idx, min(len(words), split_idx + 7)))
        if len(tail_indices) >= 4:
            return set(tail_indices[:7])
    # Fallback: últimas 4–6 palabras del título
    count = min(6, max(4, len(words) // 2))
    return set(range(max(0, len(words) - count), len(words)))


# Paleta común de la tarjeta inicial y el separador (`light` = blanco + rojo #D90429; `dark` = oscuro + amarillo #FFD60A)
_CONFESIONES_CARD_PALETTES: dict[str, dict[str, tuple[int, int, int, int]]] = {
    "light": {
        "fill": (255, 255, 255, 250),
        "outline": (229, 231, 235, 255),
        "text": (17, 17, 17, 255),
        "accent": (217, 4, 41, 255),
        "muted": (87, 94, 108, 255),
        "divider": (222, 225, 230, 255),
    },
    "dark": {
        "fill": (18, 16, 22, 246),
        "outline": (255, 214, 10, 150),
        "text": (246, 242, 238, 255),
        "accent": (255, 214, 10, 255),
        "muted": (198, 190, 178, 255),
        "divider": (70, 64, 76, 255),
    },
}
# Los subtítulos ocupan desde ~80% de la altura: la tarjeta termina antes
CONFESIONES_CARD_SAFE_BOTTOM_RATIO = 0.77


def _draw_confesiones_card_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    palette: dict[str, tuple[int, int, int, int]],
    scale: float,
) -> None:
    """Panel redondeado con sombra compartido por la tarjeta inicial y el separador de ACTUALIZACIÓN."""
    x0, y0, x1, y1 = box
    radius = max(12, int(28 * scale))
    shadow = max(4, int(12 * scale))
    draw.rounded_rectangle([x0 + shadow, y0 + shadow, x1 + shadow, y1 + shadow], radius=radius, fill=(0, 0, 0, 115))
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=radius, fill=palette["fill"], outline=palette["outline"], width=max(2, int(3 * scale))
    )


def render_confesiones_intro_card(
    output_path: str | Path,
    *,
    episode_title: str,
    category_badge: str = "HISTORIA DE REDDIT · KARMA",
    channel_handle: str = "@ConfesionesDeVenganza",
    theme: str = "light",
    width: int = 1920,
    height: int = 1080,
    transparent_background: bool = False,
) -> Path:
    """Renderiza tarjeta visual inicial estilo post viral de alto contraste (modo claro TK o modo oscuro limpio)."""
    scale = height / 1080.0
    is_light = (theme or "light").strip().lower() == "light"
    if transparent_background:
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    else:
        canvas = _vertical_gradient(width, height, (13, 8, 12), (24, 13, 19))
        _draw_radial_glow(canvas, width * 0.24, height * 0.28, width * 0.40, (186, 36, 52), 46)
        _draw_radial_glow(canvas, width * 0.78, height * 0.72, width * 0.36, (198, 156, 56), 34)

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    palette = _CONFESIONES_CARD_PALETTES["light" if is_light else "dark"]
    text_primary = palette["text"]
    text_highlight = palette["accent"]
    muted_color = palette["muted"]

    # Tarjeta estilo post viral: la altura sigue al título y nunca invade la franja de subtítulos
    card_w = int(width * 0.76)
    card_x0 = (width - card_w) // 2
    card_x1 = card_x0 + card_w
    pad_x = int(56 * scale)
    pad_y = int(44 * scale)
    avatar_d = int(84 * scale)
    title_gap = int(34 * scale)
    footer_h = int(78 * scale)
    safe_top = int(height * 0.08)
    safe_bottom = int(height * CONFESIONES_CARD_SAFE_BOTTOM_RATIO)

    display_title = (
        sanitize_display_text(episode_title, language="es", drop_heading_lines=False).strip()
        or "Confesión de Venganza"
    )
    fixed_h = pad_y + avatar_d + title_gap * 2 + footer_h
    title_lines, title_font, title_step = _fit_wrapped_text(
        draw,
        display_title,
        _FONT_CANDIDATES_BOLD,
        start_size=max(28, int(round(66 * scale))),
        min_size=max(18, int(round(36 * scale))),
        max_width_px=card_w - pad_x * 2,
        max_height_px=safe_bottom - safe_top - fixed_h,
    )
    card_h = min(safe_bottom - safe_top, fixed_h + title_step * len(title_lines))
    card_y0 = safe_top + (safe_bottom - safe_top - card_h) // 2
    card_y1 = card_y0 + card_h

    _draw_confesiones_card_panel(draw, (card_x0, card_y0, card_x1, card_y1), palette=palette, scale=scale)

    # Encabezado: avatar circular + handle verificado + categoría
    ax0, ay0 = card_x0 + pad_x, card_y0 + pad_y
    draw.ellipse([ax0, ay0, ax0 + avatar_d, ay0 + avatar_d], fill=(217, 4, 41, 255))
    av_font = _load_ttf(_FONT_CANDIDATES_BOLD, max(14, int(round(34 * scale))))
    draw.text((ax0 + avatar_d / 2, ay0 + avatar_d / 2), "CV", fill=(255, 255, 255, 255), font=av_font, anchor="mm")

    handle_x = ax0 + avatar_d + int(24 * scale)
    handle_font = _load_ttf(_FONT_CANDIDATES_BOLD, max(14, int(round(34 * scale))))
    handle_txt = channel_handle.strip() or "@ConfesionesDeVenganza"
    handle_cy = ay0 + int(24 * scale)
    draw.text((handle_x, handle_cy), handle_txt, fill=text_primary, font=handle_font, anchor="lm")

    # Ícono de verificado: el tilde se dibuja, no depende de los glifos de la fuente
    vr = 15 * scale
    vcx = handle_x + draw.textlength(handle_txt, font=handle_font) + 30 * scale
    draw.ellipse([vcx - vr, handle_cy - vr, vcx + vr, handle_cy + vr], fill=(29, 155, 240, 255))
    draw.line(
        [
            (vcx - 7 * scale, handle_cy + 0.5 * scale),
            (vcx - 2 * scale, handle_cy + 5.5 * scale),
            (vcx + 7 * scale, handle_cy - 5 * scale),
        ],
        fill=(255, 255, 255, 255),
        width=max(1, int(round(4 * scale))),
        joint="curve",
    )

    meta_font = _load_ttf(_FONT_CANDIDATES_BOLD, max(11, int(round(24 * scale))))
    badge_clean = sanitize_display_text(category_badge, language="es", drop_heading_lines=False).strip().upper()
    draw.text((handle_x, ay0 + int(66 * scale)), badge_clean, fill=muted_color, font=meta_font, anchor="lm")

    # Título grande con la frase del conflicto en rojo (#D90429) o amarillo (#FFD60A)
    cursor_y = ay0 + avatar_d + title_gap
    all_words = display_title.split()
    highlight_indices = _select_confesiones_highlight_word_indices(all_words)
    space_w = int(draw.textlength(" ", font=title_font))

    word_cursor = 0
    for line in title_lines:
        line_words = line.split()
        tx = card_x0 + pad_x
        for lw in line_words:
            color = text_highlight if word_cursor in highlight_indices else text_primary
            draw.text((tx, cursor_y), lw, fill=color, font=title_font)
            tx += int(draw.textlength(lw, font=title_font)) + space_w
            word_cursor += 1
        cursor_y += title_step

    # Pie: divisor + comentarios y compartir
    footer_y0 = card_y1 - footer_h
    footer_cy = footer_y0 + footer_h // 2
    draw.line([(card_x0 + pad_x, footer_y0), (card_x1 - pad_x, footer_y0)], fill=palette["divider"], width=max(1, int(2 * scale)))
    bubble_x = card_x0 + pad_x
    bubble_w, bubble_h = 32 * scale, 23 * scale
    bubble_top = footer_cy - 15 * scale
    draw.rounded_rectangle(
        [bubble_x, bubble_top, bubble_x + bubble_w, bubble_top + bubble_h], radius=7 * scale, fill=muted_color
    )
    draw.polygon(
        [
            (bubble_x + 7 * scale, bubble_top + bubble_h - 1),
            (bubble_x + 17 * scale, bubble_top + bubble_h - 1),
            (bubble_x + 7 * scale, bubble_top + bubble_h + 8 * scale),
        ],
        fill=muted_color,
    )
    draw.text(
        (bubble_x + 46 * scale, footer_cy),
        "99+ comentarios  ·  Compartir",
        fill=muted_color,
        font=meta_font,
        anchor="lm",
    )

    canvas.alpha_composite(overlay)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if transparent_background:
        canvas.save(out_path, format="PNG")
    else:
        canvas.convert("RGB").save(out_path, format="PNG")
    return out_path


def render_confesiones_update_separator_png(
    output_path: str | Path,
    *,
    label: str = "ACTUALIZACIÓN",
    theme: str = "light",
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Renderiza el separador RGBA de una ACTUALIZACIÓN con la misma paleta y panel que la tarjeta inicial."""
    scale = height / 1080.0
    palette = _CONFESIONES_CARD_PALETTES["light" if (theme or "light").strip().lower() == "light" else "dark"]
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    text = sanitize_display_text(label, language="es", drop_heading_lines=False).strip().upper() or "ACTUALIZACIÓN"
    pad_x = int(54 * scale)
    bar_w = int(16 * scale)
    bar_gap = int(28 * scale)
    lines, font, _step = _fit_wrapped_text(
        draw,
        text,
        _FONT_CANDIDATES_BOLD,
        start_size=max(24, int(round(76 * scale))),
        min_size=max(16, int(round(40 * scale))),
        max_width_px=int(width * 0.76) - pad_x * 2 - bar_w - bar_gap,
        max_height_px=int(100 * scale),
    )
    text = " ".join(lines)
    box_w = int(draw.textlength(text, font=font)) + pad_x * 2 + bar_w + bar_gap
    box_h = int(148 * scale)
    x0 = (width - box_w) // 2
    y0 = int(height * 0.14)
    _draw_confesiones_card_panel(draw, (x0, y0, x0 + box_w, y0 + box_h), palette=palette, scale=scale)

    # Barra de acento + etiqueta; el número o "FINAL" va en el color de acento
    center_y = y0 + box_h / 2
    draw.rounded_rectangle(
        [x0 + pad_x, center_y - 38 * scale, x0 + pad_x + bar_w, center_y + 38 * scale],
        radius=bar_w / 2,
        fill=palette["accent"],
    )
    text_x = x0 + pad_x + bar_w + bar_gap
    head, sep, tail = text.partition(" ")
    draw.text((text_x, center_y), head + sep, font=font, fill=palette["text"], anchor="lm")
    if tail:
        tail_x = text_x + draw.textlength(head + sep, font=font)
        draw.text((tail_x, center_y), tail, font=font, fill=palette["accent"], anchor="lm")

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(dst, format="PNG")
    return dst


_CONFESSION_OUTGOING_CHAT_CUE_RE = re.compile(
    r"\b(?:le\s+escrib[ií]|le\s+mand[eé]|le\s+envi[eé]|respond[ií]|contest[eé]|envi[eé]\s+un|mand[eé]\s+un|escrib[ií]\s+un)\b",
    re.IGNORECASE,
)
_CONFESSION_DAY_TIME_RE = re.compile(
    r"\b(lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)\b"
    r"(?:[^.\n]{0,30}?\b(\d{1,2}:\d{2}(?:\s*(?:am|pm|a\.?\s*m\.?|p\.?\s*m\.?))?)\b)?",
    re.IGNORECASE,
)


def extract_confession_chat_card_data(
    scene_text: str,
    *,
    chapter_title: str | None = None,
    suppress_chat_card: bool = False,
    max_chars: int = 96,
) -> tuple[str | None, str | None, bool]:
    """Resuelve qué mostrar en la tarjeta superior de `Confesiones de Venganza`.

    Reglas estrictas:
    - Solo devuelve tarjeta `MENSAJE RECIBIDO` / `MENSAJE ENVIADO` (`is_chat_card=True`) cuando
      `scene_text` contiene un disparador de chat/mensaje Y una cita literal entre comillas
      presente en la narración (y `suppress_chat_card` es False).
    - NUNCA inventa frases genéricas ni congela la primera oración del narrador como si fuera
      un mensaje recibido.
    - Si no hay mensaje citado en la escena (o ya se mostró en un segmento previo), devuelve un
      encabezado limpio de día/hora o capítulo (`body=None`, `is_chat_card=False`), o `(None, None, False)`
      para ocultar la tarjeta por completo.
    """
    cleaned = sanitize_display_text(" ".join((scene_text or "").split()), language="es", drop_heading_lines=False)
    clean_chapter = sanitize_display_text(chapter_title or "", language="es", drop_heading_lines=False).strip()[:44]

    if not suppress_chat_card and cleaned and _CONFESSION_CHAT_TRIGGER_RE.search(cleaned):
        m_quote = re.search(r'["“«]([^"”»]{8,120})["”»]', cleaned)
        if m_quote:
            snippet = m_quote.group(1).strip()
            prefix_ctx = cleaned[max(0, m_quote.start() - 60) : m_quote.start()]
            is_outgoing = bool(_CONFESSION_OUTGOING_CHAT_CUE_RE.search(prefix_ctx))
            badge = "MENSAJE ENVIADO" if is_outgoing else "MENSAJE RECIBIDO"
            trimmed = snippet if len(snippet) <= max_chars else snippet[: max_chars - 1].rstrip() + "…"
            return badge, f"«{trimmed}»", True

    # Sin mensaje citado: encabezado limpio de día/hora o capítulo (sin cuerpo de chat falso)
    if cleaned:
        m_dt = _CONFESSION_DAY_TIME_RE.search(cleaned)
        if m_dt:
            day_str = m_dt.group(1).upper()
            time_str = (m_dt.group(2) or "").strip().upper()
            header = f"{day_str} · {time_str}" if time_str else day_str
            return header, None, False

    if clean_chapter:
        return clean_chapter.upper(), None, False

    return None, None, False


def _extract_confession_context_snippet(scene_text: str, *, max_chars: int = 96) -> str:
    """Extrae únicamente una cita literal entre comillas si existe en la narración (sin inventar ni usar narrador)."""
    _, body, is_chat = extract_confession_chat_card_data(scene_text, max_chars=max_chars)
    return body or "" if is_chat else ""


def render_confesiones_scene_plate(
    output_path: str | Path,
    *,
    scene_index: int,
    scene_text: str = "",
    chapter_title: str | None = None,
    suppress_chat_card: bool = False,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Fondo dark minimalista con gradiente dinámico, grano/partículas discretas y card de chat/encabezado limpio."""
    scale = height / 1080.0
    rng = random.Random(scene_index * 6133 + 17)

    # Gradiente dinámico noir carmesí/grafito que varía sutilmente entre escenas
    palettes = (
        ((13, 9, 13), (24, 14, 20), (176, 36, 52), (188, 148, 58)),
        ((12, 10, 15), (22, 15, 24), (156, 42, 62), (178, 138, 64)),
        ((15, 9, 12), (26, 14, 18), (188, 44, 48), (196, 156, 62)),
        ((11, 10, 14), (20, 16, 22), (164, 38, 56), (172, 142, 68)),
    )
    top_rgb, bot_rgb, accent_rgb, gold_rgb = palettes[scene_index % len(palettes)]
    canvas = _vertical_gradient(width, height, top_rgb, bot_rgb)

    gx = 0.22 + ((scene_index * 0.21) % 0.56)
    _draw_radial_glow(canvas, width * gx, height * 0.30, width * 0.44, accent_rgb, 44)
    _draw_radial_glow(canvas, width * (1.0 - gx), height * 0.66, width * 0.34, gold_rgb, 28)

    # Partículas/grano fino discreto
    _draw_stars_and_particles(
        canvas,
        rng=rng,
        count=42,
        color=(224, 206, 186),
        max_alpha=54,
        y_max_ratio=0.92,
    )

    # Card de chat real o encabezado limpio de capítulo/tiempo (nunca texto del narrador ni citas inventadas)
    badge_label, snippet, is_chat_scene = extract_confession_chat_card_data(
        scene_text,
        chapter_title=chapter_title,
        suppress_chat_card=suppress_chat_card,
        max_chars=92,
    )

    if badge_label and is_chat_scene and snippet:
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        card_w = int(width * 0.62)
        card_h = int(height * 0.22)
        card_x0 = (width - card_w) // 2
        card_y0 = int(height * 0.14)
        card_x1 = card_x0 + card_w
        card_y1 = card_y0 + card_h
        radius = max(12, int(18 * scale))

        is_sent = badge_label == "MENSAJE ENVIADO"
        border_col = (212, 175, 55, 130) if is_sent else (56, 189, 248, 120)
        badge_bg = (120, 53, 15, 225) if is_sent else (22, 101, 52, 220)

        draw.rounded_rectangle(
            [card_x0, card_y0, card_x1, card_y1],
            radius=radius,
            fill=(18, 14, 19, 208),
            outline=border_col,
            width=max(2, int(2 * scale)),
        )
        pad_x = int(34 * scale)
        badge_font = _load_ttf(_FONT_CANDIDATES_BOLD, max(12, int(round(16 * scale))))
        bb = draw.textbbox((0, 0), badge_label, font=badge_font)
        bw = (bb[2] - bb[0]) + int(26 * scale)
        bh = (bb[3] - bb[1]) + int(14 * scale)
        by = card_y0 + int(24 * scale)
        draw.rounded_rectangle(
            [card_x0 + pad_x, by, card_x0 + pad_x + bw, by + bh],
            radius=max(6, int(7 * scale)),
            fill=badge_bg,
        )
        draw.text((card_x0 + pad_x + int(13 * scale), by + int(5 * scale)), badge_label, fill=(248, 248, 248, 240), font=badge_font)

        body_lines, body_font, body_step = _fit_wrapped_text(
            draw,
            snippet,
            _FONT_CANDIDATES_BOLD,
            start_size=max(16, int(round(26 * scale))),
            min_size=max(14, int(round(19 * scale))),
            max_width_px=card_w - pad_x * 2,
            max_height_px=int(card_h * 0.56),
        )
        ty = by + bh + int(20 * scale)
        for line in body_lines[:2]:
            draw.text((card_x0 + pad_x, ty), line, fill=(236, 232, 228, 228), font=body_font)
            ty += body_step

        canvas.alpha_composite(overlay)
    elif badge_label:
        # Encabezado minimalista de capítulo/tiempo sin caja de chat
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pill_font = _load_ttf(_FONT_CANDIDATES_BOLD, max(14, int(round(20 * scale))))
        bb = draw.textbbox((0, 0), badge_label, font=pill_font)
        pw = (bb[2] - bb[0]) + int(44 * scale)
        ph = (bb[3] - bb[1]) + int(22 * scale)
        px0 = (width - pw) // 2
        py0 = int(height * 0.14)
        draw.rounded_rectangle(
            [px0, py0, px0 + pw, py0 + ph],
            radius=max(8, int(10 * scale)),
            fill=(18, 14, 19, 192),
            outline=(212, 175, 55, 110),
            width=max(1, int(2 * scale)),
        )
        draw.text(
            (px0 + int(22 * scale), py0 + int(8 * scale)),
            badge_label,
            fill=(236, 224, 200, 232),
            font=pill_font,
        )
        canvas.alpha_composite(overlay)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG")
    return out_path


_SLEEP_OVERCAST_SKY_RE = re.compile(
    r"\b(?:overcast|cloud[- ]?covered|thick\s+clouds?|heavy\s+clouds?|no\s+stars|starless|"
    r"without\s+stars|hidden\s+(?:behind|by)\s+clouds|moonless|blanket\s+of\s+clouds|"
    r"cielo\s+cubierto|nublado|sin\s+estrellas|nubes\s+espesas)\b",
    re.IGNORECASE,
)
_SLEEP_STARRY_SKY_RE = re.compile(
    r"\b(?:starry|stars\s+overhead|clear\s+(?:night\s+)?sky|constellations|moonlight|crescent\s+moon|"
    r"cielo\s+estrellado|estrellas|luz\s+de\s+la\s+luna)\b",
    re.IGNORECASE,
)
_SLEEP_WATER_CUE_RE = re.compile(
    r"\b(?:river|lake|harbor|harbour|shore|boat|skiff|canal|dock|pier|bay|sea|ocean|water|waves|tide|creek|estuary|reflection)\b",
    re.IGNORECASE,
)
_SLEEP_MIST_CUE_RE = re.compile(
    r"\b(?:mist|fog|haze|vapor|vapour|dew|damp\s+air|niebla|bruma)\b",
    re.IGNORECASE,
)


def extract_sleep_scene_visual_tags(
    scene_text: str | None,
    *,
    environment_lock: EnvironmentLock | None = None,
) -> dict[str, Any]:
    """Deriva tags visuales determinísticos desde el guion de la escena para `sleep_history`.

    Prohíbe estrellas o luna cuando el texto describe cielo cubierto/nublado sin estrellas.
    """
    txt = str(scene_text or "")
    lock_obscured = is_sleep_sky_obscured(environment_lock)
    text_overcast = bool(_SLEEP_OVERCAST_SKY_RE.search(txt))
    text_starry = bool(_SLEEP_STARRY_SKY_RE.search(txt)) and not text_overcast

    if lock_obscured or text_overcast:
        sky_state = "overcast"
        allow_stars = False
        allow_moon = False
    elif text_starry:
        sky_state = "starry"
        allow_stars = True
        allow_moon = True
    else:
        sky_state = "clear"
        allow_stars = True
        allow_moon = True

    return {
        "sky_state": sky_state,
        "allow_stars": allow_stars,
        "allow_moon": allow_moon,
        "has_water": bool(_SLEEP_WATER_CUE_RE.search(txt)),
        "has_mist": bool(_SLEEP_MIST_CUE_RE.search(txt)) or text_overcast,
    }


def render_sleep_atmosphere_plate(
    output_path: str | Path,
    *,
    theme: str,
    scene_index: int,
    width: int = 1920,
    height: int = 1080,
    modern_era: bool = False,
    environment_lock: EnvironmentLock | None = None,
    sleep_scene_bible: SleepSceneBible | None = None,
    scene_visual_type: Literal["exterior_moon", "warm_hearth_interior", "dim_bedroom"] | None = None,
    thematic_mode: SleepThematicMode | None = None,
    scene_text: str | None = None,
) -> Path:
    """Genera una de 6 capas atmosféricas nocturnas minimalistas y homogéneas (20%–30% luminancia).

    Vincula la paleta y capas oscuras tanto al modo temático (`space_station`, `rain_cabin`,
    `ocean_night`, `night_window`, `nocturnal_landscape`) como al tipo de escena y tags del guion
    (`sky_state`, `allow_stars`, `allow_moon`, `has_water`, `has_mist`), manteniendo paleta baja y cero flashes.
    """
    _ = modern_era
    variant_idx = scene_index % SLEEP_VARIANT_COUNT
    spec = _SLEEP_VARIANT_SPECS[variant_idx]
    composition = str(spec["composition"])
    validate_visual_template_for_channel("sleep_history", composition)
    rng = random.Random(scene_index * 4999 + hash(theme) % 991)

    resolved_mode: SleepThematicMode = thematic_mode or resolve_sleep_thematic_mode(
        theme,
        environment_lock=environment_lock,
        sleep_scene_bible=sleep_scene_bible,
    )
    scene_tags = extract_sleep_scene_visual_tags(scene_text, environment_lock=environment_lock)
    sky_obscured = (not scene_tags["allow_stars"]) or is_sleep_sky_obscured(environment_lock)
    rainy = is_sleep_rainy_weather(environment_lock) or resolved_mode == "rain_cabin"
    if resolved_mode == "rain_cabin":
        sky_obscured = True

    amber_xy = spec["amber_xy"]  # type: ignore[assignment]
    cool_xy = spec["cool_xy"]  # type: ignore[assignment]
    mist_ratios = spec["mist"]  # type: ignore[assignment]

    top_rgb, bottom_rgb, warm_rgb, cool_rgb, mist_rgb, is_water = _resolve_sleep_palette(
        theme,
        sleep_scene_bible,
        sky_obscured,
        scene_visual_type=scene_visual_type,
    )
    if resolved_mode == "space_station":
        top_rgb = (6, 9, 20)
        bottom_rgb = (13, 21, 37)
        warm_rgb = (122, 162, 198)
        cool_rgb = (68, 114, 168)
        mist_rgb = (78, 112, 152)
        is_water = False
        sky_obscured = False
    elif resolved_mode == "rain_cabin":
        top_rgb = (13, 14, 23)
        bottom_rgb = (31, 22, 25)
        warm_rgb = (224, 150, 78)
        cool_rgb = (74, 96, 134)
        mist_rgb = (118, 126, 148)
        is_water = False
    elif resolved_mode == "ocean_night":
        top_rgb = (7, 15, 31)
        bottom_rgb = (16, 30, 49)
        warm_rgb = (188, 156, 108)
        cool_rgb = (78, 124, 178)
        mist_rgb = (104, 138, 176)
        is_water = True
    elif resolved_mode == "night_window":
        top_rgb = (9, 13, 27)
        bottom_rgb = (21, 25, 40)
        warm_rgb = (204, 154, 94)
        cool_rgb = (76, 104, 154)
        mist_rgb = (104, 122, 156)
        is_water = False

    canvas = _vertical_gradient(width, height, top_rgb, bottom_rgb)

    amber_alpha = 88 if sky_obscured else 108
    if scene_visual_type == "dim_bedroom":
        amber_alpha = 68
    elif scene_visual_type == "warm_hearth_interior":
        amber_alpha = 116

    _draw_radial_glow(
        canvas,
        width * amber_xy[0],
        height * amber_xy[1],
        width * 0.38,
        warm_rgb,
        amber_alpha,
    )
    _draw_radial_glow(
        canvas,
        width * cool_xy[0],
        height * cool_xy[1],
        width * 0.30,
        cool_rgb,
        42 if scene_visual_type == "dim_bedroom" else (48 if sky_obscured else 66),
    )

    is_interior = (
        theme in _INTERIOR_ENVIRONMENTS
        or scene_visual_type in {"warm_hearth_interior", "dim_bedroom"}
    )
    if not is_interior and not sky_obscured:
        _draw_stars_and_particles(
            canvas,
            rng=rng,
            count=int(spec["star_count"]),
            color=(210, 224, 245),
            max_alpha=110,
            y_max_ratio=0.70 if composition == "starfield_canopy" else 0.58,
        )
    if not sky_obscured:
        _draw_stars_and_particles(
            canvas,
            rng=rng,
            count=max(16, int(spec["mote_count"]) // 2) if scene_visual_type == "dim_bedroom" else int(spec["mote_count"]),
            color=warm_rgb,
            max_alpha=58 if scene_visual_type == "dim_bedroom" else 82,
            y_max_ratio=0.88,
        )

    _draw_mist_bands(canvas, y_ratios=mist_ratios, color=mist_rgb, alpha=26 if scene_visual_type == "dim_bedroom" else 34)

    # Polish Bedtime Stories: capa de textura/ilustración temática ultra-tenue (opacidad 12–18%)
    # detrás del bokeh para diferenciar visualmente cada episodio sin romper la baja estimulación.
    _draw_sleep_thematic_texture_layer(
        canvas,
        resolved_mode=resolved_mode,
        theme=theme,
        scene_index=scene_index,
        rng=rng,
    )

    # Capas específicas sutiles por tipo de escena (manteniendo siempre lenguaje minimalista de bajo contraste)
    if scene_visual_type == "warm_hearth_interior":
        _draw_soft_bokeh_layer(canvas, rng=rng, count=14, color=warm_rgb, max_alpha=54, y_min_ratio=0.34, y_max_ratio=0.84)
        _draw_radial_glow(canvas, width * 0.50, height * 0.72, width * 0.30, warm_rgb, 118)
        _draw_radial_glow(canvas, width * 0.50, height * 0.78, width * 0.16, (250, 194, 110), 112)
        _draw_mist_bands(canvas, y_ratios=(0.66, 0.78), color=mist_rgb, alpha=30)
    elif scene_visual_type == "dim_bedroom":
        # Halo tenue lateral tipo lámpara de mesa baja + atmósfera ultra calmada de dormitorio
        _draw_radial_glow(canvas, width * 0.74, height * 0.62, width * 0.24, warm_rgb, 78)
        _draw_soft_bokeh_layer(canvas, rng=rng, count=8, color=warm_rgb, max_alpha=32, y_min_ratio=0.30, y_max_ratio=0.76)
        _draw_mist_bands(canvas, y_ratios=(0.58, 0.74), color=mist_rgb, alpha=24)
    elif composition == "wide_landscape":
        # Horizonte atmosférico ultra suave + resplandor cálido crepuscular + bokeh tenue
        _draw_radial_glow(canvas, width * float(spec["focus_x"]), height * 0.66, width * 0.32, warm_rgb, 112)
        if is_water:
            _draw_soft_water_reflections(
                canvas,
                rng=rng,
                horizon_ratio=0.68,
                color=warm_rgb,
                cx_ratio=float(spec["focus_x"]),
                strength=94,
            )
        else:
            _draw_soft_bokeh_layer(canvas, rng=rng, count=12, color=warm_rgb, max_alpha=46, y_min_ratio=0.35, y_max_ratio=0.80)
        _draw_mist_bands(canvas, y_ratios=(0.64, 0.74, 0.84), color=mist_rgb, alpha=38)

    elif composition == "warm_hearth_lantern":
        _draw_soft_bokeh_layer(canvas, rng=rng, count=18, color=warm_rgb, max_alpha=62, y_min_ratio=0.24, y_max_ratio=0.82)
        _draw_radial_glow(canvas, width * 0.52, height * 0.66, width * 0.28, warm_rgb, 118)
        _draw_radial_glow(canvas, width * 0.52, height * 0.72, width * 0.15, (252, 202, 122), 124)
        _draw_stars_and_particles(
            canvas,
            rng=rng,
            count=36,
            color=(248, 188, 102),
            max_alpha=106,
            y_max_ratio=0.86,
        )

    elif composition == "mist_reflection":
        if is_water:
            _draw_soft_water_reflections(
                canvas,
                rng=rng,
                horizon_ratio=float(spec["horizon"]),
                color=warm_rgb,
                cx_ratio=0.48,
                strength=96,
            )
            _draw_mist_bands(canvas, y_ratios=(0.56, 0.64, 0.76), color=mist_rgb, alpha=36)
        else:
            # Capas cálidas de neblina y bokeh difuso (sin ventana ni árboles vectoriales)
            _draw_soft_bokeh_layer(canvas, rng=rng, count=14, color=warm_rgb, max_alpha=54, y_min_ratio=0.28, y_max_ratio=0.78)
            _draw_radial_glow(canvas, width * 0.46, height * 0.58, width * 0.30, warm_rgb, 104)
            _draw_mist_bands(canvas, y_ratios=(0.52, 0.66, 0.80), color=mist_rgb, alpha=42)

    elif composition == "distant_silhouette":
        # Profundidad atmosférica en capas difuminadas + halo cálido lateral (cero clipart vectorial)
        _draw_radial_glow(canvas, width * float(spec["focus_x"]), height * 0.56, width * 0.34, warm_rgb, 106)
        _draw_soft_bokeh_layer(canvas, rng=rng, count=10, color=cool_rgb, max_alpha=44, y_min_ratio=0.22, y_max_ratio=0.76)
        if is_water:
            _draw_soft_water_reflections(
                canvas,
                rng=rng,
                horizon_ratio=0.70,
                color=warm_rgb,
                cx_ratio=float(spec["focus_x"]),
                strength=78,
            )
        _draw_mist_bands(canvas, y_ratios=(0.58, 0.70, 0.82), color=mist_rgb, alpha=40)

    elif composition == "twilight_clouds":
        clouds = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(clouds)
        for _ in range(10):
            cx = rng.randint(int(width * 0.05), int(width * 0.95))
            cy = rng.randint(int(height * 0.26), int(height * 0.74))
            rx = rng.randint(int(width * 0.14), int(width * 0.32))
            ry = rng.randint(int(height * 0.04), int(height * 0.09))
            cdraw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(24, 34, 52, rng.randint(75, 130)))
        canvas.alpha_composite(clouds.filter(ImageFilter.GaussianBlur(radius=max(14, width // 44))))
        _draw_radial_glow(canvas, width * 0.64, height * 0.70, width * 0.30, warm_rgb, 96)

    else:
        # `starfield_canopy`: cielo sereno + neblina baja suave + resplandor inferior tenue
        _draw_radial_glow(canvas, width * 0.50, height * 0.78, width * 0.36, warm_rgb, 92)
        _draw_mist_bands(canvas, y_ratios=(0.64, 0.76, 0.86), color=mist_rgb, alpha=40)

    if resolved_mode == "space_station":
        _draw_space_station_viewport_layer(
            canvas,
            rng=rng,
            width=width,
            height=height,
            variant_idx=variant_idx,
        )
    elif resolved_mode == "rain_cabin":
        _draw_rain_cabin_window_layer(
            canvas,
            rng=rng,
            width=width,
            height=height,
            warm_rgb=warm_rgb,
        )
    elif resolved_mode == "night_window":
        _draw_night_window_layer(
            canvas,
            rng=rng,
            width=width,
            height=height,
            warm_rgb=warm_rgb,
            rainy=rainy,
        )
    elif sky_obscured:
        _draw_overcast_and_rain_atmosphere(
            canvas,
            rng=rng,
            rainy=rainy,
            width=width,
            height=height,
        )
    elif (
        not is_interior
        and scene_tags["allow_moon"]
        and (scene_visual_type == "exterior_moon" or (scene_visual_type is None and bool(spec["draw_moon"])))
    ):
        # Mantener constantes los parámetros globales de la luna (posición, radio, fase y opacidad)
        # durante todo el video para que el cielo nocturno sea 100% continuo en las transiciones.
        _draw_single_crescent_moon(
            canvas,
            cx_ratio=SLEEP_GLOBAL_MOON_XY[0],
            cy_ratio=SLEEP_GLOBAL_MOON_XY[1],
            radius_ratio=SLEEP_GLOBAL_MOON_RADIUS_RATIO,
            sky_rgb=(12, 18, 28),
            alpha=SLEEP_GLOBAL_MOON_ALPHA,
        )

    if (resolved_mode == "ocean_night" or scene_tags["has_water"]) and composition not in {"wide_landscape", "mist_reflection", "distant_silhouette"}:
        _draw_soft_water_reflections(
            canvas,
            rng=rng,
            horizon_ratio=0.68,
            color=warm_rgb,
            cx_ratio=0.50,
            strength=82,
        )
    if scene_tags["has_mist"]:
        _draw_mist_bands(canvas, y_ratios=(0.60, 0.72, 0.84), color=mist_rgb, alpha=38)

    _draw_vignette(canvas, strength=124 if scene_visual_type == "dim_bedroom" else 115)

    rgb = canvas.convert("RGB")
    mean_luma = ImageStat.Stat(rgb.convert("L")).mean[0]
    target_min, target_max = (49.0, 62.0) if scene_visual_type == "dim_bedroom" else (51.0, 74.0)
    if mean_luma > 0.0 and (mean_luma < target_min or mean_luma > target_max):
        target_luma = (54.0 if scene_visual_type == "dim_bedroom" else 62.0) if mean_luma < target_min else (60.0 if scene_visual_type == "dim_bedroom" else 70.0)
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
