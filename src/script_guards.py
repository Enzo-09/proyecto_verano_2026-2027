"""Guardias deterministas de separación de modos, perspectiva y tono narrativo.

Compartidas entre la Etapa 01 (QA determinista del guion) y la Etapa 02 (compuerta
previa a la síntesis TTS para impedir que filtraciones de estilo o cambios de
perspectiva prohibidos lleguen al pipeline de audio).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Literal

from src.i18n import is_spanish_language, normalize_language_code
from src.tts_text_normalizer import (
    detect_broken_possessives,
    detect_markdown_syntax,
    detect_suspicious_glued_tokens,
    normalize_typographic_quotes,
    split_sentences_safe,
    strip_dialogue_voice_tags,
    strip_script_dialogue_voice_tags,
)


class PerspectiveViolationError(RuntimeError):
    """Se lanza cuando un guion viola las reglas de perspectiva del modo de canal."""


class DeterministicQAGateError(RuntimeError):
    """Se lanza cuando el QA gate determinístico (pre-TTS o pre-render) bloquea un guion."""


class SceneContinuityOrRestartError(DeterministicQAGateError):
    """Error `SCENE_CONTINUITY_OR_RESTART_ERROR`: reinicio narrativo, duplicación entre escenas u outro en Escena 1."""

    def __init__(
        self,
        message: str,
        *,
        issues: Sequence[Any] = (),
        forbidden_repeated_facts: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.issues = list(issues)
        self.forbidden_repeated_facts = list(forbidden_repeated_facts)


_CHANNEL_MODE_ALIASES: dict[str, str] = {
    "uncharted_archive": "archive_documentary",
    "archive_documentary": "archive_documentary",
    "bedtime_stories": "sleep_history",
    "sleep_history": "sleep_history",
}

_QUOTED_SPAN_RE = re.compile(r'["“«][^"”»\n]{1,300}["”»]')

_SECOND_PERSON_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\byou\b",
        r"\byour\b",
        r"\byourself\b",
        r"\byou['’](?:re|ve|ll|d)\b",
        r"\bt[uú]\b",
        r"\bte\s+encuentras\b",
        r"\bimagina\s+que\b",
    )
)

_SLEEP_ARCHETYPE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:the\s+)?watchman\s+with\s+a\s+lantern\b",
        r"\blone\s+watchman\b",
        r"\bquiet\s+watchman\b",
        r"\byou\s+stand\b",
        r"\byou\s+ponder\b",
        r"\byou\s+step\s+into\b",
        r"\byou\s+walk\s+along\b",
        r"\bclose\s+your\s+eyes\b",
        r"\bdrift\s+off\s+to\s+sleep\b",
        r"\blet\s+your\s+mind\s+drift\b",
    )
)

_FICTIONAL_DIALOGUE_RE = re.compile(
    r'["“«]([^"”»\n]{4,220})["”»]\s*,?\s*'
    r'(?:he|she|they|[A-Z][a-z]+)\s+'
    r'(?:whispered|murmured|muttered|exclaimed|replied|asked|answered|shouted|cried|sighed|said)\b',
    re.IGNORECASE,
)

_SLEEP_ALERT_WORD_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\btrap\b",
        r"\btrapped\b",
        r"\bthick\s+with\s+anticipation\b",
        r"\bambush\b",
        r"\bpanic\b",
        r"\bterrified\b",
        r"\bmenacing\b",
        r"\bsinister\b",
        r"\bominous\b",
        r"\bheart\s+racing\b",
        r"\bpulse\s+quickened\b",
        r"\bsuddenly\b",
        r"\bdeadly\b",
        r"\blurking\b",
        r"\bdanger(?:ous)?\b",
        r"\bthreat(?:ening)?\b",
        r"\balarmed\b",
        r"\bfrantic(?:ally)?\b",
        r"\bscreamed\b",
        r"\bshouted\b",
    )
)

_SLEEP_UNSAFE_VOCABULARY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\beerily\b",
        r"\beerie\b",
        r"\bdecaying\b",
        r"\bdecayed\b",
        r"\bdecay\b",
        r"\boppressively\b",
        r"\boppressive\b",
        r"\bominously\b",
        r"\bominous\b",
        r"\bcreepily\b",
        r"\bcreepy\b",
        r"\bhauntingly\b",
        r"\bhaunting\b",
        r"\bhaunted\b",
        r"\bdreadful(?:ly)?\b",
        r"\bdread\b",
        r"\bunsettling(?:ly)?\b",
        r"\bforeboding\b",
        r"\bghastly\b",
        r"\bmacabre\b",
        r"\bsuffocating(?:ly)?\b",
        r"\bclaustrophobic\b",
        r"\brotting\b",
        r"\brotten\b",
        r"\bcorpse\b",
        r"\bnightmarish\b",
        r"\bnightmare\b",
        r"\bspooky\b",
        r"\bterrifying(?:ly)?\b",
        r"\bhorrifying(?:ly)?\b",
        r"\bbone-chilling\b",
        r"\bchilling(?:ly)?\b",
        r"\bsinister(?:ly)?\b",
        r"\bmenacing(?:ly)?\b",
        r"\bunearthly\b",
        r"\bmorbid(?:ly)?\b",
    )
)

_YOU_VERB_SENTENCE_START_RE = re.compile(
    r"^\s*(?:[\"“«'\(]\s*)?you(?:\s+[a-zà-ÿ]+|['’](?:re|ve|ll|d))\b",
    re.IGNORECASE,
)

_OVERUSED_YOU_PARAGRAPH_OPENER_RE = re.compile(
    r"^\s*(?:[\"“«'\(]\s*)?(you\s+(?:step|listen|feel|notice|pause|watch|hear|breathe|stand|walk|sit|look|turn|reach|settle|take|let|rest))\b",
    re.IGNORECASE,
)

_YOU_FEEL_WEIGHT_OF_RE = re.compile(r"\byou\s+feel\s+the\s+weight\s+of\b", re.IGNORECASE)

_OUTER_GARMENT_FAMILIES: dict[str, tuple[str, ...]] = {
    "cloak": ("cloak", "cape", "mantle"),
    "coat": ("wool coat", "heavy coat", "fur coat", "overcoat", "greatcoat", "coat"),
    "robe": ("robe", "dressing gown", "cassock"),
    "shawl": ("shawl", "wool wrap"),
    "jacket": ("jacket", "doublet", "jerkin"),
}

_GARMENT_CHANGE_TRANSITION_RE = re.compile(
    r"\b(?:remove|removes|removing|take\s+off|takes\s+off|hang\s+up|hangs\s+up|"
    r"slip\s+off|slips\s+off|set\s+aside|sets\s+aside|swap|swaps|exchange|exchanges|"
    r"change\s+into|changes\s+into|don|dons|pull\s+on|pulls\s+on|slip\s+into|slips\s+into|"
    r"drape\s+(?:a|the|your)\s+\w+\s+over|unfasten|unfastens)\b",
    re.IGNORECASE,
)

_EXCLAMATION_QUOTE_RE = re.compile(r'["“«][^"”»\n]{2,180}![^"”»\n]*["”»]')

_NARRATOR_SELF_NAME_RE = re.compile(
    r"\b(?:[Yy]our\s+name\s+is|[Yy]ou\s+are\s+called|[Yy]ou\s+are|[Mm]y\s+name\s+is|[Ii]\s+am)\s+"
    r"([A-ZÀ-Ý][a-zà-ÿ]{2,20})\b",
)

_STRUCTURAL_MARKER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    for pattern in (
        r"^\s*#{1,6}\s+\S",
        r"^\s*(?:chapter|scene|part|act|section|block|cap[ií]tulo|escena|parte)\s+(?:\d+|[IVXLCDM]+)\s*[:.\-–—]",
        r"^\s*\d{1,3}[.)]\s+\S",
        r"\[[^\]\n]{1,60}\]",
    )
)

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_EARLY_SPOILER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:was\s+)?(?:eventually|ultimately|finally)\s+(?:solved|explained|proven|confirmed)\s+(?:when|by|as|that|to\s+be)\b[^.!?]{0,120}",
        r"\b(?:investigators|researchers|experts|authorities|scientists)\s+(?:eventually|ultimately|finally)\s+(?:concluded|proved|determined|discovered)\s+that\b[^.!?]{0,120}",
        r"\bthe\s+(?:mystery|case|disappearance)\s+was\s+(?:finally\s+|eventually\s+|later\s+)?solved\b[^.!?]{0,120}",
        r"\bin\s+the\s+end\s*,?\s*(?:it\s+turned\s+out|the\s+cause\s+was|they\s+discovered)\b[^.!?]{0,120}",
        r"\bthe\s+(?:real|true)\s+cause\s+(?:turned\s+out\s+to\s+be|was\s+later\s+found\s+to\s+be)\b[^.!?]{0,120}",
        r"\b(?:la\s+investigaci[oó]n|los\s+investigadores|los\s+expertos)\s+(?:concluy[oó]|concluyeron|demostr[oó]|demostraron)\s+finalmente\s+que\b[^.!?]{0,120}",
        r"\bel\s+misterio\s+(?:se\s+resolvi[oó]|fue\s+resuelto)\s+(?:finalmente|a[nñ]os\s+despu[eé]s)\b[^.!?]{0,120}",
        r"\bfinalmente\s+se\s+(?:descubri[oó]|confirm[oó]|demostr[oó])\s+que\s+(?:la\s+causa|todo\s+se\s+debi[oó])\b[^.!?]{0,120}",
    )
)

_DEFINITIVE_CAUSE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:conclusively|definitively)\s+(?:proved|proven|confirmed|established)\s+that\b[^.!?]{0,120}",
        r"\bproved\s+beyond\s+(?:a\s+|any\s+)?doubt\s+that\b[^.!?]{0,120}",
        r"\bthe\s+(?:exact|true|real|definitive)\s+cause\s+was\b[^.!?]{0,120}",
        r"\b(?:was|were)\s+(?:(?:definitively|conclusively)\s+)?caused\s+by\b[^.!?]{0,120}",
        r"\bconfirmed\s+that\s+the\s+(?:cause|reason|culprit)\s+was\b[^.!?]{0,120}",
        r"\b(?:demostr[oó]|confirm[oó])\s+(?:de\s+forma\s+definitiva|sin\s+lugar\s+a\s+dudas)\s+que\b[^.!?]{0,120}",
        r"\bla\s+causa\s+(?:exacta|definitiva|real)\s+fue\b[^.!?]{0,120}",
        r"\bfue\s+causad[oa]\s+(?:definitivamente\s+)?por\b[^.!?]{0,120}",
    )
)

_HEDGE_CONTEXT_RE = re.compile(
    r"\b(?:may|might|could|possibly|allegedly|reportedly|whether|if|suggest(?:ed|s|ing)?|"
    r"believ(?:e|ed|es)|argu(?:e|ed|es)|theoriz(?:e|ed|es)|claim(?:ed|s)?|suspect(?:ed|s)?|"
    r"hypothesi[sz](?:e|ed|es)|podr[ií]a|sugier(?:e|en)|sugi?ri[oó]|creen|hip[oó]tesis|supuestamente|si)\b",
    re.IGNORECASE,
)

_OPEN_DEBATE_CAUSE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:still|remains?)\s+(?:being\s+)?debated\b[^.!?]{0,120}",
        r"\b(?:experts|historians|researchers|investigators|scholars)\s+still\s+debate\b[^.!?]{0,120}",
        r"\b(?:the\s+cause|what\s+(?:really\s+)?happened|what\s+caused\s+(?:it|the\s+\w+))\s+(?:remains?|is\s+still)\s+(?:unknown|unexplained|a\s+mystery|debated)\b[^.!?]{0,120}",
        r"\bnobody\s+(?:truly\s+|really\s+)?knows\s+what\s+caused\b[^.!?]{0,120}",
        r"\btodav[ií]a\s+se\s+debate\b[^.!?]{0,120}",
        r"\bsigue\s+debati[eé]ndose\b[^.!?]{0,120}",
        r"\bla\s+causa\s+(?:sigue\s+siendo\s+desconocida|permanece\s+sin\s+explicaci[oó]n)\b[^.!?]{0,120}",
        r"\bnadie\s+sabe\s+qu[eé]\s+(?:lo\s+)?caus[oó]\b[^.!?]{0,120}",
    )
)

_SLEEP_OBJECT_NOUNS = (
    "coat", "coats", "cloak", "cloaks", "mantle", "scarf", "boots",
    "cushion", "cushions", "glove", "gloves", "glass", "wheel", "wheels",
    "carriage", "roof", "bridge", "inn",
    "kettle", "teapot", "mug", "mugs", "cup", "cups", "teacup", "teacups",
    "hearth", "fireplace", "embers", "fire", "flame", "flames",
    "window", "windows", "windowpane", "windowpanes", "shutter", "shutters",
    "chair", "armchair", "bench", "blanket", "quilt", "pillow",
    "candle", "candles", "lantern", "lanterns", "lamp", "lamps",
    "table", "desk", "door", "latch", "peg", "shelf", "shelves",
    "rug", "book", "books", "bowl", "spoon", "stove", "curtain", "curtains",
    "abrigo", "capa", "bufanda", "botas", "cojín", "cojines", "guante", "guantes",
    "vidrio", "rueda", "ruedas", "carruaje", "techo", "puente", "posada",
    "tetera", "taza", "chimenea",
    "brasas", "fuego", "ventana", "ventanal", "silla", "sillón", "manta",
    "almohada", "vela", "lámpara", "mesa", "puerta", "estante", "alfombra",
    "libro", "cuenco", "cuchara", "estufa", "cortina",
)

_SLEEP_CLOSED_SKY_WEATHER_RE = re.compile(
    r"\b(?:rain|steady_rain|mist|light_mist|fog|overcast|storm|cloud|lluvia|niebla|bruma|nublado)\b",
    re.IGNORECASE,
)

_SLEEP_CLEAR_SKY_MENTION_RE = re.compile(
    r"\b(?:"
    r"starlight|starlit|star-filled\s+sky|starry\s+sky|constellations?|"
    r"stars\s+(?:above|overhead|twinkl\w*|shining|glitter\w*|sparkl\w*)|"
    r"clear\s+moon|full\s+moon|crescent\s+moon|bright\s+moon|moonlit\s+sky|"
    r"cielo\s+estrellado|estrellas\s+(?:arriba|brillando|en\s+el\s+cielo)|"
    r"luna\s+(?:llena|despejada|brillante)"
    r")\b",
    re.IGNORECASE,
)

_SKY_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|without|hidden|obscured|concealed|veiled|behind\s+clouds|sin|oculta|ocultas)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

_SLEEP_PROCEDURAL_TRANSITION_RE = re.compile(
    r"(?:^|(?<=[.!?…]\s)|(?<=\n))\s*(Next|Then|After\s+that|Finally|Luego|Despu[eé]s|A\s+continuaci[oó]n)\s*,",
    re.IGNORECASE,
)

_SLEEP_SENSORY_ADJECTIVES = frozenset(
    {
        "soothing",
        "familiar",
        "comforting",
        "cool",
        "soft",
        "damp",
        "gentle",
        "calmante",
        "reconfortante",
        "suave",
        "húmedo",
        "húmeda",
        "fresco",
        "fresca",
        "apacible",
    }
)

_SLEEP_PAST_TENSE_SHIFT_RE = re.compile(
    r"\byou\s+(?:stepped|noticed|walked|saw|heard|felt|sat|stood|reached|opened|closed|"
    r"looked|turned|paused|entered|breathed|watched|listened|touched|held|placed|moved|"
    r"rested|leaned|settled|lifted|glanced|sipped|drank|pulled|pushed|crossed|arrived)\b",
    re.IGNORECASE,
)

_SLEEP_WINTER_OR_SNOW_RE = re.compile(
    r"\b(?:snow|snowy|snowfall|blizzard|winter|frost|freezing|nieve|nevada|invierno|helada)\b",
    re.IGNORECASE,
)

_SLEEP_DIURNAL_BIRDSONG_RE = re.compile(
    r"\b(?:"
    r"chirping\s+birds?|birds?\s+(?:chirping|singing|twittering|warbling)|"
    r"birdsong|songbirds?|morning\s+birds?|robins?\s+singing|sparrows?\s+chirping|"
    r"cantos?\s+de\s+p[aá]jaros(?:\s+diurnos)?|p[aá]jaros\s+cantando"
    r")\b",
    re.IGNORECASE,
)

_SLEEP_DAYTIME_CONTRADICTION_RE = re.compile(
    r"\b(?:"
    r"sunrise|sun\s+rises?|rising\s+sun|morning\s+sun(?:light)?|"
    r"bright\s+blue\s+sky|clear\s+blue\s+sky|sunlit\s+morning|sunny\s+morning|"
    r"broad\s+daylight|midday\s+sun|afternoon\s+sun|noon\s+sun|"
    r"long\s+peaceful\s+day\s+ahead|peaceful\s+day\s+ahead|bright\s+day\s+ahead|"
    r"dawn\s+breaks?|breaking\s+dawn|first\s+rays\s+of\s+morning|"
    r"golden\s+morning\s+light|warm\s+morning\s+light|"
    r"amanecer\s+soleado|sol\s+naciente|cielo\s+azul\s+brillante|pleno\s+d[ií]a|luz\s+del\s+mediod[ií]a"
    r")\b",
    re.IGNORECASE,
)

_DAYTIME_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:before|long\s+before|hours\s+before|far\s+from|without|no|never|until|antes\s+del|sin)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

_YOU_SENTENCE_START_RE = re.compile(r"^\s*(?:[\"“«'\(]\s*)?you(?:\b|['’])", re.IGNORECASE)

_GLOVES_WEAR_RE = re.compile(
    r"\b(?:leather|wool|cloth|thick|lined|warm)?\s*gloves?\b",
    re.IGNORECASE,
)
_GLOVES_REMOVE_RE = re.compile(
    r"\b(?:remove|removes|removing|slip\s+off|slips\s+off|pull\s+off|pulls\s+off|"
    r"take\s+off|takes\s+off|set\s+aside|sets\s+aside|without\s+gloves|bare\s+hands?|unclothed\s+hands?)\b",
    re.IGNORECASE,
)
_HANDS_IN_WATER_RE = re.compile(
    r"\b(?:dip|dips|dipping|submerge|submerges|submerging|plunge|plunges|plunging|"
    r"soak|soaks|soaking|rinse|rinses|rinsing|wash|washes|washing|sink|sinks|sinking|"
    r"immerse|immerses|immersing|cup|cups|cupping|put|puts|putting)\s+(?:your\s+)?(?:hands?|fingers?|palms?)\s+"
    r"(?:in|into|beneath|under)\s+(?:the\s+)?(?:[a-z]+\s+){0,2}(?:water|basin|fountain|stream|river|pool|bowl)\b",
    re.IGNORECASE,
)
_RAIN_ON_FACE_INDOORS_RE = re.compile(
    r"\b(?:inside\s+the\s+(?:carriage|cabin|room|library|inn|study|hall|house)|beneath\s+the\s+roof)\b"
    r"[^.!?]{0,160}\b(?:rain(?:drops?)?\s+(?:falls?|lands?|strikes?|hits?|taps?)\s+(?:on|against)\s+your\s+(?:face|cheeks?|forehead|shoulders?))\b",
    re.IGNORECASE,
)
_BOOTS_IN_BED_RE = re.compile(
    r"\b(?:wet|muddy|heavy|leather)\s+boots\b[^.!?]{0,120}\b(?:climb\s+into\s+bed|under\s+the\s+blankets?|beneath\s+the\s+quilt)\b",
    re.IGNORECASE,
)
_PIER_OVER_EARTH_RE = re.compile(
    r"(?:\b(?:wooden\s+)?(?:pier|dock|jetty|wharf|boardwalk)\b[^.!?]{0,140}\b(?:damp\s+earth|wet\s+soil|muddy\s+ground|soft\s+soil|forest\s+floor|tierra\s+h[uú]meda|suelo\s+de\s+tierra)\b"
    r"|\b(?:damp\s+earth|wet\s+soil|muddy\s+ground|soft\s+soil|forest\s+floor|tierra\s+h[uú]meda|suelo\s+de\s+tierra)\b[^.!?]{0,140}\b(?:beneath|under|below|debajo\s+de)\s+(?:the\s+|el\s+)?(?:wooden\s+)?(?:pier|dock|jetty|wharf|boardwalk|muelle)\b)",
    re.IGNORECASE,
)

_SCENE_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "outdoor_forest": ("forest", "woods", "woodland", "pine trees", "oak trees", "forest trail", "mossy path", "canopy", "undergrowth"),
    "indoor_wooden_cabin": ("wooden cabin", "forest cabin", "log cabin", "timber cabin", "wooden cottage", "timber walls", "cabin hearth", "cabin"),
    "indoor_stone_corridor": ("stone corridor", "stone corridors", "torchlit corridor", "torchlit corridors", "stone hallway", "stone passage", "vaulted corridor", "stone hall", "castle corridor", "torchlit hall"),
    "indoor_library": ("library", "dark library", "bookshelves", "bookcases", "reading room", "scrolls", "manuscripts", "volumes", "parchment shelves", "old books", "dusty books", "leather-bound books", "shelves of books"),
    "outdoor_harbor": ("harbor", "harbour", "dock", "pier", "wooden pier", "wharf", "jetty", "boardwalk", "quayside", "lighthouse", "moored boats", "seawall", "seaside", "ocean waves", "sea breeze", "salt air"),
    "indoor_study_hearth": ("study", "fireplace", "hearth", "armchair", "bookshelf", "writing desk", "candlelit room"),
    "outdoor_street": ("cobblestone", "alleyway", "lane", "piazza", "courtyard", "archway", "bridge", "street"),
}

_PHYSICAL_TRANSITION_WORDS_RE = re.compile(
    r"\b(?:walk|walks|walking|step|steps|stepping|enter|enters|entering|open|opens|opening|"
    r"door|doorway|threshold|archway|gate|path|trail|corridor|hallway|stair|stairs|stairway|"
    r"cross|crosses|crossing|follow|follows|following|push|pushes|latch|approach|approaches|"
    r"reach|reaches|arrive|arrives|leave|leaves|leaving|move|moves|moving|pass|passes|passing|"
    r"head|heads|turn|turns|inside|indoors|outdoors)\b",
    re.IGNORECASE,
)

_SLEEP_POSTURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "seated": (
        "seated",
        "sitting",
        "sit in",
        "sit on",
        "armchair",
        "wooden chair",
        "rocking chair",
        "stool",
        "bench",
    ),
    "lying": (
        "lying",
        "reclining",
        "in bed",
        "on the bed",
        "onto the bed",
        "beneath the blanket",
        "under the blanket",
        "beneath the quilt",
        "under the quilt",
        "against the pillow",
        "on the mattress",
        "tucked in",
        "stretched out",
    ),
    "standing_walking": (
        "standing",
        "stand beside",
        "stand near",
        "walking",
        "strolling",
        "pacing",
    ),
}

_SLEEP_SUBROOM_ZONES: dict[str, tuple[str, ...]] = {
    "hearth_zone": ("fireplace", "hearth", "hearthside", "chimney", "armchair", "mantel"),
    "bed_zone": ("bed", "bedroom", "bedside", "mattress", "quilt", "cot", "bunk", "pillow", "bedstead"),
    "porch_exterior": ("porch", "veranda", "garden", "courtyard", "path", "trail", "forest", "woods", "pier", "dock"),
}

_SLEEP_POSTURE_TRANSITION_RE = re.compile(
    r"\b(?:you\s+rise|rising\s+(?:slowly\s+)?from|stand\s+up|stands\s+up|push(?:es)?\s+yourself\s+up|lift(?:s)?\s+yourself|"
    r"step|steps|stepping|walk|walks|walking|cross|crosses|crossing|move|moves|moving|"
    r"leave|leaves|leaving|turn(?:s)?\s+away|head|heads|make(?:s)?\s+your\s+way|"
    r"climb(?:s)?\s+into|lie(?:s)?\s+down|lay(?:s)?\s+down|settle(?:s)?\s+(?:onto|into|back|down)|"
    r"sink(?:s)?\s+(?:onto|into)|pull(?:s)?\s+back\s+the\s+(?:blanket|quilt|covers?)|"
    r"sit(?:s)?\s+down|lower(?:s)?\s+yourself|draw(?:s)?\s+the\s+(?:blanket|quilt))\b",
    re.IGNORECASE,
)

_SLEEP_LIGHT_SOURCE_FAMILIES: dict[str, tuple[str, ...]] = {
    "candle": ("candle", "candlelight", "tallow candle", "beeswax candle"),
    "oil_lamp": ("oil lamp", "kerosene lamp", "brass lamp", "bedside lamp"),
    "lantern": ("lantern", "iron lantern", "storm lantern"),
    "hearth": ("hearth", "fireplace", "embers", "firelight", "hearth fire"),
    "torch": ("torch", "torches", "torchlit"),
    "moonlight": ("moonlight", "crescent moon", "pale moon"),
}

_SLEEP_LIGHT_TRANSITION_RE = re.compile(
    r"\b(?:blow(?:s)?\s+out|snuff(?:s)?\s+out|extinguish(?:es)?|pick(?:s)?\s+up|"
    r"carry|carries|carrying|light(?:s)?|kindle(?:s)?|strike(?:s)?\s+a\s+match|"
    r"turn(?:s)?\s+down|trim(?:s)?\s+the\s+wick|set(?:s)?\s+(?:the\s+|your\s+)?(?:candle|lamp|lantern)\s+down|"
    r"leave(?:s)?\s+the\s+(?:candle|hearth|fire|lamp)|bring(?:s)?\s+(?:the\s+|your\s+)?(?:candle|lamp|lantern))\b",
    re.IGNORECASE,
)

_SLEEP_SENSORY_MOTIF_TEMPLATES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dimly lit by a single ...",
        re.compile(
            r"\bdimly\s+lit\s+by\s+(?:a\s+single|one|a\s+lone)\s+[a-z]+(?:\s+[a-z]+)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "crickets chirp",
        re.compile(r"\bcrickets?\s+(?:chirp(?:s|ing)?|sing(?:s|ing)?|call(?:s|ing)?)\b", re.IGNORECASE),
    ),
    (
        "cool night air",
        re.compile(
            r"\b(?:(?:the\s+)?(?:night\s+|evening\s+)?air\s+is\s+cool|cool\s+(?:night|evening|forest|autumn|winter|mountain)\s+air)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "soft flickering glow",
        re.compile(
            r"\b(?:soft|warm|gentle|faint)\s+(?:flicker(?:ing)?\s+)?glow\s+of\s+(?:the\s+|a\s+)?[a-z]+(?:\s+[a-z]+)?\b",
            re.IGNORECASE,
        ),
    ),
)

_SLEEP_SENSORY_EXTRACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:scent|smell|aroma)\s+of\s+(?:the\s+)?([a-z]+(?:\s+[a-z]+){0,2})\b", re.IGNORECASE),
    re.compile(r"\b(?:sound|hum|murmur|rustle|whisper|crackle)\s+of\s+(?:the\s+)?([a-z]+(?:\s+[a-z]+){0,2})\b", re.IGNORECASE),
)

_CLAUSE_GERUND_TAIL_RE = re.compile(
    r",\s+(?:casting|filling|creating|sending|leaving|bringing|wrapping|bathing|washing|painting|"
    r"weaving|carrying|drifting|spilling|softening|settling|illuminating|echoing|lulling|guiding|"
    r"inviting|allowing|making|giving|turning|glowing|flickering|shimmering|swaying|rustling|"
    r"[a-z]{4,}ing)\b[^.!?]{3,}[.!?]?$",
    re.IGNORECASE,
)

_GENERIC_DOC_OPENING_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bin\s+the\s+heart\s+of\b",
        r"\bbeneath\s+the\s+bustling\s+streets\b",
        r"\bunder\s+the\s+bustling\s+streets\b",
        r"\bhidden\s+beneath\s+the\s+bustling\b",
        r"\bnestled\s+in\s+the\b",
        r"\bdeep\s+in\s+the\s+heart\s+of\b",
        r"\ben\s+el\s+coraz[oó]n\s+de\b",
        r"\bbajo\s+las\s+bulliciosas\s+calles\b",
        r"\bexperienced\s+a\s+significant\s+period\s+of\s+rule\b",
        r",\s*centered\s+in\s+[A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+)?,\s*(?:was|experienced|emerged|flourished|ruled)\b",
        r"\b(?:was|is)\s+(?:a|an)\s+(?:major|significant|prominent|ancient|powerful)\s+(?:empire|civilization|kingdom|dynasty)\s+(?:that|which|centered|located)\b",
    )
)

META_LEAK_RE = re.compile(
    r"\b("
    r"the\s+narrator\s+is(?:\s+[a-zà-ÿ]+)?|"
    r"el\s+narrador\s+est[aá](?:\s+[a-zà-ÿ]+)?|"
    r"la\s+narradora\s+est[aá](?:\s+[a-zà-ÿ]+)?|"
    r"the\s+time\s+is|"
    r"la\s+hora\s+es|"
    r"the\s+weather\s+is|"
    r"el\s+clima\s+es|"
    r"scene\s+\d+|"
    r"escena\s+\d+|"
    r"camera\s+(?:pans|zooms|tilts|cuts|fades|tracks)|"
    r"la\s+c[aá]mara(?:\s+(?:se\s+acerca|se\s+aleja|hace|recorre|enfoca|muestra|gira|baja|sube|corta|panea))?|"
    r"stage\s+direction|"
    r"acotaci[oó]n|"
    r"voiceover\s+begins|"
    r"voz\s+en\s+off"
    r")\b",
    re.IGNORECASE,
)

_SCRIPT_META_COMMENTARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    META_LEAK_RE,
    *(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            # Construcciones meta-narrativas reales con `this scene` (evita falsos positivos
            # literarios como "across this scene", "surveyed this scene", "amidst this scene", "before this scene")
            r"\bin\s+this\s+scene\b",
            r"\b(?:at\s+the\s+(?:start|beginning|end)\s+of|as\s+(?:seen|shown|noted)\s+in)\s+this\s+scene\b",
            r"\bthis\s+scene\b(?=\s+(?:shows|depicts|introduces|begins|starts|opens|ends|closes|concludes|focuses|sets|establishes|presents|explores|examines|narrates|describes|highlights|illustrates|serves|shifts|transitions|moves|takes\s+place|is\s+(?:about|where|meant|designed|intended)|will\s+(?:show|depict|introduce|focus|explore|examine|set|establish))\b)",
            r"[\[(][^\]\)\n]{0,40}\bthis\s+scene\b[^\]\)\n]{0,40}[\])]",
            r"\b(?:camera|narrator|script|voiceover)\b[^.\n]{0,30}\bthis\s+scene\b",
            r"\bthis\s+scene\b[^.\n]{0,30}\b(?:camera|narrator|script|voiceover)\b",
            r"\bthis\s+chapter\b",
            r"\bin\s+this\s+chapter\b",
            r"\bsetting\s+the\s+stage\b",
            r"\bsets\s+the\s+stage\s+for\b",
            r"\bin\s+this\s+section\b",
            r"\bthis\s+section\b",
            r"\bintroduces\s+the\b",
            # Construcciones meta-narrativas reales con `esta escena` (evita falsos positivos
            # en prosa narrativa como "nunca olvidaré esta escena")
            r"\ben\s+esta\s+escena\b(?=\s*,?\s*(?:veremos|vamos\s+a|te\s+contar[eé]|les\s+contar[eé]|contaremos|exploraremos|analizaremos|descubriremos|conoceremos|revisaremos|examinaremos|hablaremos|revelaremos|repasaremos|vemos|analizamos|exploramos|se\s+presenta|se\s+muestra|se\s+narra|se\s+introduce|se\s+establece)\b)",
            r"\b(?:al\s+(?:final|inicio|comienzo)\s+de|como\s+(?:vimos|veremos)\s+en)\s+esta\s+escena\b",
            r"\besta\s+escena\b(?=\s+(?:introduce|presenta|establece|prepara|sirve\s+para|resume|explora|analiza|narra|describe|da\s+inicio)\b)",
            r"[\[(][^\]\)\n]{0,40}\besta\s+escena\b[^\]\)\n]{0,40}[\])]",
            # Construcciones meta-narrativas reales con `este capítulo` (evita expresiones
            # idiomáticas/metafóricas como "cerrar este capítulo", "este capítulo de mi vida",
            # "este capítulo de nuestra historia", "este capítulo oscuro")
            r"\ben\s+este\s+cap[ií]tulo\b(?=\s*,?\s*(?:veremos|vamos\s+a|te\s+contar[eé]|les\s+contar[eé]|contaremos|exploraremos|analizaremos|descubriremos|conoceremos|revisaremos|examinaremos|hablaremos|nos\s+adentraremos|revelaremos|repasaremos|vemos|analizamos|exploramos|se\s+presenta|se\s+muestra|se\s+narra|se\s+introduce|se\s+establece)\b)",
            r"\b(?:al\s+(?:final|inicio|comienzo)\s+de|como\s+(?:vimos|veremos)\s+en)\s+este\s+cap[ií]tulo\b",
            r"\beste\s+cap[ií]tulo\b(?=\s+(?:introduce|presenta|establece|prepara|sirve\s+para|resume|explora|analiza|narra|describe|marca\s+el\s+inicio\s+del\s+relato)\b)",
            r"[\[(][^\]\)\n]{0,40}\beste\s+cap[ií]tulo\b[^\]\)\n]{0,40}[\])]",
            r"\ben\s+esta\s+secci[oó]n\b",
            r"\bpreparando\s+el\s+terreno\b",
            r"\bintroduce\s+el\s+contexto\b",
        )
    ),
)

_SLEEP_CLICHE_AI_FULL_NAME_RE = re.compile(r"\b(?:Elena\s+Vasquez|Marcus\s+Vance)\b", re.IGNORECASE)
_SLEEP_CLICHE_AI_SINGLE_NAME_RE = re.compile(r"\b(?:Aria|Kael|Elias|Vance)\b")

BANNED_CLICHES_EN: tuple[str, ...] = (
    "riddle wrapped in a mystery",
    "remains a riddle",
    "continues to intrigue",
    "enigma puzzled historians",
    "the silence is comforting",
    "the silence was comforting",
    "balm to the soul",
    "balm for the soul",
    "a testament to nature's majesty",
    "a testament to nature's grandeur",
    "comforting cocoon",
    "symphony of sensory delights",
    "haunting reminder",
    "fraught with danger",
    "lullaby for the mind",
    "weaving a tapestry",
    "in what we now call",
    "compelling evidence",
)

BANNED_CLICHES_ES: tuple[str, ...] = (
    # Clichés y calcos robóticos del inglés en español
    "en el corazón de",
    "en lo que ahora llamamos",
    "en lo que hoy llamamos",
    "evidencia convincente",
    "pruebas convincentes",
    "tejiendo un tapiz",
    "teje un tapiz",
    "en última instancia",
    "en el sentido tradicional",
    "una elección sartorial poco común",
    "haciendo su camino",
    "tomas un paso",
    "un escalofriante recordatorio",
    "un testimonio silencioso",
    "sumergirse en el tapiz de",
    "el velo del misterio",
    "bálsamo para el alma",
    "abrazo acogedor",
    "un enigma envuelto en un misterio",
    "el silencio era ensordecedor",
    "un silencio ensordecedor",
    "escalofrío recorrió su espalda",
    "sigue siendo un misterio hasta hoy",
    "envuelto en misterio",
    "aquel fatídico día",
    "solo el tiempo lo dirá",
    "como ojos vacíos",
    "espectros silenciosos",
    "silencio casi palpable",
    "cala los huesos",
)

BANNED_CLICHES_BY_LANG: dict[str, tuple[str, ...]] = {
    "en": BANNED_CLICHES_EN,
    "es": BANNED_CLICHES_ES,
}

DEFAULT_BANNED_CLICHES: tuple[str, ...] = BANNED_CLICHES_EN + BANNED_CLICHES_ES

BANNED_OPENINGS_EN: tuple[str, ...] = (
    r"^\s*The\s+year\s+was\s+\d{3,4}\b",
    r"^\s*It\s+was\s+(?:the\s+year\s+)?\d{3,4}\b",
    r"^\s*Back\s+in\s+(?:the\s+year\s+)?\d{3,4}\b",
    r"^\s*In\s+what\s+(?:we\s+now\s+call|is\s+now)\b",
    r"^\s*Throughout\s+history\b",
    r"^\s*Since\s+the\s+dawn\s+of\s+time\b",
    r"^\s*Picture\s+this\b",
    r"^\s*Imagine\s+if\s+you\s+will\b",
)

BANNED_OPENINGS_ES: tuple[str, ...] = (
    r"^\s*El\s+a[ñn]o\s+era\s+\d{3,4}\b",
    r"^\s*Corr[ií]a\s+el\s+a[ñn]o\s+\d{3,4}\b",
    r"^\s*En\s+el\s+a[ñn]o\s+\d{3,4}\b",
    r"^\s*En\s+lo\s+que\s+(?:ahora|hoy)\s+(?:llamamos|conocemos\s+como)\b",
    r"^\s*A\s+lo\s+largo\s+de\s+la\s+historia\b",
    r"^\s*Desde\s+el\s+(?:inicio|comienzo|alba)\s+de\s+los\s+tiempos\b",
    r"^\s*Imagina\s+por\s+un\s+momento\b",
    r"^\s*[EÉ]rase\s+una\s+vez\b",
    r"^\s*Todo\s+comenz[oó]\s+en\s+\d{3,4}\b",
)

BANNED_OPENINGS_BY_LANG: dict[str, tuple[re.Pattern[str], ...]] = {
    "en": tuple(re.compile(p, re.IGNORECASE) for p in BANNED_OPENINGS_EN),
    "es": tuple(re.compile(p, re.IGNORECASE) for p in BANNED_OPENINGS_ES),
}

DEFAULT_BANNED_LLM_NAMES: tuple[str, ...] = (
    "Elena Vasquez",
    "Elena Vásquez",
    "Marcus Vance",
    "Mateo Vance",
    "Dr. Vance",
    "Doctor Vance",
    "Vance",
    "Aria",
    "Kael",
    "Elias",
    "Elías",
)

_CASE_SENSITIVE_SINGLE_BANNED_NAMES: frozenset[str] = frozenset({"aria", "kael", "elias", "elías"})

STARTER_MONOTONY_STOPWORDS_EN: frozenset[str] = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "it", "he", "she", "they", "you", "there", "in", "on", "at",
    }
)

STARTER_MONOTONY_STOPWORDS_ES: frozenset[str] = frozenset(
    {
        "el", "la", "los", "las", "en", "un", "una", "unos", "unas",
        "de", "del", "al", "a", "con", "por", "para", "sobre", "tras",
        "entre", "desde", "hasta", "sin", "bajo", "ante", "este", "esta",
        "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella",
        "yo", "mi", "mis", "me", "te", "se", "le", "les", "nos",
        "su", "sus", "tu", "tus", "nuestro", "nuestra", "nuestros", "nuestras",
    }
)

STARTER_MONOTONY_STOPWORDS_BY_LANG: dict[str, frozenset[str]] = {
    "en": STARTER_MONOTONY_STOPWORDS_EN,
    "es": STARTER_MONOTONY_STOPWORDS_ES,
}

_SAME_STARTER_ARTICLE_OR_STRUCT_TOKENS: frozenset[str] = (
    STARTER_MONOTONY_STOPWORDS_EN | STARTER_MONOTONY_STOPWORDS_ES
)
_THE_NOUN_SENTENCE_START_RE = re.compile(r"^\s*(?:[\"“«'\(]\s*)?The\s+[A-Za-zÀ-ÿ]", re.IGNORECASE)
_DOC_PROP_DUMP_IMPOSSIBLE_VERB_RE = re.compile(
    r"\bbuilt\s+(?:wooden\s+planks|iron\s+tools|metal\s+tools|european\s+clothing)\b",
    re.IGNORECASE,
)
_DOC_PROP_MATERIAL_ITEM_RE = re.compile(
    r"\b(?:wooden\s+planks?|iron\s+tools?|metal\s+tools?|european\s+clothing|clothing|garments?|"
    r"linen\s+(?:shirts?|cloth|tunics?)|wool\s+(?:coats?|cloaks?|cloth)|leather\s+(?:boots?|belts?|gloves?)|"
    r"iron\s+implements?|pottery|utensils)\b",
    re.IGNORECASE,
)

_SLEEP_OBJECT_PHRASE_RE = re.compile(
    r"\b([a-zà-ÿ]{3,18})\s+(" + "|".join(_SLEEP_OBJECT_NOUNS) + r")\b",
    re.IGNORECASE,
)

_GUARD_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "onto", "over", "under",
        "your", "our", "his", "her", "their", "its", "some", "each", "near", "beside", "across",
        "through", "against", "around", "about", "after", "before", "while", "where", "when",
        "there", "here", "just", "only", "still", "very", "more", "most", "then", "than",
        "los", "las", "una", "unos", "unas", "del", "por", "para", "con", "sin", "sobre",
        "entre", "desde", "hasta", "que", "como", "cuando", "donde", "esta", "este", "esto",
        "sus", "tus", "mis", "otro", "otra", "cada", "cerca", "junto", "bajo", "tras",
    }
)

_OPENING_DATE_RESET_RE = re.compile(
    r"^\s*(?:in|on|during|back\s+in|en|el|durante)\s+"
    r"(?:(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+|\d{1,2}\s+(?:de\s+)?"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"(?:\s+de)?\s+)?"
    r"(\d{3,4}(?:\s*(?:bc|bce|ad|a\.?\s*c\.?|d\.?\s*c\.?))?)\b",
    re.IGNORECASE,
)

_YEAR_OR_DATE_RE = re.compile(
    r"\b(?:"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{3,4}|"
    r"\d{1,2}\s+(?:de\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"(?:\s+de)?\s+\d{3,4}|"
    r"(?:1[0-9]{3}|20[0-2][0-9])"
    r")\b",
    re.IGNORECASE,
)


def normalize_channel_mode(mode: str | None) -> str:
    """Normaliza alias de modo (`uncharted_archive`, `bedtime_stories`) al modo canónico."""
    if not mode:
        return "archive_documentary"
    key = mode.strip().lower()
    return _CHANNEL_MODE_ALIASES.get(key, key)


def _strip_quoted_spans(text: str, verified_quotes: Sequence[str] | None = None) -> str:
    if verified_quotes is None:
        return _QUOTED_SPAN_RE.sub(" ", text)
    verified_norm = [
        re.sub(r"\W+", " ", q).strip().lower()
        for q in verified_quotes
        if q and q.strip()
    ]
    if not verified_norm:
        return text

    def _replace_if_verified(match: re.Match[str]) -> str:
        inner = re.sub(r"\W+", " ", match.group(0)).strip().lower()
        if inner and any(inner in v or v in inner for v in verified_norm):
            return " "
        return match.group(0)

    return _QUOTED_SPAN_RE.sub(_replace_if_verified, text)


def detect_second_person_perspective(
    text: str,
    *,
    verified_quotes: Sequence[str] | None = None,
) -> list[str]:
    """Detecta pronombres o giros en 2.ª persona fuera de citas textuales verificadas."""
    unquoted = _strip_quoted_spans(text, verified_quotes=verified_quotes)
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _SECOND_PERSON_PATTERNS:
        for match in pattern.finditer(unquoted):
            token = match.group(0).strip()
            key = token.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(token)
    return matches


def detect_sleep_archetype_leakage(text: str) -> list[str]:
    """Detecta arquetipos o fórmulas típicas de Sleep History filtradas en modo documental."""
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _SLEEP_ARCHETYPE_PATTERNS:
        for match in pattern.finditer(text):
            phrase = match.group(0).strip()
            key = phrase.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(phrase)
    return matches


def detect_invented_dialogue(
    text: str,
    verified_quotes: Sequence[str] = (),
) -> list[str]:
    """Detecta diálogos ficcionalizados con verbos de habla que no coinciden con citas verificadas."""
    verified_norm = [
        re.sub(r"\W+", " ", q).strip().lower()
        for q in verified_quotes
        if q and q.strip()
    ]
    matches: list[str] = []
    seen: set[str] = set()
    for match in _FICTIONAL_DIALOGUE_RE.finditer(text):
        quote_body = re.sub(r"\W+", " ", match.group(1)).strip().lower()
        if any(quote_body and (quote_body in v or v in quote_body) for v in verified_norm):
            continue
        full = match.group(0).strip()
        key = full.lower()
        if key not in seen:
            seen.add(key)
            matches.append(full[:160])
    return matches


def detect_sleep_alert_words(text: str) -> list[str]:
    """Detecta palabras de alerta o suspenso prohibidas en modo `sleep_history`."""
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _SLEEP_ALERT_WORD_PATTERNS:
        for match in pattern.finditer(text):
            phrase = match.group(0).strip()
            key = phrase.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(phrase)
    return matches


def detect_sleep_unsafe_vocabulary(text: str) -> list[str]:
    """Detecta vocabulario inquietante/siniestro prohibido en historias para dormir, incluso negado (ej. 'not oppressive')."""
    if not text:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _SLEEP_UNSAFE_VOCABULARY_PATTERNS:
        for match in pattern.finditer(text):
            phrase = match.group(0).strip()
            key = phrase.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(phrase)
    return matches


def detect_sleep_you_opener_monotony(
    text: str,
    *,
    max_you_ratio: float = 0.40,
    min_sentences: int = 4,
) -> list[str]:
    """Detecta monotonía de aperturas 'You [verb]...' (>40% de oraciones o párrafos consecutivos repetitivos)."""
    if not text or not text.strip():
        return []
    violations: list[str] = []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text.strip()) if p.strip()]
    all_sentences: list[str] = []
    for para in paragraphs:
        all_sentences.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip())

    if len(all_sentences) >= min_sentences:
        you_count = sum(1 for sent in all_sentences if _YOU_VERB_SENTENCE_START_RE.match(sent))
        ratio = you_count / len(all_sentences)
        if ratio > max_you_ratio:
            pct = round(ratio * 100)
            limit_pct = round(max_you_ratio * 100)
            violations.append(
                f"'You [verb]' sentence openings at {pct}% ({you_count}/{len(all_sentences)} sentences) exceed {limit_pct}% limit"
            )

    # Párrafos consecutivos que abren con fórmulas repetitivas ('You step...', 'You listen...', 'You feel...', etc.)
    prev_opener: str | None = None
    for para in paragraphs:
        m = _OVERUSED_YOU_PARAGRAPH_OPENER_RE.match(para)
        curr_opener = m.group(1).strip() if m else None
        if prev_opener and curr_opener:
            violations.append(
                f"Consecutive paragraphs open with overused 'You [verb]' ({prev_opener}... / {curr_opener}...)"
            )
        prev_opener = curr_opener

    # Penalizar 'You feel the weight of...' repetido o usado como fórmula muletilla
    weight_matches = _YOU_FEEL_WEIGHT_OF_RE.findall(text)
    if len(weight_matches) >= 2:
        violations.append(
            f"Overused opener/phrase 'You feel the weight of...' repeated {len(weight_matches)} times"
        )

    return violations


def detect_sleep_cliche_ai_names(
    text: str,
    *,
    extra_banned_names: Sequence[str] = (),
) -> list[str]:
    """Detecta nombres cliché de IA prohibidos (Elena Vasquez, Marcus Vance, Vance, Aria, Kael, Elias + extras por canal)."""
    return detect_configurable_banned_names(text, extra_names=extra_banned_names)


def detect_configurable_banned_names(
    text: str,
    *,
    extra_names: Sequence[str] = (),
    include_defaults: bool = True,
) -> list[str]:
    """Detecta nombres prohibidos por canal + nombres cliché de LLM (case-insensitive excepto nombres comunes de 1 palabra)."""
    if not text or not text.strip():
        return []
    candidates: list[str] = []
    if include_defaults:
        candidates.extend(DEFAULT_BANNED_LLM_NAMES)
    candidates.extend(str(n).strip() for n in extra_names if str(n).strip())

    # Ordenar de más largo a más corto para reportar 'Elena Vasquez' / 'Marcus Vance' antes de apellidos sueltos
    dedup_candidates: list[str] = []
    seen_cand: set[str] = set()
    for cand in sorted(candidates, key=len, reverse=True):
        key = cand.casefold()
        if key not in seen_cand:
            seen_cand.add(key)
            dedup_candidates.append(cand)

    hits_with_pos: list[tuple[int, str]] = []
    seen_hits: set[str] = set()
    matched_spans: list[tuple[int, int]] = []
    for name in dedup_candidates:
        is_single_sensitive = (" " not in name) and (name.casefold() in _CASE_SENSITIVE_SINGLE_BANNED_NAMES)
        flags = 0 if is_single_sensitive else re.IGNORECASE
        pat = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", flags)
        for match in pat.finditer(text):
            if any(s <= match.start() and match.end() <= e for s, e in matched_spans):
                continue
            val = match.group(0).strip()
            key = val.casefold()
            if val and key not in seen_hits:
                seen_hits.add(key)
                matched_spans.append(match.span())
                hits_with_pos.append((match.start(), val))
    hits_with_pos.sort(key=lambda item: item[0])
    return [val for _, val in hits_with_pos]


def detect_configurable_banned_cliches(
    text: str,
    *,
    extra_cliches: Sequence[str] = (),
    include_defaults: bool = True,
    language: str | None = None,
) -> list[str]:
    """Detecta frases cliché prohibidas configurables por canal + lista base filtrada por idioma (`en` / `es`)."""
    if not text or not text.strip():
        return []
    normalized_text = normalize_typographic_quotes(text)
    candidates: list[str] = []
    if include_defaults:
        if language is not None:
            lang_key = normalize_language_code(language)
            candidates.extend(BANNED_CLICHES_BY_LANG.get(lang_key, DEFAULT_BANNED_CLICHES))
        else:
            candidates.extend(DEFAULT_BANNED_CLICHES)
    candidates.extend(normalize_typographic_quotes(str(c).strip()) for c in extra_cliches if str(c).strip())

    hits: list[str] = []
    seen: set[str] = set()
    for phrase in sorted(candidates, key=len, reverse=True):
        if not phrase:
            continue
        pat = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        for match in pat.finditer(normalized_text):
            val = match.group(0).strip()
            key = val.casefold()
            if val and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


def detect_banned_openings(
    text: str,
    *,
    language: str | None = None,
) -> list[str]:
    """Detecta aperturas prohibidas o enlatadas por idioma (`en` / `es`) al inicio de párrafos."""
    if not text or not text.strip():
        return []
    if language is not None:
        lang_key = normalize_language_code(language)
        patterns = BANNED_OPENINGS_BY_LANG.get(lang_key, BANNED_OPENINGS_BY_LANG["en"] + BANNED_OPENINGS_BY_LANG["es"])
    else:
        patterns = BANNED_OPENINGS_BY_LANG["en"] + BANNED_OPENINGS_BY_LANG["es"]

    hits: list[str] = []
    seen: set[str] = set()
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        cleaned = para.strip()
        if not cleaned:
            continue
        first_sent = _first_sentence_text(cleaned)
        if not first_sent:
            continue
        for pat in patterns:
            if pat.match(first_sent):
                snippet = first_sent[:100].strip()
                key = snippet.casefold()
                if snippet and key not in seen:
                    seen.add(key)
                    hits.append(snippet)
                break
    return hits


_SLEEP_MONOTONY_MODES: frozenset[str] = frozenset(
    {
        "sleep_history",
        "bedtime_stories",
        "relatos_nocturnos",
    }
)


def resolve_starter_monotony_thresholds(
    channel_mode: str | None,
) -> tuple[float, float, int]:
    """Devuelve `(warning_ratio, error_ratio, min_count)` calibrados por perfil de canal.

    - Perfiles de dormir (`sleep_history` / `relatos_nocturnos`):
      `ERROR` bloqueante en `0.45` (mínimo 4 oraciones repetidas).
    - Perfiles documentales (`archive_documentary` y similares):
      `ERROR` bloqueante en `0.60`, dejando `0.45–0.60` como `WARNING` no bloqueante
      (mínimo 4 oraciones repetidas).
    """
    mode = normalize_channel_mode(channel_mode)
    if mode in _SLEEP_MONOTONY_MODES:
        return (0.45, 0.45, 4)
    return (0.45, 0.60, 4)


def detect_same_starter_monotony(
    text: str,
    *,
    max_ratio: float = 0.45,
    min_sentences: int = 4,
    min_count: int = 4,
    inclusive: bool = False,
    language: str | None = None,
) -> list[str]:
    """Penaliza monotonía en el inicio de oraciones adaptado al idioma (`en` / `es`).

    - En inglés (`en` o `None`): evalúa la palabra/artículo inicial (`The ...`, `In ...`).
    - En español (`es`): excluye artículos/preposiciones sueltos (`El`, `La`, `En`, `Los`, `Un`, etc.)
      como inicio repetitivo por sí solos y evalúa el **bigrama inicial** (o **trigrama inicial** si la
      segunda palabra también es stopword, ej. `"En el año"`, `"En la noche"`) para evitar falsos
      positivos en español natural.
    """
    if not text or not text.strip():
        return []
    sentences: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        sentences.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(para.strip()) if s.strip())

    total = len(sentences)
    if total < min_sentences:
        return []

    use_spanish_ngram = language is not None and is_spanish_language(language)
    es_stopwords = STARTER_MONOTONY_STOPWORDS_BY_LANG["es"]
    en_stopwords = STARTER_MONOTONY_STOPWORDS_BY_LANG["en"]

    starter_counts: Counter[str] = Counter()
    starter_display: dict[str, str] = {}
    for sent in sentences:
        cleaned = re.sub(r'^[\s"“«\'(\[—–¿¡-]+', "", sent).strip()
        toks = _WORD_TOKEN_RE.findall(cleaned)
        if not toks:
            continue
        first_raw = toks[0]
        first_key = first_raw.casefold()
        if use_spanish_ngram:
            if first_key in es_stopwords:
                if len(toks) < 2:
                    continue
                second_key = toks[1].casefold()
                if second_key in es_stopwords and len(toks) >= 3:
                    key = f"{first_key} {second_key} {toks[2].casefold()}"
                    display = f"{toks[0]} {toks[1]} {toks[2]}"
                else:
                    key = f"{first_key} {second_key}"
                    display = f"{toks[0]} {toks[1]}"
            else:
                key = first_key
                display = first_raw
        else:
            key = first_key
            display = first_raw
        starter_counts[key] += 1
        starter_display.setdefault(key, display)

    violations: list[str] = []
    for key, count in starter_counts.most_common():
        ratio = count / total
        exceeded = (ratio >= max_ratio) if inclusive else (ratio > max_ratio)
        if count >= min_count and exceeded:
            pct = round(ratio * 100)
            limit_pct = round(max_ratio * 100)
            label = starter_display.get(key, key)
            if use_spanish_ngram and " " in key:
                kind = "opening phrase"
            elif key in (es_stopwords if use_spanish_ngram else en_stopwords):
                kind = "article/determiner"
            else:
                kind = "opening word"
            violations.append(
                f"{pct}% of sentences ({count}/{total}) start with the same {kind} '{label} ...' (max {limit_pct}%)"
            )
    return violations


def detect_meta_leaks(text: str) -> list[str]:
    """Detecta acotaciones o metadatos narrados prohibidos en cualquier perfil (`the narrator is`, `el narrador está`, `the time is`, `the weather is`, `scene 1`, `camera pans`, `stage direction`, etc.)."""
    return detect_script_meta_commentary(text)


def detect_sleep_the_noun_opener_monotony(
    text: str,
    *,
    max_per_paragraph: int = 2,
) -> list[str]:
    """Detecta párrafos en sleep stories con más de `max_per_paragraph` oraciones iniciadas con 'The [noun]...'."""
    if not text or not text.strip():
        return []
    violations: list[str] = []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text.strip()) if p.strip()]
    for p_idx, para in enumerate(paragraphs, start=1):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        the_count = sum(1 for sent in sentences if _THE_NOUN_SENTENCE_START_RE.match(sent))
        if the_count > max_per_paragraph:
            violations.append(
                f"Paragraph {p_idx} starts {the_count} sentences with 'The [noun]...' (max {max_per_paragraph} per paragraph)"
            )
    return violations


def detect_documentary_prop_list_dump(text: str) -> list[str]:
    """Detecta oraciones que vuelcan listas artificiales de objetos, herramientas o vestimenta en documentales."""
    if not text or not text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        for sent in _SENTENCE_SPLIT_RE.split(para.strip()):
            cleaned = sent.strip()
            if not cleaned:
                continue
            if _DOC_PROP_DUMP_IMPOSSIBLE_VERB_RE.search(cleaned):
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    hits.append(cleaned)
                continue
            items = {m.group(0).casefold() for m in _DOC_PROP_MATERIAL_ITEM_RE.finditer(cleaned)}
            and_count = len(re.findall(r"\band\b", cleaned, re.IGNORECASE))
            if len(items) >= 3 and and_count >= 2:
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    hits.append(cleaned)
    return hits


def detect_repeated_stock_phrase_overuse(
    texts: Sequence[str],
    *,
    phrase: str = "unexplained disappearance",
    max_occurrences: int = 1,
) -> list[tuple[int, str]]:
    """Detecta frases stock permitidas a lo sumo `max_occurrences` veces en todo el guion (ej. 'unexplained disappearance')."""
    if not phrase.strip():
        return []
    pat = re.compile(rf"\b{re.escape(phrase.strip())}\b", re.IGNORECASE)
    total_seen = 0
    flagged: list[tuple[int, str]] = []
    for idx, raw_text in enumerate(texts, start=1):
        for match in pat.finditer(raw_text or ""):
            total_seen += 1
            if total_seen > max_occurrences:
                flagged.append((idx, match.group(0).strip()))
                break
    return flagged


def _extract_outer_garment_families(text: str) -> set[str]:
    lowered = text.lower()
    found: set[str] = set()
    for family, terms in _OUTER_GARMENT_FAMILIES.items():
        if any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered) for term in terms):
            found.add(family)
    return found


def _get_world_state_field(state: Any, field_name: str) -> str:
    if state is None:
        return ""
    if isinstance(state, dict):
        val = state.get(field_name, "")
    else:
        val = getattr(state, field_name, "")
    return str(val).strip() if val is not None else ""


def _extract_family_match(text: str, families: dict[str, tuple[str, ...]]) -> str | None:
    lowered = text.lower()
    for family, terms in families.items():
        if any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered) for term in terms):
            return family
    return None


def _extract_all_family_matches(text: str, families: dict[str, tuple[str, ...]]) -> set[str]:
    lowered = text.lower()
    found: set[str] = set()
    for family, terms in families.items():
        if any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered) for term in terms):
            found.add(family)
    return found


def detect_sleep_world_state_contradictions(
    prev_state: Any | None,
    curr_state: Any | None,
    curr_text: str,
) -> list[tuple[str, str, str]]:
    """Valida continuidad de `world_state` entre escena N y escena N+1 (ubicación, postura, luz, vestimenta).

    Devuelve lista de `(issue_type, quote, fix_instruction)`.
    """
    if prev_state is None:
        return []

    violations: list[tuple[str, str, str]] = []
    prev_loc = _get_world_state_field(prev_state, "current_location")
    curr_loc = _get_world_state_field(curr_state, "current_location")
    prev_clothing = _get_world_state_field(prev_state, "clothing_worn")
    curr_clothing = _get_world_state_field(curr_state, "clothing_worn")
    prev_pos = _get_world_state_field(prev_state, "current_posture") or _get_world_state_field(
        prev_state, "last_physical_position"
    )
    curr_pos = _get_world_state_field(curr_state, "current_posture") or _get_world_state_field(
        curr_state, "last_physical_position"
    )
    prev_light = _get_world_state_field(prev_state, "active_light_source") or _get_world_state_field(
        prev_state, "lighting"
    )
    curr_light = _get_world_state_field(curr_state, "active_light_source") or _get_world_state_field(
        curr_state, "lighting"
    )

    # 1. Consistencia de vestimenta (no cambiar silenciosamente de 'woven cloak' a 'heavy wool coat')
    prev_garments = _extract_outer_garment_families(prev_clothing)
    if prev_garments:
        curr_garments = _extract_outer_garment_families(curr_clothing) | _extract_outer_garment_families(curr_text)
        unexpected_garments = curr_garments - prev_garments
        if unexpected_garments and not _GARMENT_CHANGE_TRANSITION_RE.search(curr_text):
            unexpected_list = ", ".join(sorted(unexpected_garments))
            violations.append(
                (
                    "prop_contradiction",
                    f"clothing_worn drift: '{prev_clothing}' -> '{curr_clothing or unexpected_list}'",
                    (
                        f"Clothing continuity broken: previous scene established '{prev_clothing}', "
                        f"but this scene introduces '{unexpected_list}' without an explicit garment change. "
                        f"Keep wearing '{prev_clothing}' consistently."
                    ),
                )
            )

    # 2. Consistencia de ubicación, sub-zona y transición física explícita desde `current_posture` / `last_physical_position`
    opening_paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(curr_text.strip()) if p.strip()]
    opening_head = ""
    if opening_paras:
        first_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(opening_paras[0]) if s.strip()]
        opening_head = " ".join(first_sents[:3])

    has_physical_transition = bool(
        _PHYSICAL_TRANSITION_WORDS_RE.search(opening_head) or _SLEEP_POSTURE_TRANSITION_RE.search(opening_head)
    )

    prev_domain = _infer_paragraph_scene_domain(f"{prev_loc} {prev_pos}")
    curr_domain = _infer_paragraph_scene_domain(f"{curr_loc} {opening_head}")
    reported_loc_jump = False
    if prev_domain and curr_domain and prev_domain != curr_domain:
        if frozenset({prev_domain, curr_domain}) in _INCOMPATIBLE_SENTENCE_DOMAINS:
            reported_loc_jump = True
            violations.append(
                (
                    "continuity_reset",
                    f"location teleport: '{prev_loc}' ({prev_domain}) -> '{curr_loc or opening_head[:80]}' ({curr_domain})",
                    (
                        f"Teleportation detected between incompatible environments ('{prev_loc}' -> '{curr_loc}'). "
                        f"Stay in the same continuous setting or narrate a smooth, explicit physical transition "
                        f"starting directly from current_posture/last_physical_position: '{prev_pos}'."
                    ),
                )
            )
        elif not has_physical_transition:
            reported_loc_jump = True
            violations.append(
                (
                    "continuity_reset",
                    f"missing transition: '{prev_pos}' -> '{curr_loc}'",
                    (
                        f"Scene changed location from '{prev_loc}' to '{curr_loc}' without an explicit physical transition. "
                        f"Open with 2-3 slow physical transition sentences (rising, walking, settling) starting from '{prev_pos}'."
                    ),
                )
            )
    elif prev_loc and curr_loc:
        prev_tokens = set(_content_tokens(prev_loc))
        curr_tokens = set(_content_tokens(curr_loc))
        overlap = (
            (len(prev_tokens & curr_tokens) / max(1, min(len(prev_tokens), len(curr_tokens))))
            if (prev_tokens and curr_tokens)
            else 1.0
        )
        if overlap < 0.35 and opening_head and not has_physical_transition:
            reported_loc_jump = True
            violations.append(
                (
                    "continuity_reset",
                    f"missing transition: '{prev_loc}' -> '{curr_loc}'",
                    (
                        f"Location shifted from '{prev_loc}' to '{curr_loc}' without an explicit physical transition. "
                        f"Begin this scene by moving slowly from '{prev_pos}' (standing, walking, settling)."
                    ),
                )
            )

    # 2b. Consistencia de sub-zona (ej. frente a la chimenea -> en la cama) y postura (`current_posture`)
    if not reported_loc_jump and opening_head:
        prev_zone = _extract_family_match(f"{prev_loc} {prev_pos}", _SLEEP_SUBROOM_ZONES)
        curr_zone = _extract_family_match(f"{curr_loc} {curr_pos} {opening_head}", _SLEEP_SUBROOM_ZONES)
        if prev_zone and curr_zone and prev_zone != curr_zone and not has_physical_transition:
            violations.append(
                (
                    "continuity_reset",
                    f"sub-room teleport: {prev_zone} ('{prev_loc}') -> {curr_zone} ('{curr_loc or opening_head[:80]}')",
                    (
                        f"Teleportation detected from {prev_zone} to {curr_zone} without physical movement. "
                        f"Write 2-3 slow, natural transition sentences (rising from '{prev_pos}', walking across the room, "
                        f"settling into '{curr_loc or curr_zone}')."
                    ),
                )
            )
        else:
            prev_posture = _extract_family_match(prev_pos, _SLEEP_POSTURE_FAMILIES)
            curr_posture_source = curr_pos if (curr_pos and curr_pos != prev_pos) else opening_head
            curr_posture = _extract_family_match(curr_posture_source, _SLEEP_POSTURE_FAMILIES)
            if prev_posture and curr_posture and prev_posture != curr_posture and not has_physical_transition:
                violations.append(
                    (
                        "continuity_reset",
                        f"posture jump: '{prev_pos}' ({prev_posture}) -> '{curr_pos or opening_head[:80]}' ({curr_posture})",
                        (
                            f"Posture changed abruptly from {prev_posture} ('{prev_pos}') to {curr_posture} without transition. "
                            "Narrate the slow physical movement (standing up, stepping slowly, sitting or lying down)."
                        ),
                    )
                )

    # 3. Consistencia de fuente de luz (`active_light_source` / `lighting`)
    if prev_light and (curr_light or opening_head):
        prev_has_torch = bool(re.search(r"\btorch(?:es|lit)?\b", prev_light, re.IGNORECASE))
        curr_has_torch = bool(re.search(r"\btorch(?:es|lit)?\b", curr_light, re.IGNORECASE))
        if not prev_has_torch and curr_has_torch and prev_domain == "indoor_wooden_cabin":
            violations.append(
                (
                    "prop_contradiction",
                    f"lighting jump: '{prev_light}' -> '{curr_light}'",
                    (
                        f"Lighting jumped abruptly from '{prev_light}' to '{curr_light}'. "
                        "Preserve consistent, gentle nocturnal lighting across scenes."
                    ),
                )
            )
        else:
            prev_lights = _extract_all_family_matches(prev_light, _SLEEP_LIGHT_SOURCE_FAMILIES)
            curr_state_lights = _extract_all_family_matches(curr_light, _SLEEP_LIGHT_SOURCE_FAMILIES)
            portable_lights = {"candle", "oil_lamp", "lantern"}
            prev_portable = prev_lights & portable_lights
            curr_portable = curr_state_lights & portable_lights
            if not curr_portable and not has_physical_transition:
                curr_portable = _extract_all_family_matches(opening_head, _SLEEP_LIGHT_SOURCE_FAMILIES) & portable_lights
            if (
                prev_portable
                and curr_portable
                and not (prev_portable & curr_portable)
                and not _SLEEP_LIGHT_TRANSITION_RE.search(curr_text)
            ):
                violations.append(
                    (
                        "prop_contradiction",
                        f"active_light_source swap: '{prev_light}' -> '{curr_light or ', '.join(sorted(curr_portable))}'",
                        (
                            f"Active light source switched silently from '{prev_light}' to '{curr_light or ', '.join(sorted(curr_portable))}'. "
                            "Either keep the same light source or narrate blowing out/carrying/lighting it naturally."
                        ),
                    )
                )

    return violations


def extract_sleep_sensory_motifs(text: str) -> list[str]:
    """Extrae motivos y plantillas sensoriales recurrentes de una escena `sleep_history` para exclusión temporal."""
    if not text or not text.strip():
        return []
    motifs: list[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        cleaned = " ".join(label.split()).strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            motifs.append(cleaned)

    for canonical_label, pattern in _SLEEP_SENSORY_MOTIF_TEMPLATES:
        for match in pattern.finditer(text):
            _add(canonical_label)
            exact = " ".join(match.group(0).split()).strip().lower()
            if exact and exact != canonical_label:
                _add(exact)

    for pattern in _SLEEP_SENSORY_EXTRACT_PATTERNS:
        for match in pattern.finditer(text):
            phrase = " ".join(match.group(0).split()).strip().lower()
            if len(phrase) >= 8:
                _add(phrase)

    return motifs


def detect_sleep_sensory_motif_repetition(
    blocks_data: Sequence[tuple[int, str, Sequence[str]]],
    *,
    window_blocks: int = 2,
) -> list[tuple[int, str, int]]:
    """Detecta repetición de motivos/frases sensoriales dentro de una escena o en escenas cercanas (`window_blocks`).

    `blocks_data` contiene tuplas `(block_index, narration_text, declared_used_sensory_motifs)`.
    Devuelve lista de `(block_index, repeated_motif, origin_block_index)`.
    """
    violations: list[tuple[int, str, int]] = []
    seen_violations: set[tuple[int, str]] = set()
    recent_motifs: list[tuple[int, str]] = []  # (origin_block_index, canonical_motif)

    for blk_idx, text, declared_motifs in blocks_data:
        if not text:
            continue

        # 1) Repetición de la misma plantilla sensorial >= 2 veces dentro del mismo bloque
        for canonical_label, pattern in _SLEEP_SENSORY_MOTIF_TEMPLATES:
            hits = list(pattern.finditer(text))
            if len(hits) >= 2:
                key = (blk_idx, canonical_label)
                if key not in seen_violations:
                    seen_violations.add(key)
                    violations.append((blk_idx, canonical_label, blk_idx))

        # 2) Repetición contra bloques recientes dentro de `window_blocks`
        curr_motifs = set(extract_sleep_sensory_motifs(text))
        lowered_text = " ".join(text.lower().split())
        for origin_idx, motif in recent_motifs:
            if blk_idx <= origin_idx or (blk_idx - origin_idx) > window_blocks:
                continue
            matched = motif in curr_motifs or (len(motif) >= 10 and motif in lowered_text)
            if matched:
                key = (blk_idx, motif)
                if key not in seen_violations:
                    seen_violations.add(key)
                    violations.append((blk_idx, motif, origin_idx))

        # Registrar motivos de este bloque para los bloques siguientes
        block_motifs: list[str] = list(curr_motifs)
        for item in declared_motifs:
            cleaned = " ".join(str(item).split()).strip().lower()
            if len(cleaned) >= 6 and cleaned not in block_motifs:
                block_motifs.append(cleaned)
        for m in block_motifs:
            recent_motifs.append((blk_idx, m))

    return violations


def detect_sleep_syntactic_monotony(text: str) -> list[str]:
    """Detecta efecto IA monótono: cadenas de `cláusula + gerundio` o longitud de oración casi idéntica."""
    if not text or not text.strip():
        return []
    violations: list[str] = []
    sentences: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        sentences.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(para.strip()) if s.strip())

    if len(sentences) < 3:
        return []

    # 1) Cadenas de 3+ oraciones seguidas con patrón `cláusula + , gerundio`
    gerund_flags = [bool(_CLAUSE_GERUND_TAIL_RE.search(sent)) for sent in sentences]
    streak = 0
    max_streak = 0
    for flag in gerund_flags:
        if flag:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    if max_streak >= 3:
        violations.append(
            f"Syntactic monotony: {max_streak} consecutive sentences use the same 'clause + gerund' (, ...ing) structure"
        )
    elif len(sentences) >= 5:
        gerund_ratio = sum(gerund_flags) / len(sentences)
        if gerund_ratio >= 0.45:
            violations.append(
                f"Syntactic monotony: {round(gerund_ratio * 100)}% of sentences end with repetitive ', <gerund>ing' tails"
            )

    # 2) Longitud de oraciones excesivamente uniforme (baja desviación estándar en >= 6 oraciones)
    if len(sentences) >= 6:
        word_counts = [len(_WORD_TOKEN_RE.findall(s)) for s in sentences]
        mean_len = sum(word_counts) / len(word_counts)
        variance = sum((c - mean_len) ** 2 for c in word_counts) / len(word_counts)
        std_dev = variance ** 0.5
        if std_dev < 2.2:
            violations.append(
                f"Uniform sentence length monotony (mean={mean_len:.1f} words, std={std_dev:.2f} across {len(sentences)} sentences)"
            )

    return violations


def detect_sleep_fast_dialogue(text: str) -> list[str]:
    """Detecta diálogos rápidos o exclamativos de suspenso en `sleep_history`."""
    matches: list[str] = []
    for match in _EXCLAMATION_QUOTE_RE.finditer(text):
        matches.append(match.group(0).strip()[:160])
    for para in _PARAGRAPH_SPLIT_RE.split(text):
        quotes = _QUOTED_SPAN_RE.findall(para)
        if len(quotes) >= 2:
            matches.append(" / ".join(q.strip() for q in quotes[:2])[:160])
    return matches


def infer_sleep_narrative_perspective(first_scene_text: str) -> Literal["second_person", "third_person"]:
    """Infiere la perspectiva narrativa fijada por Escena 1 en `sleep_history`."""
    cleaned = (first_scene_text or "").strip()
    if not cleaned:
        return "second_person"
    first_paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(cleaned) if p.strip()]
    opening_unit = first_paragraphs[0] if first_paragraphs else cleaned
    return "second_person" if detect_second_person_perspective(opening_unit) else "third_person"


def detect_sleep_perspective_shift(texts: Sequence[str]) -> list[tuple[int, str]]:
    """Detecta saltos de perspectiva en `sleep_history` (ej. intro 3.ª persona -> escena 2.ª persona).

    Devuelve lista de `(indice_1_based, fragmento)` donde ocurre el cambio prohibido.
    """
    non_empty = [(idx, t.strip()) for idx, t in enumerate(texts, start=1) if t and t.strip()]
    if not non_empty:
        return []

    first_idx, first_text = non_empty[0]
    first_paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(first_text) if p.strip()]
    opening_unit = first_paragraphs[0] if first_paragraphs else first_text
    opening_is_second_person = bool(detect_second_person_perspective(opening_unit))

    violations: list[tuple[int, str]] = []
    if not opening_is_second_person:
        # Si el primer párrafo completo es 3.ª persona (intro enciclopédica), NO puede saltar luego a 2.ª persona
        if len(first_paragraphs) > 1:
            for para in first_paragraphs[1:]:
                found = detect_second_person_perspective(para)
                if found:
                    violations.append((first_idx, para[:160]))
                    break

        for idx, text in non_empty[1:]:
            if detect_second_person_perspective(text):
                violations.append((idx, text[:160]))

    return violations


# ---------------------------------------------------------------------------
# Guardas estrictas separadas por perfil de canal:
# 1) confesiones_venganza (ES)
# 2) relatos_nocturnos (ES)
# 3) sleep_history / Bedtime Stories (EN)
# ---------------------------------------------------------------------------

_RELATOS_DOCUMENTARY_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bsiglo\s+(?:xx|xix|xviii|xvii|xvi|xv|xiv|xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i|1\d|20|[1-9])\b",
        r"\b(?:[eé]poca|per[ií]odo|tiempos)\s+colonial(?:es)?\b",
        r"\b(?:particularmente\s+)?abundante\s+en\s+la\s+regi[oó]n\b",
        r"\b(?:especie\s+end[eé]mica|fauna\s+(?:local|regional|aut[oó]ctona)|flora\s+y\s+fauna|h[aá]bitat\s+natural)\b",
        r"\b(?:seg[uú]n\s+los\s+historiadores|fuentes\s+enciclop[eé]dicas|archivos\s+hist[oó]ricos|documentos\s+hist[oó]ricos|registro\s+arqueol[oó]gico)\b",
        r"\b(?:se\s+remonta\s+a\s+la\s+[eé]poca|hist[oó]ricamente\s+conocid[oa]\s+como|fue\s+fundad[oa]\s+en\s+\d{3,4})\b",
    )
)

_SPANISH_GRAMMAR_TYPO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("durante de", re.compile(r"\bdurante\s+de\b", re.IGNORECASE)),
    ("me devolvía al reflejo", re.compile(r"\bme\s+devolv[ií]a\s+al\s+reflejo\b", re.IGNORECASE)),
    ("a través de de", re.compile(r"\ba\s+trav[eé]s\s+de\s+de\b", re.IGNORECASE)),
    ("preposición duplicada", re.compile(r"\b(?:desde|hacia)\s+de\s+(?:el|la|los|las|un|una)\b", re.IGNORECASE)),
)


def detect_relatos_documentary_leak(text: str) -> list[str]:
    """Detecta fugas enciclopédicas, históricas/coloniales o zoológicas/geográficas en `relatos_nocturnos`."""
    if not text or not text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _RELATOS_DOCUMENTARY_LEAK_PATTERNS:
        for m in pat.finditer(text):
            tok = m.group(0).strip()
            key = tok.casefold()
            if tok and key not in seen:
                seen.add(key)
                hits.append(tok)
    return hits


def detect_spanish_grammar_typos(text: str) -> list[str]:
    """Detecta errores gramaticales frecuentes de LLM en español (`durante de`, `me devolvía al reflejo`, etc.)."""
    if not text or not text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for _label, pat in _SPANISH_GRAMMAR_TYPO_PATTERNS:
        for m in pat.finditer(text):
            tok = m.group(0).strip()
            key = tok.casefold()
            if tok and key not in seen:
                seen.add(key)
                hits.append(tok)
    return hits


_CONFESSION_HISTORICAL_INTRUSION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\btitanic\b",
        r"\btratado\s+de\s+[a-záéíóúñ]{3,}\b",
        r"\b(?:primera|segunda)\s+guerra\s+mundial\b",
        r"\bguerra\s+fr[ií]a\b",
        r"\bimperio\s+(?:romano|otomano|austroh[uú]ngaro|bizantino|espa[ñn]ol|brit[aá]nico)\b",
        r"\brevoluci[oó]n\s+(?:francesa|industrial|rusa|mexicana)\b",
        r"\bedad\s+(?:media|de\s+bronce|antigua)\b",
        r"\bsiglo\s+(?:xx|xix|xviii|xvii|xvi|xv|xiv|xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i|1\d|20|[1-9])\b",
        r"\b\d{1,4}\s*(?:a\.\s*c\.|d\.\s*c\.|bc|bce|ad)\b",
        r"(?<!\$)\b1[0-9]\d{2}\b(?!\s*(?:pesos|d[oó]lares|euros|metros|kil[oó]metros|gramos|kilos|horas|minutos|segundos|mil))",
        r"\b(?:historiadores|arque[oó]logos|cr[oó]nicas\s+antiguas|documentos\s+hist[oó]ricos)\b",
    )
)

_CONFESSION_REMOTE_MEDIUM_RE = re.compile(
    r"\b(?:mensaje|mensajes|whatsapp|chat|chats|correo|correos|email|llamada|tel[eé]fono|celular|pantalla|texto)\b",
    re.IGNORECASE,
)
_CONFESSION_FACE_TO_FACE_JUMP_RE = re.compile(
    r"\b(?:l[ao]\s+mir[eé]\s+a\s+los\s+ojos|me\s+mir[oó]\s+a\s+los\s+ojos|cara\s+a\s+cara|frente\s+a\s+frente)\b",
    re.IGNORECASE,
)
_CONFESSION_PHYSICAL_TRANSITION_RE = re.compile(
    r"\b(?:fui|llegu[eé]|entr[eé]|entr[oó]|nos\s+vimos|nos\s+encontramos|cit[oó]|reuni[oó]n|oficina|puerta|al\s+d[ií]a\s+siguiente|horas\s+despu[eé]s|cuando\s+lleg|fui\s+hasta|me\s+present[eé]|cruzamos)\b",
    re.IGNORECASE,
)

_SPANISH_PAST_VERB_RE = re.compile(
    r"\b(?:estaba|estaban|ten[ií]a|ten[ií]an|hab[ií]a|hab[ií]an|era|eran|avanzaba|avanz[oó]|"
    r"lleg[oó]|llegaba|llegu[eé]|caminaba|camin[eé]|miraba|mir[eé]|escuchaba|escuch[eé]|"
    r"sent[ií]a|sent[ií]|vi|ve[ií]a|abri[oó]|abr[ií]a|cerr[oó]|cerraba|decid[ií]|sab[ií]a|"
    r"qued[oó]|quedaba|apareci[oó]|aparec[ií]a|subi[oó]|sub[ií]|baj[oó]|baj[eé]|corri[oó]|corr[ií]a|"
    r"detuvo|deten[ií]a|son[oó]|sonaba|temblaba|iluminaba|ilumin[oó]|manejaba|conduc[ií]a|"
    r"entr[oó]|entraba|sali[oó]|sal[ií]a|fren[oó]|frenaba|cruj[ií]a|soplaba|flotaba|ca[ií]a)\b",
    re.IGNORECASE,
)
_SPANISH_PRESENT_VERB_RE = re.compile(
    r"\b(?:está|están|tiene|tienen|hay|avanza|avanzan|llega|llegan|llego|camina|camino|"
    r"mira|miro|escucha|escucho|siente|siento|veo|abre|abro|cierra|cierro|decide|decido|"
    r"queda|aparece|sube|subo|baja|bajo|corre|corro|detiene|suena|tiembla|ilumina|"
    r"manejo|conduzco|entra|entro|sale|salgo|frena|cruje|sopla|flota|cae)\b",
    re.IGNORECASE,
)

# Diálogos citados en español ("...", “...”, «...», —...— o línea de diálogo con —)
_SPANISH_DIALOGUE_SPAN_RE = re.compile(
    r'["“«][^"”»\n]{1,400}["”»]|—[^—\n]{1,400}—|(?:^|\n)\s*—[^\n]{1,400}'
)

# Demostrativos sin tilde que nunca son verbos conjugados en español
_SPANISH_TENSE_NON_VERB_DEMONSTRATIVES: frozenset[str] = frozenset({"esta", "este", "esto"})

# Sustantivos/adjetivos/preposiciones homógrafos frecuentes que no deben marcarse como verbos en presente
_SPANISH_TENSE_HOMOGRAPHS: frozenset[str] = frozenset(
    {
        "camino",
        "esta",
        "este",
        "esto",
        "paso",
        "vista",
        "cuenta",
        "parte",
        "tarde",
        "puerta",
        "sombra",
        "casa",
        "calle",
        "peso",
        "canto",
        "grito",
        "silencio",
        "viento",
        "recuerdo",
        "sueño",
        "miedo",
        "fuego",
        "bajo",
    }
)

# Artículos, preposiciones y determinantes que preceden a sustantivos homógrafos (ej. "el camino", "en el paso")
_SPANISH_PRE_NOUN_MARKERS: frozenset[str] = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "del",
        "al",
        "en",
        "por",
        "hacia",
        "sobre",
        "mi",
        "tu",
        "su",
        "ese",
        "esa",
        "este",
        "esta",
        "aquel",
        "aquella",
        "todo",
        "toda",
        "cada",
        "otro",
        "otra",
        "ningún",
        "algún",
        "largo",
        "viejo",
        "oscuro",
        "mismo",
    }
)
_PRECEDING_WORD_RE = re.compile(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)\s*$")
_FOLLOWING_ARTICLE_RE = re.compile(r"^\s+(?:el|la|los|las|un|una|unos|unas|su|mi|tu|ese|esa|este|esta)\b", re.IGNORECASE)

_CLOCK_TIME_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})(?:\s*(?:a\.?\s*m\.?|p\.?\s*m\.?|de\s+la\s+madrugada|de\s+la\s+noche))?\b",
    re.IGNORECASE,
)
_TIME_PROGRESSION_RE = re.compile(
    r"\b(?:minutos?\s+(?:despu[eé]s|m[aá]s\s+tarde)|horas?\s+(?:despu[eé]s|m[aá]s\s+tarde)|"
    r"pasaron|hab[ií]an\s+pasado|avanz[oó]\s+el\s+reloj|marc[oó]\s+ahora|se\s+adelant[oó])\b",
    re.IGNORECASE,
)
_SLOW_MOTION_RE = re.compile(
    r"\b(?:avanza(?:ba)?\s+lentamente|se\s+mov[ií]a\s+despacio|marcha\s+lenta|a\s+paso\s+lento|casi\s+detenido)\b",
    re.IGNORECASE,
)
_FAST_MOTION_RE = re.compile(
    r"\b(?:a\s+toda\s+velocidad|velocidad\s+vertiginosa|cruz[oó]\s+disparado|lanzado\s+a\s+toda\s+m[aá]quina)\b",
    re.IGNORECASE,
)
_SPEED_TRANSITION_RE = re.compile(
    r"\b(?:aceler[oó]|empez[oó]\s+a\s+acelerar|gan[oó]\s+velocidad|fren[oó]|redujo\s+la\s+velocidad|aument[oó]\s+la\s+velocidad)\b",
    re.IGNORECASE,
)
_TRAIN_ANCHOR_RE = re.compile(r"\bel\s+tren\b", re.IGNORECASE)
_DOG_ANCHOR_RE = re.compile(r"\b(?:perro|sabueso|lobo|mast[ií]n|perra)\b", re.IGNORECASE)
_HALLUCINATED_CAN_RE = re.compile(r"\bel\s+can\b", re.IGNORECASE)

_FULL_PROPER_NAME_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b")
_NON_PERSON_BIGRAM_PREFIXES: frozenset[str] = frozenset(
    {
        "New", "Old", "North", "South", "East", "West", "Upper", "Lower", "Great", "Little",
        "Royal", "Saint", "St", "St.", "Mount", "Mt", "Mt.", "Loch", "Lake", "River", "Sea",
        "Bay", "Gulf", "Strait", "Firth", "Glen", "Valley", "Isle", "Island", "Cape", "Port",
        "Harbor", "Harbour", "Canal", "Bridge", "Castle", "Abbey", "Cathedral", "Church",
        "Tower", "Palace", "Fort", "Street", "Road", "Square", "Gate", "Wall", "Pass",
        "Forest", "Wood", "Woods", "Hill", "Hills", "Moor", "Fens", "Highlands", "Lowlands",
        "Ben", "Strath", "Craig", "Cairn", "Kirk",
        "King", "Queen", "Lord", "Lady", "Sir", "Captain", "Doctor", "Professor", "Father",
        "Brother", "Sister", "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December", "Monday", "Tuesday",
        "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "United", "British", "Roman",
        "Greek", "Scottish", "English", "Irish", "Welsh", "French", "Italian", "Spanish",
        "German", "Nordic", "Highland", "Lowland", "Victorian", "Medieval", "Ancient",
        "Appalachian", "Atlantic", "Pacific", "London", "Edinburgh", "Glasgow", "Paris",
        "Vienna", "Florence", "Venice", "Rome", "Athens", "Boston", "York",
    }
)
_NON_PERSON_BIGRAM_SUFFIXES: frozenset[str] = frozenset(
    {
        "Street", "Road", "Lane", "Avenue", "Square", "Bridge", "Harbor", "Harbour", "Bay",
        "Gulf", "Strait", "Firth", "Glen", "Canal", "Pass", "Sea", "Ocean", "River", "Loch",
        "Lake", "Valley", "Mountains", "Mountain", "Forest", "Wood", "Woods", "Hill", "Hills",
        "Moor", "Fens", "Highlands", "Lowlands", "Isle", "Island", "Cape", "Port", "Fort",
        "Church", "Abbey", "Cathedral", "Chapel", "Priory", "Monastery", "Station", "Hall",
        "House", "Manor", "Lodge", "Inn", "Tavern", "Library", "Museum", "Palace", "Castle",
        "Tower", "Market", "Gate", "Wall", "Park", "Garden", "Wharf", "Pier", "Dock", "Quay",
        "Point", "Head", "Peak", "Ridge", "Creek", "Brook", "Marsh", "Heath", "Vale", "Dale",
        "Shire", "County", "Parish", "Century", "Empire", "Kingdom", "Era", "Age", "Period",
    }
)

_GEOGRAPHIC_AND_PLACE_TOKENS_CF: frozenset[str] = frozenset(
    {tok.rstrip(".").casefold() for tok in (_NON_PERSON_BIGRAM_PREFIXES | _NON_PERSON_BIGRAM_SUFFIXES)}
)

_HUMAN_AGENCY_VERB_RE = re.compile(
    r"^(?:"
    r"walk(?:s|ed)?|step(?:s|ped)?|look(?:s|ed)?|turn(?:s|ed)?|trim(?:s|med)?|"
    r"light(?:s)?|lit|fold(?:s|ed)?|listen(?:s|ed)?|settle(?:s|d)?|sat|sit(?:s)?|"
    r"stood|stand(?:s)?|reach(?:es|ed)?|held|hold(?:s)?|pick(?:s|ed)?|open(?:s|ed)?|"
    r"close(?:s|d)?|wrote|write(?:s)?|read(?:s)?|spoke|speak(?:s)?|whisper(?:s|ed)?|"
    r"nod(?:s|ded)?|pause(?:s|d)?|stop(?:s|ped)?|move(?:s|d)?|enter(?:s|ed)?|"
    r"cross(?:es|ed)?|climb(?:s|ed)?|carr(?:ies|ied)|lift(?:s|ed)?|place(?:s|d)?|"
    r"pour(?:s|ed)?|drank|drink(?:s)?|ate|eat(?:s)?|slept|sleep(?:s)?|rest(?:s|ed)?|"
    r"breathe(?:s|d)?|sigh(?:s|ed)?|smile(?:s|d)?|watch(?:es|ed)?|gaze(?:s|d)?|"
    r"stare(?:s|d)?|remember(?:s|ed)?|thought|think(?:s)?|felt|feel(?:s)?|knew|know(?:s)?|"
    r"wonder(?:s|ed)?|decide(?:s|d)?|pull(?:s|ed)?|push(?:es|ed)?|adjust(?:s|ed)?|"
    r"tuck(?:s|ed)?|wrap(?:s|ped)?|took|take(?:s)?|gave|give(?:s)?|made|make(?:s)?|"
    r"found|find(?:s)?|left|leave(?:s)?|return(?:s|ed)?|arrive(?:s|d)?|wait(?:s|ed)?|"
    r"stay(?:s|ed)?|work(?:s|ed)?|tend(?:s|ed)?|stoke(?:s|d)?|stir(?:s|red)?|"
    r"check(?:s|ed)?|examine(?:s|d)?|stud(?:ies|ied)|count(?:s|ed)?|mark(?:s|ed)?|"
    r"sign(?:s|ed)?|laid|lay(?:s)?|hung|hang(?:s)?|wore|wear(?:s)?|fasten(?:s|ed)?|"
    r"lean(?:s|ed)?|knelt|kneel(?:s)?|bow(?:s|ed)?|shook|shake(?:s)?|rub(?:s|bed)?|"
    r"wipe(?:s|d)?|brush(?:es|ed)?|touch(?:es|ed)?|trace(?:s|d)?|heard|hear(?:s)?|"
    r"saw|see(?:s)?|notice(?:s|d)?"
    r")$",
    re.IGNORECASE,
)

_THIRD_PERSON_HUMAN_PRONOUN_RE = re.compile(
    r"\b(?:he|she|his|her|him|himself|herself)\b",
    re.IGNORECASE,
)

_NON_PERSON_SINGLE_CAP_WORDS_CF: frozenset[str] = frozenset(
    {
        "the", "you", "your", "this", "that", "these", "those", "there", "here", "when",
        "while", "where", "after", "before", "inside", "outside", "beneath", "below",
        "above", "across", "along", "beside", "beyond", "behind", "near", "far", "still",
        "quiet", "soft", "warm", "cold", "cool", "dark", "deep", "slow", "gentle", "night",
        "dusk", "dawn", "midnight", "evening", "morning", "rain", "wind", "mist", "fog",
        "snow", "water", "waters", "tide", "waves", "light", "candlelight", "lamplight",
        "moonlight", "starlight", "shadow", "shadows", "fire", "embers", "hearth", "smoke",
        "air", "time", "silence", "sound", "sounds", "every", "each", "some", "many",
        "most", "once", "then", "soon", "later", "now", "yet", "only", "even", "just",
        "perhaps", "maybe", "nothing", "everything", "something", "someone", "anyone",
        "everyone", "nobody", "winter", "autumn", "summer", "spring", "he", "she", "they",
        "it", "we", "one", "two", "three", "around", "through", "between", "against",
        "under", "over", "into", "onto", "upon", "from", "with", "without", "within",
        "another", "other", "both", "such", "neither", "either", "distant", "faint",
        "steady", "heavy", "thick", "thin", "pale", "dim", "amber", "golden", "silver",
        "wooden", "stone", "iron", "brass", "copper", "wool", "woolen", "linen",
    }
)

_SENSORY_OF_MOTIF_RE = re.compile(
    r"\b((?:scent|smell|aroma|fragrance|glow|flicker|dance|hum|whisper|warmth|chill|sound|"
    r"creak|rustle|softness|weight|rhythm|cadence|murmur|shimmer)\s+of\s+"
    r"(?:the\s+|a\s+|an\s+)?[a-z]{3,})\b",
    re.IGNORECASE,
)

_PRE_1900_ANACHRONISM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(rf"\b{pattern}\b", re.IGNORECASE))
    for label, pattern in (
        ("paperbacks", r"paperbacks?"),
        ("plastic", r"plastics?"),
        ("fluorescent", r"fluorescent"),
        ("zipper", r"zippers?"),
        ("flashlight", r"flashlights?"),
        ("neon", r"neon"),
        ("nylon", r"nylon"),
        ("polyester", r"polyester"),
        ("velcro", r"velcro"),
        ("cellophane", r"cellophane"),
        ("smartphone", r"smartphones?"),
        ("headphones", r"headphones?"),
        ("wristwatch", r"wristwatches?"),
        ("asphalt", r"asphalt"),
    )
)
_PRE_1880_ANACHRONISM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(rf"\b{pattern}\b", re.IGNORECASE))
    for label, pattern in (
        ("phone", r"(?:tele)?phones?"),
        ("electricity", r"electric(?:ity|al)?\s+(?:lights?|bulbs?|wires?|power|lamps?)|\belectricity\b"),
    )
)
_PRE_1900_ERA_RE = re.compile(
    r"\b(?:1[0-8]\d{2}s?|\d{1,3}\s*(?:bc|bce)|(?:1st|2nd|3rd|[4-9]th|1[0-9]th)\s+century|"
    r"victorian|medieval|ancient|renaissance|colonial|georgian|edwardian|antiquity|18\d0s)\b",
    re.IGNORECASE,
)
_PRE_1880_ERA_RE = re.compile(
    r"\b(?:1[0-7]\d{2}s?|18[0-7]\d s?|\d{1,3}\s*(?:bc|bce)|(?:1st|2nd|3rd|[4-9]th|1[0-8]th)\s+century|"
    r"medieval|ancient|renaissance|colonial|georgian|antiquity)\b",
    re.IGNORECASE,
)


def is_historical_anchors_disabled(channel_cfg: Any | None) -> bool:
    """Devuelve True si el canal desactiva anclas históricas, fechas históricas y reglas enciclopédicas."""
    if channel_cfg is None:
        return False
    mode = normalize_channel_mode(getattr(channel_cfg, "channel_mode", None))
    if mode == "confesiones_venganza":
        return True
    script_cfg = getattr(channel_cfg, "script", None)
    return bool(getattr(script_cfg, "disable_historical_anchors", False))


def detect_confession_historical_intrusion(text: str) -> list[str]:
    """Detecta datos históricos, geopolíticos o enciclopédicos inyectados en una confesión personal."""
    if not text:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _CONFESSION_HISTORICAL_INTRUSION_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            key = val.casefold()
            if key and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


def detect_confession_spatial_transition_jump(text: str) -> list[str]:
    """Detecta saltos espaciales bruscos (ej. arranca por chat/mensaje y salta a 'la miré a los ojos' sin transición)."""
    if not text:
        return []
    if (
        _CONFESSION_REMOTE_MEDIUM_RE.search(text)
        and _CONFESSION_FACE_TO_FACE_JUMP_RE.search(text)
        and not _CONFESSION_PHYSICAL_TRANSITION_RE.search(text)
    ):
        m = _CONFESSION_FACE_TO_FACE_JUMP_RE.search(text)
        return [m.group(0).strip()] if m else ["salto presencial sin transición"]
    return []


_CONFESSION_LITERARY_PROSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[áa]cido\s+corrosivo(?:\s+en\s+(?:mi|el|su)\s+est[oó]mago)?\b", re.IGNORECASE),
    re.compile(r"\btestig[oa]s?\s+mud[oa]s?\b", re.IGNORECASE),
    re.compile(r"\b(?:plan\s+)?meticulosamente\s+orquestad[oa]\b", re.IGNORECASE),
    re.compile(r"\bsuspiro\s+amargo\b", re.IGNORECASE),
    re.compile(r"\besta\s+maldici[oó]n\b", re.IGNORECASE),
    re.compile(r"\bveneno\s+silencioso\b", re.IGNORECASE),
    re.compile(r"\bsonrisa\s+maquiav[eé]lica\b", re.IGNORECASE),
    re.compile(r"\bmirada\s+g[eé]lida\b", re.IGNORECASE),
    re.compile(r"\bel\s+silencio\s+cortaba\s+el\s+aire\b", re.IGNORECASE),
    re.compile(r"\barquitect[oa]\s+de\s+(?:mi|su)\s+(?:propia\s+)?venganza\b", re.IGNORECASE),
    re.compile(r"\bcoraz[oó]n\s+(?:destrozado|roto|hecho)\s+(?:en\s+)?mil\s+pedazos\b", re.IGNORECASE),
    re.compile(r"\bpu[ñn]al\s+(?:clavado\s+)?en\s+la\s+espalda\b", re.IGNORECASE),
    re.compile(r"\bel\s+peso\s+del\s+mundo\s+sobre\s+(?:mis|sus)\s+hombros\b", re.IGNORECASE),
    re.compile(r"\bl[áa]grimas\s+de\s+fuego\b", re.IGNORECASE),
    re.compile(r"\bnudo\s+de\s+acero\b", re.IGNORECASE),
    re.compile(r"\buna\s+tormenta\s+se\s+gestaba\b", re.IGNORECASE),
    re.compile(r"\beco\s+ensordecedor\b", re.IGNORECASE),
    re.compile(r"\bdaga\s+invisible\b", re.IGNORECASE),
)

_CONFESSION_SPAIN_REGIONALISM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bordenador(?:es)?\b", re.IGNORECASE),
    re.compile(r"\bcoche(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bvosotr[oa]s\b", re.IGNORECASE),
    re.compile(r"\bvuestr[oa]s?\b", re.IGNORECASE),
    re.compile(r"\bm[oó]vil(?:es)?\b", re.IGNORECASE),
    re.compile(r"\bgilipollas\b", re.IGNORECASE),
    re.compile(r"\bjoder\b", re.IGNORECASE),
    re.compile(r"\bhostia(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bchaval(?:es|a|as)?\b", re.IGNORECASE),
    re.compile(r"\bcurro\b", re.IGNORECASE),
    re.compile(r"\bpisito\b", re.IGNORECASE),
    re.compile(
        r"\b(?:sab[eé]is|ten[eé]is|pod[eé]is|quer[eé]is|hac[eé]is|dec[ií]s|est[aá]is|sois|hab[eé]is|ven[ií]s|volv[eé]is)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:Madrid|Barcelona|Sevilla|Bilbao|M[aá]laga|Zaragoza)\b"),
)

# Salto temporal que abre una Actualización: "dos semanas después", "tres meses más tarde", "al mes siguiente".
_CONFESSION_TIME_JUMP = (
    r"(?:(?:apenas|casi|solo|como|unos|unas)\s+)?(?:"
    r"(?:(?:un\s+par\s+de|un|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|varios|varias|algunos|algunas|pocos|pocas|\d+)"
    r"\s+)?(?:d[ií]as?|semanas?|mes(?:es)?|años?)\s+(?:despu[eé]s|m[aá]s\s+tarde|luego)"
    r"|(?:despu[eé]s\s+de|al\s+cabo\s+de|pasad[oa]s|pasaron|tras)\s+(?:casi\s+)?\w+\s+(?:d[ií]as?|semanas?|mes(?:es)?|años?)"
    r"|(?:al|a\s+la)\s+(?:mes|semana|año)\s+siguiente)\b"
)
_CONFESSION_UPDATE_NOUN = r"actualizaci[oó]n"
# Encabezado de Actualización al inicio de un párrafo u oración, con o sin numeración, tilde o Markdown.
_CONFESSION_EXPLICIT_UPDATE_RE = re.compile(
    r"(?:(?<=^)|(?<=\n)|(?<=\r)|(?<=[.!?…]\s)|(?<=[.!?…]\"\s)|(?<=[.!?…]”\s)|(?<=[.!?…]»\s)|(?<=\"[.!?…]\s))"
    r"[ \t]*(?:[*_#>•-]+[ \t]*)?"
    r"(?:"
    rf"(?P<ordinal>primera|segunda|tercera|[uú]ltima|nueva)\s+{_CONFESSION_UPDATE_NOUN}\b(?:\s+(?:final\b|\d+))?"
    r"(?!\s+(?:de|del|que|en|a|al|para|con|sobre)\b)"
    rf"|{_CONFESSION_UPDATE_NOUN}\s*(?P<suffix>final\b|\d+)"
    rf"|{_CONFESSION_UPDATE_NOUN}(?=\s*[*_]*\s*[:.,(—–-]|\s+{_CONFESSION_TIME_JUMP})"
    r")"
    r"(?:[ \t]*[*_]*[ \t]*[:.,—–-])?",
    re.IGNORECASE | re.MULTILINE,
)
_CONFESSION_PARAGRAPH_TIME_JUMP_RE = re.compile(rf"\s*[¿¡]?{_CONFESSION_TIME_JUMP}", re.IGNORECASE)


def find_confession_update_markers(text: str) -> list[re.Match[str]]:
    """Encuentra marcadores explícitos de Actualización sin doble conteo de marcadores adyacentes."""
    if not text:
        return []
    raw_matches = list(_CONFESSION_EXPLICIT_UPDATE_RE.finditer(text))
    deduped: list[re.Match[str]] = []
    for m in raw_matches:
        if deduped:
            between = text[deduped[-1].end() : m.start()]
            # Si dos marcadores están pegados o separados solo por puntuación/espacios, cuentan como 1 transición
            if not re.search(r"\w", between, re.UNICODE):
                continue
        deduped.append(m)
    return deduped


def detect_confession_literary_prose(text: str) -> list[str]:
    """Detecta prosa literaria o metáforas melodramáticas de IA prohibidas en `confesiones_venganza`."""
    if not text:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _CONFESSION_LITERARY_PROSE_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            key = val.casefold()
            if key and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


# Relleno ambiental: no avanza el conflicto, la evidencia ni la consecuencia (caso real `20270101_003`).
_FILLER_WEATHER_CLAUSE_RE = re.compile(
    r"(?:hac[ií]a|hace)\s+(?:mucho\s+|un\s+|algo\s+de\s+)?(?:sol|fr[ií]o|calor|viento|fresco|buen\s+tiempo|d[ií]a\s+\w+)\b"
    r"|(?:el|un|una|la)\s+(?:aire|cielo|sol|viento|brisa|clima|luna|lluvia|neblina)\s+(?:\w+\s+)?"
    r"(?:estaba|era|brillaba|soplaba|entraba|ca[ií]a|golpeaba|se\s+sent[ií]a|luc[ií]a|acariciaba)\b"
    r"|(?:llov[ií]a|lloviznaba|nevaba)\b|(?:la|una)\s+(?:ma[ñn]ana|tarde|noche)\s+(?:estaba|era)\s+"
    r"(?:fresca|fr[ií]a|c[áa]lida|soleada|gris|lluviosa|hermosa|tranquila)\b",
    re.IGNORECASE,
)
_FILLER_SCENERY_RE = re.compile(
    r"\b(?:huel[ea]n?|ol[ií]an?|olor|aroma)\s+(?:\w+\s+)?a\s+(?:\w+\s+)?(?:canela|madera|caf[eé]|pan|jazm[ií]n|lavanda|vainilla|"
    r"flores|naftalina|tierra\s+mojada|libros?|lluvia|hogar|infancia)(?:\s+(?:y|e)\s+\w+(?:\s+\w+)?)?"
    r"|\b(?:como\s+)?(?:sacad[oa]s?\s+)?de\s+(?:una\s+)?postal\b|\bcalles\s+empedradas\b|\bcasas\s+antiguas\b"
    r"|\bluz\s+del\s+(?:atardecer|amanecer)\b",
    re.IGNORECASE,
)
_FILLER_FAMILY_HOUSE_RE = re.compile(
    r"\bmis?\s+(?:bis)?abuel[oa]s?\s+l[oa]s?\s+(?:construy|levant|plant|hered|compr)\w+(?:\s+despu[eé]s\s+de\s+[^,;.]+?(?=\s+y\s|[,;.]|$))?"
    r"|\bvolver\s+del\s+frente\b|\bmi\s+casa\s+(?:\w+\s+){0,2}?es\s+(?:\w+\s+){0,2}?antigua\b"
    r"(?:,?\s+(?:que\s+)?hered\w+\s+de\s+mis?\s+\w+)?",
    re.IGNORECASE,
)
# Si la casa o la herencia son el conflicto, la historia de la casa sí es trama.
_FAMILY_HOUSE_PLOT_RE = re.compile(
    r"\b(?:casas?|herencias?|hered\w+|abuel[oa]s?|propiedad(?:es)?|terrenos?|escrituras?|inmuebles?)\b", re.IGNORECASE
)
_FILLER_TIME_ANCHOR_RE = re.compile(
    r"(?:era|fue)\s+(?:(?:un|una|el|la|ese|esa|de)\s+)?(?:lunes|martes|mi[eé]rcoles|jueves|viernes|s[áa]bado|domingo|ma[ñn]ana|tarde|noche)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConfessionFiller:
    """Oración con relleno ambiental. `trimmed` es lo que queda sin él, o `None` si está mezclado con un hecho."""

    sentence: str
    samples: tuple[str, ...]
    trimmed: str | None


def confession_plot_text(title: str, cast_bible: Any | None) -> str:
    """Título y bien en disputa: lo que decide si la historia de una casa es trama o relleno."""
    return f"{title} {getattr(cast_bible, 'core_asset_or_conflict', '') or ''}"


def find_confession_filler(text: str, *, plot_text: str = "") -> list[ConfessionFiller]:
    """Oraciones narradas con clima, olores, paisaje o historia familiar que no afectan la trama.

    El clima solo cuenta si la oración no dice otra cosa: "Llovía cuando me echó" se conserva. El diálogo no se mira.
    """
    scenery = [_FILLER_SCENERY_RE]
    if not _FAMILY_HOUSE_PLOT_RE.search(plot_text):
        scenery.append(_FILLER_FAMILY_HOUSE_RE)
    found: list[ConfessionFiller] = []
    for sentence in split_sentences_safe(text or ""):
        if re.search(r"[\"“«]", sentence):
            continue
        clauses = [c.strip(" .!?…") for c in re.split(r"[,;]\s*|\s+y\s+(?=\S)", sentence) if c.strip(" .!?…")]
        # "La noche estaba tranquila hasta que llegó" ya cuenta un hecho.
        weather = [
            c
            for c in clauses
            if _FILLER_WEATHER_CLAUSE_RE.match(c)
            and len(c.split()) <= 8
            and not re.search(r"\b(?:que|cuando|mientras|porque|pero|aunque|para)\b", c, re.IGNORECASE)
        ]
        hits = [m.group(0).strip() for pattern in scenery for m in pattern.finditer(sentence)]
        anchors = [c for c in clauses if _FILLER_TIME_ANCHOR_RE.match(c) and len(c.split()) <= 7]
        # "Entré con Laura por las calles empedradas" trae un hecho: la descripción tiene que ocupar casi toda la cláusula.
        hit_words = set(" ".join(hits).split())
        filler = [
            c for c in clauses if c in weather or sum(w in hit_words for w in c.split()) >= 0.6 * len(c.split())
        ]
        facts = [c for c in clauses if c not in filler and c not in anchors]
        if not hits and (not weather or facts):
            continue
        found.append(
            ConfessionFiller(
                sentence=sentence,
                samples=tuple(dict.fromkeys(hits or weather)),
                trimmed=None if facts else (f"{anchors[0]}." if anchors else ""),
            )
        )
    return found


def trim_confession_filler(text: str, *, plot_text: str = "", drop_mixed: bool = False) -> str:
    """Quita las oraciones que son solo relleno ambiental. Las que lo mezclan con un hecho quedan para la reparación.

    Con `drop_mixed` (último recurso) también quita las mezcladas, salvo que lleven un nombre propio o una cifra.
    """
    result = text
    for item in find_confession_filler(text, plot_text=plot_text):
        replacement = item.trimmed
        if replacement is None:
            if not drop_mixed or re.search(r"\d|(?<=\s)[A-ZÁÉÍÓÚÑ]", item.sentence):
                continue
            replacement = ""
        pattern = re.escape(item.sentence) + ("" if replacement else r"[ \t]*")
        result = re.sub(pattern, lambda _m, new=replacement: new, result, count=1)
    if result == text:
        return text
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", result)).strip()


def detect_spain_regionalisms(text: str) -> list[str]:
    """Detecta modismos, pronombres, verbos o ciudades de España incompatibles con español latino neutro."""
    if not text:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _CONFESSION_SPAIN_REGIONALISM_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            key = val.casefold()
            if key and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


def detect_confession_missing_opening_question(
    scenes: Sequence[Any],
    *,
    test_mode: bool = False,
    aita_phrase: str = "¿Soy el malo",
) -> tuple[int, str] | None:
    """Verifica que la primera oración de la Escena 1 sea una pregunta directa de apertura (estilo AITA)."""
    if test_mode or not scenes:
        return None
    first_scene = scenes[0]
    sid = int(getattr(first_scene, "scene_id", 1))
    text = str(getattr(first_scene, "narration_text", "") or "").strip()
    if not text:
        return None
    first_sent = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    if "?" in first_sent:
        return None
    return (
        sid,
        (
            f"Escena {sid}: la primera oración debe ser una pregunta directa de apertura estilo AITA "
            f"(ej. '{aita_phrase} por [lo que hice]?')."
        ),
    )


_OPENING_SENTENCE_RE = re.compile(r"\S.*?(?:[.!?…]+[\"”»']*(?=\s|$)|$)", re.DOTALL)
_AITA_QUESTION_RE = re.compile(r"\bsoy\s+(?:yo\s+)?(?:el|la)\s+mal[oa]\b")
_OPENING_OVERLAP_STOPWORDS = frozenset({"para", "como", "cuando", "donde", "desde", "hasta", "despues", "antes", "porque"})
_OPENING_OVERLAP_MIN_SHARED = 3
_OPENING_OVERLAP_MIN_RATIO = 0.6


def confession_openings_restate(first: str, second: str) -> bool:
    """Indica si dos frases de apertura plantean la misma pregunta o premisa (ambas AITA, o casi el mismo contenido)."""
    norm_a, norm_b = _strip_accents_lower_guard(first), _strip_accents_lower_guard(second)
    if _AITA_QUESTION_RE.search(norm_a) and _AITA_QUESTION_RE.search(norm_b):
        return True
    words_a, words_b = (
        {w for w in re.findall(r"\w+", t) if len(w) >= 4} - _OPENING_OVERLAP_STOPWORDS for t in (norm_a, norm_b)
    )
    shared = len(words_a & words_b)
    return shared >= _OPENING_OVERLAP_MIN_SHARED and shared / min(len(words_a), len(words_b)) >= (
        _OPENING_OVERLAP_MIN_RATIO
    )


def dedupe_confession_opening_hook(text: str, *, title: str = "") -> str:
    """Deja un único gancho al inicio de la Escena 1 de `confesiones_venganza`.

    El gancho es la primera pregunta dentro de las 3 primeras oraciones. Se quitan las preguntas siguientes que la
    reformulan y, antes de ella, el título leído o la premisa repetida. El resto de la narración no se toca.
    """
    spans = [m.span() for _, m in zip(range(4), _OPENING_SENTENCE_RE.finditer(text or ""))]
    sentences = [text[start:end] for start, end in spans]
    hook_idx = next((i for i, sent in enumerate(sentences[:3]) if "?" in sent), None)
    if hook_idx is None:
        return text
    hook = sentences[hook_idx]
    drop = [
        i
        for i, sent in enumerate(sentences)
        if i != hook_idx
        and (i < hook_idx or "?" in sent)
        and (
            confession_openings_restate(sent, hook)
            or (i < hook_idx and bool(title) and confession_openings_restate(sent, title))
        )
    ]
    result = text
    for i in reversed(drop):
        start, end = spans[i]
        if i == 0:
            result = result[end:].lstrip()
        else:
            result = result[:start].rstrip(" ") + (" " if result[start - 1] == " " else "") + result[end:].lstrip(" ")
    return re.sub(r"\n{3,}", "\n\n", result) if drop else text


# Cita que cierra la pregunta (`¿... me dijo: "Eres reemplazable"?`): el TTS la lee con entonación interrogativa.
_HOOK_QUOTE_IN_QUESTION_RE = re.compile(
    r'¿(?P<head>[^¿?"]{8,}?)(?P<tag>\[VOZ_\w+\]\s*)?"(?P<quote>[^"¿?\n]{2,})"\s*[.,]?\s*\?'
)
_HOOK_SPEECH_RE = re.compile(
    r"\b(?:me|nos|le|les)?\s*(?:dijo|dijeron|grit[oó]|gritaron|solt[oó]|respondi[oó]|contest[oó]|escribi[oó]|repiti[oó]|"
    r"dijeran?|gritaran?|soltara|respondiera|contestara|escribiera|llamaran?|"
    r"asegur[oó]|anunci[oó]|llam[oó]|mand[oó]|confes[oó]|susurr[oó]|lanz[oó])\b[^\"]{0,60}$",
    re.IGNORECASE,
)
_HOOK_CONNECTOR_RE = re.compile(
    r",?\s+(?:(?P<after>despu[eé]s\s+de\s+que)|cuando|porque|donde|mientras|ya\s+que|y(?=,|\s+(?:me|nos|le|les|luego|despu[eé]s|entonces|en|"
    r"delante|frente|encima|al|ese|esa|esta|este)\b))\s*,?\s+|,?\s+y,\s+",
    re.IGNORECASE,
)


def find_hook_quote_in_question(text: str) -> re.Match[str] | None:
    """Pregunta del gancho (3 primeras oraciones) que termina en una cita declarativa. Espera comillas `"..."`."""
    match = _HOOK_QUOTE_IN_QUESTION_RE.search(text or "")
    if match is None or len(re.findall(r"[.!?…]+[\"”»]*\s", text[: match.start()])) >= 3:
        return None
    # `¿Soy el malo por llamarlo "ladrón"?` no cita a nadie: es una palabra entre comillas dentro de la pregunta.
    is_speech = match["head"].rstrip().endswith(":") or _HOOK_SPEECH_RE.search(match["head"])
    return match if is_speech or len(match["quote"].split()) >= 3 else None


def move_hook_quote_out_of_question(text: str) -> str:
    """Cierra la pregunta del gancho antes de la cita: `¿...? Me dijo: "Eres reemplazable".`

    Si la oración no se puede partir sin reescribirla (ej. "por renunciar al oírlo decir"), devuelve el texto igual y el
    gate pide la reparación.
    """
    unified = normalize_spanish_dialogue_quotes(text or "")
    match = find_hook_quote_in_question(unified)
    if match is None:
        return text
    head = match["head"]
    speech = _HOOK_SPEECH_RE.search(head)
    if speech is None:
        return text
    for connector in reversed(list(_HOOK_CONNECTOR_RE.finditer(head, 0, speech.start() + 1))):
        question = head[: connector.start()].rstrip(" ,;:")
        clause = head[connector.end() :].strip().rstrip(" ,;:")
        if len(question.split()) < 5 or not clause or re.match(r"(?:que|a|de)\b", clause, re.IGNORECASE):
            continue
        if connector["after"]:
            clause = f"Fue después de que {clause}"
        quote = match["quote"].strip()
        ending = "" if quote[-1] in ".!…" else "."
        opening = f'{clause[0].upper()}{clause[1:]}: {match["tag"] or ""}"{quote}"{ending}'
        return f"{unified[: match.start()]}¿{question}? {opening}{unified[match.end() :]}"
    return text


def resolve_confession_act4_index(total_scenes: int) -> int:
    """Índice 0-based de la escena del Acto 4: la penúltima si hay `narrator_outro` (>= 6 escenas) o la última."""
    return total_scenes - 2 if total_scenes >= 6 else total_scenes - 1


ConfessionSceneRole = Literal["apertura", "acto_1", "acto_2", "acto_3", "acto_4", "narrator_outro"]


def resolve_confession_scene_role(pos: int, total_scenes: int) -> ConfessionSceneRole:
    """Función narrativa de la escena en posición 0-based `pos`.

    Única fuente de verdad para el redactor, la expansión, el QA gate y la auto-reparación. Con menos de
    5 escenas (`--test-mode`) no hay Acto 4: los bloques siguen el orden Apertura, Acto 1, Acto 2, Acto 3.
    """
    if pos <= 0:
        return "apertura"
    if pos == 1:
        return "acto_1"
    if total_scenes >= 5:
        act4_pos = resolve_confession_act4_index(total_scenes)
        if pos == act4_pos:
            return "acto_4"
        if pos > act4_pos:
            return "narrator_outro"
        return "acto_3" if pos == act4_pos - 1 else "acto_2"
    return "acto_2" if pos == 2 else "acto_3"


def get_confession_act4_scene_indices(scenes: Sequence[Any]) -> list[int]:
    """Índices 0-based de las escenas (o bloques) del Acto 4; nunca incluye `narrator_outro`.

    Única fuente de verdad para el redactor, el QA gate y las reparaciones: las actualizaciones se piden, se auditan y
    se reparan en la misma escena. El Acto 4 ocupa siempre una sola. Lista vacía con menos de 5 escenas (`--test-mode`).
    """
    total = len(scenes)
    return [pos for pos in range(total) if resolve_confession_scene_role(pos, total) == "acto_4"]


# Presupuesto de palabras por función (suma 3.200, el `target_words` del canal) y peso del diálogo directo en cada
# una respecto de `min_dialogue_ratio`. Con los pesos, cumplir cada escena deja el guion ~2 puntos sobre el mínimo:
# la apertura y el cierre casi no llevan diálogo y lo tienen que compensar los Actos 2 a 4.
_CONFESSION_ROLE_WORD_WEIGHTS: dict[ConfessionSceneRole, int] = {
    "apertura": 200,
    "acto_1": 500,
    "acto_2": 900,
    "acto_3": 700,
    "acto_4": 700,
    "narrator_outro": 200,
}
_CONFESSION_ROLE_DIALOGUE_WEIGHTS: dict[ConfessionSceneRole, float] = {
    "apertura": 0.0,
    "acto_1": 0.5,
    "acto_2": 1.6,
    "acto_3": 1.4,
    "acto_4": 1.2,
    "narrator_outro": 0.0,
}


def resolve_confession_scene_word_budgets(total_scenes: int, target_words: int) -> list[int]:
    """Reparte `target_words` entre las escenas según su función narrativa (apertura y cierre breves, conflicto largo)."""
    roles = [resolve_confession_scene_role(pos, total_scenes) for pos in range(total_scenes)]
    weights = [_CONFESSION_ROLE_WORD_WEIGHTS[role] / roles.count(role) for role in roles]
    scale = target_words / sum(weights) if weights else 0.0
    return [max(50, round(weight * scale)) for weight in weights]


def resolve_confession_scene_dialogue_target(role: ConfessionSceneRole, min_dialogue_ratio: float) -> float:
    """Proporción de diálogo que debe buscar una escena para que el guion completo alcance `min_dialogue_ratio`."""
    return min(0.6, _CONFESSION_ROLE_DIALOGUE_WEIGHTS[role] * min_dialogue_ratio)


@dataclass(frozen=True)
class ConfessionPlotIssue:
    """Fallo de trama de `confesiones_venganza`: desenlace adelantado o repetido, rol que contradice la Cast Bible, un
    mismo nombre en dos roles o un fallo de la auditoría de `src/confession_coherence.py`."""

    category: Literal[
        "confession_premature_resolution",
        "confession_repeated_outcome",
        "confession_role_contradiction",
        "confession_entity_collision",
        "confession_gender_mismatch",
        "confession_hook_repetition",
        "confession_illogical_hook",
        "confession_abrupt_introduction",
        "confession_cliche_company",
        "confession_unintroduced_character",
        "confession_channel_contradiction",
        "confession_ambiguous_event",
        "confession_broken_dialogue",
    ]
    scene_id: int
    message: str
    samples: tuple[str, ...]
    severity: Literal["error", "warning"] = "error"


# Los patrones de trama se aplican sobre oraciones sin acentos, en minúsculas y sin diálogo citado: una amenaza
# ("te vas a quedar en la calle") o la pregunta de apertura no son un desenlace narrado.
_CONFESSION_OUTCOME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "el antagonista renuncia a la propiedad en disputa",
        re.compile(
            r"\b(?:renuncio|renunciaron|ha\s+renunciado|habia\s+renunciado)\b(?:\s+\w+){0,2}?\s+a\s+(?:\w+\s+){0,3}?"
            r"(?:derechos?|parte|propiedad|departamento|casa|herencia|custodia|acciones|escritura)\b"
            r"|\b(?:firmo|firmaron|firmamos|formalizo|formalizar|formalizamos)\b(?:\s+\w+){0,4}?\s+renuncia\b"
            r"|\bcedio\s+(?:\w+\s+){0,2}?(?:derechos|parte)\b"
            r"|\b(?:casa|departamento|negocio|empresa)\s+(?:ya\s+)?(?:es\s+mi[oa]|quedo\s+a\s+mi\s+nombre)\b"
        ),
    ),
)
# También son consecuencias, pero aparecen en antecedentes legítimos ("perdió su trabajo y yo pagué todo"): antes del
# Acto 4 solo cuentan junto a una señal de cierre en la misma oración.
_CONFESSION_RUIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "el antagonista pierde su trabajo",
        re.compile(
            r"\bperdio\s+(?:\w+\s+){0,2}?(?:trabajo|empleo|puesto)\b|\b(?:la|lo|los)\s+(?:despidieron|echaron\s+del?\s+trabajo)\b"
        ),
    ),
    (
        "el antagonista pierde su casa o su dinero",
        re.compile(
            r"\bperdio\s+(?:\w+\s+){0,2}?(?:casa|departamento|credito|todo|negocio|empresa|licencia)\b"
            r"|\b(?:la|lo|los)\s+desalojaron\b|\b(?:le|les)\s+embargaron\b|\ben\s+(?:la\s+)?bancarrota\b"
            r"|\bse\s+quedo\s+(?:sin\s+nada|sol[oa]|en\s+la\s+calle)\b"
            r"|\btermino\s+(?:sol[oa]|arruinad[oa]|endeudad[oa]|en\s+la\s+calle)\b"
        ),
    ),
    (
        "se firma el divorcio",
        re.compile(r"\b(?:firmo|firme|firmamos|salio)\s+(?:\w+\s+){0,3}?divorcio\b"),
    ),
)
_CONFESSION_CLOSING_CUE_RE = re.compile(
    r"\b\w+\s+(?:semanas|meses|anos)\s+despues\b(?!\s+de\b)|\bal\s+final\b|\bfinalmente\b|\bdesde\s+entonces\b"
    r"|\bcon\s+el\s+tiempo\b|\bhoy\b"
)
_CONFESSION_DEFINITIVE_CLOSURE_RE = re.compile(
    r"\bno\s+he\s+(?:vuelto\s+a\s+(?:verl|hablar|saber)|tenido\s+(?:mas\s+)?(?:contacto|noticias))"
    r"|\b(?:no|nunca)\s+(?:mas\s+)?(?:l[aoe]s?\s+)?volvi\s+a\s+(?:verl[ao]s?\b|hablarle|contactarl[ao]|hablar\s+con\b|saber\s+de\b)"
    r"|\b(?:no|nunca)\s+(?:mas\s+)?l[ao]s?\s+volvi\s+a\s+ver\b"
    r"|\bcorte\s+todo\s+(?:el\s+)?contacto\b"
    r"|\bsupere\s+todo\b"
    r"|\bme\s+alegr[eo]\s+de\s+haber\s+terminado\s+con\b"
    r"|\brecupere\s+mi\s+(?:paz|vida)\b|\brehice\s+mi\s+vida\b|\bcerre\s+(?:esa|esta|aquella)\s+etapa\b"
    r"|\b(?:hoy|ahora)\s+(?:vivo|estoy)\s+(?:tranquil[oa]|en\s+paz|feliz)\b"
    r"|\b(?:el\s+karma|la\s+justicia)\s+(?:\w+\s+){0,3}?(?:llego|hizo|cobro|alcanzo|se\s+encargo)\b"
    r"|\brecibio\s+(?:su\s+merecido|lo\s+que\s+(?:se\s+)?merecia)\b"
    r"|\basi\s+(?:fue\s+como\s+)?termino\s+(?:todo|mi\s+matrimonio|nuestra\s+relacion|la\s+historia)\b"
    r"|\bfue\s+la\s+ultima\s+vez\s+que\s+l[ao]s?\s+vi\b"
)
_CONFESSION_STRIKE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "el narrador entrega las pruebas a terceros",
        re.compile(
            r"\b(?:envie|mande|reenvie|entregue|mostre|publique)\b(?:\s+\w+){0,4}?\s+"
            r"(?:pruebas?|capturas?|chats?|carpeta|archivos?|audios?|videos?|fotos?|documentos?|correos|mensajes)\b"
            r"(?:\s+\w+){0,4}?\s+(?:a|al|en)\s+(?:\w+\s+)?"
            r"(?:padres|papas|mama|papa|suegros?|familia|jefes?|jefa|trabajo|empresa|esposo|esposa|policia|fiscalia|redes|grupo)\b"
        ),
    ),
    (
        "el narrador cancela pagos, cuentas o la boda",
        re.compile(
            r"\bcancele\s+(?:\w+\s+){0,3}?(?:boda|tarjetas?|cuentas?|fondo|credito|debitos|contrato|transferencias?|hipoteca|pagos?)\b"
        ),
    ),
    (
        "el narrador denuncia o demanda",
        re.compile(
            r"\b(?:l[ao]s?\s+(?:denuncie|demande)|(?:denuncie|demande)\s+a|(?:presente|puse)\s+(?:la|una)\s+(?:denuncia|demanda))\b"
        ),
    ),
    (
        "el narrador echa al antagonista",
        re.compile(
            r"\bl[ao]s?\s+(?:eche|desaloje)\b|\bdesaloje\s+a\b|\bcambie\s+(?:la|las)\s+(?:cerraduras?|chapas?)\b"
        ),
    ),
    (
        "el narrador vende la propiedad en disputa",
        re.compile(r"\bvendi\s+(?:la|el|mi|nuestra|nuestro)\s+(?:parte\s+del?\s+(?:la\s+)?)?(?:casa|departamento|negocio|empresa)\b"),
    ),
)
_CONFESSION_NEGATION_TAIL_RE = re.compile(r"\b(?:no|nunca|jamas|sin)\s+(?:\w+\s+){0,2}$")
# Retomar un hecho en una subordinada ("cuando cancelé las tarjetas...") es continuidad, no volver a contarlo.
_CONFESSION_BACK_REFERENCE_TAIL_RE = re.compile(
    r"\b(?:cuando|que|porque|aunque|como|mientras|donde)\s+(?:\w+\s+){0,3}$"
)
# Un mensaje citado sin comillas ("No he tenido noticias tuyas") le habla a alguien: no es el cierre del narrador.
_CONFESSION_ADDRESSED_TO_YOU_RE = re.compile(r"\b(?:tu|tuy[oa]s?|te|ti|contigo)\b")
_CONFESSION_REPEATED_OUTCOME_ERROR_SCENES = 3


def _confession_narrated_sentences(text: str) -> list[tuple[str, str]]:
    """Oraciones narradas como hechos, en pares `(original, normalizada)`: sin diálogo citado ni preguntas."""
    unquoted = _CONFESSION_DIRECT_QUOTE_RE.sub(" ", normalize_spanish_dialogue_quotes(text or ""))
    sentences = (sent.strip() for sent in re.split(r"(?<=[.!?…])\s+|\n+", unquoted))
    return [(sent, _strip_accents_lower_guard(sent)) for sent in sentences if sent and "?" not in sent]


def _confession_narrated_events(text: str) -> dict[str, tuple[str, bool]]:
    """Golpes y desenlaces que la escena narra como hechos: `{evento: (oración, tiene_señal_de_cierre)}`."""
    events: dict[str, tuple[str, bool]] = {}
    for original, norm in _confession_narrated_sentences(text):
        for label, pattern in (*_CONFESSION_OUTCOME_PATTERNS, *_CONFESSION_RUIN_PATTERNS, *_CONFESSION_STRIKE_PATTERNS):
            for match in pattern.finditer(norm):
                head = norm[: match.start()]
                if _CONFESSION_NEGATION_TAIL_RE.search(head) or _CONFESSION_BACK_REFERENCE_TAIL_RE.search(head):
                    continue
                has_cue = bool(_CONFESSION_CLOSING_CUE_RE.search(norm))
                if label not in events or (has_cue and not events[label][1]):
                    events[label] = (original, has_cue)
                break
    return events


def describe_confession_narrated_events(text: str) -> list[str]:
    """Etiquetas de los golpes y desenlaces ya narrados en `text`, para el resumen de continuidad de los prompts."""
    return list(_confession_narrated_events(text))


def _clip_sample(sentence: str, max_words: int = 14) -> str:
    return " ".join(sentence.split()[:max_words]).strip(" ,;:")


def find_confession_premature_resolution(text: str, role: ConfessionSceneRole) -> list[tuple[str, str]]:
    """Pares `(qué_adelanta, oración)` que revelan el desenlace en una escena anterior al Acto 4.

    En la apertura también cuenta ejecutar la venganza; desde el Acto 1 solo las consecuencias y cierres definitivos.
    """
    if role in ("acto_4", "narrator_outro"):
        return []
    needs_cue = {label for label, _pattern in _CONFESSION_RUIN_PATTERNS}
    strikes = {label for label, _pattern in _CONFESSION_STRIKE_PATTERNS}
    hits = [
        (label, sentence)
        for label, (sentence, has_cue) in _confession_narrated_events(text).items()
        if (label not in needs_cue or has_cue) and (label not in strikes or role == "apertura")
    ]
    hits += [
        ("cierre definitivo de la historia", original)
        for original, norm in _confession_narrated_sentences(text)
        if _CONFESSION_DEFINITIVE_CLOSURE_RE.search(norm) and not _CONFESSION_ADDRESSED_TO_YOU_RE.search(norm)
    ]
    return hits


def detect_confession_premature_resolution(
    scenes: Sequence[Any],
    *,
    test_mode: bool = False,
) -> list[ConfessionPlotIssue]:
    """Detecta escenas anteriores al Acto 4 que ya cuentan la venganza, el karma final o un cierre definitivo.

    Complementa a `detect_confession_misplaced_updates`, que solo ve el marcador explícito "Actualización".
    """
    if test_mode or len(scenes) < 5:
        return []
    act4_pos = get_confession_act4_scene_indices(scenes)[-1]
    act4_sid = int(getattr(scenes[act4_pos], "scene_id", act4_pos + 1))
    issues: list[ConfessionPlotIssue] = []
    for pos, sc in enumerate(scenes[:act4_pos]):
        hits = find_confession_premature_resolution(
            str(getattr(sc, "narration_text", "") or ""), resolve_confession_scene_role(pos, len(scenes))
        )
        if not hits:
            continue
        sid = int(getattr(sc, "scene_id", pos + 1))
        details = "; ".join(f"{label}: '{_clip_sample(sentence)}'" for label, sentence in hits[:3])
        issues.append(
            ConfessionPlotIssue(
                category="confession_premature_resolution",
                scene_id=sid,
                message=(
                    f"Escena {sid}: adelanta el desenlace antes del Acto 4 ({details}). Elimina esas oraciones y "
                    f"cierra con el conflicto abierto; ese desenlace se cuenta recién en la Escena {act4_sid}."
                ),
                samples=tuple(dict.fromkeys(_clip_sample(sentence) for _label, sentence in hits))[:5],
            )
        )
    return issues


def detect_confession_repeated_outcomes(
    scenes: Sequence[Any],
    *,
    test_mode: bool = False,
) -> list[ConfessionPlotIssue]:
    """Detecta el mismo golpe o desenlace vuelto a contar en varias escenas, aunque cambie la redacción.

    Las consecuencias pertenecen siempre al Acto 4; un golpe, al Acto 4 si lo narra o a la primera escena que lo
    cuenta. Con 3 o más escenas es error en las demás; con 2 es un aviso, salvo el comentario del cierre, que puede
    mencionarlo una vez. Lo que ya reporta `detect_confession_premature_resolution` no se duplica.
    """
    if test_mode or len(scenes) < 5:
        return []
    act4_pos = get_confession_act4_scene_indices(scenes)[-1]
    by_event: dict[str, list[tuple[int, str]]] = {}
    for pos, sc in enumerate(scenes):
        for label, (sentence, _cue) in _confession_narrated_events(str(getattr(sc, "narration_text", "") or "")).items():
            by_event.setdefault(label, []).append((pos, sentence))

    def _sid(pos: int) -> int:
        return int(getattr(scenes[pos], "scene_id", pos + 1))

    strikes = {label for label, _pattern in _CONFESSION_STRIKE_PATTERNS}
    premature = {
        (pos, label)
        for pos in range(act4_pos)
        for label, _sentence in find_confession_premature_resolution(
            str(getattr(scenes[pos], "narration_text", "") or ""), resolve_confession_scene_role(pos, len(scenes))
        )
    }
    issues: list[ConfessionPlotIssue] = []
    for label, hits in by_event.items():
        positions = [pos for pos, _sentence in hits]
        if len(hits) < 2 or (len(hits) == 2 and positions[1] > act4_pos):
            continue
        owner = act4_pos if act4_pos in positions or label not in strikes else positions[0]
        for pos, sentence in hits:
            if pos == owner or (pos, label) in premature:
                continue
            issues.append(
                ConfessionPlotIssue(
                    category="confession_repeated_outcome",
                    scene_id=_sid(pos),
                    message=(
                        f"Escena {_sid(pos)}: vuelve a contar un hecho que corresponde a la Escena {_sid(owner)} "
                        f"({label}; aparece en las escenas {', '.join(str(_sid(p)) for p in positions)}): "
                        f"'{_clip_sample(sentence)}'. Elimínalo de esta escena."
                    ),
                    samples=(_clip_sample(sentence),),
                    severity="error" if len(hits) >= _CONFESSION_REPEATED_OUTCOME_ERROR_SCENES else "warning",
                )
            )
    return issues


def detect_confession_misplaced_updates(
    scenes: Sequence[Any],
    *,
    test_mode: bool = False,
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Devuelve `(scene_id, mensaje, marcadores)` por cada escena ajena al Acto 4 que anuncia una Actualización."""
    if test_mode or len(scenes) < 5:
        return []
    act4_pos = get_confession_act4_scene_indices(scenes)[-1]
    act4_sid = int(getattr(scenes[act4_pos], "scene_id", act4_pos + 1))
    misplaced: list[tuple[int, str, tuple[str, ...]]] = []
    for pos, sc in enumerate(scenes):
        if pos == act4_pos:
            continue
        markers = find_confession_update_markers(str(getattr(sc, "narration_text", "") or ""))
        if not markers:
            continue
        sid = int(getattr(sc, "scene_id", pos + 1))
        samples = tuple(dict.fromkeys(m.group(0).strip() for m in markers))
        fix_hint = (
            "elimina esos párrafos y no adelantes el desenlace."
            if pos < act4_pos
            else "elimina esos párrafos y deja solo el comentario final."
        )
        misplaced.append(
            (
                sid,
                (
                    f"Escena {sid}: contiene {len(markers)} bloque(s) de Actualización fuera del Acto 4 "
                    f"({', '.join(repr(x) for x in samples)}). Las actualizaciones solo van en la Escena {act4_sid}: "
                    f"{fix_hint}"
                ),
                samples,
            )
        )
    return misplaced


def _confession_update_ordinal(marker: re.Match[str]) -> int:
    """1 para la primera Actualización, 2 para la segunda o la última y 3 para la tercera."""
    label = (marker.group("ordinal") or marker.group("suffix") or "").casefold().replace("ú", "u")
    if label.isdigit():
        return int(label)
    return {"segunda": 2, "ultima": 2, "nueva": 2, "final": 2, "tercera": 3}.get(label, 1)


def find_confession_updates_problem(text: str) -> tuple[int, str] | None:
    """`(transiciones_válidas, motivo)` si `text` no tiene 2 Actualizaciones distintas y completas; `None` si las tiene.

    Repetir el mismo encabezado, o el mismo párrafo con otro encabezado, cuenta como una sola transición.
    """
    markers = find_confession_update_markers(text)
    seen_headers: set[tuple[int, str]] = set()
    seen_bodies: set[str] = set()
    sections = [section for section in split_confession_update_sections(text) if section[0]]
    incomplete: int | None = None
    for idx, (marker, (header, body)) in enumerate(zip(markers, sections, strict=True)):
        when = _CONFESSION_UPDATE_HEADER_TAIL_RE.search(header)
        key = (_confession_update_ordinal(marker), when.group("when").casefold() if when else "")
        norm_body = " ".join(_WORD_TOKEN_RE.findall(body.lower()))
        if key in seen_headers or (norm_body and norm_body in seen_bodies):
            continue
        seen_headers.add(key)
        seen_bodies.add(norm_body)
        # El último bloque se evalúa solo hasta el fin de su párrafo
        closing = body.strip().split("\n", 1)[0].strip() if idx == len(sections) - 1 else body.strip()
        words = len(re.findall(r"\w+", f"{when.group('when') if when else ''} {closing}"))
        is_complete = words >= 8 and re.search(r'[.!?…]["”»\']?$', closing)
        if incomplete is None and not is_complete:
            incomplete = idx + 1
    if len(seen_headers) < 2:
        return len(seen_headers), (
            f"faltan las 2 transiciones explícitas de Actualización del Acto 4 (detectadas: {len(seen_headers)}/2). "
            "Usa marcadores explícitos como 'Actualización:' y 'Segunda actualización, tres meses después:' "
            "mostrando el karma concreto y el rechazo firme."
        )
    if incomplete is not None:
        return len(seen_headers) - 1, (
            f"el bloque de Actualización {incomplete} está incompleto o truncado "
            "(debe cerrar con oración completa y consecuencia real, sin cortes a mitad de frase)."
        )
    return None


def _capitalize_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def normalize_confession_update_headers(text: str) -> str:
    """Lleva los encabezados del Acto 4 a `Actualización:` y `Segunda actualización[, salto temporal]:`.

    El TTS, el SFX y las placas del video reconocen esas dos formas al inicio de un párrafo. El salto temporal del
    primer encabezado pasa al cuerpo. Un `Actualización:` repetido solo se renumera si trae su propio salto temporal.
    """
    markers = find_confession_update_markers(text)
    if not markers:
        return text
    sections = split_confession_update_sections(text)
    result = "" if sections[0][0] else sections.pop(0)[1]
    used: set[int] = set()
    for idx, (marker, (header, body)) in enumerate(zip(markers, sections, strict=True)):
        tail = _CONFESSION_UPDATE_HEADER_TAIL_RE.search(header)
        when = tail.group("when").strip().lower() if tail else ""
        ordinal = _confession_update_ordinal(marker)
        if len(markers) >= 2 and idx < 2:
            repeated = ordinal in used and not (when or _CONFESSION_PARAGRAPH_TIME_JUMP_RE.match(body))
            ordinal = ordinal if repeated else idx + 1
        used.add(ordinal)
        if ordinal == 1:
            new_header = "Actualización:"
        elif ordinal == 2:
            new_header = f"Segunda actualización, {when}:" if when else "Segunda actualización:"
        else:
            new_header = _capitalize_first(header.strip(" \t*_#>•-"))
        if header != new_header:
            body_text = re.sub(r"^[\s*_,.:—–-]+", "", body)
            if ordinal == 1 and when:
                body_text = f"{_capitalize_first(when)}. {_capitalize_first(body_text)}"
            body = f" {_capitalize_first(body_text)}" if body_text else body
        if result.strip() and not result.endswith("\n"):
            result = result.rstrip() + "\n\n"
        result += new_header + body
    return result


def add_confession_update_headers(text: str) -> str:
    """Último recurso: antepone los encabezados que falten a los párrafos del Acto 4 que ya abren con un salto temporal.

    Cubre al modelo que escribió los dos saltos ("Semanas después, ...", "Tres meses más tarde, ...") sin anunciarlos.
    Si no hay un párrafo con salto temporal para cada encabezado faltante, devuelve el texto normalizado sin agregar nada.
    """
    text = normalize_confession_update_headers(text)
    if find_confession_updates_problem(text) is None:
        return text
    parts = re.split(r"(\n\s*)", text)  # párrafos en posiciones pares, separadores en impares
    paragraphs = range(0, len(parts), 2)
    marked = {pos: find_confession_update_markers(parts[pos]) for pos in paragraphs}
    headers = [(pos, _confession_update_ordinal(found[0])) for pos, found in marked.items() if found]
    # El primer párrafo es el desenlace inmediato: nunca es una Actualización.
    jumps = [pos for pos in paragraphs if pos > 0 and not marked[pos] and _CONFESSION_PARAGRAPH_TIME_JUMP_RE.match(parts[pos])]
    targets: dict[int, str] = {}
    if not headers and len(jumps) >= 2:
        targets = {jumps[-2]: "Actualización: ", jumps[-1]: "Segunda actualización: "}
    elif len(headers) == 1:
        pos, ordinal = headers[0]
        if ordinal == 1 and jumps and jumps[-1] > pos:
            targets = {jumps[-1]: "Segunda actualización: "}
        elif ordinal == 2 and (before := [jump for jump in jumps if jump < pos]):
            targets = {before[-1]: "Actualización: "}
    for pos, header in targets.items():
        parts[pos] = header + _capitalize_first(parts[pos].lstrip())
    return "".join(parts)


def detect_confession_missing_updates(
    scenes: Sequence[Any],
    *,
    test_mode: bool = False,
) -> tuple[int, str] | None:
    """Verifica que el Acto 4 de `confesiones_venganza` incluya 2 bloques distintos y completos de Actualización.

    Solo cuenta el Acto 4 (`get_confession_act4_scene_indices`), la misma escena que recibe la instrucción en el prompt
    y la que se repara; los marcadores en otra escena no suman y los reporta `detect_confession_misplaced_updates`.
    """
    if test_mode or len(scenes) < 5:
        return None
    act4 = get_confession_act4_scene_indices(scenes)
    problem = find_confession_updates_problem(
        "\n\n".join(str(getattr(scenes[pos], "narration_text", "") or "") for pos in act4)
    )
    if problem is None:
        return None
    target_sid = int(getattr(scenes[act4[-1]], "scene_id", act4[-1] + 1))
    return target_sid, f"Escena {target_sid}: {problem[1]}"


_CONFESSION_DIRECT_QUOTE_RE = re.compile(
    r'(?:"([^"\n]{3,})"|“([^”\n]{3,})”|«([^»\n]{3,})»|(?:^|(?<=[\n\r])|(?<=:\s)|(?<=[.!?]\s))—\s*([^—\n\r]{3,}))'
)

_CONFESSION_NARRATIVE_EXEMPT_TITLE_RE = re.compile(
    r"\b(?:gancho|introducci[oó]n|contexto|cierre|reflexi[oó]n|ep[ií]logo|conclusi[oó]n|desenlace\s+final)\b",
    re.IGNORECASE,
)

_CONFESSION_RELATIVE_TIME_MARKERS: tuple[tuple[int, str, re.Pattern[str]], ...] = (
    (
        1,
        "past_week_anchor",
        re.compile(
            r"\b(?:el\s+(?:lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)\s+pasado"
            r"|la\s+semana\s+pasada|hace\s+(?:dos|tres|cuatro|unos)\s+d[ií]as)\b",
            re.IGNORECASE,
        ),
    ),
    (
        2,
        "yesterday_daytime",
        re.compile(
            r"\bayer\s+(?:por\s+la\s+ma[ñn]ana|al\s+mediod[ií]a|por\s+la\s+tarde|a\s+la\s+tarde)\b",
            re.IGNORECASE,
        ),
    ),
    (
        3,
        "last_night",
        re.compile(
            r"\b(?:anoche|ayer\s+(?:por|a)\s+la\s+noche)\b",
            re.IGNORECASE,
        ),
    ),
    (
        4,
        "forward_next_day",
        re.compile(
            r"\b(?:al\s+d[ií]a\s+siguiente|a\s+la\s+ma[ñn]ana\s+siguiente"
            r"|d[ií]as\s+despu[eé]s|semanas?\s+despu[eé]s|meses?\s+despu[eé]s"
            r"|a\s+la\s+semana\s+siguiente)\b",
            re.IGNORECASE,
        ),
    ),
)

_CONFESSION_FLASHBACK_CUE_RE = re.compile(
    r"\b(?:record[eé]|recordaba|me\s+acord[eé]|te\s+acord[aá]s|te\s+acuerdas"
    r"|hac[ií]a\b|desde\s+(?:la\s+semana\s+pasada|ayer|anoche)"
    r"|lo\s+de\s+(?:la\s+semana\s+pasada|ayer|anoche)"
    r"|de\s+la\s+semana\s+pasada"
    r"|d[ií]as\s+antes|semanas\s+antes|antes\s+de\s+eso"
    r"|hab[ií]a\s+(?:dicho|pasado|ocurrido|enviado|escrito|visto|llamado|firmado|pagado|prometido)"
    r"|en\s+retrospectiva)\b",
    re.IGNORECASE,
)

_CONFESSION_QUOTED_DIALOGUE_STRIP_RE = re.compile(r'["“«][^"”»\n]{1,600}["”»]')

_CONFESSION_UPDATE_JUMP_RE = re.compile(
    r"\bactualizaci[oó]n(?:\s+(?:final|\d+))?\s*(?:[:—–\-]\s*|\s+)"
    r"(?:unos?\s+|unas?\s+)?(\d+|un|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|doce)\s+"
    r"(d[ií]as?|semanas?|mes(?:es)?|a[ñn]os?)\s+despu[eé]s\b",
    re.IGNORECASE,
)

_SPANISH_SMALL_NUM_WORDS: dict[str, int] = {
    "un": 1,
    "una": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
    "doce": 12,
}


def _extract_confession_relative_time_markers(text: str) -> list[tuple[int, int, str, str]]:
    """Extrae `(pos, rank, kind, matched_text)` de marcadores temporales relativos en orden de aparición.

    Excluye texto dentro de comillas de diálogo (`"..."`, `“...”`, `«...»`) y referencias
    retrospectivas explícitas (`recordé`, `hacía`, `desde la semana pasada`, `lo de la semana pasada`, etc.).
    """
    if not text:
        return []
    narration_only = _CONFESSION_QUOTED_DIALOGUE_STRIP_RE.sub(" ", text)
    found: list[tuple[int, int, str, str]] = []
    for rank, kind, pattern in _CONFESSION_RELATIVE_TIME_MARKERS:
        for m in pattern.finditer(narration_only):
            window_start = max(0, m.start() - 48)
            window_end = min(len(narration_only), m.end() + 48)
            context_slice = narration_only[window_start:window_end]
            if _CONFESSION_FLASHBACK_CUE_RE.search(context_slice):
                continue
            found.append((m.start(), rank, kind, m.group(0).strip()))
    found.sort(key=lambda item: item[0])
    return found


def _opening_sentences_slice(text: str, *, max_sentences: int = 3) -> str:
    """Devuelve las primeras `max_sentences` oraciones de una escena para anclaje temporal inter-escena."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", cleaned) if s.strip()]
    return " ".join(sents[:max_sentences])


def _parse_update_jump_days(num_tok: str, unit_tok: str) -> int:
    tok = num_tok.strip().lower()
    qty = int(tok) if tok.isdigit() else _SPANISH_SMALL_NUM_WORDS.get(tok, 1)
    u = _strip_accents_lower_guard(unit_tok)
    if u.startswith("ano"):
        return qty * 365
    if u.startswith("mes"):
        return qty * 30
    if u.startswith("semana"):
        return qty * 7
    return qty


def detect_confession_temporal_contradictions(
    scene_texts: Sequence[str],
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Detecta marcadores temporales relativos contradictorios dentro de una escena o entre escenas consecutivas."""
    issues: list[tuple[int, str, tuple[str, ...]]] = []
    if not scene_texts:
        return issues

    prev_scene_max_rank = 0
    prev_scene_max_label = ""
    prev_update_days = 0
    prev_update_label = ""

    for idx, raw_text in enumerate(scene_texts):
        scene_id = idx + 1
        text = str(raw_text or "")
        markers = _extract_confession_relative_time_markers(text)

        # 1) Regresión dentro de la misma escena (ej. "anoche" -> "ayer por la tarde", "al día siguiente" -> "anoche")
        scene_max_rank = 0
        scene_max_label = ""
        intra_reported = False
        for _, rank, _, label in markers:
            if scene_max_rank > 0 and rank < scene_max_rank and not intra_reported:
                issues.append(
                    (
                        scene_id,
                        (
                            f"Escena {scene_id}: marcadores temporales contradictorios en orden roto "
                            f"('{scene_max_label}' seguido de '{label}'). Mantén una línea temporal estrictamente cronológica."
                        ),
                        (scene_max_label, label),
                    )
                )
                intra_reported = True
            if rank > scene_max_rank:
                scene_max_rank = rank
                scene_max_label = label

        # 2) Regresión respecto a la escena inmediatamente anterior evaluada en las primeras 3 oraciones
        #    de anclaje temporal de la escena actual (sin contar diálogos citados ni retrospectivas).
        opening_markers = _extract_confession_relative_time_markers(_opening_sentences_slice(text, max_sentences=3))
        if idx > 0 and prev_scene_max_rank >= 3 and opening_markers:
            first_rank = opening_markers[0][1]
            first_label = opening_markers[0][3]
            if first_rank < prev_scene_max_rank:
                issues.append(
                    (
                        scene_id,
                        (
                            f"Escena {scene_id}: contradicción temporal respecto a la Escena {scene_id - 1} "
                            f"('{prev_scene_max_label}' en Escena {scene_id - 1} seguido de '{first_label}' en Escena {scene_id})."
                        ),
                        (prev_scene_max_label, first_label),
                    )
                )

        if scene_max_rank > 0:
            prev_scene_max_rank = scene_max_rank
            prev_scene_max_label = scene_max_label

        # 3) Regresión en saltos de "Actualización — X semanas/meses después"
        for um in _CONFESSION_UPDATE_JUMP_RE.finditer(text):
            jump_days = _parse_update_jump_days(um.group(1), um.group(2))
            jump_label = um.group(0).strip()
            if prev_update_days > 0 and jump_days <= prev_update_days:
                issues.append(
                    (
                        scene_id,
                        (
                            f"Escena {scene_id}: salto de Actualización incoherente o regresivo "
                            f"('{prev_update_label}' seguido de '{jump_label}')."
                        ),
                        (prev_update_label, jump_label),
                    )
                )
            else:
                prev_update_days = jump_days
                prev_update_label = jump_label

    return issues


def compute_direct_dialogue_ratio(text: str) -> tuple[float, int, int]:
    """Calcula `(ratio_palabras_dialogo, palabras_dialogo, cantidad_citas)` de diálogo directo en español.

    Reconoce comillas rectas (`"..."`), tipográficas (`“...”`), angulares (`«...»`), simples (`'...'`, `‘...’`) y
    rayas de diálogo (`—...`). Los apóstrofes (`don't`, `John's`) no cuentan como comillas.
    """
    text = normalize_spanish_dialogue_quotes(strip_dialogue_voice_tags(text or ""))
    words = re.findall(r"\b\w+\b", text or "")
    total_words = len(words)
    if total_words == 0:
        return 0.0, 0, 0
    dialogue_words = 0
    quote_count = 0
    for m in _CONFESSION_DIRECT_QUOTE_RE.finditer(text or ""):
        spoken = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").strip()
        spoken_words = re.findall(r"\b\w+\b", spoken)
        # Excluir comillas irónicas de 1–2 palabras (ej. "amigos", "consultoría")
        if len(spoken_words) >= 3:
            dialogue_words += len(spoken_words)
            quote_count += 1
    return dialogue_words / total_words, dialogue_words, quote_count


def _is_confession_separator_text(text: str) -> bool:
    """Placa o separador puro ("Actualización:", "Tres meses después."): sin diálogo y con menos de 8 palabras propias."""
    body = text
    for marker in reversed(find_confession_update_markers(text)):
        body = body[: marker.start()] + " " + body[marker.end() :]
    return '"' not in body and len(re.findall(r"\b\w+\b", body)) < 8


def select_confession_dialogue_scenes(scenes: Sequence[Any]) -> list[Any]:
    """Escenas que entran en la medición global de diálogo directo.

    Quedan fuera `narrator_outro` y los separadores puros: por diseño no llevan diálogo y solo inflan el denominador.
    """
    total = len(scenes)
    return [
        scene
        for pos, scene in enumerate(scenes)
        if resolve_confession_scene_role(pos, total) != "narrator_outro"
        and not _is_confession_separator_text(
            normalize_spanish_dialogue_quotes(str(getattr(scene, "narration_text", "") or ""))
        )
    ]


def compute_dialogue_stats_for_texts(texts: Sequence[str]) -> tuple[float, int, int]:
    """Calcula `(ratio, textos_con_diálogo, total_citas)` ponderado por palabras, con las citas ya normalizadas."""
    total_words = 0
    total_dialogue_words = 0
    texts_with_dialogue = 0
    total_quotes = 0
    for text in texts:
        total_words += len(re.findall(r"\b\w+\b", strip_dialogue_voice_tags(text or "")))
        _ratio, dialogue_words, quotes = compute_direct_dialogue_ratio(text)
        total_dialogue_words += dialogue_words
        total_quotes += quotes
        texts_with_dialogue += quotes >= 1
    return (total_dialogue_words / total_words if total_words else 0.0), texts_with_dialogue, total_quotes


def compute_script_global_dialogue_stats(scenes: Sequence[Any]) -> tuple[float, int, int]:
    """Calcula `(global_ratio, scenes_with_dialogue, total_quotes)` del guion, sin el cierre ni los separadores."""
    return compute_dialogue_stats_for_texts(
        [str(getattr(scene, "narration_text", "") or "") for scene in select_confession_dialogue_scenes(scenes)]
    )


# Política global de diálogo de `confesiones_venganza`. La auto-reparación busca `min_dialogue_ratio` (config del
# canal); el guion solo se rechaza por debajo del piso duro, o con pocas escenas dialogadas. Entre ambos es un aviso.
CONFESSION_DIALOGUE_TOLERANCE = 0.03
CONFESSION_DIALOGUE_ABSOLUTE_FLOOR = 0.18
_CONFESSION_MIN_DIALOGUE_SCENES = 3
# Proporción que debe alcanzar una escena reescrita por la reparación global de diálogo.
CONFESSION_DIALOGUE_REPAIR_SCENE_TARGET = 0.35


def resolve_confession_dialogue_floor(min_dialogue_ratio: float) -> float:
    """Piso duro: `max(18%, objetivo - 3 puntos)`, sin superar nunca el objetivo en canales que piden menos de 18%."""
    floor = max(CONFESSION_DIALOGUE_ABSOLUTE_FLOOR, min_dialogue_ratio - CONFESSION_DIALOGUE_TOLERANCE)
    return min(min_dialogue_ratio, round(floor, 6))


@dataclass(frozen=True)
class ConfessionDialogueStatus:
    """Resultado de la regla global de diálogo, con los dos motivos de fallo por separado."""

    ratio: float
    scenes_with_dialogue: int
    total_scenes: int
    channel_target: float
    hard_floor: float
    min_scenes: int

    @property
    def ratio_ok(self) -> bool:
        return self.ratio >= self.hard_floor

    @property
    def scenes_ok(self) -> bool:
        return self.scenes_with_dialogue >= self.min_scenes

    @property
    def hard_ok(self) -> bool:
        return self.ratio_ok and self.scenes_ok

    @property
    def target_ok(self) -> bool:
        """Cumple el objetivo del canal, no solo el piso duro."""
        return self.ratio >= self.channel_target and self.scenes_ok

    def describe_failure(self) -> str:
        """Explica qué condición falla sin comparar nunca un valor que sí cumple."""
        # Truncar en vez de redondear: 5.97% no debe mostrarse como "6.0% < 6%".
        ratio_pct = f"{math.floor(self.ratio * 1000) / 10:.1f}%"
        floor_pct = f"{self.hard_floor * 100:g}%"
        reasons: list[str] = []
        if not self.ratio_ok:
            reasons.append(
                f"proporción global por debajo del piso ({ratio_pct} < {floor_pct}; "
                f"objetivo del canal: {self.channel_target * 100:g}%)"
            )
        if not self.scenes_ok:
            reasons.append(
                f"pocas escenas con diálogo directo ({self.scenes_with_dialogue}/{self.total_scenes}; "
                f"mínimo {self.min_scenes})"
            )
        text = "Diálogo directo global insuficiente: " + " y ".join(reasons)
        if self.ratio_ok:
            text += f". La proporción global ({ratio_pct}) sí cumple el piso de {floor_pct}"
        return text + "."


def evaluate_confession_global_dialogue(
    scenes: Sequence[Any],
    *,
    min_dialogue_ratio: float,
) -> ConfessionDialogueStatus:
    """Evalúa la regla global de diálogo directo (proporción y cantidad de escenas) contra la config del canal."""
    measured = len(select_confession_dialogue_scenes(scenes))
    ratio, scenes_with_dialogue, _quotes = compute_script_global_dialogue_stats(scenes)
    return ConfessionDialogueStatus(
        ratio=ratio,
        scenes_with_dialogue=scenes_with_dialogue,
        total_scenes=measured,
        channel_target=min_dialogue_ratio,
        hard_floor=resolve_confession_dialogue_floor(min_dialogue_ratio),
        min_scenes=min(_CONFESSION_MIN_DIALOGUE_SCENES, measured),
    )


def select_confession_dialogue_repair_positions(
    scenes: Sequence[Any],
    *,
    min_dialogue_ratio: float,
    exclude: Collection[int] = (),
) -> list[int]:
    """Posiciones 0-based a reescribir para alcanzar `min_dialogue_ratio`, de menor a mayor proporción de diálogo.

    Nunca elige `narrator_outro`, separadores ni la apertura cuando es un gancho puro (menos de 2 réplicas). A igual
    proporción van primero los Actos 2 y 3. Si el guion ya cumple el objetivo, solo devuelve escenas sin ninguna
    réplica: las centrales (bloquean por sí solas) o las que falten para el mínimo de escenas con diálogo.
    """
    total = len(scenes)
    if total < 2:
        return []
    status = evaluate_confession_global_dialogue(scenes, min_dialogue_ratio=min_dialogue_ratio)
    measured = {id(scene) for scene in select_confession_dialogue_scenes(scenes)}
    ranked: list[tuple[float, bool, int]] = []
    for pos, scene in enumerate(scenes):
        role = resolve_confession_scene_role(pos, total)
        ratio, _words, quotes = compute_direct_dialogue_ratio(str(getattr(scene, "narration_text", "") or ""))
        if pos in exclude or id(scene) not in measured or (role == "apertura" and quotes < 2):
            continue
        is_central = role in ("acto_2", "acto_3")
        if status.target_ok:
            needs_repair = is_central and quotes == 0
        elif status.ratio >= status.channel_target:
            needs_repair = quotes == 0
        else:
            needs_repair = ratio < CONFESSION_DIALOGUE_REPAIR_SCENE_TARGET
        if needs_repair:
            ranked.append((ratio, not is_central, pos))
    return [pos for _ratio, _not_central, pos in sorted(ranked)]


_CONFESSION_UPDATE_HEADER_TAIL_RE = re.compile(
    rf"[ \t]*[,(—–-]?[ \t]*(?P<when>{_CONFESSION_TIME_JUMP}[^:.!?\n\"()]{{0,25}}?)[ \t]*\)?[ \t]*[*_]*[ \t]*:", re.IGNORECASE
)


def split_confession_update_sections(text: str) -> list[tuple[str, str]]:
    """Divide el Acto 4 en pares `(encabezado_exacto, cuerpo)`; concatenarlos devuelve `text` sin cambios.

    El primer par lleva encabezado vacío si hay narración antes de `Actualización:`. El encabezado incluye el salto
    temporal (`Segunda actualización, tres meses después:`), para que una reescritura del cuerpo nunca lo toque.
    """
    bounds: list[tuple[int, int]] = []
    for marker in find_confession_update_markers(text):
        end = marker.end()
        if not marker.group(0).rstrip("*_ \t").endswith(":"):
            tail = _CONFESSION_UPDATE_HEADER_TAIL_RE.match(text, end)
            end = tail.end() if tail else end
        bounds.append((marker.start(), end))
    sections: list[tuple[str, str]] = []
    first_start = bounds[0][0] if bounds else len(text)
    if first_start > 0:
        sections.append(("", text[:first_start]))
    for idx, (start, end) in enumerate(bounds):
        next_start = bounds[idx + 1][0] if idx + 1 < len(bounds) else len(text)
        sections.append((text[start:end], text[end:next_start]))
    return sections


_CONFESSION_FIRST_PERSON_RE = re.compile(r"\b(?:yo|me|mi|mis|mí|mío|mía|conmigo|nos|nuestr[oa]s?)\b", re.IGNORECASE)
_MID_SENTENCE_PROPER_NOUN_RE = re.compile(
    r"(?<=[a-záéíóúüñ,;]\s)[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}\b(?:\s+(?:(?:de|del|la|los|las|y)\s+)*[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}\b)*"
)
_CONFESSION_COMMON_CAPITALIZED = frozenset({"dios", "navidad", "internet", "facebook", "instagram", "linkedin", "whatsapp"})
# Un cargo u organismo genérico ("Consejo Directivo", "Recursos Humanos") no es un personaje inventado.
_CONFESSION_INSTITUTION_WORDS = frozenset(
    "administración asamblea auditoría banco cámara colegio comisión comité consejo consorcio departamento dirección "
    "división facultad fiscalía gerencia hospital inspección junta juzgado ministerio notaría policía recursos registro "
    "secretaría sindicato tribunal universidad".split()
)


def _shared_content_ngrams(
    spans_a: Sequence[str], spans_b: Sequence[str], size: int, *, ignored: Collection[str] = ()
) -> set[str]:
    """N-gramas comunes a ambos textos, sin cruzar de un tramo a otro, con al menos 2 palabras de contenido, sin contar las de `ignored`."""

    def _ngrams(spans: Sequence[str]) -> set[str]:
        token_spans = [_WORD_TOKEN_RE.findall(strip_dialogue_voice_tags(span).lower()) for span in spans]
        return {
            " ".join(window)
            for tokens in token_spans
            for window in (tokens[i : i + size] for i in range(len(tokens) - size + 1))
            if sum(len(w) >= 3 and w not in _LEXICAL_FATIGUE_STOPWORDS and w not in ignored for w in window) >= 2
        }

    return _ngrams(spans_a) & _ngrams(spans_b)


def detect_confession_new_repetitions(
    old_text: str, new_text: str, neighbor_texts: Sequence[str], *, ignored_words: Collection[str] = ()
) -> list[str]:
    """Frases que `new_text` repite de las escenas vecinas y `old_text` no repetía.

    En la narración alcanza con 4 palabras. En las réplicas hacen falta 6: una frase hecha corta ("¿a qué te
    refieres?") puede decirse en dos escenas sin que suene copiada.
    """

    def _narrated(text: str) -> list[str]:
        # Por tramos: quitar las réplicas no debe unir palabras que no estaban juntas ("le dije" + "me contestó").
        return re.split(r'"[^"]*"', normalize_spanish_dialogue_quotes(text))

    def _whole(text: str) -> list[str]:
        return [text]

    repeated: set[str] = set()
    for neighbor in neighbor_texts:
        for size, view in ((4, _narrated), (6, _whole)):
            after = _shared_content_ngrams(view(neighbor), view(new_text), size, ignored=ignored_words)
            repeated |= after - _shared_content_ngrams(view(neighbor), view(old_text), size, ignored=ignored_words)
    return sorted(repeated)


def detect_confession_dialogue_rewrite_issues(old_text: str, new_text: str, *, known_text: str | None) -> list[str]:
    """Nombres nuevos o cambio de punto de vista introducidos al reescribir una escena.

    `known_text` reúne el guion y la Cast Bible: un nombre propio que no está ahí lo inventó la reescritura. Cubre los
    nombres sueltos (`..., dijo Fernanda`), que `detect_cast_bible_violations` no puede distinguir en un guion completo.
    Sin Cast Bible (`known_text=None`) no hay contra qué comparar los nombres.
    """
    issues: list[str] = []
    known = {word.casefold() for word in re.findall(r"\w+", known_text or "")} | _CONFESSION_COMMON_CAPITALIZED
    invented: list[str] = []
    for phrase in dict.fromkeys(_MID_SENTENCE_PROPER_NOUN_RE.findall(strip_dialogue_voice_tags(new_text))):
        words = [word for word in phrase.split() if word[0].isupper()]
        if known_text is not None and not _CONFESSION_INSTITUTION_WORDS.intersection(word.casefold() for word in words):
            invented += [word for word in words if word.casefold() not in known and word not in invented]
    if invented:
        issues.append(f"undeclared_character_name ({', '.join(invented[:3])})")

    def _first_person_density(text: str) -> tuple[int, float]:
        narrated = _CONFESSION_DIRECT_QUOTE_RE.sub(" ", normalize_spanish_dialogue_quotes(text))
        hits = len(_CONFESSION_FIRST_PERSON_RE.findall(narrated))
        return hits, hits / max(1, len(narrated.split()))

    old_hits, old_density = _first_person_density(old_text)
    if old_hits >= 3 and _first_person_density(new_text)[1] < old_density * 0.4:
        issues.append("confession_pov_shift")
    return issues


def detect_confession_rewrite_regressions(
    scenes: Sequence[Any],
    pos: int,
    new_text: str,
    *,
    min_dialogue_ratio: float = 0.0,
    cast_bible: Any | None = None,
) -> list[str]:
    """Categorías estructurales que se romperían al reemplazar la escena `pos` por `new_text`.

    Con `min_dialogue_ratio`, también cuenta diluir el diálogo de una escena que ya no cumple el objetivo de su función.
    """
    candidate = [
        sc.model_copy(update={"narration_text": new_text}) if idx == pos else sc for idx, sc in enumerate(scenes)
    ]
    regressions: list[str] = []
    if len(scenes) >= 5 and pos in get_confession_act4_scene_indices(scenes):
        # También cuenta empeorar un Acto 4 incompleto: una reparación ajena lo llevó de 1/2 a 0/2 (`20270101_003`).
        before = find_confession_updates_problem(str(getattr(scenes[pos], "narration_text", "") or ""))
        after = find_confession_updates_problem(new_text)
        if after is not None and (before is None or after[0] < before[0]):
            regressions.append("confession_missing_updates")
    scene_id = int(getattr(scenes[pos], "scene_id", pos + 1))
    misplaced_before = {item[0] for item in detect_confession_misplaced_updates(scenes)}
    misplaced_after = {item[0] for item in detect_confession_misplaced_updates(candidate)}
    if scene_id in misplaced_after - misplaced_before:
        regressions.append("confession_misplaced_updates")

    def _plot_keys(items: Sequence[Any]) -> set[str]:
        found = [*detect_confession_premature_resolution(items), *detect_confession_repeated_outcomes(items)]
        found += detect_confession_role_contradictions(items[pos : pos + 1], cast_bible)
        found += detect_confession_entity_collisions(items, cast_bible)
        return {issue.category for issue in found if issue.severity == "error" and issue.scene_id == scene_id}

    regressions += sorted(_plot_keys(candidate) - _plot_keys(scenes))
    old_ratio, _old_words, old_quotes = compute_direct_dialogue_ratio(
        str(getattr(scenes[pos], "narration_text", "") or "")
    )
    new_ratio, _new_words, new_quotes = compute_direct_dialogue_ratio(new_text)
    role_target = resolve_confession_scene_dialogue_target(
        resolve_confession_scene_role(pos, len(scenes)), min_dialogue_ratio
    )
    if (old_quotes > 0 and new_quotes == 0) or new_ratio < min(old_ratio, role_target * 0.75):
        regressions.append("confession_low_dialogue")
    return regressions


def detect_confession_low_dialogue_ratio(
    scenes: Sequence[Any],
    *,
    min_dialogue_ratio: float = 0.12,
    test_mode: bool = False,
) -> list[tuple[int, float, int, str]]:
    """Valida presencia de diálogo directo en escenas centrales de escalada/conflicto de `confesiones_venganza`.

    Exime bloques naturalmente narrativos/reflexivos:
    - Bloque 1 (Gancho) y Bloque 2 (Contexto/apuesta en guiones >= 4 escenas).
    - Últimas 2 escenas (Actualizaciones finales y Cierre reflexivo/epílogo en guiones >= 5 escenas;
      última escena en guiones más cortos).
    - Escenas cuyo título indique contexto/cierre/epílogo.
    """
    if test_mode or min_dialogue_ratio <= 0.0 or not scenes:
        return []
    total_scenes = len(scenes)
    if total_scenes < 2:
        return []

    findings: list[tuple[int, float, int, str]] = []
    for pos, scene in enumerate(scenes):
        scene_id = int(getattr(scene, "scene_id", pos + 1))
        text = str(getattr(scene, "narration_text", "") or "")
        chapter_title = str(getattr(scene, "chapter_title", "") or "")
        # Eximir Bloque 1 (Gancho), Bloque 2 (Contexto/apuesta) y últimas 2 escenas
        # (Actualizaciones finales y Cierre reflexivo/epílogo).
        if pos == 0 or pos == total_scenes - 1:
            continue
        if total_scenes >= 4 and pos == 1:
            continue
        if total_scenes >= 5 and pos >= total_scenes - 2:
            continue
        if chapter_title and _CONFESSION_NARRATIVE_EXEMPT_TITLE_RE.search(chapter_title):
            continue

        ratio, _dw, quote_count = compute_direct_dialogue_ratio(text)
        min_quotes_here = 1
        if quote_count < min_quotes_here or ratio < min_dialogue_ratio:
            findings.append(
                (
                    scene_id,
                    ratio,
                    quote_count,
                    (
                        f"Escena {scene_id}: bajo ratio de diálogo directo ({ratio * 100:.1f}% < {min_dialogue_ratio * 100:.0f}%, "
                        f"{quote_count} citas; mínimo {min_quotes_here}). Dramatiza las escenas con diálogo textual real "
                        'entre comillas dobles ("...") y réplicas cortas en lugar de resumirlas.'
                    ),
                )
            )
    return findings


def validate_confession_outline(
    outline: Any,
    *,
    banned_names: Sequence[str] = (),
    require_six_blocks: bool = True,
) -> list[str]:
    """Valida determinísticamente un `ContemporaryConfessionOutline` antes de redactar escenas."""
    from src.confession_coherence import validate_outline_leads

    if outline is None:
        return ["Outline ausente."]
    errors: list[str] = validate_outline_leads(outline)

    timeline = list(getattr(outline, "timeline", []) or []) or list(getattr(outline, "relative_timeline", []) or [])
    min_timeline_steps = 4 if require_six_blocks else 2
    if len(timeline) < min_timeline_steps:
        errors.append(
            f"El outline debe incluir una `timeline` cronológica estricta con al menos {min_timeline_steps} hitos "
            f"(recibidos: {len(timeline)})."
        )
    else:
        timeline_contradictions = detect_confession_temporal_contradictions(timeline)
        for step_idx, msg, _samples in timeline_contradictions:
            errors.append(f"Timeline del outline (hito {step_idx}): {msg}")

    blocks = list(getattr(outline, "blocks", []) or [])
    if require_six_blocks and len(blocks) != 6:
        errors.append(
            f"Estructura obligatoria de 6 bloques en `confesiones_venganza` (recibidos: {len(blocks)} bloques)."
        )

    # Validar nombres genéricos/prohibidos en campos del outline
    outline_corpus_parts = [
        str(getattr(outline, "working_topic", "") or ""),
        str(getattr(outline, "setting", "") or ""),
        str(getattr(outline, "core_angle", "") or ""),
        str(getattr(outline, "relationship", "") or ""),
        str(getattr(outline, "conflict", "") or ""),
        *list(getattr(outline, "characters", []) or []),
        *timeline,
    ]
    for blk in blocks:
        outline_corpus_parts.append(str(getattr(blk, "title", "") or ""))
        outline_corpus_parts.extend(str(b) for b in (getattr(blk, "beats", []) or []))
        outline_corpus_parts.extend(str(f) for f in (getattr(blk, "exclusive_facts", []) or []))
    outline_corpus = "\n".join(outline_corpus_parts)
    banned_hits = detect_configurable_banned_names(outline_corpus, extra_names=banned_names)
    if banned_hits:
        errors.append(
            f"Nombres genéricos o prohibidos detectados en el outline ({', '.join(banned_hits[:5])}). "
            "Usa nombres hispanos naturales variados y rubros específicos."
        )

    for name, role, phrase in find_client_list_collisions(
        outline_corpus, employers=find_confession_employers([outline_corpus])
    ):
        errors.append(f"'{name}' es el {role} y no puede ser también cliente (dice '{phrase}'). Usa otro nombre.")

    # Validar progresión temporal entre los bloques del outline (usar `time_anchor` si existe; si no, `beats`, sin duplicar ambos)
    block_texts = [
        (
            str(getattr(blk, "time_anchor", "") or "").strip()
            or " ".join(str(b) for b in (getattr(blk, "beats", []) or [])).strip()
        )
        for blk in blocks
    ]
    for blk_idx, msg, _samples in detect_confession_temporal_contradictions(block_texts):
        errors.append(f"Bloque {blk_idx} del outline: {msg}")

    # En estructura completa de 6 bloques, verificar que exista planificación de Actualizaciones (Reddit)
    if require_six_blocks and blocks:
        update_search_corpus = [
            *timeline,
            *block_texts,
            *(str(getattr(blk, "title", "") or "") for blk in blocks),
            *(str(b) for blk in blocks for b in (getattr(blk, "beats", []) or [])),
        ]
        has_updates_plan = any(
            re.search(r"\bactualizaci[oó]n\b", txt, re.IGNORECASE)
            for txt in update_search_corpus
        )
        if not has_updates_plan:
            errors.append(
                "El outline de 6 bloques debe planificar explícitamente 'Actualización 1' y 'Actualización 2' "
                "(formato Reddit) en el Bloque 5 y en `timeline`."
            )

    return errors


def _extract_unambiguous_spanish_present_verbs(unquoted: str) -> list[str]:
    """Extrae verbos inequívocos en presente excluyendo demostrativos y homógrafos en contexto nominal/preposicional."""
    hits: list[str] = []
    for m in _SPANISH_PRESENT_VERB_RE.finditer(unquoted):
        tok = m.group(0).lower()
        if tok in _SPANISH_TENSE_NON_VERB_DEMONSTRATIVES:
            continue
        if tok in _SPANISH_TENSE_HOMOGRAPHS:
            prefix = unquoted[max(0, m.start() - 32) : m.start()]
            prev_m = _PRECEDING_WORD_RE.search(prefix)
            if prev_m and prev_m.group(1).lower() in _SPANISH_PRE_NOUN_MARKERS:
                continue
            # "bajo la lluvia", "bajo un cielo" -> preposición, no verbo "yo bajo"
            if tok == "bajo" and _FOLLOWING_ARTICLE_RE.match(unquoted[m.end() : m.end() + 20]):
                continue
        hits.append(tok)
    return hits


def analyze_spanish_tense_drift(
    text: str,
    *,
    expected_tense: Literal["past", "present"],
    min_error_verbs: int = 4,
    min_error_ratio: float = 0.30,
) -> tuple[Literal["none", "warning", "error"], list[str]]:
    """Analiza deriva de tiempo verbal en español ignorando diálogos citados y homógrafos nominales.

    Devuelve `(severity, verbos_ofensores)`:
    - `"error"` solo si hay `>= min_error_verbs` (4) verbos inequívocos fuera de diálogo Y superan
      `min_error_ratio` (30%) de los verbos narrativos de la escena.
    - `"warning"` si hay 1–3 verbos sueltos (o `>= 4` sin superar el 30%).
    - `"none"` si no hay discrepancia.
    """
    if not text or not text.strip():
        return "none", []
    unquoted = _SPANISH_DIALOGUE_SPAN_RE.sub(" ", text)
    past_hits = [m.group(0).lower() for m in _SPANISH_PAST_VERB_RE.finditer(unquoted)]
    present_hits = _extract_unambiguous_spanish_present_verbs(unquoted)
    total = len(past_hits) + len(present_hits)
    if total == 0:
        return "none", []

    offending = present_hits if expected_tense == "past" else past_hits
    if not offending:
        return "none", []

    unique_offending = list(dict.fromkeys(offending))[:6]
    ratio = len(offending) / float(total)
    if len(offending) >= min_error_verbs and ratio > min_error_ratio:
        return "error", unique_offending
    return "warning", unique_offending


def detect_spanish_tense_drift(
    text: str,
    *,
    expected_tense: Literal["past", "present"],
) -> list[str]:
    """Devuelve verbos en tiempo incorrecto únicamente cuando la deriva alcanza severidad `error`."""
    severity, offending = analyze_spanish_tense_drift(text, expected_tense=expected_tense)
    return offending if severity == "error" else []


def detect_internal_story_anchor_contradictions(scenes: Sequence[Any]) -> list[tuple[int, str]]:
    """Detecta contradicciones de anclas internas en `relatos_nocturnos`:
    - Horas exactas contradictorias dentro de la misma hora sin transición temporal (`3:00 AM` vs `3:17 AM`).
    - Contradicciones de velocidad/movimiento (`avanza lentamente` vs `a toda velocidad` sin transición).
    - Sustantivos alucinados respecto al sujeto de Escena 1 (ej. `el can` en vez de `el tren`).
    """
    if not scenes:
        return []

    def _scene_text(sc: Any) -> str:
        return str(getattr(sc, "narration_text", sc) or "")

    def _scene_id(sc: Any, fallback: int) -> int:
        return int(getattr(sc, "scene_id", fallback) or fallback)

    issues: list[tuple[int, str]] = []
    first_text = _scene_text(scenes[0])
    anchor_times_by_hour: dict[int, tuple[int, str]] = {}
    for m in _CLOCK_TIME_RE.finditer(first_text):
        hr, mn = int(m.group(1)), int(m.group(2))
        anchor_times_by_hour.setdefault(hr, (mn, m.group(0).strip()))

    first_has_train = bool(_TRAIN_ANCHOR_RE.search(first_text))
    any_dog_established = bool(_DOG_ANCHOR_RE.search(first_text))
    prev_motion_state: str | None = None

    for idx, sc in enumerate(scenes, start=1):
        sid = _scene_id(sc, idx)
        txt = _scene_text(sc)
        if _DOG_ANCHOR_RE.search(txt):
            any_dog_established = True

        # 1) Sustantivo alucinado ("el can" en lugar de "el tren")
        if first_has_train and not any_dog_established and _HALLUCINATED_CAN_RE.search(txt):
            issues.append(
                (
                    sid,
                    "Sustantivo alucinado 'el can' cuando Escena 1 fijó 'el tren' (sin ningún perro establecido).",
                )
            )

        # 2) Horas exactas contradictorias respecto a Escena 1 (ej. 3:00 AM vs 3:17 AM sin paso de tiempo)
        if idx > 1 and anchor_times_by_hour and not _TIME_PROGRESSION_RE.search(txt):
            for m in _CLOCK_TIME_RE.finditer(txt):
                hr, mn = int(m.group(1)), int(m.group(2))
                if hr in anchor_times_by_hour:
                    anchor_mn, anchor_raw = anchor_times_by_hour[hr]
                    if mn != anchor_mn:
                        issues.append(
                            (
                                sid,
                                f"Contradicción horaria: Escena 1 fijó '{anchor_raw}' pero Escena {sid} usa '{m.group(0).strip()}' sin transición temporal.",
                            )
                        )
                        break

        # 3) Contradicción de velocidad/movimiento (intra-escena o consecutiva sin transición)
        has_slow = bool(_SLOW_MOTION_RE.search(txt))
        has_fast = bool(_FAST_MOTION_RE.search(txt))
        has_speed_change = bool(_SPEED_TRANSITION_RE.search(txt))
        if has_slow and has_fast and not has_speed_change:
            issues.append(
                (
                    sid,
                    "Contradicción de movimiento en la misma escena ('avanza lentamente' vs 'a toda velocidad' sin transición).",
                )
            )
        elif not has_speed_change:
            if prev_motion_state == "slow" and has_fast:
                issues.append(
                    (
                        sid,
                        "Contradicción de velocidad respecto a la escena anterior (lento -> 'a toda velocidad' sin transición).",
                    )
                )
            elif prev_motion_state == "fast" and has_slow:
                issues.append(
                    (
                        sid,
                        "Contradicción de velocidad respecto a la escena anterior (rápido -> 'avanza lentamente' sin transición).",
                    )
                )
        if has_fast and not has_slow:
            prev_motion_state = "fast"
        elif has_slow and not has_fast:
            prev_motion_state = "slow"

    return issues


def _is_toponym_or_place_name(
    candidate: str,
    *,
    allowed_locations_cf: Sequence[str] = (),
) -> bool:
    """Devuelve True si `candidate` corresponde a un topónimo, monumento, edificio o lugar en whitelist."""
    cleaned = " ".join(candidate.strip().split())
    if not cleaned:
        return True
    cand_cf = cleaned.casefold()
    parts = [p.rstrip(".") for p in cleaned.split()]
    if any(p.casefold() in _GEOGRAPHIC_AND_PLACE_TOKENS_CF for p in parts):
        return True
    for loc in allowed_locations_cf:
        if not loc:
            continue
        if cand_cf == loc or cand_cf in loc or (len(loc) >= 4 and loc in cand_cf):
            return True
    return False


def collect_sleep_allowed_locations(
    *,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
    requested_topic: str | None = None,
) -> list[str]:
    """Recopila nombres de lugares/escenarios declarados en `blueprint`/`story_bible`/`historical_card`
    para usarlos como whitelist en `detect_sleep_pov_violations`."""
    raw_items: list[str] = []

    def _add(val: Any) -> None:
        s = str(val or "").strip()
        if s:
            raw_items.append(s)

    if blueprint is not None:
        _add(getattr(blueprint, "era_and_setting", None))
        sleep_bible = getattr(blueprint, "sleep_scene_bible", None)
        if sleep_bible is not None:
            _add(getattr(sleep_bible, "historical_setting", None))
            for loc in getattr(sleep_bible, "location_progression", ()) or ():
                _add(loc)
        sb = getattr(blueprint, "story_bible", None)
        if sb is not None:
            _add(getattr(sb, "canonical_location", None))
            for grp in getattr(sb, "verified_facts", ()) or ():
                for place in getattr(grp, "places_and_ships", ()) or ():
                    _add(place)
        fs = getattr(blueprint, "fact_sheet", None)
        if fs is not None:
            _add(getattr(fs, "real_location", None))
            _add(getattr(fs, "exact_location", None))
            for ent in getattr(fs, "entities", ()) or ():
                ent_type = str(getattr(ent, "type", "") or "").casefold()
                if any(k in ent_type for k in ("place", "location", "city", "region", "landmark", "building", "water", "geo")):
                    _add(getattr(ent, "name", None))

    if historical_card is not None:
        _add(getattr(historical_card, "specific_location", None))
        _add(getattr(historical_card, "real_location", None))
        _add(getattr(historical_card, "exact_period", None))

    if requested_topic:
        _add(requested_topic)

    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for piece in re.split(r"[,;/|–—]+", item):
            cleaned = " ".join(piece.strip().split())
            if len(cleaned) >= 3:
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    out.append(cleaned)
    return out


def _extract_candidate_full_person_names(
    text: str,
    *,
    allowed_locations_cf: Sequence[str] = (),
) -> list[str]:
    """Extrae posibles nombres completos (`Nombre Apellido`) descartando lugares, topónimos, fechas y títulos."""
    found: list[str] = []
    seen: set[str] = set()
    for m in _FULL_PROPER_NAME_RE.finditer(text):
        cand = m.group(1).strip()
        parts = cand.split()
        if len(parts) != 2:
            continue
        first, last = parts
        if first in _NON_PERSON_BIGRAM_PREFIXES or last in _NON_PERSON_BIGRAM_SUFFIXES:
            continue
        if _is_toponym_or_place_name(cand, allowed_locations_cf=allowed_locations_cf):
            continue
        key = cand.casefold()
        if key not in seen:
            seen.add(key)
            found.append(cand)
    return found


def detect_sleep_pov_violations(
    scenes: Sequence[Any],
    *,
    pov_mode: Literal["second_person_pure", "third_person_intimate"] | None,
    allowed_locations: Sequence[str] | None = None,
) -> list[tuple[int, str]]:
    """Valida el modo estricto de POV en `sleep_history`:
    - `second_person_pure`: prohíbe nombrar un protagonista humano paralelo en 3.ª persona junto a `you/your`,
      excluyendo topónimos/lugares geográficos, edificios, monumentos y ubicaciones del `story_bible`/`blueprint`.
      Solo dispara por protagonista paralelo si el nombre propio aparece como sujeto de un verbo de agencia
      humana explícita o acompañado de pronombres personales de 3.ª persona (`he/she/his/her/him`).
    - `third_person_intimate`: prohíbe `you/your` y limita el nombre completo del protagonista a máx. 1 vez cada 3 escenas.
    """
    if not scenes or not pov_mode:
        return []

    allowed_locs_cf = [
        " ".join(str(loc or "").strip().split()).casefold()
        for loc in (allowed_locations or ())
        if str(loc or "").strip()
    ]

    def _scene_text(sc: Any) -> str:
        return str(getattr(sc, "narration_text", sc) or "")

    def _scene_id(sc: Any, fallback: int) -> int:
        return int(getattr(sc, "scene_id", fallback) or fallback)

    issues: list[tuple[int, str]] = []

    if pov_mode == "third_person_intimate":
        last_full_name_pos: dict[str, int] = {}
        for idx, sc in enumerate(scenes, start=1):
            sid = _scene_id(sc, idx)
            txt = _scene_text(sc)
            sp_hits = detect_second_person_perspective(txt)
            if sp_hits:
                issues.append(
                    (
                        sid,
                        f"POV 'third_person_intimate' prohíbe pronombres de 2.ª persona ({', '.join(sp_hits[:4])}).",
                    )
                )
            for full_name in _extract_candidate_full_person_names(txt, allowed_locations_cf=allowed_locs_cf):
                key = full_name.casefold()
                prev_pos = last_full_name_pos.get(key)
                if prev_pos is not None and (idx - prev_pos) < 3:
                    issues.append(
                        (
                            sid,
                            f"Nombre completo '{full_name}' repetido en Escena {sid} (ya apareció en Escena {prev_pos}; máx. 1 vez cada 3 escenas).",
                        )
                    )
                else:
                    last_full_name_pos[key] = idx
        return issues

    if pov_mode == "second_person_pure":
        name_scene_occurrences: dict[str, list[tuple[int, str]]] = {}
        single_cap_verb_re = re.compile(r"\b([A-Z][a-z]{2,})\s+([a-z]{2,})\b")

        for idx, sc in enumerate(scenes, start=1):
            sid = _scene_id(sc, idx)
            txt = _scene_text(sc)
            has_2p = bool(detect_second_person_perspective(txt))
            has_3p_pronoun = bool(_THIRD_PERSON_HUMAN_PRONOUN_RE.search(txt))
            flagged_names_in_scene: set[str] = set()

            # 1) Nombres completos (`Nombre Apellido`) que no sean topónimos/lugares
            for full_name in _extract_candidate_full_person_names(txt, allowed_locations_cf=allowed_locs_cf):
                key = full_name.casefold()
                subj_verb_matches = list(
                    re.finditer(rf"\b{re.escape(full_name)}\s+([a-z]{{2,}})\b", txt)
                )
                has_human_agency = any(
                    _HUMAN_AGENCY_VERB_RE.match(m.group(1)) is not None for m in subj_verb_matches
                )
                has_any_subj_verb_with_3p = has_3p_pronoun and bool(
                    re.search(
                        rf"\b{re.escape(full_name)}\s+(?:[a-z]{{2,}}s|[a-z]{{2,}}ed|is|was|has|had)\b",
                        txt,
                        re.IGNORECASE,
                    )
                )
                if has_human_agency or has_any_subj_verb_with_3p:
                    name_scene_occurrences.setdefault(key, []).append((sid, full_name))
                    if has_2p:
                        flagged_names_in_scene.add(key)
                        issues.append(
                            (
                                sid,
                                f"POV 'second_person_pure' mezcla 'you' con protagonista paralelo en 3.ª persona ('{full_name}').",
                            )
                        )

            # 2) Nombres de pila individuales (ej. "Thomas walked... he looked...") acompañados de
            #    verbo de agencia humana explícita Y pronombre personal de 3.ª persona en la misma escena.
            if has_2p and has_3p_pronoun:
                for m in single_cap_verb_re.finditer(txt):
                    cand_name = m.group(1)
                    verb = m.group(2)
                    cand_cf = cand_name.casefold()
                    if not _HUMAN_AGENCY_VERB_RE.match(verb):
                        continue
                    if (
                        cand_cf in _NON_PERSON_SINGLE_CAP_WORDS_CF
                        or cand_cf in _GEOGRAPHIC_AND_PLACE_TOKENS_CF
                        or _is_toponym_or_place_name(cand_name, allowed_locations_cf=allowed_locs_cf)
                    ):
                        continue
                    if any(cand_cf in fn.split() for fn in flagged_names_in_scene):
                        continue
                    if cand_cf not in flagged_names_in_scene:
                        flagged_names_in_scene.add(cand_cf)
                        name_scene_occurrences.setdefault(cand_cf, []).append((sid, cand_name))
                        issues.append(
                            (
                                sid,
                                f"POV 'second_person_pure' mezcla 'you' con protagonista paralelo en 3.ª persona ('{cand_name}').",
                            )
                        )

        already_flagged = {(sid, msg) for sid, msg in issues}
        for occs in name_scene_occurrences.values():
            if len(occs) >= 2:
                for sid, display_name in occs[1:]:
                    msg = f"POV 'second_person_pure' repite protagonista paralelo en 3.ª persona ('{display_name}')."
                    if (sid, msg) not in already_flagged and not any(s == sid and display_name in m for s, m in already_flagged):
                        issues.append((sid, msg))
                        already_flagged.add((sid, msg))

    return issues


_SLEEP_SECOND_PERSON_CONNECTOR_RE = re.compile(
    r"\b(you\s+(?:notice|pause|see))\b",
    re.IGNORECASE,
)


def _normalize_stem_token(tok: str) -> str:
    low = tok.casefold()
    for suf in ("ing", "ed", "es", "s"):
        if len(low) > len(suf) + 3 and low.endswith(suf):
            return low[: -len(suf)]
    return low


def detect_sleep_second_person_connector_overuse(
    scenes: Sequence[Any],
    *,
    window_scenes: int = 3,
) -> list[tuple[int, str]]:
    """Detecta abuso de conectores de 2.ª persona (`You notice`, `You pause`, `You see`) en `sleep_history`.

    Regla: cada conector debe usarse como máximo 1 vez cada 3–4 escenas (nunca >= 2 veces en la
    misma escena ni repetir el mismo conector en una ventana de 3 escenas consecutivas).
    """
    if not scenes:
        return []
    issues: list[tuple[int, str]] = []
    last_seen_idx: dict[str, int] = {}
    for idx, sc in enumerate(scenes):
        sid = int(getattr(sc, "scene_id", idx + 1) or (idx + 1))
        text = str(getattr(sc, "narration_text", sc) or "")
        matches = [re.sub(r"\s+", " ", m.group(1).strip().lower()) for m in _SLEEP_SECOND_PERSON_CONNECTOR_RE.finditer(text)]
        counts: Counter[str] = Counter(matches)
        for conn, cnt in counts.items():
            if cnt >= 2:
                issues.append((sid, f"{conn} ({cnt}x en la misma escena)"))
            elif conn in last_seen_idx and (idx - last_seen_idx[conn]) < max(2, window_scenes):
                issues.append((sid, f"{conn} (repetido dentro de {window_scenes} escenas)"))
            last_seen_idx[conn] = idx
    return issues


_SENSORY_MOTIF_STRUCTURAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for", "from",
        "with", "by", "as", "into", "onto", "over", "under", "beneath", "below", "above",
        "around", "across", "through", "beside", "behind", "between", "against", "toward",
        "towards", "along", "near", "upon", "within", "without", "inside", "outside",
        "about", "after", "before", "during", "down", "back", "away", "off", "out", "up",
        "that", "this", "these", "those", "there", "here", "where", "when", "while", "then",
        "than", "still", "just", "even", "only", "very", "much", "more", "most", "some",
        "each", "every", "both", "such", "also", "again", "same", "other", "another",
        "it", "its", "is", "was", "were", "are", "be", "been", "had", "has", "have",
        "would", "could", "should", "might", "will", "shall", "does", "did",
        "he", "she", "they", "we", "you", "your", "his", "her", "their", "our", "own",
        "not", "no", "so", "if", "all", "any", "few", "many", "now", "too", "yet",
        "el", "la", "los", "las", "un", "una", "unos", "unas", "y", "e", "o", "u", "pero",
        "de", "del", "en", "con", "por", "para", "sin", "sobre", "entre", "hacia", "desde",
        "bajo", "debajo", "encima", "cerca", "lejos", "junto", "contra", "tras", "durante",
        "que", "como", "cuando", "donde", "se", "su", "sus", "mi", "mis", "tu", "tus", "es",
        "era", "fue", "eran", "fueron", "al", "lo", "le", "les", "me", "te", "nos",
    }
)

_DISTINCTIVE_SENSORY_IMAGE_STEMS: frozenset[str] = frozenset(
    {
        "cling", "cloak", "mantle", "lantern", "candl", "candle", "candlelight", "hearth",
        "ember", "fireplace", "chimney", "incens", "incense", "tallow", "beeswax",
        "parchment", "velvet", "wool", "linen", "frost", "drizzl", "drizzle", "mist",
        "whisper", "murmur", "rustl", "rustle", "creak", "crackl", "crackle", "chime",
        "shimmer", "flicker", "glow", "fragranc", "fragrance", "aroma", "scent", "smell",
        "warmth", "chill", "breez", "breeze", "draft", "shadow", "moonlight", "starlight",
        "twilight", "amber", "copper", "brass", "cedar", "pine", "leather", "mahogany",
        "cobbleston", "cobblestone", "raindrop", "snowfall", "hearthfire", "lamplight",
    }
)


_CLOTHING_AND_HISTORICAL_CONTINUITY_STEMS: frozenset[str] = frozenset(
    {
        # Prendas, telas, calzado y descriptores de continuidad de vestimenta histórica (EN)
        "wool", "woolen", "woollen", "cloth", "clothing", "garment", "garments",
        "attire", "apparel", "tunic", "cloak", "coat", "overcoat", "greatcoat",
        "mantle", "shawl", "cape", "hood", "boots", "boot", "shoe", "shoes",
        "hat", "cap", "apron", "trouser", "trousers", "breeches", "shirt",
        "dress", "skirt", "gown", "sleeve", "sleeves", "collar", "cuff", "cuffs",
        "linen", "cotton", "flannel", "tweed", "canvas", "oilskin", "waterproof",
        "leather", "suede", "fur", "felt", "silk", "homespun", "knit", "knitted",
        "woven", "heavy", "thick", "warm", "sturdy", "layered", "layer", "layers",
        "worn", "wear", "wearing", "dressed", "wrapped", "buttoned", "fastened",
        "belted", "hooded", "lined", "rough", "coarse", "plain", "dark", "brown",
        "gray", "grey", "black", "navy",
        # Equivalentes en español
        "ropa", "lana", "capa", "abrigo", "botas", "bota", "zapato", "zapatos",
        "túnica", "tunica", "lino", "cuero", "impermeable", "vestimenta", "prenda",
        "prendas", "sombrero", "gorro", "chal", "grueso", "gruesa", "pesado",
        "pesada", "tejido", "tejida", "algodón", "algodon",
    }
)


def _is_wardrobe_continuity_phrase(content_words: Sequence[str]) -> bool:
    """Devuelve True si todas las palabras de contenido son vestimenta/indumentaria de continuidad histórica."""
    if not content_words:
        return False
    for word in content_words:
        low = word.lower()
        stem = _normalize_stem_token(low)
        if low not in _CLOTHING_AND_HISTORICAL_CONTINUITY_STEMS and stem not in _CLOTHING_AND_HISTORICAL_CONTINUITY_STEMS:
            return False
    return True


def is_severe_consecutive_sensory_duplication(
    prev_text: str,
    curr_text: str,
    matched_motif: str = "",
) -> bool:
    """Devuelve True solo si hay duplicación severa entre escenas adyacentes:
    >= 6 palabras idénticas consecutivas o una oración completa (>= 5 palabras) repetida."""
    prev_words = re.findall(r"[a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ']+", (prev_text or "").lower())
    curr_words = re.findall(r"[a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ']+", (curr_text or "").lower())
    if len(prev_words) >= 6 and len(curr_words) >= 6:
        prev_6grams = {
            tuple(prev_words[i : i + 6]) for i in range(0, len(prev_words) - 5)
        }
        for i in range(0, len(curr_words) - 5):
            gram = tuple(curr_words[i : i + 6])
            if gram in prev_6grams:
                gram_content = [
                    w
                    for w in gram
                    if w not in _SENSORY_MOTIF_STRUCTURAL_STOPWORDS and len(w) >= 4
                ]
                if not _is_wardrobe_continuity_phrase(gram_content):
                    return True

    if matched_motif:
        motif_words = re.findall(r"[a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ']+", matched_motif.lower())
        if len(motif_words) >= 6:
            motif_content = [
                w
                for w in motif_words
                if w not in _SENSORY_MOTIF_STRUCTURAL_STOPWORDS and len(w) >= 4
            ]
            if not _is_wardrobe_continuity_phrase(motif_content):
                return True

    prev_sents = [
        re.sub(r"\s+", " ", re.sub(r"[^a-z0-9áéíóúüñ\s]", " ", s.lower())).strip()
        for s in re.split(r"(?<=[.!?…])\s+|\n+", prev_text or "")
    ]
    curr_sents = [
        re.sub(r"\s+", " ", re.sub(r"[^a-z0-9áéíóúüñ\s]", " ", s.lower())).strip()
        for s in re.split(r"(?<=[.!?…])\s+|\n+", curr_text or "")
    ]
    prev_sent_set = {s for s in prev_sents if len(s.split()) >= 5}
    for s in curr_sents:
        if len(s.split()) >= 5 and s in prev_sent_set:
            return True
    return False


def _extract_scene_sensory_motif_map(text: str) -> dict[str, str]:
    """Extrae `{clave_normalizada: muestra_legible}` de motivos sensoriales distintivos de una escena.

    Excluye stopwords estructurales y frases puramente de continuidad de vestimenta/indumentaria
    histórica (ej. `'woolen clothing and a waterproof cloak'`) que no son muletillas sensoriales.
    """
    motifs: dict[str, str] = {}
    if not text:
        return motifs

    for m in _SENSORY_OF_MOTIF_RE.finditer(text):
        norm = re.sub(r"\s+", " ", m.group(1).strip().lower())
        norm = re.sub(r"\bof\s+(?:the|a|an)\s+", "of ", norm)
        motifs.setdefault(norm, norm)

    for existing in extract_sleep_sensory_motifs(text):
        cleaned = re.sub(r"\s+", " ", existing.strip().lower())
        content = [
            w
            for w in re.findall(r"[a-zA-Z']+", cleaned)
            if w not in _SENSORY_MOTIF_STRUCTURAL_STOPWORDS and len(w) >= 4
        ]
        if len(content) >= 2 and not _is_wardrobe_continuity_phrase(content):
            motifs.setdefault(cleaned, cleaned)

    # N-gramas con stemming liviano:
    # - Exige >= 3 palabras de contenido no-stopword (descarta `'the wood beneath'` con solo 1)
    #   y descarta frases compuestas 100% por vestimenta/continuidad histórica,
    # - O bien un 4-grama donde al menos 2 palabras de contenido son anclas sensoriales/imagery
    #   distintivas (ej. `'clinging to your cloak'` / `'clings to your cloak'`).
    raw_words = re.findall(r"[a-zA-Z']+", text.lower())
    for n in (3, 4, 5, 6):
        for i in range(0, len(raw_words) - n + 1):
            span = raw_words[i : i + n]
            content_words = [
                w
                for w in span
                if w not in _SENSORY_MOTIF_STRUCTURAL_STOPWORDS and len(w) >= 4
            ]
            if _is_wardrobe_continuity_phrase(content_words):
                continue
            if len(content_words) >= 3:
                stem_key = " ".join(_normalize_stem_token(w) for w in span)
                motifs.setdefault(stem_key, " ".join(span))
            elif n == 4 and len(content_words) == 2:
                stems = [_normalize_stem_token(w) for w in content_words]
                if all(st in _DISTINCTIVE_SENSORY_IMAGE_STEMS for st in stems):
                    stem_key = " ".join(_normalize_stem_token(w) for w in span)
                    motifs.setdefault(stem_key, " ".join(span))
    return motifs


def extract_consecutive_scene_avoid_phrases(
    text: str,
    *,
    max_phrases: int = 8,
) -> list[str]:
    """Extrae los motivos y frases sensoriales distintivos de la escena N para inyectarlos como
    `avoid_phrases` al generador de la escena N+1 y prevenir `consecutive_sensory_repetition` de origen."""
    if not text or max_phrases <= 0:
        return []

    candidates: list[str] = []
    seen_norm: set[str] = set()

    def _add(phrase: str) -> None:
        cleaned = re.sub(r"\s+", " ", str(phrase or "").strip().lower())
        if not cleaned or len(cleaned) < 6:
            return
        words = re.findall(r"[a-zA-Z']+", cleaned)
        content = [
            w
            for w in words
            if w not in _SENSORY_MOTIF_STRUCTURAL_STOPWORDS and len(w) >= 4
        ]
        if len(content) < 2 or _is_wardrobe_continuity_phrase(content):
            return
        if cleaned in seen_norm:
            return
        # Evitar sub-fragmentos redundantes si ya agregamos una frase que lo contiene o viceversa
        for existing in list(candidates):
            if cleaned in existing or existing in cleaned:
                if len(cleaned) > len(existing):
                    candidates.remove(existing)
                    seen_norm.discard(existing)
                else:
                    return
        seen_norm.add(cleaned)
        candidates.append(cleaned)

    # 1) Priorizar motivos sensoriales explícitos (`the scent of ...`, plantillas sensoriales)
    for m in _SENSORY_OF_MOTIF_RE.finditer(text):
        _add(m.group(1))
    for existing in extract_sleep_sensory_motifs(text):
        _add(existing)

    # 2) Completar con n-gramas sensoriales distintivos que contengan anclas en `_DISTINCTIVE_SENSORY_IMAGE_STEMS`
    motif_map = _extract_scene_sensory_motif_map(text)
    scored_ngrams: list[tuple[int, int, str]] = []
    for phrase in motif_map.values():
        words = re.findall(r"[a-zA-Z']+", phrase.lower())
        stems = [_normalize_stem_token(w) for w in words if w not in _SENSORY_MOTIF_STRUCTURAL_STOPWORDS]
        distinctive_hits = sum(1 for st in stems if st in _DISTINCTIVE_SENSORY_IMAGE_STEMS)
        if distinctive_hits >= 1:
            scored_ngrams.append((distinctive_hits, len(words), phrase))
    scored_ngrams.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for _, _, phrase in scored_ngrams:
        _add(phrase)
        if len(candidates) >= max_phrases:
            break

    return candidates[:max_phrases]


def detect_consecutive_sensory_motif_repetition(
    scenes: Sequence[Any],
    *,
    window_scenes: int = 3,
) -> list[tuple[int, str]]:
    """Detecta motivos sensoriales distintivos o frases de >= 2 palabras sensoriales / >= 3 palabras de contenido
    repetidas dentro de una ventana de `window_scenes` escenas (por defecto 3 escenas: actual vs. 2 previas).

    Filtra stopwords, palabras estructurales (`the`, `beneath`, `around`, etc.) y detalles puros de
    continuidad histórica/vestimenta (`'woolen clothing and a waterproof cloak'`) para evitar falsos positivos.
    """
    if len(scenes) < 2:
        return []

    _SENSORY_BIGRAM_RE = re.compile(
        r"\b(exposed\s+skin|leather\s+shoes|peat\s+smoke|salt\s+spray|cold\s+mist|damp\s+air|warm\s+glow|"
        r"wood\s+smoke|pine\s+resin|wet\s+stone|iron\s+latch|wool\s+blanket|oil\s+lamp)\b",
        re.IGNORECASE,
    )

    def _scene_motifs_with_sensory_bigrams(text: str) -> dict[str, str]:
        motifs = _extract_scene_sensory_motif_map(text)
        for m in _SENSORY_BIGRAM_RE.finditer(text or ""):
            phrase = " ".join(m.group(1).split())
            motifs.setdefault(phrase.casefold(), phrase)
        return motifs

    issues: list[tuple[int, str]] = []
    lookback = max(1, int(window_scenes) - 1)
    history: list[dict[str, str]] = [
        _scene_motifs_with_sensory_bigrams(str(getattr(scenes[0], "narration_text", scenes[0]) or ""))
    ]
    for idx in range(1, len(scenes)):
        sc = scenes[idx]
        sid = int(getattr(sc, "scene_id", idx + 1) or (idx + 1))
        curr_motifs = _scene_motifs_with_sensory_bigrams(str(getattr(sc, "narration_text", sc) or ""))
        recent_keys: set[str] = set()
        for prev_map in history[-lookback:]:
            recent_keys.update(prev_map.keys())
        overlap = sorted(recent_keys & set(curr_motifs))
        if overlap:
            best_key = max(overlap, key=lambda k: len(curr_motifs[k].split()))
            issues.append((sid, curr_motifs[best_key]))
        history.append(curr_motifs)
    return issues


_SLEEP_SHORE_LOCATION_RE = re.compile(
    r"\b(?:shore|shoreline|bank|dock|pier|wharf|jetty|harbor\s+edge|beach|cobblestone\s+quay)\b",
    re.IGNORECASE,
)
_SLEEP_IN_BOAT_RE = re.compile(
    r"\b(?:inside\s+the\s+(?:boat|skiff|vessel|craft|canoe)|seated\s+in\s+the\s+(?:boat|skiff|vessel)|"
    r"aboard\s+the\s+(?:boat|skiff|vessel)|the\s+(?:boat|skiff)\s+(?:glides|drifts|rocks|sways)\s+beneath\s+you|"
    r"rowing\s+across|oars\s+dip\s+into)\b",
    re.IGNORECASE,
)
_SLEEP_BOARDING_TRANSITION_RE = re.compile(
    r"\b(?:step\s+(?:into|aboard|onto)|climb\s+(?:into|aboard)|board\s+the|push\s+off|untie\s+the|"
    r"settle\s+into\s+the\s+(?:wooden\s+)?seat|lower\s+yourself\s+into)\b",
    re.IGNORECASE,
)


def detect_sleep_abrupt_spatial_teleport(scenes: Sequence[Any]) -> list[tuple[int, str]]:
    """Detecta teletransportaciones físicas en `sleep_history` (ej. pasar de la orilla a estar ya dentro del bote sin narrar el embarque)."""
    if len(scenes) < 2:
        return []
    issues: list[tuple[int, str]] = []
    for idx in range(1, len(scenes)):
        prev_txt = str(getattr(scenes[idx - 1], "narration_text", scenes[idx - 1]) or "")
        curr_txt = str(getattr(scenes[idx], "narration_text", scenes[idx]) or "")
        sid = int(getattr(scenes[idx], "scene_id", idx + 1) or (idx + 1))
        if (
            _SLEEP_SHORE_LOCATION_RE.search(prev_txt)
            and not _SLEEP_IN_BOAT_RE.search(prev_txt)
            and _SLEEP_IN_BOAT_RE.search(curr_txt)
            and not _SLEEP_BOARDING_TRANSITION_RE.search(prev_txt[-320:] + " " + curr_txt[:360])
        ):
            issues.append(
                (
                    sid,
                    "Transición física faltante: la escena anterior termina en la orilla/muelle y esta escena "
                    "arranca ya dentro del bote sin narrar el embarque.",
                )
            )
    return issues


_ES_MATERIAL_PAIRS: tuple[tuple[str, re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        "llave",
        re.compile(r"\bllave\s+de\s+madera\b|\bmadera\s+(?:tallada|oscura|gastada)\b[^.]{0,60}\bllave\b", re.IGNORECASE),
        re.compile(r"\b(?:fr[ií]o\s+del\s+metal|metal\s+fr[ií]o|llave\s+met[aá]lica|hierro\s+fr[ií]o|acero\s+fr[ií]o)\b", re.IGNORECASE),
        "llave descrita como de madera y luego como metal frío",
    ),
    (
        "puerta",
        re.compile(r"\bpuerta\s+de\s+madera\b", re.IGNORECASE),
        re.compile(r"\b(?:puerta\s+de\s+hierro|puerta\s+met[aá]lica|chapa\s+met[aá]lica\s+de\s+la\s+puerta)\b", re.IGNORECASE),
        "puerta descrita como de madera y luego como hierro/metal",
    ),
)

_ES_BEDROOM_RE = re.compile(r"\b(?:dormitorio|habitaci[oó]n|cuarto|cama|almohada|s[aá]banas)\b", re.IGNORECASE)
_ES_FOREST_RE = re.compile(r"\b(?:en\s+medio\s+del\s+bosque|entre\s+los\s+[aá]rboles\s+del\s+bosque|dentro\s+del\s+monte|el\s+bosque\s+me\s+rodeaba)\b", re.IGNORECASE)
_ES_EXIT_TRANSITION_RE = re.compile(
    r"\b(?:sal[ií]\s+de|abr[ií]\s+la\s+puerta|cruc[eé]\s+(?:el\s+umbral|la\s+puerta|el\s+patio)|"
    r"camin[eé]\s+hacia|baj[eé]\s+las\s+escaleras|me\s+levant[eé]\s+y\s+sal[ií]|me\s+adentr[eé])\b",
    re.IGNORECASE,
)
_ES_DIALOGUE_RUNON_RE = re.compile(
    r'["«—]([^"»—\n]{35,})["»—]'
)
_ES_DIALOGUE_RUNON_CUES_RE = re.compile(
    r"\b(?:ten\s+cuidado|no\s+vayas|escuchame|esc[uú]chame|mir[aá]|o[ií]me|pero\s+recuerda)\s+[a-z\u00e0-\u00ff]{2,}",
    re.IGNORECASE,
)


def detect_spanish_object_material_contradictions(scenes: Sequence[Any]) -> list[tuple[int, str, str]]:
    """Detecta inconsistencias físicas de material del mismo objeto en oraciones cercanas en español."""
    issues: list[tuple[int, str, str]] = []
    for idx, sc in enumerate(scenes, start=1):
        sid = int(getattr(sc, "scene_id", idx) or idx)
        text = str(getattr(sc, "narration_text", sc) or "")
        for obj_name, pat_a, pat_b, desc in _ES_MATERIAL_PAIRS:
            m_a = pat_a.search(text)
            m_b = pat_b.search(text)
            if m_a and m_b and abs(m_a.start() - m_b.start()) <= 500:
                issues.append((sid, obj_name, f"Inconsistencia física de objeto: {desc}."))
    return issues


def detect_spanish_abrupt_spatial_teleport(scenes: Sequence[Any]) -> list[tuple[int, str]]:
    """Detecta cortes espaciales abruptos en español (ej. dormitorio -> bosque sin narrar la salida)."""
    if len(scenes) < 2:
        return []
    issues: list[tuple[int, str]] = []
    for idx in range(1, len(scenes)):
        prev_txt = str(getattr(scenes[idx - 1], "narration_text", scenes[idx - 1]) or "")
        curr_txt = str(getattr(scenes[idx], "narration_text", scenes[idx]) or "")
        sid = int(getattr(scenes[idx], "scene_id", idx + 1) or (idx + 1))
        if (
            _ES_BEDROOM_RE.search(prev_txt[-400:])
            and not _ES_FOREST_RE.search(prev_txt[-400:])
            and _ES_FOREST_RE.search(curr_txt[:400])
            and not _ES_EXIT_TRANSITION_RE.search(prev_txt[-320:] + " " + curr_txt[:360])
        ):
            issues.append(
                (
                    sid,
                    "Transición espacial faltante: se corta de un dormitorio/habitación al bosque sin narrar la salida.",
                )
            )
    return issues


def detect_spanish_unpunctuated_dialogue_runons(scenes: Sequence[Any]) -> list[tuple[int, str]]:
    """Detecta diálogos en español sin pausas/comas internas que el TTS pega en una sola cláusula."""
    issues: list[tuple[int, str]] = []
    for idx, sc in enumerate(scenes, start=1):
        sid = int(getattr(sc, "scene_id", idx) or idx)
        text = str(getattr(sc, "narration_text", sc) or "")
        for m in _ES_DIALOGUE_RUNON_RE.finditer(text):
            quote = m.group(1).strip()
            if not any(p in quote for p in (",", ";", ":", ".", "!", "?", "…")) and _ES_DIALOGUE_RUNON_CUES_RE.search(quote):
                issues.append((sid, quote))
    return issues


def detect_sleep_period_anachronisms(
    text: str,
    *,
    historical_card: Any | None = None,
    era_and_setting: str | None = None,
) -> list[str]:
    """Detecta anacronismos de período en `sleep_history` (ej. 'paperbacks' en 1850 o ítems de `anachronisms_to_avoid`)."""
    if not text:
        return []
    hits: list[str] = []
    seen: set[str] = set()

    if historical_card is not None:
        for raw_item in getattr(historical_card, "anachronisms_to_avoid", ()) or ():
            term = str(raw_item or "").strip()
            if len(term) < 3:
                continue
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE):
                key = term.casefold()
                if key not in seen:
                    seen.add(key)
                    hits.append(term)

    era_blob = " ".join(
        str(x or "")
        for x in (
            era_and_setting,
            getattr(historical_card, "exact_period", None) if historical_card is not None else None,
            getattr(historical_card, "specific_location", None) if historical_card is not None else None,
        )
    )
    if _PRE_1900_ERA_RE.search(era_blob):
        for label, pat in _PRE_1900_ANACHRONISM_PATTERNS:
            m = pat.search(text)
            if m:
                val = m.group(0).strip()
                key = label.casefold()
                if key not in seen:
                    seen.add(key)
                    hits.append(val)
    if _PRE_1880_ERA_RE.search(era_blob):
        for label, pat in _PRE_1880_ANACHRONISM_PATTERNS:
            m = pat.search(text)
            if m:
                val = m.group(0).strip()
                key = label.casefold()
                if key not in seen:
                    seen.add(key)
                    hits.append(val)
    return hits


_CROSS_GENRE_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
_LEXICAL_FATIGUE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for", "from",
        "with", "by", "as", "into", "over", "under", "that", "this", "these", "those", "it",
        "its", "is", "was", "were", "are", "be", "been", "had", "has", "have", "he", "she",
        "they", "we", "you", "your", "his", "her", "their", "our", "not", "no", "so", "if",
        "el", "la", "los", "las", "un", "una", "unos", "unas", "y", "e", "o", "u", "pero",
        "de", "del", "en", "con", "por", "para", "sin", "sobre", "entre", "hacia", "desde",
        "que", "como", "cuando", "donde", "se", "su", "sus", "mi", "mis", "tu", "tus", "es",
        "era", "fue", "eran", "fueron", "al", "lo", "le", "les", "me", "te", "nos",
    }
)
_FULL_PERSON_NAME_RE = re.compile(
    r"\b([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}){1,3})\b"
)
_NON_PERSON_NAME_PREFIXES: frozenset[str] = frozenset(
    {
        "the", "new", "old", "san", "santa", "saint", "mount", "lake", "river", "port",
        "fort", "cape", "bay", "sea", "ocean", "island", "street", "avenue", "road",
        "north", "south", "east", "west", "united", "great", "royal", "bronze", "iron",
        "la", "el", "los", "las", "san", "santa", "río", "mar", "monte", "calle",
        "avenida", "plaza", "puerto", "estación", "tratado", "guerra", "imperio",
        "following", "while", "during", "after", "before", "within", "among",
        "despite", "however", "according", "tras", "mientras", "durante", "después", "antes",
    }
)


_CAST_BIBLE_NON_PERSON_TERMS: frozenset[str] = frozenset(
    {
        "whatsapp", "google", "google drive", "google maps", "excel", "word", "pdf",
        "mercado pago", "mercado libre", "banco nación", "banco central", "banco galicia",
        "banco santander", "banco provincia", "banco bbva", "registro civil",
        "registro público", "código civil", "código penal", "policía federal",
        "defensa del consumidor", "recursos humanos", "ministerio público",
        "juzgado civil", "notaría pública", "carta documento", "correo argentino",
        "caja de ahorro", "cuenta corriente", "contrato de alquiler",
        "transferencia bancaria", "oficina central", "administración central",
        "año nuevo", "noche buena", "semana santa", "día de la madre", "día del padre",
        "facebook", "instagram", "tiktok", "gmail", "outlook", "zoom", "uber", "netflix",
        "spotify", "paypal", "visa", "mastercard", "american express", "linkedin",
        "youtube", "reddit", "airbnb", "amazon", "zelle", "bizum", "buenos aires",
        "ciudad de méxico", "nueva york", "santa fe", "san telmo", "palermo",
        "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo",
        "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
        "septiembre", "octubre", "noviembre", "diciembre",
    }
)

_CAST_BIBLE_NON_HUMAN_ENTITY_TOKENS: frozenset[str] = frozenset(
    {
        # Instituciones, oficinas, departamentos, documentos, lugares y empresas (ES)
        "estudio", "notarial", "notaría", "notaria", "escribanía", "escribania",
        "bufete", "juzgado", "tribunal", "corte", "fiscalía", "fiscalia",
        "comisaría", "comisaria", "registro", "banco", "finanzas",
        "recursos", "humanos", "directorio", "junta", "comité", "comite",
        "departamento", "oficina", "ministerio", "hospital", "clínica", "clinica",
        "universidad", "facultad", "colegio", "escuela", "empresa",
        "corporación", "corporacion", "grupo", "asociación", "asociacion",
        "fundación", "fundacion", "sociedad", "consultoría", "consultoria",
        "inmobiliaria", "hotel", "restaurante", "avenida", "calle", "plaza",
        "barrio", "ciudad", "provincia", "estado", "edificio", "consorcio",
        "centro", "carta", "contrato", "cuenta", "caja", "código", "codigo",
        "policía", "policia", "correo", "administración", "administracion",
        "defensa", "municipalidad", "ayuntamiento", "gobierno",
        "secretaría", "secretaria", "gerencia", "dirección", "direccion",
        "auditoría", "auditoria", "contaduría", "contaduria",
        "tesorería", "tesoreria", "cámara", "camara", "sucursal", "agencia",
        "instituto", "laboratorio", "farmacia", "supermercado", "aeropuerto",
        "estación", "estacion", "parque", "sala", "comercio",
        "civil", "penal", "laboral", "comercial", "público", "publico",
        "pública", "publica", "nacional", "federal", "municipal", "provincial",
        "central", "general", "superior", "suprema", "supremo",
        "ejecutivo", "directivo", "legal", "jurídico", "juridico",
        "jurídica", "juridica", "bancario", "bancaria", "financiero",
        "financiera", "inmobiliario", "notariales",
        # Documentos, correos, trámites legales, financieros y administrativos (ES)
        "acuerdo", "acuerdos", "divorcio", "venta", "ventas", "compra", "compras",
        "propiedad", "propiedades", "confirmación", "confirmacion",
        "transferencia", "transferencias", "factura", "facturas", "recibo", "recibos",
        "certificado", "certificados", "escritura", "escrituras", "sentencia", "sentencias",
        "demanda", "demandas", "notificación", "notificacion", "informe", "informes",
        "reporte", "reportes", "acta", "actas", "documento", "documentos",
        "expediente", "expedientes", "archivo", "archivos", "carpeta", "carpetas",
        "correos", "mensaje", "mensajes", "asunto", "cuentas", "saldo", "saldos",
        "préstamo", "prestamo", "hipoteca", "garantía", "garantia", "aval",
        "crédito", "credito", "pago", "pagos", "depósito", "deposito", "cheque", "cheques",
        "herencia", "testamento", "resolución", "resolucion", "reunión", "reunion",
        "audiencia", "juicio", "caso", "plan", "proyecto", "propuesta",
        "actualización", "actualizacion", "capítulo", "capitulo", "parte", "final",
        "anexo", "anexos", "cláusula", "clausula", "cláusulas", "clausulas",
        "comprobante", "comprobantes", "alquiler", "arrendamiento", "comodato",
        "desalojo", "embargo", "fideicomiso", "liquidación", "liquidacion",
        "rescisión", "rescision", "renovación", "renovacion", "cesión", "cesion",
        "balance", "presupuesto", "reclamo", "denuncia", "citación", "citacion",
        "intimación", "intimacion", "constancia", "copia", "borrador", "resumen",
        "detalle", "historial", "movimiento", "movimientos", "operación", "operacion",
        "transacción", "transaccion", "inversión", "inversion", "capital", "cuota",
        "impuesto", "impuestos", "seguro", "póliza", "poliza", "licencia", "permiso",
        "autorización", "autorizacion", "solicitud", "trámite", "tramite",
        "gestión", "gestion", "servicio", "servicios", "asamblea", "sesión", "sesion",
        "firma", "plazo", "cierre", "apertura", "aviso", "alerta", "respuesta",
        "nota", "lista", "reglamento", "estatuto", "protocolo", "política", "politica",
        # Carreras, profesiones y áreas corporativas/académicas (ES)
        "ingeniería", "ingenieria", "arquitectura", "derecho", "medicina",
        "contabilidad", "logística", "logistica", "marketing", "sistemas",
        "presidencia", "economía", "economia", "psicología", "psicologia",
        "sociología", "sociologia", "biología", "biologia", "informática",
        "informatica", "tecnología", "tecnologia", "abogacía", "abogacia",
        # Empresas, marcas y sufijos corporativos (EN/ES)
        "tech", "solutions", "systems", "global", "digital", "labs",
        "ventures", "holdings", "partners", "capital", "logistics",
        "media", "studio", "design", "works", "corp", "inc", "llc", "ltd",
        "s.a.", "s.r.l.", "s.a.s.", "technologies", "industries",
        "enterprises", "services", "network", "networks", "software",
        "cloud", "innovations", "dynamics", "interactive", "creative",
        "productions", "properties", "realty", "motors", "airlines",
        "express", "international", "internacional", "soluciones",
        "tecnologías", "tecnologias", "inversiones", "constructora",
        "asociados",
        # Equivalentes en inglés (EN)
        "office", "department", "ministry", "court", "bank", "finance",
        "human", "resources", "board", "committee", "clinic", "university",
        "faculty", "college", "school", "company", "corporation", "group",
        "association", "foundation", "society", "consulting", "agency",
        "restaurant", "avenue", "street", "square", "district", "city",
        "province", "state", "notary", "registry", "firm", "bureau",
        "council", "institute", "center", "centre", "building",
    }
)

_CAST_BIBLE_NON_PERSON_PREFIXES: frozenset[str] = (
    _NON_PERSON_NAME_PREFIXES
    | _CAST_BIBLE_NON_HUMAN_ENTITY_TOKENS
    | frozenset({"día", "año", "semana", "noche"})
)


_CAST_BIBLE_ABSTRACT_SUFFIX_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "soledad", "trinidad", "caridad", "piedad", "natividad", "felicidad",
        "florencia", "clemencia", "prudencia", "hortensia",
        "ventura", "laura", "maura",
        "maría", "maria", "valeria", "victoria", "gloria", "nuria", "daria",
        "federico", "enrico", "américo", "americo", "mónica", "monica",
        "verónica", "veronica", "angélica", "angelica", "jéssica", "jessica",
        "érica", "erica",
    }
)
_CAST_BIBLE_COMMON_ABSTRACT_SUFFIXES: tuple[str, ...] = (
    "ría", "ria",
    "logía", "logia",
    "ción", "cion",
    "sión", "sion",
    "dad", "tad",
    "miento",
    "encia", "ancia",
    "aje",
    "ura",
    "tural",
    "cial",
    "nal",
    "rial",
    "tivo", "tiva",
    "ico", "ica",
)


def _has_non_human_morphological_suffix(token_lower: str) -> bool:
    if len(token_lower) < 5 or token_lower in _CAST_BIBLE_ABSTRACT_SUFFIX_EXCEPTIONS:
        return False
    return token_lower.endswith(_CAST_BIBLE_COMMON_ABSTRACT_SUFFIXES)


def _is_spanish_common_or_abstract_noun_token(token_lower: str) -> bool:
    if not token_lower:
        return True
    if (
        token_lower in _CAST_BIBLE_NON_HUMAN_ENTITY_TOKENS
        or token_lower in _CAST_BIBLE_NON_PERSON_PREFIXES
        or token_lower in _NON_PERSON_NAME_PREFIXES
    ):
        return True
    return _has_non_human_morphological_suffix(token_lower)


def _is_cast_bible_non_human_entity_phrase(parts: Sequence[str]) -> bool:
    """Descarta frases de instituciones, lugares, oficinas, empresas, carreras/disciplinas,
    títulos de documentos/correos o conceptos/adjetivos abstractos que no son personas."""
    if not parts:
        return True
    lowered = [p.casefold() for p in parts]
    if lowered[0] in _CAST_BIBLE_NON_PERSON_PREFIXES:
        return True
    if any(tok in _CAST_BIBLE_NON_HUMAN_ENTITY_TOKENS for tok in lowered):
        return True
    if lowered[-1] in _NON_PERSON_NAME_PREFIXES:
        return True
    # Filtro morfológico directo sobre el 1.º o 2.º término (carreras, disciplinas, adjetivos abstractos)
    if _has_non_human_morphological_suffix(lowered[0]):
        return True
    if len(lowered) >= 2 and _has_non_human_morphological_suffix(lowered[1]):
        return True
    # Si la mayoría de las palabras del candidato son sustantivos comunes/abstractos en español, descartar
    common_count = sum(1 for tok in lowered if _is_spanish_common_or_abstract_noun_token(tok))
    if common_count * 2 > len(lowered):
        return True
    return False


_COMMON_GIVEN_NAMES_ES_EN: frozenset[str] = frozenset(
    {
        # Masculinos ES
        "adrián", "adrian", "agustín", "agustin", "alberto", "alejandro", "alfredo",
        "andrés", "andres", "antonio", "arturo", "bruno", "carlos", "césar", "cesar",
        "cristian", "damián", "damian", "daniel", "david", "diego", "eduardo",
        "elías", "elias", "emilio", "enrique", "esteban", "fabián", "fabian",
        "facundo", "federico", "felipe", "fernando", "francisco", "franco",
        "gabriel", "germán", "german", "gonzalo", "guillermo", "gustavo",
        "héctor", "hector", "hernán", "hernan", "horacio", "hugo", "ignacio",
        "iván", "ivan", "jaime", "javier", "joaquín", "joaquin", "jorge",
        "josé", "jose", "juan", "julián", "julian", "julio", "leandro",
        "leonardo", "lorenzo", "lucas", "luis", "manuel", "marcelo", "marcos",
        "mariano", "mario", "martín", "martin", "mateo", "matías", "matias",
        "mauricio", "maximiliano", "miguel", "nicolás", "nicolas", "omar",
        "óscar", "oscar", "pablo", "patricio", "pedro", "rafael", "ramiro",
        "ramón", "ramon", "raúl", "raul", "ricardo", "roberto", "rodrigo",
        "rubén", "ruben", "salvador", "santiago", "sebastián", "sebastian",
        "sergio", "simón", "simon", "tomás", "tomas", "valentín", "valentin",
        "víctor", "victor",
        # Femeninos ES
        "abril", "agustina", "alejandra", "alicia", "amalia", "ana", "andrea",
        "ángela", "angela", "angélica", "angelica", "antonella", "beatriz",
        "belén", "belen", "camila", "carla", "carmen", "carolina", "catalina",
        "cecilia", "clara", "claudia", "constanza", "cristina", "daniela",
        "diana", "elena", "elisa", "emilia", "estefanía", "estefania", "eva",
        "fernanda", "florencia", "gabriela", "gloria", "graciela", "inés", "ines",
        "irene", "isabel", "jimena", "josefina", "julia", "juliana", "julieta",
        "karina", "laura", "leticia", "liliana", "lorena", "lucía", "lucia",
        "luisa", "magdalena", "marcela", "margarita", "maría", "maria", "mariana",
        "marta", "martina", "mercedes", "micaela", "milagros", "miriam",
        "mónica", "monica", "nadia", "natalia", "noelia", "nora", "olga",
        "patricia", "paula", "pilar", "raquel", "rebeca", "rocío", "rocio",
        "romina", "rosa", "rosario", "sandra", "sara", "silvia", "sofía", "sofia",
        "soledad", "sonia", "susana", "tamara", "teresa", "valentina", "valeria",
        "vanesa", "vanessa", "verónica", "veronica", "victoria", "virginia",
        "viviana", "ximena", "yanina", "yolanda",
        # Comunes EN
        "andrew", "anthony", "ashley", "betty", "brian", "charles", "claire",
        "edward", "elizabeth", "emily", "emma", "george", "hannah", "james",
        "jennifer", "jessica", "john", "karen", "kevin", "linda", "lisa",
        "margaret", "mark", "mary", "matthew", "michael", "nancy", "olivia",
        "paul", "rachel", "richard", "robert", "sarah", "sophia", "steven",
        "susan", "thomas", "william",
    }
)

_PERSON_CONTEXT_BEFORE_RE = re.compile(
    r"(?:"
    r"\b(?:dijo|respondi[oó]|contest[oó]|pregunt[oó]|grit[oó]|susurr[oó]|murmur[oó]|"
    r"exclam[oó]|anunci[oó]|exigi[oó]|replic[oó]|agreg[oó]|añadi[oó]|insisti[oó]|"
    r"advirti[oó]|confirm[oó]|aclar[oó]|coment[oó]|explic[oó]|confes[oó]|rog[oó]|"
    r"pidi[oó]|llam[oó]|escribi[oó]|mir[oó]|sonri[oó]|soy|hola|se\s+llama(?:ba)?)\b|"
    r"\b(?:llam[eé]|escrib[ií]|respond[ií]|le\s+dije|salud[oóeé]|conoc[ií]|vi|encontr[eé])\s+a\b|"
    r"\b(?:cruc[eé]|reun[ií]|habl[eé])\s+con\b|"
    r"\b(?:mi|tu|su|el|la)\s+(?:espos[oa]|marido|mujer|jef[ea]|herman[oa]|cuñad[oa]|"
    r"suegr[oa]|t[ií][oa]|prim[oa]|novi[oa]|abogad[oa]|doctor[a]?|m[eé]dic[oa]|escriban[oa]|"
    r"contador[a]?|soci[oa]|vecin[oa]|amig[oa]|compañer[oa]|madre|padre|mam[aá]|pap[aá]|"
    r"hij[oa]|juez|gerente|director[a]?|president[ea]|colega|cliente|inquilin[oa]|propietari[oa]|dueñ[oa])\b|"
    r"\b(?:señor|senor|señora|senora|sr\.?|sra\.?|dr\.?|dra\.?|don|doña|dona)\b"
    r")[\s,:;\"“«-]{0,6}$",
    re.IGNORECASE,
)

_PERSON_CONTEXT_AFTER_RE = re.compile(
    r"^[\s,:;\"”»-]{0,6}(?:"
    r"(?:me|te|le|nos|les|se)\s+)?"
    r"(?:dijo|respondi[oó]|contest[oó]|pregunt[oó]|grit[oó]|susurr[oó]|murmur[oó]|"
    r"exclam[oó]|anunci[oó]|exigi[oó]|replic[oó]|agreg[oó]|añadi[oó]|insisti[oó]|"
    r"advirti[oó]|confirm[oó]|aclar[oó]|coment[oó]|explic[oó]|confes[oó]|rog[oó]|"
    r"pidi[oó]|llam[oó]|escribi[oó]|mir[oó]|sonri[oó]|entr[oó]|sali[oó]|lleg[oó]|"
    r"abri[oó]|cerr[oó]|firm[oó]|tom[oó]|dej[oó]|levant[oó]|acerc[oó]|apareci[oó])\b",
    re.IGNORECASE,
)


def _has_real_person_signal(
    text: str,
    cand: str,
    *,
    match_start: int | None = None,
    match_end: int | None = None,
    from_relation_match: bool = False,
) -> bool:
    """Verifica si un candidato capitalizado tiene señal real de persona humana antes de bloquear como ERROR:
    a) contexto explícito de diálogo/persona (verbo de habla/acción humana o vínculo/título), o
    b) primera palabra en lista estándar de nombres de pila ES/EN, o repetición >= 2 veces en la escena.
    """
    if from_relation_match:
        return True
    parts = [p for p in (cand or "").strip().split() if p]
    if not parts:
        return False
    if parts[0].casefold() in _COMMON_GIVEN_NAMES_ES_EN:
        return True
    occurrences = list(re.finditer(r"\b" + re.escape(cand) + r"\b", text))
    if len(occurrences) >= 2:
        return True
    spans = [(match_start, match_end)] if (match_start is not None and match_end is not None) else [
        (m.start(), m.end()) for m in occurrences
    ]
    for s_idx, e_idx in spans:
        before_win = text[max(0, s_idx - 35) : s_idx]
        after_win = text[e_idx : min(len(text), e_idx + 35)]
        if _PERSON_CONTEXT_BEFORE_RE.search(before_win) or _PERSON_CONTEXT_AFTER_RE.search(after_win):
            return True
    return False

_CAST_RELATION_NAME_RE = re.compile(
    r"\b(?:mi\s+(?:cuñad[oa]|suegr[oa]|herman[oa]|tí[oa]|prim[oa]|espos[oa]|marido|mujer|"
    r"novi[oa]|jef[ea]|abogad[oa]|vecin[oa]|madre|padre|mamá|papá|hij[oa]|amig[oa]|"
    r"compañer[oa]|soci[oa]|inquilin[oa]|propietari[oa]|dueñ[oa])|"
    r"llam[eé]\s+a|escrib[ií]\s+a|respond[ií]\s+a|le\s+dije\s+a|se\s+llamaba|se\s+llama)\s+"
    r"([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}){0,2})\b"
)

_FEMALE_NARRATOR_MARKERS_RE = re.compile(
    r"\b(?:"
    r"estoy\s+casada|"
    r"soy\s+(?:abogada|ingeniera|arquitecta|m[eé]dica|doctora|profesora|madre|mam[aá]|"
    r"diseñadora|contadora|enfermera|propietaria|dueña|inquilina|mujer)|"
    r"mi\s+(?:esposo|marido)|"
    r"yo\s+estaba\s+embarazada|qued[eé]\s+embarazada|"
    r"me\s+qued[eé]\s+sola|"
    r"me\s+sent[ií]\s+(?:sola|traicionada|engañada|humillada|cansada|harta)|"
    r"yo\s+estaba\s+(?:segura|cansada|convencida|harta|sola|decidida|dispuesta|acostumbrada)|"
    r"como\s+mujer|"
    r"fui\s+ingenua"
    r")\b",
    re.IGNORECASE,
)

_MALE_NARRATOR_MARKERS_RE = re.compile(
    r"\b(?:"
    r"estoy\s+casado|"
    r"soy\s+(?:abogado|ingeniero|arquitecto|m[eé]dico|doctor|profesor|padre|pap[aá]|"
    r"diseñador|contador|enfermero|propietario|dueño|inquilino|hombre)|"
    r"mi\s+(?:esposa|mujer)|"
    r"me\s+qued[eé]\s+solo|"
    r"me\s+sent[ií]\s+(?:solo|traicionado|engañado|humillado|cansado|harto)|"
    r"yo\s+estaba\s+(?:seguro|cansado|convencido|harto|solo|decidido|dispuesto|acostumbrado)|"
    r"como\s+hombre|"
    r"fui\s+ingenuo"
    r")\b",
    re.IGNORECASE,
)

_DIALOGUE_QUOTE_STRIP_RE = re.compile(r'["“«][^"”»]{1,240}["”»]')


def format_cast_bible_prompt_block(cast_bible: Any | None) -> str:
    """Formatea una `CastBible` en un bloque compacto para inyectar en prompts de `confesiones_venganza`.

    No incluye `scene_beats`: cada prompt ya recibe los beats de su escena y el resumen de las anteriores.
    """
    if cast_bible is None:
        return ""
    from src.confession_coherence import confession_aita_phrase, resolve_protagonist_gender

    gender = resolve_protagonist_gender(cast_bible)
    name = str(getattr(cast_bible, "protagonist_name", "") or "").strip()
    role = str(getattr(cast_bible, "narrator_role", "") or "").strip()
    ant_name = str(getattr(cast_bible, "antagonist_name", "") or "").strip()
    ant_rel = str(getattr(cast_bible, "antagonist_relation", "") or "").strip()
    supporting = [str(x).strip() for x in (getattr(cast_bible, "supporting_characters", ()) or ()) if str(x).strip()]
    conflict = str(getattr(cast_bible, "core_asset_or_conflict", "") or "").strip()

    gender_es = "masculino (hombre)" if gender == "M" else "femenino (mujer)"
    ant_gender = {"F": ", mujer", "M": ", hombre"}.get(str(getattr(cast_bible, "antagonist_gender", "") or ""), "")
    lines = [
        "CAST_BIBLE (CONTINUIDAD ESTRICTA DE ELENCO Y ROLES — NO MODIFICAR):",
        f"- Narrador (yo): {f'{name} | ' if name else ''}género {gender_es} | rol: {role}",
        f"- Pregunta de apertura: empieza con '{confession_aita_phrase(gender)}'. Adjetivos y participios del narrador, siempre en {gender_es.split()[0]}.",
        f"- Antagonista único: {ant_name} ({ant_rel}{ant_gender})",
        f"- Personajes secundarios permitidos: {', '.join(supporting) if supporting else '(ninguno adicional)'}",
        f"- Bien/conflicto central: {conflict}",
    ]
    names_by_role: dict[str, list[str]] = {}
    for entity in getattr(cast_bible, "entities", ()) or ():
        names_by_role.setdefault(str(entity.role), []).append(str(entity.name).strip())
    if names_by_role:
        lines.append("- TABLA DE ENTIDADES (cada nombre tiene UN solo rol; el empleador NUNCA es cliente):")
        lines += [f"  - {role}: {', '.join(names_by_role[role])}" for role in CAST_ENTITY_ROLES if role in names_by_role]
    lines.append(
        "- REGLA DURA: PROHIBIDO introducir nombres propios de personas fuera de esta ficha "
        "o cambiar el género del narrador o el vínculo de cualquier personaje: cada nombre conserva SIEMPRE el rol de esta ficha."
    )
    return "\n".join(lines) + "\n\n"


_CAST_BIBLE_STRIP_PREFIX_WORDS: frozenset[str] = frozenset(
    {
        "soy", "hola", "mira", "oye", "pero", "cuando", "entonces", "aquí", "aqui",
        "gracias", "perdón", "perdon", "disculpa", "escucha",
        "señor", "senor", "señora", "senora", "sr", "sra",
        "doctor", "doctora", "dr", "dra", "don", "doña", "dona",
        "juez", "abogado", "abogada",
        "mi", "tu", "su", "el", "la", "los", "las",
    }
)


def _strip_cast_bible_leading_prefixes(candidate: str) -> str:
    """Elimina prefijos iniciales de oración/diálogo o títulos (`Soy`, `Hola`, `Señor`, `Dr.`, `Mi`, etc.)."""
    tokens = [tok for tok in (candidate or "").strip().split() if tok]
    while tokens:
        head_norm = tokens[0].strip(",.;:!?¡¿\"'“”«»()").casefold()
        if head_norm in _CAST_BIBLE_STRIP_PREFIX_WORDS:
            tokens.pop(0)
        else:
            break
    return " ".join(tokens).strip(",.;:!?¡¿\"'“”«»()")


def detect_cast_bible_violations(
    text: str,
    cast_bible: Any | None,
) -> list[tuple[str, str]]:
    """Detecta nombres propios no declarados en `cast_bible` o contradicciones de género del narrador."""
    if not text or not text.strip() or cast_bible is None:
        return []

    violations: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, token: str) -> None:
        key = (kind, token.casefold())
        if key not in seen:
            seen.add(key)
            violations.append((kind, token))

    # 1) Construir pool de nombres/entidades permitidos desde CastBible
    allowed_phrases: list[str] = []
    for raw_field in (
        getattr(cast_bible, "protagonist_name", "") or "",
        getattr(cast_bible, "antagonist_name", "") or "",
        getattr(cast_bible, "antagonist_relation", "") or "",
        getattr(cast_bible, "narrator_role", "") or "",
        getattr(cast_bible, "core_asset_or_conflict", "") or "",
        *(getattr(cast_bible, "supporting_characters", ()) or ()),
        *(getattr(cast_bible, "scene_beats", ()) or ()),
        *(entity.name for entity in getattr(cast_bible, "entities", ()) or ()),
    ):
        val = str(raw_field or "").strip()
        if val:
            allowed_phrases.append(val.casefold())
    allowed_blob = " ".join(allowed_phrases)
    allowed_cap_tokens: set[str] = set()
    for raw_field in (
        getattr(cast_bible, "protagonist_name", "") or "",
        getattr(cast_bible, "antagonist_name", "") or "",
        getattr(cast_bible, "narrator_role", "") or "",
        *(getattr(cast_bible, "supporting_characters", ()) or ()),
    ):
        for tok in re.findall(r"\b[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}\b", str(raw_field or "")):
            allowed_cap_tokens.add(tok.casefold())

    def _is_declared_in_cast_bible(candidate: str) -> bool:
        cleaned = _strip_cast_bible_leading_prefixes(candidate)
        cand_l = cleaned.casefold()
        if not cand_l or cand_l in _CAST_BIBLE_NON_PERSON_TERMS:
            return True
        if cand_l in allowed_blob or cand_l in allowed_cap_tokens:
            return True
        if any(cand_l in ph or ph in cand_l for ph in allowed_phrases if len(ph) >= 3):
            return True
        parts = cand_l.split()
        if parts and (all(p in allowed_cap_tokens for p in parts) or parts[0] in allowed_cap_tokens):
            return True
        return False

    # 1a) Nombres compuestos (2-4 palabras capitalizadas)
    for m in _FULL_PERSON_NAME_RE.finditer(text):
        raw_cand = m.group(1).strip()
        cand = _strip_cast_bible_leading_prefixes(raw_cand)
        parts = cand.split()
        if not parts:
            continue
        if len(parts) == 1:
            # Si tras quitar prefijo ("Soy Sebastián") queda 1 solo nombre, aceptar si está en CastBible
            if _is_declared_in_cast_bible(cand):
                continue
            if parts[0].lower() in _CAST_BIBLE_NON_PERSON_PREFIXES or cand.casefold() in _CAST_BIBLE_NON_PERSON_TERMS:
                continue
            continue
        if not (2 <= len(parts) <= 4):
            continue
        if _is_cast_bible_non_human_entity_phrase(parts):
            continue
        if cand.casefold() in _CAST_BIBLE_NON_PERSON_TERMS:
            continue
        if not _is_declared_in_cast_bible(cand):
            if _has_real_person_signal(text, cand, match_start=m.start(), match_end=m.end()):
                _add("undeclared_character_name", cand)
            else:
                _add("possible_undeclared_entity", cand)

    # 1b) Nombres propios tras marcadores de vínculo o acción interpersonal (ej. "mi suegra Ana", "mi cuñada Lucía")
    for m in _CAST_RELATION_NAME_RE.finditer(text):
        cand = _strip_cast_bible_leading_prefixes(m.group(1).strip())
        parts = cand.split()
        if not parts:
            continue
        if _is_cast_bible_non_human_entity_phrase(parts) or cand.casefold() in _CAST_BIBLE_NON_PERSON_TERMS:
            continue
        if not _is_declared_in_cast_bible(cand):
            _add("undeclared_character_name", cand)

    # 2) Contradicción de género gramatical del narrador (fuera de diálogos citados)
    narration_no_dialogue = _DIALOGUE_QUOTE_STRIP_RE.sub(" ", text)
    narrator_gender = str(getattr(cast_bible, "narrator_gender", "") or "").strip().lower()
    if narrator_gender == "male":
        for m in _FEMALE_NARRATOR_MARKERS_RE.finditer(narration_no_dialogue):
            _add("narrator_gender_contradiction", m.group(0).strip())
    elif narrator_gender == "female":
        for m in _MALE_NARRATOR_MARKERS_RE.finditer(narration_no_dialogue):
            _add("narrator_gender_contradiction", m.group(0).strip())

    return violations


# Vínculos agrupados: dentro de un grupo no hay contradicción (novia → esposa, padre ↔ padrastro).
_CAST_ROLE_GROUPS: dict[str, str] = {
    **dict.fromkeys(("hermano", "hermana", "hermanastro", "hermanastra", "hermanito", "hermanita"), "hermano"),
    **dict.fromkeys(("primo", "prima"), "primo"),
    **dict.fromkeys(("tio", "tia"), "tio"),
    **dict.fromkeys(("sobrino", "sobrina"), "sobrino"),
    **dict.fromkeys(("padre", "madre", "papa", "mama", "padrastro", "madrastra"), "progenitor"),
    **dict.fromkeys(("hijo", "hija", "hijastro", "hijastra"), "hijo"),
    **dict.fromkeys(("abuelo", "abuela"), "abuelo"),
    **dict.fromkeys(("suegro", "suegra"), "suegro"),
    **dict.fromkeys(("cunado", "cunada", "concuno", "concuna"), "cunado"),
    **dict.fromkeys(("yerno", "nuera"), "yerno"),
    **dict.fromkeys(
        ("esposo", "esposa", "marido", "mujer", "novio", "novia", "pareja", "prometido", "prometida"), "pareja"
    ),
    **dict.fromkeys(("amante",), "amante"),
    **dict.fromkeys(("amigo", "amiga"), "amigo"),
    **dict.fromkeys(
        (
            "companero", "companera", "colega", "socio", "socia", "jefe", "jefa", "empleado", "empleada", "vecino",
            "vecina", "conocido", "conocida", "secretario", "secretaria", "asistente", "abogado", "abogada", "contador",
            "contadora", "escribano", "escribana", "notario", "notaria", "medico", "medica", "terapeuta", "psicologo",
            "psicologa", "investigador", "investigadora", "entrenador", "entrenadora", "inquilino", "inquilina",
        ),
        "otro",
    ),
}
_CAST_EXCLUSIVE_GROUPS = frozenset(_CAST_ROLE_GROUPS.values()) - {"amante", "amigo", "otro"}
# El hermano de la pareja es "mi cuñado"; el padre de la pareja, "mi suegro".
_CAST_IN_LAW_GROUP = {"hermano": "cunado", "progenitor": "suegro"}
_CAST_RELATION_WORD = r"(?:ex\s*-?\s*)?[a-záéíóúñ]+"
_CAST_RELATION_MODIFIER = r"(?:\s+(?:menor|mayor|gemel[oa]|pol[ií]tic[oa]|mellizo|melliza|del\s+medio))?"


def _cast_role_group(word: str) -> str | None:
    norm = _strip_accents_lower_guard(word).strip()
    return _CAST_ROLE_GROUPS.get(norm) or _CAST_ROLE_GROUPS.get(re.sub(r"^ex\s*-?\s*", "", norm))


def _declared_cast_roles(cast_bible: Any) -> dict[str, tuple[str, set[str]]]:
    """Mapa `{nombre_de_pila_o_apellido: (rol_declarado, vínculos_admitidos_con_el_narrador)}`.

    Omite personajes cuyo rol no nombra ningún vínculo reconocible: sin rol claro no hay contradicción que afirmar.
    """
    raw_entries = [
        (str(getattr(cast_bible, "antagonist_name", "") or ""), str(getattr(cast_bible, "antagonist_relation", "") or ""))
    ]
    for item in getattr(cast_bible, "supporting_characters", ()) or ():
        m = re.match(r"\s*([^(:–—,-]+?)\s*[(:–—,-]\s*(.+?)\)?\s*$", str(item or ""))
        if m:
            raw_entries.append((m.group(1), m.group(2)))

    def _name_tokens(name: str) -> list[str]:
        return [
            tok
            for tok in re.findall(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]{2,}\b", name)
            if tok.casefold() not in _CAST_BIBLE_STRIP_PREFIX_WORDS
        ]

    tokens_by_entry = [_name_tokens(name) for name, _role in raw_entries]
    all_tokens = [tok for tokens in tokens_by_entry for tok in tokens]
    declared: dict[str, tuple[str, set[str]]] = {}
    for (_name, role), tokens in zip(raw_entries, tokens_by_entry, strict=True):
        allowed: set[str] = set()
        others = "|".join(re.escape(tok) for tok in all_tokens if tok not in tokens)
        for m in re.finditer(r"[A-Za-zÁÉÍÓÚÑáéíóúñ]+", role):
            group = _cast_role_group(m.group(0))
            if group is None:
                continue
            owner_tail = role[m.end() :]
            is_someone_elses = re.match(
                rf"{_CAST_RELATION_MODIFIER}\s+de\s+(?:ella\b|él\b|mi\b|su\b|la\b|el\b{'|(?:' + others + r')' if others else ''})",
                owner_tail,
            )
            if re.search(r"\bde\s+(?:mi|su|la|el)\s+$", role[: m.start()]):
                continue  # "amante de mi esposa": `esposa` describe a otra persona
            allowed.add(_CAST_IN_LAW_GROUP.get(group, "otro") if is_someone_elses else group)
        if not allowed:
            continue
        for tok in tokens:
            if all_tokens.count(tok) == 1:
                declared[tok] = (role.strip(), allowed)
    return declared


def find_cast_role_contradictions(text: str, cast_bible: Any | None) -> list[tuple[str, str, str]]:
    """Ternas `(nombre, rol_declarado, frase)` donde la narración da al personaje un vínculo que contradice la Cast Bible.

    Solo mira lo que afirma el narrador ("mi hermano X", "X, mi primo"): en un diálogo, "mi" es de quien habla.
    Un parentesco o una relación de pareja exige haber sido declarado; "un tal X" contradice a quien ya es cercano.
    """
    if cast_bible is None or not (text or "").strip():
        return []
    declared = _declared_cast_roles(cast_bible)
    if not declared:
        return []
    narrated = _CONFESSION_DIRECT_QUOTE_RE.sub(" ", normalize_spanish_dialogue_quotes(text))
    names = "|".join(sorted(map(re.escape, declared), key=len, reverse=True))
    title = r"(?:[Dd]octora?\s+|[Dd]ra?\.\s+)?"
    claim_before = re.compile(
        rf"\b[Mm]i\s+(?:propi[oa]\s+|mejor\s+|querid[oa]\s+)?(?P<rel>{_CAST_RELATION_WORD}){_CAST_RELATION_MODIFIER}"
        rf"(?:\s+{title}(?P<n1>{names})\b|,\s+{title}(?P<n2>{names})\b(?=\s*[,.;:]))"
    )
    claim_after = re.compile(
        rf"\b(?P<name>{names})\b(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]+)?(?:,|\s+(?:es|era|fue))\s+(?:que\s+(?:es|era)\s+)?"
        rf"mi\s+(?:propi[oa]\s+|mejor\s+|querid[oa]\s+)?(?P<rel>{_CAST_RELATION_WORD}){_CAST_RELATION_MODIFIER}"
        rf"(?!\s*,?\s+y\s+mi\b)(?!\s*,\s+mi\b)(?!\s+[A-ZÁÉÍÓÚÑ])(?=\s*[,.;:!…)]|\s+\w)"
    )
    stranger = re.compile(rf"\b[Uu]na?\s+tal\s+(?:de\s+)?(?P<name>{names})\b")

    found: list[tuple[str, str, str]] = []
    for m in claim_before.finditer(narrated):
        found.append((m.group("n1") or m.group("n2"), m.group("rel"), m.group(0)))
    for m in claim_after.finditer(narrated):
        found.append((m.group("name"), m.group("rel"), m.group(0)))
    contradictions: list[tuple[str, str, str]] = []
    for name, relation, phrase in found:
        role, allowed = declared[name]
        claimed = _cast_role_group(relation)
        if claimed is None or claimed in allowed:
            continue
        if claimed in _CAST_EXCLUSIVE_GROUPS or (claimed in {"amigo", "amante"} and allowed <= _CAST_EXCLUSIVE_GROUPS):
            contradictions.append((name, role, " ".join(phrase.split())))
    for m in stranger.finditer(narrated):
        role, allowed = declared[m.group("name")]
        if allowed & (_CAST_EXCLUSIVE_GROUPS | {"amigo"}):
            contradictions.append((m.group("name"), role, " ".join(m.group(0).split())))
    return list(dict.fromkeys(contradictions))


def detect_confession_role_contradictions(
    scenes: Sequence[Any],
    cast_bible: Any | None,
) -> list[ConfessionPlotIssue]:
    """Un hallazgo por escena cuyo narrador cambia el vínculo de un personaje respecto de la Cast Bible."""
    issues: list[ConfessionPlotIssue] = []
    for pos, sc in enumerate(scenes):
        hits = find_cast_role_contradictions(str(getattr(sc, "narration_text", "") or ""), cast_bible)
        if not hits:
            continue
        sid = int(getattr(sc, "scene_id", pos + 1))
        details = "; ".join(f"dice '{phrase}', pero {name} es '{role}'" for name, role, phrase in hits[:4])
        issues.append(
            ConfessionPlotIssue(
                category="confession_role_contradiction",
                scene_id=sid,
                message=f"Escena {sid}: contradice el rol declarado en CAST_BIBLE ({details}).",
                samples=tuple(dict.fromkeys(phrase for _name, _role, phrase in hits))[:5],
            )
        )
    return issues


# Orden de prioridad: si un nombre aparece en dos roles, conserva el primero.
CAST_ENTITY_ROLES: tuple[str, ...] = ("protagonista", "antagonista", "empleador", "cliente", "tercero")
# Palabras que no distinguen a una empresa de otra: "Estudio Sánchez" y "Sánchez & Asociados" son la misma.
_COMPANY_GENERIC_WORDS = frozenset(
    "estudio contable juridico grupo empresa firma compania cia sociedad sa srl sas asociados asociadas hijos hermanos "
    "consultora consultoria agencia bufete y e de del la las los el".split()
)
_COMPANY_MARKER_RE = re.compile(
    r"&|\b(?:asociad[oa]s|estudio|grupo|empresa|compa[ñn][ií]a|consultor[ai]a?|agencia|bufete|industrias?|constructora|"
    r"agropecuaria|transportes|laboratorios?|inmobiliaria|seguros|log[ií]stica|distribuidora|corporaci[oó]n|hermanos|hijos|"
    r"textiles?|servicios|s\.?a\.?s?|s\.?r\.?l\.?)(?![\w])",
    re.IGNORECASE,
)
_ENTITY_NAME = r"[A-ZÁÉÍÓÚÑ][\w'’-]*(?:\.\w+)*"
_ENTITY_NAME_RUN = rf"{_ENTITY_NAME}(?:(?:\s*,\s*|\s+)(?:(?:y|e|&|de|del|la|las|los|el|a|con)\s+){{0,3}}{_ENTITY_NAME})*"
_COMPANY_NAME = rf"{_ENTITY_NAME}(?:\s+(?:(?:y|e|&|de|del|la|los)\s+){{0,2}}{_ENTITY_NAME})*"
_EMPLOYER_CLAIM_RE = re.compile(
    rf"(?:\b(?:[Tt]rabaj(?:o|é|ando)|(?:[Hh]e|[Hh]abía)\s+trabajado|[Yy]o\s+trabajaba|[Ee]ntré(?:\s+a\s+trabajar)?|[Rr]enuncié)|(?:^|(?<=[.!?…]\s))Trabajaba)\b(?:\s+[a-záéíóúñ]+){{0,4}}?\s+(?:en|a)\s+"
    rf"(?:(?:la|el)\s+(?:empresa|firma|estudio|consultora|agencia)(?:\s+contable)?\s+)?(?P<direct>{_COMPANY_NAME})"
    rf"|\b(?:empresa|estudio|firma|consultora|agencia|compañía)(?:\s+contable)?\s+de\s+mi\s+(?:ex\s*)?jef[ea],?\s+"
    rf"(?P<owned>{_COMPANY_NAME})"
)
_CLIENT_LIST_RES: tuple[re.Pattern[str], ...] = (
    # "los tres clientes principales – A, B y C –", "clientes: A y B", "clientes como A", "los clientes eran A y B"
    re.compile(
        rf"\b[Cc]lientes?(?:\s+[a-záéíóúñ]+){{0,3}}?(?:\s*[–—―:(-]\s*|\s+(?:como|eran?|son|fueron|incluyendo)\s+"
        rf"|,?\s+entre\s+ell[oa]s,?\s+)(?P<names>{_ENTITY_NAME_RUN})"
    ),
    # "los tres clientes, A, B y C, firmaron": con coma tiene que ser una enumeración cerrada
    re.compile(
        rf"\b[Cc]lientes?(?:\s+[a-záéíóúñ]+){{0,3}}?,\s+(?P<names>{_ENTITY_NAME}[^.;:!?\n\"]*?\s(?:y|e)\s+{_COMPANY_NAME})"
        r"(?=\s*(?:[,.;:!?)–—\"]|$))"
    ),
    # "mi cliente A"
    re.compile(rf"\b(?:[Mm]i|[Nn]uestro|[Ee]l)\s+(?:mejor\s+|mayor\s+|principal\s+)?cliente\s+(?P<names>{_COMPANY_NAME})"),
    # "A, uno de mis mejores clientes", "A era nuestro cliente"
    re.compile(
        rf"(?P<names>{_COMPANY_NAME})(?:,\s+|\s+(?:es|era|fue)\s+)(?:otr[oa]\s+de\s+|un[oa]\s+de\s+)?"
        r"(?:mi|mis|nuestro|nuestros|los|el)\s+(?:[a-záéíóúñ]+\s+){0,2}?clientes?\b"
    ),
)


def _narration_without_quotes(text: str) -> str:
    """Narración sin diálogo: en boca de un abogado, "mi cliente Carlos Sánchez" es correcto."""
    unified = normalize_spanish_dialogue_quotes(strip_dialogue_voice_tags(text or ""))
    return re.sub(r'"[^"\n]*"', '""', unified)


def _entity_words(name: str) -> list[str]:
    return re.findall(r"\w+", _strip_accents_lower_guard(name).replace("&", " y "))


def same_story_entity(first: str, second: str) -> bool:
    """Indica si dos nombres designan a la misma persona o empresa ("Estudio Sánchez" y "Sánchez & Asociados")."""
    words_a, words_b = _entity_words(first), _entity_words(second)
    if not words_a or not words_b:
        return False
    if words_a == words_b:
        return True
    if not (_COMPANY_MARKER_RE.search(first) and _COMPANY_MARKER_RE.search(second)):
        return False
    core_a, core_b = (set(words) - _COMPANY_GENERIC_WORDS for words in (words_a, words_b))
    return bool(core_a) and core_a == core_b


def _antagonist_is_client(cast_bible: Any | None) -> bool:
    return "client" in _strip_accents_lower_guard(str(getattr(cast_bible, "antagonist_relation", "") or ""))


def find_cast_entity_conflicts(cast_bible: Any | None) -> list[tuple[str, str, str]]:
    """Ternas `(nombre, rol_que_conserva, rol_en_conflicto)` de la tabla de entidades: un nombre no puede tener dos roles."""
    entities = sorted(getattr(cast_bible, "entities", ()) or (), key=lambda item: CAST_ENTITY_ROLES.index(item.role))
    named = [(str(entity.name), str(entity.role)) for entity in entities]
    antagonist = str(getattr(cast_bible, "antagonist_name", "") or "").strip()
    if antagonist and not _antagonist_is_client(cast_bible):
        named.insert(0, (antagonist, "antagonista"))
    conflicts: list[tuple[str, str, str]] = []
    for pos, (name, role) in enumerate(named):
        for earlier_name, earlier_role in named[:pos]:
            if earlier_role != role and same_story_entity(earlier_name, name):
                conflicts.append((name, earlier_role, role))
                break
    return conflicts


def find_placeholder_entity_names(cast_bible: Any | None) -> list[str]:
    """Empresas y clientes de la tabla sin nombre propio ("Cliente1", "Cliente Feliz S.A.", "Empresa Contable"): el redactor los leería tal cual."""
    generic = _COMPANY_GENERIC_WORDS | {"", "empleador", "jefe", "principal", "nombre", "otra"}
    return [
        str(entity.name)
        for entity in getattr(cast_bible, "entities", ()) or ()
        if entity.role in {"empleador", "cliente"}
        and (
            _entity_words(entity.name)[0].startswith("cliente")
            or all(w.strip("0123456789_") in generic or len(w) == 1 for w in _entity_words(entity.name))
        )
    ]


def clean_cast_entities(cast_bible: Any) -> Any:
    """Deja un solo rol por nombre (el de mayor prioridad en `CAST_ENTITY_ROLES`) y quita los nombres de relleno."""
    rejected = {(name, role) for name, _kept, role in find_cast_entity_conflicts(cast_bible)}
    placeholders = set(find_placeholder_entity_names(cast_bible))
    rejected |= {(e.name, e.role) for e in cast_bible.entities if e.name in placeholders}
    if not rejected:
        return cast_bible
    return cast_bible.model_copy(
        update={"entities": [e for e in cast_bible.entities if (e.name, e.role) not in rejected]}
    )


def find_confession_employers(texts: Sequence[str], cast_bible: Any | None = None) -> list[str]:
    """Empresa donde trabaja quien narra: la de la tabla de entidades y la que declara la narración ("Trabajé en X")."""
    employers = [str(e.name) for e in getattr(cast_bible, "entities", ()) or () if e.role == "empleador"]
    for text in texts:
        for match in _EMPLOYER_CLAIM_RE.finditer(_narration_without_quotes(text)):
            name = (match["direct"] or match["owned"]).rstrip(".,")
            # Sin una marca de empresa puede ser una ciudad ("trabajé en Buenos Aires").
            if _COMPANY_MARKER_RE.search(name) and not any(same_story_entity(name, known) for known in employers):
                employers.append(name)
    return employers


def find_client_list_collisions(
    text: str,
    *,
    employers: Sequence[str],
    cast_bible: Any | None = None,
) -> list[tuple[str, str, str]]:
    """Ternas `(nombre, rol_real, frase)` donde la narración presenta como cliente al empleador o al antagonista."""
    banned = [(name, "empleador") for name in employers]
    antagonist = str(getattr(cast_bible, "antagonist_name", "") or "").strip()
    if antagonist and not _antagonist_is_client(cast_bible):
        banned.append((antagonist, "antagonista"))
    if not banned:
        return []
    collisions: list[tuple[str, str, str]] = []
    narration = _narration_without_quotes(text)
    for pattern in _CLIENT_LIST_RES:
        for match in pattern.finditer(narration):
            listed = match["names"]
            padded = f" {' '.join(_entity_words(listed))} "
            items = re.split(r"\s*,\s*|\s+(?:y|e)\s+", listed)
            for name, role in banned:
                words = _entity_words(name)
                # Un nombre de pila suelto solo cuenta si es el ítem completo: "Carlos Méndez" no es "Carlos Sánchez".
                in_list = len(words) > 1 and f" {' '.join(words)} " in padded
                if in_list or any(
                    same_story_entity(item, name) or (role == "antagonista" and _entity_words(item) == words[:1])
                    for item in items
                ):
                    collisions.append((name, role, " ".join(match.group(0).split())))
    return list(dict.fromkeys(collisions))


def detect_confession_entity_collisions(
    scenes: Sequence[Any],
    cast_bible: Any | None = None,
) -> list[ConfessionPlotIssue]:
    """Un hallazgo por escena que pone al empleador o al antagonista en la lista de clientes."""
    texts = [str(getattr(sc, "narration_text", "") or "") for sc in scenes]
    # Después del golpe, quien narra puede trabajar en la empresa de un cliente: ese empleo no define al empleador.
    before_outcome = [
        text
        for pos, text in enumerate(texts)
        if len(texts) < 5 or resolve_confession_scene_role(pos, len(texts)) not in {"acto_4", "narrator_outro"}
    ]
    employers = find_confession_employers(before_outcome, cast_bible)
    issues: list[ConfessionPlotIssue] = []
    for pos, (sc, text) in enumerate(zip(scenes, texts, strict=True)):
        hits = find_client_list_collisions(text, employers=employers, cast_bible=cast_bible)
        if not hits:
            continue
        sid = int(getattr(sc, "scene_id", pos + 1))
        details = "; ".join(f"{name} es {role}, pero dice '{phrase}'" for name, role, phrase in hits[:3])
        issues.append(
            ConfessionPlotIssue(
                category="confession_entity_collision",
                scene_id=sid,
                message=f"Escena {sid}: un mismo nombre ocupa dos roles ({details}).",
                samples=tuple(dict.fromkeys(phrase for _name, _role, phrase in hits))[:5],
            )
        )
    return issues


def detect_cross_genre_violations(
    text: str,
    *,
    forbidden_patterns: Sequence[str] = (),
    forbidden_topics: Sequence[str] = (),
) -> list[tuple[str, str]]:
    """Detecta fugas de reglas entre canales (`forbidden_topics` / `forbidden_patterns`).

    Devuelve pares `(regla_o_termino, frase_ofensora)` para regenerar puntualmente la escena culpable.
    """
    if not text or (not forbidden_patterns and not forbidden_topics):
        return []
    sentences = [s.strip() for s in _CROSS_GENRE_SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        sentences = [text.strip()]

    hits: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for raw_topic in forbidden_topics:
        topic = str(raw_topic or "").strip()
        if not topic:
            continue
        pat = re.compile(rf"(?<!\w){re.escape(topic)}(?!\w)", re.IGNORECASE)
        for sent in sentences:
            m = pat.search(sent)
            if m:
                key = (topic.casefold(), sent[:80].casefold())
                if key not in seen:
                    seen.add(key)
                    hits.append((m.group(0).strip(), sent[:180]))
                break

    for raw_pattern in forbidden_patterns:
        pat_str = str(raw_pattern or "").strip()
        if not pat_str:
            continue
        try:
            compiled = re.compile(pat_str, re.IGNORECASE)
        except re.error:
            compiled = re.compile(re.escape(pat_str), re.IGNORECASE)
        for sent in sentences:
            m = compiled.search(sent)
            if m:
                matched = m.group(0).strip() or pat_str
                key = (matched.casefold(), sent[:80].casefold())
                if key not in seen:
                    seen.add(key)
                    hits.append((matched, sent[:180]))
                break

    return hits


def collect_story_bible_allowed_proper_nouns(
    *,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
    fact_pack: Any | None = None,
    script: Any | None = None,
) -> list[str]:
    """Recolecta nombres propios, títulos y lugares declarados en Story Bible / FactPack para evitar falsos positivos en `mixed_language`."""
    allowed: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if not val:
            return
        cleaned = str(val).strip()
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            allowed.append(cleaned)

    if script is not None:
        _add(getattr(script, "title", None))

    if blueprint is not None:
        _add(getattr(blueprint, "working_topic", None))
        _add(getattr(blueprint, "era_and_setting", None))
        sb = getattr(blueprint, "story_bible", None)
        if sb is not None:
            _add(getattr(sb, "canonical_subject", None))
            _add(getattr(sb, "canonical_location", None))
            for ent in getattr(sb, "canonical_entities", ()) or ():
                _add(ent)
            for grp in getattr(sb, "verified_facts", ()) or ():
                for p in getattr(grp, "people", ()) or ():
                    _add(p)
                for pl in getattr(grp, "places_and_ships", ()) or ():
                    _add(pl)
        fs = getattr(blueprint, "fact_sheet", None)
        if fs is not None:
            _add(getattr(fs, "canonical_subject", None))
            _add(getattr(fs, "real_location", None))
            for p in getattr(fs, "key_people", ()) or ():
                _add(p)
            for ent in getattr(fs, "entities", ()) or ():
                _add(getattr(ent, "name", None))
            for q in getattr(fs, "verified_quotes", ()) or ():
                _add(q)

    if historical_card is not None:
        _add(getattr(historical_card, "canonical_subject", None))
        _add(getattr(historical_card, "specific_location", None))
        _add(getattr(historical_card, "real_location", None))
        for p in getattr(historical_card, "key_people", ()) or ():
            _add(p)
        for ent in getattr(historical_card, "real_entities", ()) or ():
            _add(getattr(ent, "name", None))
        for q in getattr(historical_card, "verified_quotes", ()) or ():
            _add(q)

    if fact_pack is not None:
        _add(getattr(fact_pack, "source_title", None))
        for ent in getattr(fact_pack, "verified_entities", ()) or ():
            _add(ent)
        for q in getattr(fact_pack, "verified_quotes", ()) or ():
            _add(q)

    return allowed


def detect_cross_scene_lexical_fatigue(
    scenes: Sequence[Any],
    *,
    min_ngram: int = 4,
    excluded_entities: Sequence[str] = (),
) -> list[tuple[int, str]]:
    """Detecta n-gramas descriptivos/sensoriales repetidos (4+ palabras) entre escenas consecutivas."""
    if len(scenes) < 2 or min_ngram < 3:
        return []

    excluded_norms = {
        " ".join(_WORD_TOKEN_RE.findall(str(e).lower()))
        for e in excluded_entities
        if e and str(e).strip()
    }

    def _extract_content_ngrams(text: str) -> set[str]:
        tokens = _WORD_TOKEN_RE.findall(text.lower())
        if len(tokens) < min_ngram:
            return set()
        grams: set[str] = set()
        for i in range(0, len(tokens) - min_ngram + 1):
            window = tokens[i : i + min_ngram]
            content_words = [w for w in window if w not in _LEXICAL_FATIGUE_STOPWORDS and len(w) >= 3]
            if len(content_words) < 2:
                continue
            phrase = " ".join(window)
            if any(ent and ent in phrase for ent in excluded_norms):
                continue
            grams.add(phrase)
        return grams

    issues: list[tuple[int, str]] = []
    prev_grams = _extract_content_ngrams(str(getattr(scenes[0], "narration_text", "") or ""))
    for idx in range(1, len(scenes)):
        sc = scenes[idx]
        sid = int(getattr(sc, "scene_id", idx + 1) or (idx + 1))
        curr_grams = _extract_content_ngrams(str(getattr(sc, "narration_text", "") or ""))
        repeated = sorted(prev_grams & curr_grams)
        if repeated:
            issues.append((sid, repeated[0]))
        prev_grams = curr_grams
    return issues


def detect_protagonist_name_overuse(
    scenes: Sequence[Any],
    *,
    excluded_entities: Sequence[str] = (),
) -> list[tuple[int, str]]:
    """Detecta repetición excesiva del nombre completo de un protagonista (> 1 vez cada 2 escenas)."""
    if len(scenes) < 3:
        return []

    excluded_lower = {str(e).strip().lower() for e in excluded_entities if e and str(e).strip()}
    occurrences: dict[str, list[int]] = {}

    for idx, sc in enumerate(scenes, start=1):
        sid = int(getattr(sc, "scene_id", idx) or idx)
        text = str(getattr(sc, "narration_text", "") or "")
        seen_in_scene: set[str] = set()
        for match in _FULL_PERSON_NAME_RE.finditer(text):
            full_name = match.group(1).strip()
            parts = full_name.split()
            if not (2 <= len(parts) <= 4):
                continue
            if any(p.lower() in _NON_PERSON_NAME_PREFIXES for p in parts):
                continue
            key = full_name.lower()
            if key in excluded_lower or key in seen_in_scene:
                continue
            seen_in_scene.add(key)
            occurrences.setdefault(full_name, []).append(sid)

    max_allowed_scenes = max(1, (len(scenes) + 1) // 2)
    issues: list[tuple[int, str]] = []
    for full_name, sids in occurrences.items():
        if len(sids) > max_allowed_scenes:
            issues.append(
                (
                    sids[-1],
                    f"repetición excesiva del nombre completo '{full_name}' "
                    f"({len(sids)}/{len(scenes)} escenas; máximo 1 vez cada 2 escenas).",
                )
            )
    return issues


_HISTORICAL_NON_PERSON_TAIL_WORDS: frozenset[str] = frozenset(
    {
        "isles", "isle", "island", "islands", "lighthouse", "board", "commissioners",
        "hebrides", "scotland", "england", "ireland", "wales", "britain", "atlantic",
        "pacific", "ocean", "sea", "strait", "sound", "bay", "harbor", "harbour",
        "port", "cape", "head", "point", "rock", "coast", "station", "house",
        "tower", "beacon", "steamer", "vessel", "ship", "boat", "schooner", "brigantine",
        "company", "office", "ministry", "department", "archive", "archives", "museum",
        "university", "college", "society", "committee", "council", "authority",
        "records", "report", "inquiry", "logbook", "journal", "chronicle", "gazette",
        "winter", "summer", "autumn", "spring", "storm", "gale", "gales", "wind",
        "december", "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "monday", "tuesday", "wednesday",
        "thursday", "friday", "saturday", "sunday", "christmas", "eve", "day", "night",
        "north", "south", "east", "west", "outer", "inner", "upper", "lower", "western",
        "eastern", "northern", "southern", "central", "atlantic", "scottish", "british",
    }
)

_PERSON_TITLE_PREFIX_RE = re.compile(
    r"^(?:Captain|Capt\.?|Superintendent|Keeper|Principal|Assistant|Inspector|Doctor|Dr\.?|Sir|Lord|Mr\.?|Mrs\.?|Ms\.?|Miss|Lieutenant|Lt\.?|Commander|Cmdr\.?|Admiral|Adm\.?|Professor|Prof\.?)\s+",
    re.IGNORECASE,
)

_PERSON_NAME_PAIR_RE = re.compile(
    r"(?<!\w)(?:(?:Captain|Capt\.?|Superintendent|Keeper|Inspector|Doctor|Dr\.?|Mr\.?|Mrs\.?|Sir|Lord)\s+)?"
    r"([A-Z][a-z]{2,}(?:\s+[A-Z]\.?)?\s+(?:Mc|Mac|O'|De|Van|Von)?[A-Z][a-z]{2,})(?!\w)"
)


def detect_unverified_fact_sheet_person_names(
    scenes: Sequence[Any],
    *,
    fact_sheet: Any | None = None,
    story_bible: Any | None = None,
    historical_card: Any | None = None,
    fact_pack: Any | None = None,
    channel_mode: str = "archive_documentary",
) -> list[tuple[int, str, str]]:
    """Verifica que los nombres propios de personas en escenas de `archive_documentary` existan en `fact_sheet`/`story_bible`/`fact_pack`.

    Bloquea alucinaciones como inventar o mezclar nombres de fareros/tripulantes que no figuran en el
    `fact_sheet` estructurado generado antes de redactar el guion.
    Devuelve lista de `(scene_id, offending_name, message)`.
    """
    if normalize_channel_mode(channel_mode) != "archive_documentary" or not scenes:
        return []

    verified_entries: list[str] = []
    verified_people: list[str] = []

    def _collect(val: Any, *, is_person: bool = False) -> None:
        if not val or not isinstance(val, str):
            return
        cleaned = " ".join(val.strip().split())
        if len(cleaned) >= 3:
            verified_entries.append(cleaned.casefold())
            if is_person:
                verified_people.append(cleaned.casefold())

    if fact_sheet is not None:
        _collect(getattr(fact_sheet, "canonical_subject", None))
        _collect(getattr(fact_sheet, "real_location", None))
        _collect(getattr(fact_sheet, "exact_location", None))
        for kp in getattr(fact_sheet, "key_people", ()) or ():
            _collect(kp, is_person=True)
        for ent in getattr(fact_sheet, "entities", ()) or ():
            ent_name = getattr(ent, "name", None)
            ent_type = str(getattr(ent, "type", "") or "").casefold()
            _collect(ent_name, is_person=("person" in ent_type or "people" in ent_type or "keeper" in ent_type))
        for cf in getattr(fact_sheet, "confirmed_facts", ()) or ():
            _collect(cf)
        for tl in (*(getattr(fact_sheet, "verified_timeline", ()) or ()), *(getattr(fact_sheet, "key_dates", ()) or ())):
            _collect(getattr(tl, "event", None))

    if story_bible is not None:
        _collect(getattr(story_bible, "canonical_subject", None))
        _collect(getattr(story_bible, "canonical_location", None))
        for ent in getattr(story_bible, "canonical_entities", ()) or ():
            _collect(ent, is_person=True)
        for vf in getattr(story_bible, "verified_facts", ()) or ():
            for p in getattr(vf, "people", ()) or ():
                _collect(p, is_person=True)
            for ps in getattr(vf, "places_and_ships", ()) or ():
                _collect(ps)
            for cf in getattr(vf, "confirmed_facts", ()) or ():
                _collect(cf)
        for tl in getattr(story_bible, "verified_timeline", ()) or ():
            _collect(getattr(tl, "event", None))

    if historical_card is not None:
        _collect(getattr(historical_card, "canonical_subject", None))
        _collect(getattr(historical_card, "real_location", None))
        _collect(getattr(historical_card, "specific_location", None))
        for kp in getattr(historical_card, "key_people", ()) or ():
            _collect(kp, is_person=True)
        for ent in getattr(historical_card, "real_entities", ()) or ():
            ent_name = getattr(ent, "name", None)
            ent_type = str(getattr(ent, "type", "") or "").casefold()
            _collect(ent_name, is_person=("person" in ent_type or "people" in ent_type))
        for vf in getattr(historical_card, "verifiable_facts", ()) or ():
            _collect(vf)

    if fact_pack is not None:
        _collect(getattr(fact_pack, "verified_summary", None))
        for ent in getattr(fact_pack, "verified_entities", ()) or ():
            _collect(ent, is_person=True)
        for kf in getattr(fact_pack, "key_facts", ()) or ():
            _collect(kf)

    # Solo activar la verificación estricta si existe un `fact_sheet`/`story_bible`/`fact_pack` poblado con personas/entidades
    if not verified_people:
        return []

    verified_blob = " \n ".join(verified_entries)
    findings: list[tuple[int, str, str]] = []

    for idx, sc in enumerate(scenes, start=1):
        sid = int(getattr(sc, "scene_id", idx) or idx)
        text = str(getattr(sc, "narration_text", "") or "")
        seen_in_scene: set[str] = set()
        for match in _PERSON_NAME_PAIR_RE.finditer(text):
            raw_cand = _PERSON_TITLE_PREFIX_RE.sub("", match.group(1).strip()).strip()
            parts = raw_cand.split()
            if len(parts) < 2 or len(parts) > 3:
                continue
            low_parts = [p.lower().rstrip(".") for p in parts]
            if (
                low_parts[0] in _NON_PERSON_NAME_PREFIXES
                or low_parts[-1] in _NON_PERSON_NAME_PREFIXES
                or low_parts[0] in _HISTORICAL_NON_PERSON_TAIL_WORDS
                or low_parts[-1] in _HISTORICAL_NON_PERSON_TAIL_WORDS
            ):
                continue
            cand_l = raw_cand.casefold()
            if cand_l in seen_in_scene:
                continue
            seen_in_scene.add(cand_l)

            # Aceptar si el nombre completo figura en el dossier/fact_sheet verificado
            if cand_l in verified_blob:
                continue
            # Aceptar si tanto nombre como apellido aparecen juntos en alguna persona verificada (ej. "Donald MacArthur" vs "Donald McArthur")
            first_tok, last_tok = low_parts[0], low_parts[-1]
            if any(first_tok in vp and last_tok in vp for vp in verified_people):
                continue

            findings.append(
                (
                    sid,
                    raw_cand,
                    (
                        f"Nombre de persona no verificado en `fact_sheet`/`story_bible`: {raw_cand!r}. "
                        "Usá exclusivamente los nombres reales declarados en `fact_sheet.key_people` / `entities`."
                    ),
                )
            )

    return findings


def detect_internal_fact_consistency_issues(
    scenes: Sequence[Any],
    *,
    story_bible: Any | None = None,
    channel_mode: str = "relatos_nocturnos",
) -> list[tuple[int, str, str]]:
    """Verifica consistencia interna de horas, anclas y personajes no declarados entre escenas.

    Devuelve tuplas `(scene_id, severity, message)`.
    """
    if len(scenes) < 2:
        return []

    findings: list[tuple[int, str, str]] = []

    # 1. Contradicciones de horas (ej. 3:00 vs 3:17), velocidad o entidad central alucinada (ej. 'el can' vs 'el tren')
    if channel_mode in {"relatos_nocturnos", "confesiones_venganza", "sleep_history"}:
        for sid, msg in detect_internal_story_anchor_contradictions(scenes):
            findings.append((sid, "error", msg))

    # 2. Personajes completos no declarados en Story Bible que aparecen abruptamente en escenas tardías (>= 3)
    if story_bible is not None and len(scenes) >= 3:
        declared_items: list[str] = []
        for raw_val in (
            getattr(story_bible, "canonical_subject", "") or "",
            getattr(story_bible, "canonical_location", "") or "",
            *(getattr(story_bible, "canonical_entities", ()) or ()),
        ):
            val_s = str(raw_val or "").strip()
            if val_s:
                declared_items.append(val_s.lower())
        for vf in getattr(story_bible, "verified_facts", ()) or ():
            for raw_val in (
                getattr(vf, "event_or_expedition", "") or "",
                *(getattr(vf, "people", ()) or ()),
                *(getattr(vf, "places_and_ships", ()) or ()),
            ):
                val_s = str(raw_val or "").strip()
                if val_s:
                    declared_items.append(val_s.lower())
        for tl in getattr(story_bible, "verified_timeline", ()) or ():
            ev_s = str(getattr(tl, "event", "") or "").strip()
            if ev_s:
                declared_items.append(ev_s.lower())
        for ol in getattr(story_bible, "scene_outline", ()) or ():
            for raw_val in (
                getattr(ol, "scene_title", "") or "",
                getattr(ol, "narrative_focus", "") or "",
                getattr(ol, "primary_milestone", "") or "",
                *(getattr(ol, "events_covered", ()) or ()),
            ):
                val_s = str(raw_val or "").strip()
                if val_s:
                    declared_items.append(val_s.lower())
        declared_blob = " ".join(declared_items)

        def _is_known_or_substring(candidate_l: str, known_pool: set[str]) -> bool:
            if candidate_l in declared_blob or candidate_l in known_pool:
                return True
            if any(candidate_l in ent or ent in candidate_l for ent in declared_items if len(ent) >= 4):
                return True
            if any(candidate_l in prev or prev in candidate_l for prev in known_pool if len(prev) >= 4):
                return True
            return False

        introduced_early: set[str] = set()
        for idx, sc in enumerate(scenes, start=1):
            sid = int(getattr(sc, "scene_id", idx) or idx)
            text = str(getattr(sc, "narration_text", "") or "")
            found_names = []
            for m in _FULL_PERSON_NAME_RE.finditer(text):
                cand = m.group(1).strip()
                parts = cand.split()
                if not (2 <= len(parts) <= 4):
                    continue
                if parts[0].lower() in _NON_PERSON_NAME_PREFIXES or parts[-1].lower() in _NON_PERSON_NAME_PREFIXES:
                    continue
                found_names.append(cand)
            if idx <= 2:
                for nm in found_names:
                    introduced_early.add(nm.lower())
            else:
                for nm in dict.fromkeys(found_names):
                    nm_l = nm.lower()
                    if not _is_known_or_substring(nm_l, introduced_early):
                        findings.append(
                            (
                                sid,
                                "warning",
                                f"Posible personaje/entidad no introducida ni declarada en Story Bible: '{nm}'.",
                            )
                        )
                        introduced_early.add(nm_l)

    return findings


def detect_character_name_collision(text: str) -> list[str]:
    """Detecta si el mismo nombre propio se asigna al narrador/protagonista y a otro personaje."""
    narrator_names: list[str] = []
    seen_names: set[str] = set()
    for match in _NARRATOR_SELF_NAME_RE.finditer(text):
        candidate = match.group(1).strip()
        if candidate.lower() in {"the", "here", "there", "now", "walking", "standing", "sitting", "resting"}:
            continue
        if candidate.lower() not in seen_names:
            seen_names.add(candidate.lower())
            narrator_names.append(candidate)

    collisions: list[str] = []
    for name in narrator_names:
        escaped = re.escape(name)
        other_char_patterns = (
            rf"\b(?:another|other|fellow|companion|friend|merchant|watchman|scribe|artisan|man|woman|boy|girl)\s+(?:named\s+|called\s+)?{escaped}\b",
            rf"\byour\s+(?:companion|friend|neighbor|neighbour|partner|brother|sister|guide)\s+{escaped}\b",
            rf"\b(?:beside|near|opposite|across\s+from)\s+you\s*,?\s+{escaped}\b",
            rf"\b{escaped}\s+(?:hands|handed|greets|greeted|nods|nodded|smiles|smiled|speaks|spoke|tells|told|asks|asked)\s+(?:to\s+)?you\b",
            rf"\byou\s+(?:greet|thank|watch|follow|join|turn\s+to|look\s+at|speak\s+to|sit\s+beside)\s+{escaped}\b",
        )
        for pattern in other_char_patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                collisions.append(m.group(0).strip())
                break
    return collisions


_ALLOWED_DIALOGUE_VOICE_TAGS: frozenset[str] = frozenset(
    {
        "[voz_femenina]",
        "[voz_masculina]",
        "[antagonista]",
        "[voz_secundaria]",
    }
)


def detect_structural_markers(text: str) -> list[str]:
    """Detecta encabezados Markdown, numeración de capítulos/escenas o corchetes de acotación."""
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _STRUCTURAL_MARKER_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            key = snippet.lower()
            if key in _ALLOWED_DIALOGUE_VOICE_TAGS:
                continue
            if key and key not in seen:
                seen.add(key)
                matches.append(snippet)
    return matches


def _content_tokens(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in _WORD_TOKEN_RE.findall(text)
        if (len(tok) >= 3 or tok.isdigit()) and tok.lower() not in _GUARD_STOPWORDS
    ]


def detect_early_resolution_spoiler(
    hook_text: str,
    *,
    do_not_reveal_yet: Sequence[str] = (),
    opening_words: int = 85,
) -> list[str]:
    """Detecta spoilers tempranos de la resolución en los primeros ~30s del Hook documental."""
    words = hook_text.split()
    opening = " ".join(words[:opening_words])
    if not opening.strip():
        return []

    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _EARLY_SPOILER_PATTERNS:
        for match in pattern.finditer(opening):
            snippet = match.group(0).strip()[:160]
            key = snippet.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(snippet)

    opening_tokens = set(_content_tokens(opening))
    for reserved in do_not_reveal_yet:
        reserved_tokens = [tok for tok in _content_tokens(reserved) if len(tok) >= 4 or tok.isdigit()]
        unique_reserved = list(dict.fromkeys(reserved_tokens))
        if len(unique_reserved) < 3:
            continue
        hits = sum(1 for tok in unique_reserved if tok in opening_tokens)
        if hits >= 3 and (hits / len(unique_reserved)) >= 0.7:
            label = reserved.strip()[:160]
            key = label.lower()
            if key not in seen:
                seen.add(key)
                matches.append(label)

    return matches


def detect_rhetorical_contradictions(texts: Sequence[str]) -> list[tuple[int, str, str]]:
    """Detecta contradicciones retóricas en documental (afirmar causa definitiva y luego decir 'todavía se debate').

    Devuelve lista de `(block_index_1_based, debate_quote, definitive_quote)`.
    """
    definitive_hits: list[tuple[int, str]] = []
    debate_hits: list[tuple[int, str]] = []

    for idx, text in enumerate(texts, start=1):
        if not text:
            continue
        for pattern in _DEFINITIVE_CAUSE_PATTERNS:
            for m in pattern.finditer(text):
                prefix_start = max(0, m.start() - 60)
                prefix = text[prefix_start : m.start()]
                if _HEDGE_CONTEXT_RE.search(prefix):
                    continue
                definitive_hits.append((idx, m.group(0).strip()[:160]))
                break
            if any(h[0] == idx for h in definitive_hits):
                break
        for pattern in _OPEN_DEBATE_CAUSE_PATTERNS:
            m = pattern.search(text)
            if m:
                debate_hits.append((idx, m.group(0).strip()[:160]))
                break

    if not definitive_hits or not debate_hits:
        return []

    first_def_quote = definitive_hits[0][1]
    contradictions: list[tuple[int, str, str]] = []
    seen_blocks: set[int] = set()
    for block_idx, debate_quote in debate_hits:
        if block_idx not in seen_blocks:
            seen_blocks.add(block_idx)
            contradictions.append((block_idx, debate_quote, first_def_quote))
    return contradictions


def _singularize_object_noun(noun: str) -> str:
    lower = noun.lower()
    if lower in {"shelves"}:
        return "shelf"
    if lower.endswith("s") and len(lower) > 4 and not lower.endswith(("ss", "brasas")):
        return lower[:-1]
    return lower


def extract_concrete_object_phrases(text: str) -> list[str]:
    """Extrae pares `<modificador> <objeto concreto>` para detectar objetos redescritos en Sleep History."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _SLEEP_OBJECT_PHRASE_RE.finditer(text):
        modifier = match.group(1).strip().lower()
        noun = match.group(2).strip().lower()
        if modifier in _GUARD_STOPWORDS:
            continue
        norm_key = f"{modifier} {_singularize_object_noun(noun)}"
        if norm_key not in seen:
            seen.add(norm_key)
            found.append(f"{modifier} {noun}")
    return found


def detect_sleep_repeated_objects(
    paragraphs_by_block: Sequence[tuple[int, Sequence[str]]],
    used_imagery_by_block: Sequence[tuple[int, Sequence[str]]] = (),
) -> list[tuple[int, str, int]]:
    """Detecta objetos o imágenes concretas descritos en dos párrafos distintos en `sleep_history`.

    Devuelve lista de `(block_index, repeated_phrase, origin_block_index)`.
    """
    violations: list[tuple[int, str, int]] = []
    seen_violations: set[tuple[int, str]] = set()

    # 1) Validar explícitamente `used_imagery` reportado por bloques previos
    prior_imagery: list[tuple[int, str, list[str]]] = []
    imagery_map = {blk_idx: items for blk_idx, items in used_imagery_by_block}
    for blk_idx, paragraphs in paragraphs_by_block:
        joined = " ".join(paragraphs)
        joined_norm = " ".join(_WORD_TOKEN_RE.findall(joined.lower()))
        for origin_idx, raw_phrase, tokens in prior_imagery:
            if origin_idx >= blk_idx:
                continue
            phrase_norm = " ".join(tokens)
            if phrase_norm and phrase_norm in joined_norm:
                key = (blk_idx, phrase_norm)
                if key not in seen_violations:
                    seen_violations.add(key)
                    violations.append((blk_idx, raw_phrase, origin_idx))
        for raw_item in imagery_map.get(blk_idx, ()):
            toks = _content_tokens(raw_item)
            if len(toks) >= 2:
                prior_imagery.append((blk_idx, raw_item.strip(), toks))

    # 2) Detectar exactamente el mismo descriptor `<modificador> <objeto>` en dos párrafos distintos
    first_seen: dict[str, tuple[int, int]] = {}  # norm_key -> (block_idx, global_para_idx)
    global_para_idx = 0
    for blk_idx, paragraphs in paragraphs_by_block:
        for para in paragraphs:
            global_para_idx += 1
            for phrase in extract_concrete_object_phrases(para):
                parts = phrase.lower().split()
                if len(parts) != 2:
                    continue
                norm_key = f"{parts[0]} {_singularize_object_noun(parts[1])}"
                prev = first_seen.get(norm_key)
                if prev is None:
                    first_seen[norm_key] = (blk_idx, global_para_idx)
                elif prev[1] != global_para_idx:
                    vkey = (blk_idx, norm_key)
                    if vkey not in seen_violations:
                        seen_violations.add(vkey)
                        violations.append((blk_idx, phrase, prev[0]))

    return violations


def detect_sleep_past_tense_shift(text: str) -> list[str]:
    """Detecta cambios prohibidos a tiempo pasado en segunda persona en `sleep_history`."""
    if not text:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for match in _SLEEP_PAST_TENSE_SHIFT_RE.finditer(text):
        phrase = match.group(0).strip()
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            matches.append(phrase)
    return matches


def detect_generic_documentary_opening(
    hook_text: str,
    *,
    opening_words: int = 35,
) -> list[str]:
    """Detecta aperturas genéricas de folleto turístico en los primeros ~10s de un documental."""
    opening = " ".join(hook_text.split()[:opening_words])
    if not opening.strip():
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _GENERIC_DOC_OPENING_PATTERNS:
        for match in pattern.finditer(opening):
            phrase = match.group(0).strip()
            key = phrase.lower()
            if key not in seen:
                seen.add(key)
                matches.append(phrase)
    return matches


def detect_sleep_daytime_contradictions(text: str) -> list[str]:
    """Detecta menciones prohibidas de amanecer, sol diurno, cielo azul brillante o 'long peaceful day ahead'."""
    if not text:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for match in _SLEEP_DAYTIME_CONTRADICTION_RE.finditer(text):
        prefix = text[max(0, match.start() - 36) : match.start()]
        if _DAYTIME_NEGATION_PREFIX_RE.search(prefix):
            continue
        phrase = match.group(0).strip()
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            matches.append(phrase)
    return matches


def detect_sleep_you_anaphora(text: str, *, max_consecutive: int = 2) -> list[str]:
    """Detecta abuso de anáfora: más de `max_consecutive` oraciones seguidas empezando con 'You ...'."""
    if not text or max_consecutive < 1:
        return []
    violations: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para.strip()) if s.strip()]
        streak: list[str] = []
        for sent in sentences:
            if _YOU_SENTENCE_START_RE.match(sent):
                streak.append(sent)
                if len(streak) == max_consecutive + 1:
                    snippet = " / ".join(s[:60] for s in streak)
                    violations.append(snippet[:200])
            else:
                streak = []
    return violations


def detect_sleep_physical_illogic(text: str) -> list[str]:
    """Detecta acciones físicamente ilógicas en prosa de sueño (ej. guantes de cuero + manos al agua)."""
    if not text:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        cleaned = para.strip()
        if not cleaned:
            continue
        if _GLOVES_WEAR_RE.search(cleaned) and _HANDS_IN_WATER_RE.search(cleaned):
            if not _GLOVES_REMOVE_RE.search(cleaned):
                m = _HANDS_IN_WATER_RE.search(cleaned)
                snippet = (m.group(0).strip() if m else cleaned[:120])
                key = f"gloves_water:{snippet.lower()}"
                if key not in seen:
                    seen.add(key)
                    matches.append(f"wearing gloves while {snippet}")
        for pat in (_RAIN_ON_FACE_INDOORS_RE, _BOOTS_IN_BED_RE, _PIER_OVER_EARTH_RE):
            m = pat.search(cleaned)
            if m:
                snippet = m.group(0).strip()[:160]
                key = snippet.lower()
                if key not in seen:
                    seen.add(key)
                    matches.append(snippet)
    return matches


_DISTANT_OR_SCENT_CONTEXT_RE = re.compile(
    r"\b(?:scent\s+of|smell\s+of|sound\s+of|view\s+of|from\s+the(?:\s+nearby)?|outside(?:\s+in)?\s+the|"
    r"beyond\s+the(?:\s+window|\s+eaves|\s+glass|\s+door)?|through\s+the\s+window|in\s+the\s+distance)\s+(?:\w+\s+){0,4}$",
    re.IGNORECASE,
)


def _infer_paragraph_scene_domain(text: str) -> str | None:
    lowered = text.lower()
    best_domain: str | None = None
    best_hits = 0
    for domain, keywords in _SCENE_DOMAIN_KEYWORDS.items():
        hits = 0
        for kw in keywords:
            for match in re.finditer(rf"(?<!\w){re.escape(kw)}(?!\w)", lowered):
                if domain.startswith("outdoor_"):
                    prefix = lowered[max(0, match.start() - 45) : match.start()]
                    if _DISTANT_OR_SCENT_CONTEXT_RE.search(prefix):
                        continue
                hits += 1
                break
        if hits > best_hits:
            best_hits = hits
            best_domain = domain
    return best_domain if best_hits >= 1 else None


def detect_sleep_abrupt_scene_jump(prev_text: str, curr_text: str) -> list[str]:
    """Detecta saltos bruscos de escenario entre bloques (ej. bosque -> biblioteca) sin transición física."""
    if not prev_text or not curr_text:
        return []
    prev_paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(prev_text.strip()) if p.strip()]
    curr_paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(curr_text.strip()) if p.strip()]
    if not prev_paras or not curr_paras:
        return []
    prev_domain = _infer_paragraph_scene_domain(prev_paras[-1])
    curr_opening = curr_paras[0]
    curr_domain = _infer_paragraph_scene_domain(curr_opening)
    if not prev_domain or not curr_domain or prev_domain == curr_domain:
        return []
    # Solo exige transición física explícita cuando salta entre dominios incompatibles (ej. outdoor -> indoor distinto)
    opening_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(curr_opening) if s.strip()]
    opening_head = " ".join(opening_sentences[:2])
    if _PHYSICAL_TRANSITION_WORDS_RE.search(opening_head):
        return []
    return [f"{prev_domain} -> {curr_domain}: {opening_head[:140]}"]


_INCOMPATIBLE_SENTENCE_DOMAINS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"outdoor_harbor", "indoor_library"}),
        frozenset({"outdoor_forest", "indoor_library"}),
        frozenset({"outdoor_harbor", "indoor_study_hearth"}),
        frozenset({"outdoor_forest", "indoor_study_hearth"}),
        frozenset({"outdoor_harbor", "outdoor_forest"}),
        frozenset({"indoor_wooden_cabin", "indoor_stone_corridor"}),
        frozenset({"outdoor_forest", "indoor_stone_corridor"}),
        frozenset({"outdoor_harbor", "indoor_stone_corridor"}),
    }
)


def detect_sleep_intra_block_scene_jump(text: str) -> list[str]:
    """Detecta teletransportaciones abruptas entre oraciones o párrafos consecutivos dentro del mismo bloque."""
    if not text or not text.strip():
        return []
    violations: list[str] = []
    seen: set[str] = set()

    # 1) Saltos entre párrafos consecutivos
    paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text.strip()) if p.strip()]
    for prev_p, curr_p in zip(paras, paras[1:]):
        for hit in detect_sleep_abrupt_scene_jump(prev_p, curr_p):
            if hit not in seen:
                seen.add(hit)
                violations.append(hit)

    # 2) Saltos entre oraciones consecutivas dentro de un mismo párrafo entre biomas/entornos incompatibles
    for para in paras:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for prev_s, curr_s in zip(sentences, sentences[1:]):
            prev_dom = _infer_paragraph_scene_domain(prev_s)
            curr_dom = _infer_paragraph_scene_domain(curr_s)
            if not prev_dom or not curr_dom or prev_dom == curr_dom:
                continue
            if frozenset({prev_dom, curr_dom}) not in _INCOMPATIBLE_SENTENCE_DOMAINS:
                continue
            if _PHYSICAL_TRANSITION_WORDS_RE.search(curr_s):
                continue
            hit = f"{prev_dom} -> {curr_dom}: {curr_s[:140]}"
            if hit not in seen:
                seen.add(hit)
                violations.append(hit)

    return violations


def detect_sleep_environment_contradictions(
    text: str,
    *,
    sky_visible: bool | None = None,
    weather: str | None = None,
    time_of_day: str | None = None,
) -> list[str]:
    """Detecta contradicciones con `environment_lock` (amaneceres, estrellas bajo lluvia/niebla o pájaros diurnos de noche/invierno)."""
    if not text:
        return []

    matches: list[str] = []
    seen: set[str] = set()

    for daytime_hit in detect_sleep_daytime_contradictions(text):
        key = daytime_hit.lower()
        if key not in seen:
            seen.add(key)
            matches.append(daytime_hit)

    closed_sky = sky_visible is False or bool(
        weather and _SLEEP_CLOSED_SKY_WEATHER_RE.search(weather.replace("_", " "))
    )
    if closed_sky:
        for match in _SLEEP_CLEAR_SKY_MENTION_RE.finditer(text):
            prefix = text[max(0, match.start() - 32) : match.start()]
            if _SKY_NEGATION_PREFIX_RE.search(prefix):
                continue
            phrase = match.group(0).strip()
            key = phrase.lower()
            if key not in seen:
                seen.add(key)
                matches.append(phrase)

    is_night_or_snow = (
        (time_of_day is not None and time_of_day.strip().lower() in {"night", "pre-dawn"})
        or bool(weather and _SLEEP_WINTER_OR_SNOW_RE.search(weather.replace("_", " ")))
    )
    if is_night_or_snow:
        for match in _SLEEP_DIURNAL_BIRDSONG_RE.finditer(text):
            prefix = text[max(0, match.start() - 32) : match.start()]
            if _SKY_NEGATION_PREFIX_RE.search(prefix):
                continue
            phrase = match.group(0).strip()
            key = phrase.lower()
            if key not in seen:
                seen.add(key)
                matches.append(phrase)

    return matches


def detect_sleep_procedural_transitions(text: str) -> list[str]:
    """Detecta conectores procedimentales abruptos ('Next,', 'Then,', 'After that,') en prosa de sueño."""
    if not text:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for match in _SLEEP_PROCEDURAL_TRANSITION_RE.finditer(text):
        snippet = match.group(0).strip()
        key = snippet.lower()
        if key not in seen:
            seen.add(key)
            matches.append(snippet)
    return matches


def detect_sleep_sensory_adjective_overuse(
    text: str,
    *,
    window_words: int = 150,
) -> list[tuple[str, int]]:
    """Detecta adjetivos sensoriales repetidos a menos de `window_words` palabras en `sleep_history`.

    Devuelve lista de `(adjetivo, distancia_en_palabras)`.
    """
    if not text or window_words <= 0:
        return []
    tokens = [tok.lower() for tok in _WORD_TOKEN_RE.findall(text)]
    last_pos: dict[str, int] = {}
    violations: list[tuple[str, int]] = []
    reported: set[str] = set()
    for idx, tok in enumerate(tokens):
        if tok not in _SLEEP_SENSORY_ADJECTIVES:
            continue
        prev = last_pos.get(tok)
        if prev is not None and (idx - prev) < window_words and tok not in reported:
            reported.add(tok)
            violations.append((tok, idx - prev))
        last_pos[tok] = idx
    return violations


def detect_date_premise_reintroduction(
    blocks_texts: Sequence[tuple[int, str]],
) -> list[tuple[int, str, int]]:
    """Detecta bloques posteriores que re-abren con la misma fecha/año ya establecida en bloques previos."""
    seen_dates: dict[str, int] = {}
    violations: list[tuple[int, str, int]] = []

    for pos, (blk_idx, text) in enumerate(blocks_texts):
        cleaned = text.strip()
        if not cleaned:
            continue
        if pos > 0:
            opening_match = _OPENING_DATE_RESET_RE.match(cleaned)
            if opening_match:
                year_key = re.sub(r"\s+", " ", opening_match.group(1).strip().lower())
                origin = seen_dates.get(year_key)
                if origin is not None and origin != blk_idx:
                    snippet = opening_match.group(0).strip()
                    violations.append((blk_idx, snippet, origin))

        for date_match in _YEAR_OR_DATE_RE.finditer(cleaned):
            year_match = re.search(r"\b(\d{3,4})\b", date_match.group(0))
            if year_match:
                y_key = year_match.group(1).lower()
                seen_dates.setdefault(y_key, blk_idx)

    return violations


def validate_script_for_audio(
    texts: Sequence[str],
    *,
    channel_mode: str,
) -> list[str]:
    """Valida reglas estrictas de perspectiva/modo antes de enviar un guion al pipeline de audio."""
    mode = normalize_channel_mode(channel_mode)
    violations: list[str] = []

    if mode == "archive_documentary":
        for idx, text in enumerate(texts, start=1):
            second_person = detect_second_person_perspective(text)
            if second_person:
                violations.append(
                    f"Escena {idx}: uso prohibido de 2.ª persona en modo documental ({', '.join(second_person[:4])})."
                )
            archetypes = detect_sleep_archetype_leakage(text)
            if archetypes:
                violations.append(
                    f"Escena {idx}: filtración de estilo Sleep History en modo documental ({', '.join(archetypes[:3])})."
                )
    elif mode == "sleep_history":
        shifts = detect_sleep_perspective_shift(texts)
        for idx, snippet in shifts:
            violations.append(
                f"Escena {idx}: cambio prohibido de perspectiva (intro 3.ª persona -> 2.ª persona): '{snippet[:80]}'."
            )
        combined = "\n\n".join(t for t in texts if t)
        collisions = detect_character_name_collision(combined)
        for col in collisions:
            violations.append(
                f"Colisión de nombre entre narrador y otro personaje en sleep_history: '{col}'."
            )

    return violations


# ---------------------------------------------------------------------------
# Gate de QA rápido en consola sobre `02_script.json` (antes de TTS y FFmpeg)
# ---------------------------------------------------------------------------

_SPANISH_HIGH_CONFIDENCE_TOKENS: frozenset[str] = frozenset(
    {
        "farol",
        "faroles",
        "lámpara",
        "lampara",
        "también",
        "tambien",
        "según",
        "segun",
        "después",
        "despues",
        "entonces",
        "mientras",
        "porque",
        "aunque",
        "además",
        "ademas",
        "había",
        "habia",
        "estaba",
        "estaban",
        "fueron",
        "oscuridad",
        "niebla",
        "misterio",
        "silencio",
        "sombras",
        "noche",
        "amanecer",
        "atardecer",
        "madrugada",
        "ventana",
        "puerta",
        "ciudad",
        "barco",
        "fuego",
        "bosque",
        "biblioteca",
        "piedra",
        "camino",
        "lluvia",
        "viento",
        "guantes",
        "cuero",
        "cielo",
        "estrellas",
        "puente",
        "habitación",
        "habitacion",
        "corazón",
        "corazon",
        "sueño",
        "sueno",
        "tranquilo",
        "tranquila",
        "suave",
        "aquí",
        "aqui",
        "allí",
        "alli",
        "ningún",
        "ningun",
        "algún",
        "algun",
    }
)

_PORTUGUESE_HIGH_CONFIDENCE_TOKENS: frozenset[str] = frozenset(
    {
        "não",
        "também",
        "você",
        "vocês",
        "então",
        "coração",
        "noite",
        "manhã",
        "janela",
        "silêncio",
        "escuro",
        "escuridão",
        "água",
        "fogo",
        "cidade",
        "muito",
        "ainda",
        "através",
        "floresta",
        "caminho",
        "chuva",
        "vento",
        "estrela",
        "estrelas",
        "sonho",
        "calmo",
        "suave",
        "aqui",
        "além",
        "porém",
        "nenhum",
        "algum",
    }
)

_ALLOWED_EN_NON_ASCII_CHARS: frozenset[str] = frozenset(
    {
        "\u2014",  # — em dash
        "\u2013",  # – en dash
        "\u2018",  # ‘ left single quote
        "\u2019",  # ’ right single quote / apostrophe
        "\u201c",  # “ left double quote
        "\u201d",  # ” right double quote
        "\u2026",  # … ellipsis
        "\u00b7",  # · middle dot
        "\u00a0",  # non-breaking space
        "\u00b0",  # ° degree sign
    }
)

_SPANISH_COMMON_STOPWORDS: frozenset[str] = frozenset(
    {
        "cuando",
        "donde",
        "hacia",
        "sobre",
        "entre",
        "hasta",
        "desde",
        "pero",
        "como",
        "para",
        "esto",
        "esta",
        "estos",
        "estas",
        "quien",
        "quienes",
        "bajo",
        "tras",
    }
)

_ENGLISH_FUNCTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "with",
        "from",
        "that",
        "this",
        "were",
        "was",
        "their",
        "through",
        "beneath",
        "between",
        "however",
        "although",
        "because",
        "before",
        "after",
        "which",
        "where",
        "while",
        "would",
        "could",
        "should",
    }
)


@dataclass(frozen=True, slots=True)
class ScriptQAFinding:
    """Hallazgo individual del gate rápido de QA sobre `02_script.json`."""

    severity: Literal["warning", "error"]
    category: str
    message: str
    scene_id: int | None = None
    samples: tuple[str, ...] = ()


@dataclass(slots=True)
class ScriptConsoleQAReport:
    """Reporte estructurado del gate rápido de QA en consola."""

    findings: list[ScriptQAFinding] = field(default_factory=list)

    @property
    def warnings(self) -> list[ScriptQAFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def errors(self) -> list[ScriptQAFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    @property
    def ok(self) -> bool:
        return not self.findings


_KNOWN_GEOGRAPHIC_PROPER_NOUNS: tuple[str, ...] = (
    "Tierra del Fuego",
    "Rio de Janeiro",
    "Río de Janeiro",
    "Buenos Aires",
    "Mar del Plata",
    "Punta Arenas",
    "Cabo Verde",
    "Cabo de Hornos",
    "Costa Rica",
    "Puerto Rico",
    "Sierra Nevada",
    "Sierra Madre",
    "El Paso",
    "El Salvador",
    "Los Angeles",
    "Los Ángeles",
    "Las Vegas",
    "San Francisco",
    "San Diego",
    "San Jose",
    "San José",
    "Santa Fe",
    "Santa Cruz",
    "Santo Domingo",
    "Baja California",
    "São Paulo",
    "Morro do Vintém",
    "Ciudad Juárez",
    "Monte Carlo",
    "Boca Raton",
    "Palo Alto",
    "Aguascalientes",
    "Guadalajara",
    "Valparaíso",
    "Córdoba",
    "Yucatán",
    "Bogotá",
    "Medellín",
    "Asunción",
    "Iguazú",
    "Málaga",
    "Cádiz",
)

_KNOWN_GEOGRAPHIC_PROPER_NOUN_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(name) for name in _KNOWN_GEOGRAPHIC_PROPER_NOUNS) + r")(?!\w)"
)

_EN_SENTENCE_STARTER_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "in", "on", "at", "by", "to", "for", "with", "from", "under",
        "over", "near", "after", "before", "while", "when", "where", "as", "but", "and",
        "or", "yet", "so", "this", "that", "these", "those", "it", "he", "she", "they",
        "we", "you", "there", "here", "then", "now", "soon", "still", "just", "only",
        "even", "each", "every", "some", "many", "most", "all", "no", "not", "however",
        "although", "because", "meanwhile", "inside", "outside", "beneath", "beyond",
        "across", "through", "during", "around", "behind", "beside", "between", "against",
        "toward", "towards", "one", "two", "three",
    }
)

_CAPITALIZED_PROPER_NOUN_SEQ_RE = re.compile(
    r"\b([A-ZÀ-Ý][a-zà-ÿ]{1,})"
    r"(?:\s+(?:(?:del|de|la|las|los|el|do|da|dos|das|di|du|des|von|van|der|den|y|e)\s+)?[A-ZÀ-Ý][a-zà-ÿ]{1,})+\b"
)


def _strip_capitalized_proper_noun_sequences(text: str) -> str:
    """Enmascara topónimos conocidos y secuencias con mayúscula inicial tipo 'Tierra del Fuego'."""
    masked = _KNOWN_GEOGRAPHIC_PROPER_NOUN_RE.sub(" ", text)

    def _mask_seq(match: re.Match[str]) -> str:
        first_word = match.group(1)
        if first_word.lower() in _EN_SENTENCE_STARTER_WORDS:
            return match.group(0)
        return " "

    return _CAPITALIZED_PROPER_NOUN_SEQ_RE.sub(_mask_seq, masked)


_ENGLISH_ACCEPTED_DIACRITIC_LOANWORDS: frozenset[str] = frozenset(
    {
        "rubáiyát",
        "khayyám",
        "tamám",
        "café",
        "cafés",
        "naïve",
        "naïveté",
        "résumé",
        "résumés",
        "façade",
        "façades",
        "exposé",
        "exposés",
        "attaché",
        "attachés",
        "protégé",
        "protégés",
        "cliché",
        "clichés",
        "fiancé",
        "fiancée",
        "soirée",
        "soirées",
        "doppelgänger",
        "vis-à-vis",
        "tête-à-tête",
        "éclair",
        "entrée",
        "matinée",
        "mémoire",
        "passé",
        "risqué",
        "déjà",
        "voilà",
        "über",
        "pièce",
        "résistance",
        "fête",
    }
)

_SPANISH_PORTUGUESE_DIACRITIC_COMMON_WORDS: frozenset[str] = frozenset(
    {
        "mañana", "estación", "corazón", "canción", "información", "investigación",
        "también", "además", "después", "había", "tenía", "podía", "sabía",
        "día", "días", "años", "año", "niño", "niña", "señor", "señora",
        "está", "están", "será", "aquí", "allí", "todavía", "más", "sí",
        "él", "cómo", "dónde", "cuándo", "quién", "qué", "porqué", "sólo",
        "são", "não", "então", "também", "vocês", "você", "estão", "português",
        "español", "frío", "vacío", "río", "música", "público", "último",
        "número", "búsqueda", "pérdida", "trágico", "misterióso", "lámpara",
    }
)


def _is_isolated_literary_or_proper_diacritic_loanword(word: str) -> bool:
    """Permite préstamos propios o títulos literarios aislados con diacríticos latinos en inglés (ej. `Rubáiyát`)."""
    if not word:
        return False
    low = word.lower()
    if (
        low in _SPANISH_HIGH_CONFIDENCE_TOKENS
        or low in _PORTUGUESE_HIGH_CONFIDENCE_TOKENS
        or low in _SPANISH_COMMON_STOPWORDS
        or low in _SPANISH_PORTUGUESE_DIACRITIC_COMMON_WORDS
    ):
        return False
    non_ascii = [ch for ch in word if ord(ch) > 127 and ch not in _ALLOWED_EN_NON_ASCII_CHARS]
    if not non_ascii:
        return False
    # Solo aceptar diacríticos latinos (nunca cirílico, CJK, griego, árabe, etc.)
    if not all(unicodedata.name(ch, "").startswith("LATIN ") for ch in non_ascii):
        return False
    if low in _ENGLISH_ACCEPTED_DIACRITIC_LOANWORDS:
        return True
    # Título literario o nombre propio aislado en Title Case (ej. `Rubáiyát`, `Khayyám`, `Tamám`, `Émile`)
    if word[0].isupper() and len(word) >= 3 and not word.isupper():
        return True
    return False


def detect_foreign_language_and_charset(
    text: str,
    *,
    expected_language: str,
    allowed_proper_nouns: Sequence[str] = (),
) -> list[str]:
    """Detecta palabras en español/portugués o caracteres fuera de ASCII/latín inglés esperado en canales `en`."""
    if not text or not expected_language:
        return []
    lang_base = expected_language.strip().lower().replace("_", "-").split("-", 1)[0]
    normalized = normalize_typographic_quotes(text)
    scrubbed = _strip_capitalized_proper_noun_sequences(normalized) if lang_base == "en" else normalized
    raw_tokens = [tok.lower() for tok in _WORD_TOKEN_RE.findall(scrubbed)]
    allowed_tokens: set[str] = set()
    for noun in allowed_proper_nouns:
        if noun and noun.strip():
            for part in _WORD_TOKEN_RE.findall(noun.lower()):
                allowed_tokens.add(part)

    if lang_base == "en":
        hits: list[str] = []
        seen: set[str] = set()

        def _push(item: str) -> None:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                hits.append(item)

        if "¿" in normalized or "¡" in normalized:
            _push("¿/¡")

        for tok in raw_tokens:
            if tok in allowed_tokens:
                continue
            if tok in _SPANISH_HIGH_CONFIDENCE_TOKENS or tok in _PORTUGUESE_HIGH_CONFIDENCE_TOKENS:
                _push(tok)

        common_hits = [
            tok
            for tok in dict.fromkeys(raw_tokens)
            if tok in _SPANISH_COMMON_STOPWORDS and tok not in allowed_tokens
        ]
        if len(common_hits) >= 2:
            for tok in common_hits:
                _push(tok)

        # Detectar tokens con caracteres fuera de ASCII/latín inglés esperado (ej. ñ, ç, ã, õ, á, é, ó, cirílico, CJK)
        for raw_word in re.findall(r"\S+", scrubbed):
            cleaned_word = raw_word.strip(".,;:!?\"'()[]{}—–“”‘’…·")
            if not cleaned_word:
                continue
            word_lower = cleaned_word.lower()
            if word_lower in allowed_tokens:
                continue
            bad_chars = [
                ch for ch in cleaned_word if ord(ch) > 127 and ch not in _ALLOWED_EN_NON_ASCII_CHARS
            ]
            if bad_chars:
                if _is_isolated_literary_or_proper_diacritic_loanword(cleaned_word):
                    continue
                _push(cleaned_word)

        return hits

    if lang_base == "es":
        en_hits = [
            tok
            for tok in dict.fromkeys(raw_tokens)
            if tok in _ENGLISH_FUNCTION_STOPWORDS and tok not in allowed_tokens
        ]
        if len(en_hits) >= 2:
            return en_hits
        return []

    return []


_ES_ENGLISH_ERA_CI_RE = re.compile(r"(?<![A-Za-zÀ-ÿ])(?:BC|BCE)(?![A-Za-zÀ-ÿ])", re.IGNORECASE)
_ES_ENGLISH_ERA_CS_RE = re.compile(r"(?<![A-Za-zÀ-ÿ])(?:AD|CE)(?![A-Za-zÀ-ÿ])")
_ES_ENGLISH_ERA_DIGIT_RE = re.compile(r"\b\d{1,4}\s*(?:AD|CE)\b", re.IGNORECASE)
_ES_ENGLISH_STRUCTURAL_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÀ-ÿ])(?:"
    r"Archive\s+Log|Key\s+Evidence|Evidence\s+File|Aftermath\s*&\s*Legacy|"
    r"Evidence|Scene|Chapter|Timeline|Location|Subject|Unknown|Unresolved|Unexplained|"
    r"January|February|March|April|June|July|August|September|October|November|December"
    r")(?![A-Za-zÀ-ÿ])",
    re.IGNORECASE,
)
_ES_ENGLISH_ABBREV_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan|Feb|Apr|Aug|Sept|Oct|Nov|Dec)\.?\s+\d{1,4}\b",
    re.IGNORECASE,
)


def detect_english_token_leakage_in_spanish(
    text: str,
    *,
    allowed_proper_nouns: Sequence[str] = (),
) -> list[str]:
    """Detecta tokens filtrados en inglés (`BC`, `AD`, `BCE`, `CE`, `Evidence`, `Scene`, meses EN, etc.) en texto `es`."""
    if not text or not text.strip():
        return []
    allowed_lower = {str(n).strip().casefold() for n in allowed_proper_nouns if str(n).strip()}
    hits: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip()
        key = cleaned.casefold()
        if not cleaned or key in allowed_lower or key in seen:
            return
        seen.add(key)
        hits.append(cleaned)

    for rx in (_ES_ENGLISH_ERA_CI_RE, _ES_ENGLISH_ERA_CS_RE, _ES_ENGLISH_ERA_DIGIT_RE):
        for m in rx.finditer(text):
            _add(m.group(0))

    for rx in (_ES_ENGLISH_STRUCTURAL_TOKEN_RE, _ES_ENGLISH_ABBREV_MONTH_DATE_RE):
        for m in rx.finditer(text):
            _add(m.group(0))

    return hits


def detect_story_bible_english_leakage(
    story_bible: Any,
    *,
    language: str = "es",
    allowed_proper_nouns: Sequence[str] = (),
) -> list[str]:
    """Audita un `StoryBible` buscando tokens filtrados en inglés cuando `language == 'es'`."""
    if story_bible is None or not is_spanish_language(language):
        return []

    findings: list[str] = []
    seen: set[str] = set()

    def _scan(field_label: str, value: Any) -> None:
        if not value:
            return
        raw = str(value).strip()
        if not raw:
            return
        leaks = detect_english_token_leakage_in_spanish(raw, allowed_proper_nouns=allowed_proper_nouns)
        for leak in leaks:
            entry = f"{field_label}: {leak}"
            key = entry.casefold()
            if key not in seen:
                seen.add(key)
                findings.append(entry)

    _scan("story_bible.canonical_subject", getattr(story_bible, "canonical_subject", None))
    _scan("story_bible.canonical_location", getattr(story_bible, "canonical_location", None))
    _scan("story_bible.canonical_timeframe", getattr(story_bible, "canonical_timeframe", None))

    for idx, entry in enumerate(getattr(story_bible, "verified_timeline", ()) or (), start=1):
        _scan(f"story_bible.verified_timeline[{idx}].date", getattr(entry, "date", None))
        _scan(f"story_bible.verified_timeline[{idx}].event", getattr(entry, "event", None))

    for idx, group in enumerate(getattr(story_bible, "verified_facts", ()) or (), start=1):
        _scan(f"story_bible.verified_facts[{idx}].event_or_expedition", getattr(group, "event_or_expedition", None))
        _scan(f"story_bible.verified_facts[{idx}].date_range", getattr(group, "date_range", None))
        for f_idx, fact in enumerate(getattr(group, "confirmed_facts", ()) or (), start=1):
            _scan(f"story_bible.verified_facts[{idx}].confirmed_facts[{f_idx}]", fact)

    for item in getattr(story_bible, "scene_outline", ()) or ():
        sid = getattr(item, "scene_index", "?")
        _scan(f"story_bible.scene_outline[{sid}].scene_title", getattr(item, "scene_title", None))
        _scan(f"story_bible.scene_outline[{sid}].narrative_focus", getattr(item, "narrative_focus", None))
        _scan(f"story_bible.scene_outline[{sid}].time_window", getattr(item, "time_window", None))
        _scan(f"story_bible.scene_outline[{sid}].primary_milestone_date", getattr(item, "primary_milestone_date", None))
        _scan(f"story_bible.scene_outline[{sid}].primary_milestone", getattr(item, "primary_milestone", None))
        for ev_idx, ev in enumerate(getattr(item, "events_covered", ()) or (), start=1):
            _scan(f"story_bible.scene_outline[{sid}].events_covered[{ev_idx}]", ev)
        for dnc_idx, dnc in enumerate(getattr(item, "do_not_cover_yet", ()) or (), start=1):
            _scan(f"story_bible.scene_outline[{sid}].do_not_cover_yet[{dnc_idx}]", dnc)

    return findings


def detect_mixed_language(
    text: str,
    *,
    expected_language: str,
    allowed_proper_nouns: Sequence[str] = (),
) -> list[str]:
    """Detecta mezcla de idioma (ej. palabras en español/portugués en guion EN o viceversa)."""
    return detect_foreign_language_and_charset(
        text,
        expected_language=expected_language,
        allowed_proper_nouns=allowed_proper_nouns,
    )


def run_script_console_qa_gate(
    script: Any,
    *,
    channel_cfg: Any | None = None,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
    fact_pack: Any | None = None,
    requested_topic: str | None = None,
    test_mode: bool = False,
) -> ScriptConsoleQAReport:
    """Ejecuta una verificación rápida sobre `02_script.json` antes de lanzar TTS o FFmpeg.

    Reporta warnings/errores si detecta:
    - Tokens camelCase/pegados sospechosos (`EstMasks`, `farolLight`).
    - Posesivos rotos (`farol S light`, `farol 's`).
    - Idioma mezclado respecto a `script.language`.
    - Secciones fuera de longitud esperada o desalineadas del tema.
    """
    report = ScriptConsoleQAReport()
    if getattr(script, "scenes", None):
        # Las etiquetas de segunda voz no se leen ni se muestran: el QA evalúa solo lo que se escucha.
        script = strip_script_dialogue_voice_tags(script)
    scenes = getattr(script, "scenes", None) or []
    language = getattr(script, "language", "en") or "en"
    total_words = 0

    effective_mode = (
        normalize_channel_mode(getattr(channel_cfg, "channel_mode", None))
        if channel_cfg is not None
        else "archive_documentary"
    )
    warn_starter_ratio, err_starter_ratio, min_starter_count = resolve_starter_monotony_thresholds(
        effective_mode
    )

    title_text = str(getattr(script, "title", "") or "")
    title_md_hits = detect_markdown_syntax(title_text)
    if title_md_hits:
        report.findings.append(
            ScriptQAFinding(
                severity="error",
                category="markdown_syntax",
                scene_id=None,
                samples=tuple(title_md_hits[:6]),
                message=(
                    f"MARKDOWN_SYNTAX_ERROR — título del guion contiene sintaxis Markdown prohibida "
                    f"({', '.join(title_md_hits[:6])})."
                ),
            )
        )

    allowed_proper_nouns_from_bible = collect_story_bible_allowed_proper_nouns(
        blueprint=blueprint,
        historical_card=historical_card,
        fact_pack=fact_pack,
        script=script,
    )

    for scene in scenes:
        scene_id = getattr(scene, "scene_id", None)
        text = str(getattr(scene, "narration_text", "") or "")
        chapter_title = str(getattr(scene, "chapter_title", "") or "")
        evidence_bullets = getattr(scene, "evidence_bullets", None) or ()
        word_count = len(text.split())
        total_words += word_count

        scene_md_hits: list[str] = []
        for field_text in (text, chapter_title, *(str(b or "") for b in evidence_bullets)):
            for hit in detect_markdown_syntax(field_text):
                if hit not in scene_md_hits:
                    scene_md_hits.append(hit)
        if scene_md_hits:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="markdown_syntax",
                    scene_id=scene_id,
                    samples=tuple(scene_md_hits[:6]),
                    message=(
                        f"Escena {scene_id}: MARKDOWN_SYNTAX_ERROR — sintaxis Markdown prohibida detectada "
                        f"({', '.join(scene_md_hits[:6])})."
                    ),
                )
            )

        trunc_reason = detect_truncated_block_ending(text, language=None)
        if trunc_reason is not None:
            tail_sample = " ".join(text.strip().split()[-8:])
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="truncated_block_ending",
                    scene_id=scene_id,
                    samples=(tail_sample,) if tail_sample else (),
                    message=(
                        f"Escena {scene_id}: TRUNCATED_BLOCK_ENDING — {trunc_reason} "
                        f"(final: {tail_sample!r}). Completá la última oración con puntuación de cierre (. ? ! ”)."
                    ),
                )
            )

        if language and language.strip().lower().startswith("es"):
            unbal_reason = detect_unbalanced_spanish_punctuation(text)
            if unbal_reason is not None:
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="unbalanced_punctuation",
                        scene_id=scene_id,
                        samples=(unbal_reason,),
                        message=(
                            f"Escena {scene_id}: UNBALANCED_PUNCTUATION — {unbal_reason} (aviso no bloqueante). "
                            "Verificá que cada signo de apertura '¿'/'¡' tenga su correspondiente "
                            "cierre '?'/'!' y viceversa."
                        ),
                    )
                )

        glued = detect_suspicious_glued_tokens(text)
        if glued:
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="glued_token",
                    scene_id=scene_id,
                    samples=tuple(glued[:6]),
                    message=(
                        f"Escena {scene_id}: token(s) camelCase/pegados sospechosos detectados "
                        f"({', '.join(glued[:6])}); se separarán antes del TTS."
                    ),
                )
            )

        broken_poss = detect_broken_possessives(text)
        if broken_poss:
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="broken_possessive",
                    scene_id=scene_id,
                    samples=tuple(broken_poss[:6]),
                    message=(
                        f"Escena {scene_id}: posesivo(s) roto(s) detectado(s) "
                        f"({', '.join(broken_poss[:6])}); se repararán antes del TTS."
                    ),
                )
            )

        mixed = detect_mixed_language(
            text,
            expected_language=language,
            allowed_proper_nouns=allowed_proper_nouns_from_bible,
        )
        if mixed:
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="mixed_language",
                    scene_id=scene_id,
                    samples=tuple(mixed[:6]),
                    message=(
                        f"Escena {scene_id}: posible mezcla de idioma para language='{language}' "
                        f"(tokens: {', '.join(mixed[:6])})."
                    ),
                )
            )

        meta_check_text = re.sub(
            r"^\s*scene\s+\d+\s*:[^\n.!?]{1,60}\n(?=\s*\d{1,3}[.)]\s+)",
            "",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        meta_hits = detect_script_meta_commentary(meta_check_text)
        if meta_hits:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="meta_commentary",
                    scene_id=scene_id,
                    samples=tuple(meta_hits[:6]),
                    message=(
                        f"Escena {scene_id}: META_LEAK_ERROR — acotación o meta-comentario prohibido "
                        f"detectado en narration_text ({', '.join(meta_hits[:6])})."
                    ),
                )
            )

        extra_cliches = (
            getattr(getattr(channel_cfg, "script", None), "banned_cliches", ())
            if channel_cfg is not None
            else ()
        )
        extra_names = (
            getattr(getattr(channel_cfg, "script", None), "banned_names", ())
            if channel_cfg is not None
            else ()
        )
        forbidden_patterns = (
            getattr(getattr(channel_cfg, "script", None), "forbidden_patterns", ())
            if channel_cfg is not None
            else ()
        )
        forbidden_topics = (
            getattr(getattr(channel_cfg, "script", None), "forbidden_topics", ())
            if channel_cfg is not None
            else ()
        )
        if forbidden_patterns or forbidden_topics:
            cross_genre_hits = detect_cross_genre_violations(
                text,
                forbidden_patterns=forbidden_patterns,
                forbidden_topics=forbidden_topics,
            )
            if cross_genre_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="cross_genre_leak",
                        scene_id=scene_id,
                        samples=tuple(f"{term}: {sent}" for term, sent in cross_genre_hits[:4]),
                        message=(
                            f"Escena {scene_id}: CROSS_GENRE_LEAK — fuga de contenido prohibido para este canal "
                            f"({'; '.join(f'{term!r} en {sent[:90]!r}' for term, sent in cross_genre_hits[:3])})."
                        ),
                    )
                )
        max_starter_ratio = (
            float(getattr(getattr(channel_cfg, "script", None), "max_same_starter_ratio", 0.40))
            if channel_cfg is not None
            else 0.40
        )

        banned_name_hits = detect_configurable_banned_names(text, extra_names=extra_names)
        if banned_name_hits:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="banned_llm_name",
                    scene_id=scene_id,
                    samples=tuple(banned_name_hits[:6]),
                    message=(
                        f"Escena {scene_id}: nombre prohibido/cliché de LLM detectado "
                        f"({', '.join(banned_name_hits[:6])})."
                    ),
                )
            )

        banned_cliche_hits = detect_configurable_banned_cliches(
            text,
            extra_cliches=extra_cliches,
            language=language,
        )
        if banned_cliche_hits:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="banned_cliche",
                    scene_id=scene_id,
                    samples=tuple(banned_cliche_hits[:6]),
                    message=(
                        f"Escena {scene_id}: frase cliché prohibida detectada "
                        f"({', '.join(banned_cliche_hits[:6])})."
                    ),
                )
            )

        if is_spanish_language(language):
            en_leak_hits: list[str] = []
            for field_text in (
                text,
                chapter_title,
                str(getattr(scene, "date_label", "") or ""),
                str(getattr(scene, "primary_year", "") or ""),
                *(str(b or "") for b in evidence_bullets),
            ):
                for hit in detect_english_token_leakage_in_spanish(field_text):
                    if hit not in en_leak_hits:
                        en_leak_hits.append(hit)
            if en_leak_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="english_token_leakage",
                        scene_id=scene_id,
                        samples=tuple(en_leak_hits[:6]),
                        message=(
                            f"Escena {scene_id}: ENGLISH_TOKEN_LEAKAGE — token(s) en inglés prohibidos "
                            f"en guion español ({', '.join(en_leak_hits[:6])}). Usá formato español (ej. '1250 a. C.')."
                        ),
                    )
                )

        starter_monotony_err_hits = detect_same_starter_monotony(
            text,
            max_ratio=err_starter_ratio,
            min_count=min_starter_count,
            language=language,
        )
        if starter_monotony_err_hits:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="starter_monotony",
                    scene_id=scene_id,
                    samples=tuple(starter_monotony_err_hits[:3]),
                    message=(
                        f"Escena {scene_id}: monotonía de inicio de oraciones "
                        f"({'; '.join(starter_monotony_err_hits[:2])})."
                    ),
                )
            )
        elif warn_starter_ratio < err_starter_ratio:
            starter_monotony_warn_hits = detect_same_starter_monotony(
                text,
                max_ratio=warn_starter_ratio,
                min_count=min_starter_count,
                inclusive=True,
                language=language,
            )
            if starter_monotony_warn_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="starter_monotony",
                        scene_id=scene_id,
                        samples=tuple(starter_monotony_warn_hits[:3]),
                        message=(
                            f"Escena {scene_id}: monotonía moderada de inicio de oraciones "
                            f"({'; '.join(starter_monotony_warn_hits[:2])}; aviso no bloqueante 45–60%)."
                        ),
                    )
                )

        if word_count == 0:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="section_length",
                    scene_id=scene_id,
                    message=f"Escena {scene_id}: narración vacía (0 palabras).",
                )
            )
        elif not test_mode and word_count < 8:
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="section_length",
                    scene_id=scene_id,
                    message=f"Escena {scene_id}: sección demasiado corta ({word_count} palabras).",
                )
            )
        elif word_count > (1200 if effective_mode == "confesiones_venganza" else 600):
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="section_length",
                    scene_id=scene_id,
                    message=f"Escena {scene_id}: sección excesivamente larga ({word_count} palabras).",
                )
            )

        if effective_mode == "confesiones_venganza":
            hist_intrusions = detect_confession_historical_intrusion(text)
            if hist_intrusions:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_historical_intrusion",
                        scene_id=scene_id,
                        samples=tuple(hist_intrusions[:5]),
                        message=(
                            f"Escena {scene_id}: dato histórico/geopolítico prohibido en confesión personal "
                            f"({', '.join(hist_intrusions[:4])})."
                        ),
                    )
                )
            bp_cast_bible = getattr(blueprint, "cast_bible", None) if blueprint is not None else None
            if bp_cast_bible is not None:
                cast_violations = detect_cast_bible_violations(text, bp_cast_bible)
                hard_cast = [
                    (k, t)
                    for k, t in cast_violations
                    if k not in {"undeclared_character_name", "possible_undeclared_entity"}
                ]
                soft_cast = [
                    (k, t)
                    for k, t in cast_violations
                    if k in {"undeclared_character_name", "possible_undeclared_entity"}
                ]
                if hard_cast:
                    samples_cast = tuple(dict.fromkeys(tok for _, tok in hard_cast))[:5]
                    details_cast = "; ".join(f"{kind}: '{tok}'" for kind, tok in hard_cast[:4])
                    report.findings.append(
                        ScriptQAFinding(
                            severity="error",
                            category="cast_bible_violation",
                            scene_id=scene_id,
                            samples=samples_cast,
                            message=(
                                f"Escena {scene_id}: violación de continuidad de género/rol respecto a CastBible "
                                f"({details_cast})."
                            ),
                        )
                    )
                if soft_cast:
                    samples_soft = tuple(dict.fromkeys(tok for _, tok in soft_cast))[:5]
                    details_soft = "; ".join(f"{kind}: '{tok}'" for kind, tok in soft_cast[:4])
                    report.findings.append(
                        ScriptQAFinding(
                            severity="warning",
                            category="cast_bible_violation",
                            scene_id=scene_id,
                            samples=samples_soft,
                            message=(
                                f"Escena {scene_id}: nombre/entidad no declarado en CastBible "
                                f"({details_soft}; aviso no bloqueante)."
                            ),
                        )
                    )
            spatial_jumps = detect_confession_spatial_transition_jump(text)
            if spatial_jumps:
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="spatial_continuity",
                        scene_id=scene_id,
                        samples=tuple(spatial_jumps[:2]),
                        message=(
                            f"Escena {scene_id}: salto de interacción por mensaje/chat a presencial "
                            f"({', '.join(spatial_jumps[:2])}) sin narrar la transición física."
                        ),
                    )
                )
            literary_hits = detect_confession_literary_prose(text)
            if literary_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_literary_prose",
                        scene_id=scene_id,
                        samples=tuple(literary_hits[:5]),
                        message=(
                            f"Escena {scene_id}: prosa literaria o metáfora melodramática prohibida "
                            f"({', '.join(literary_hits[:4])}). Reescribe en lenguaje oral cotidiano de Reddit."
                        ),
                    )
                )
            filler_hits = find_confession_filler(text, plot_text=confession_plot_text(script.title, bp_cast_bible))
            if filler_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_filler_prose",
                        scene_id=scene_id,
                        samples=tuple(dict.fromkeys(s for hit in filler_hits for s in hit.samples))[:6],
                        message=(
                            f"Escena {scene_id}: relleno ambiental que no avanza la trama: "
                            + "; ".join(f"'{hit.sentence[:140]}'" for hit in filler_hits[:3])
                            + "."
                        ),
                    )
                )
            spain_hits = detect_spain_regionalisms(text)
            if spain_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_regionalism_leak",
                        scene_id=scene_id,
                        samples=tuple(spain_hits[:5]),
                        message=(
                            f"Escena {scene_id}: modismo o término de España prohibido en español latino neutro "
                            f"({', '.join(spain_hits[:4])}). Usa computadora, auto, celular, departamento, ustedes."
                        ),
                    )
                )

        if effective_mode == "relatos_nocturnos":
            configured_tense = (
                getattr(getattr(channel_cfg, "script", None), "narrative_tense", None)
                if channel_cfg is not None
                else None
            )
            if configured_tense in {"past", "present"}:
                tense_sev, tense_drift = analyze_spanish_tense_drift(text, expected_tense=configured_tense)
                if tense_sev in {"error", "warning"} and tense_drift:
                    report.findings.append(
                        ScriptQAFinding(
                            severity=tense_sev,
                            category="tense_consistency",
                            scene_id=scene_id,
                            samples=tuple(tense_drift[:5]),
                            message=(
                                f"Escena {scene_id}: cambio de tiempo verbal respecto a narrative_tense='{configured_tense}' "
                                f"(verbos: {', '.join(tense_drift[:5])})."
                            ),
                        )
                    )
            doc_leaks = detect_relatos_documentary_leak(text)
            if doc_leaks:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="relatos_documentary_leak",
                        scene_id=scene_id,
                        samples=tuple(doc_leaks[:5]),
                        message=(
                            f"Escena {scene_id}: fuga enciclopédica/documental o histórica prohibida en relatos_nocturnos "
                            f"({', '.join(doc_leaks[:5])})."
                        ),
                    )
                )
            grammar_typos = detect_spanish_grammar_typos(text)
            if grammar_typos:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="spanish_grammar_typo",
                        scene_id=scene_id,
                        samples=tuple(grammar_typos[:5]),
                        message=(
                            f"Escena {scene_id}: error gramatical detectado en español "
                            f"({', '.join(grammar_typos[:5])})."
                        ),
                    )
                )

        if effective_mode == "sleep_history":
            era_ctx = (
                getattr(blueprint, "era_and_setting", None)
                if blueprint is not None
                else None
            )
            anach_hits = detect_sleep_period_anachronisms(
                text,
                historical_card=historical_card,
                era_and_setting=era_ctx,
            )
            if anach_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="period_anachronism",
                        scene_id=scene_id,
                        samples=tuple(anach_hits[:5]),
                        message=(
                            f"Escena {scene_id}: anacronismo incompatible con el período histórico "
                            f"({', '.join(anach_hits[:4])})."
                        ),
                    )
                )

        if effective_mode == "archive_documentary":
            filler_hits = detect_encyclopedic_filler(text)
            if filler_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="encyclopedic_filler",
                        scene_id=scene_id,
                        samples=tuple(filler_hits[:4]),
                        message=(
                            f"Escena {scene_id}: relleno enciclopédico genérico detectado "
                            f"({'; '.join(filler_hits[:3])})."
                        ),
                    )
                )

            story_era_qa = _infer_story_bible_default_era(
                getattr(blueprint, "story_bible", None) if blueprint is not None else None,
                blueprint,
            )
            scene_tw_qa: str | None = None
            sb_qa = getattr(blueprint, "story_bible", None) if blueprint is not None else None
            if sb_qa is not None and scene_id is not None:
                for ol_item in getattr(sb_qa, "scene_outline", ()) or ():
                    if int(getattr(ol_item, "scene_index", 0) or 0) == int(scene_id):
                        scene_tw_qa = getattr(ol_item, "time_window", None)
                        break
            simultaneity_hits = detect_simultaneity_across_different_years(
                text,
                default_era=infer_default_era(scene_tw_qa) or story_era_qa,
                time_window=scene_tw_qa,
            )
            if simultaneity_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="chronological_discipline",
                        scene_id=scene_id,
                        samples=tuple(simultaneity_hits[:3]),
                        message=(
                            f"Escena {scene_id}: conector de simultaneidad incoherente entre años distintos "
                            f"({'; '.join(simultaneity_hits[:2])})."
                        ),
                    )
                )

            is_first_scene = bool(scenes) and (scene is scenes[0])
            is_final_scene = bool(scenes) and (scene is scenes[-1])
            chaos_hits = detect_intra_scene_chronological_chaos(
                text,
                is_first_scene=is_first_scene,
                is_final_scene=is_final_scene,
                scene_index=scene_id,
                default_era=infer_default_era(scene_tw_qa) or story_era_qa,
                time_window=scene_tw_qa,
            )
            if chaos_hits:
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="chronological_discipline",
                        scene_id=scene_id,
                        samples=tuple(chaos_hits[:3]),
                        message=(
                            f"Escena {scene_id}: saltos cronológicos caóticos intra-escena "
                            f"({'; '.join(chaos_hits[:2])})."
                        ),
                    )
                )

            if chapter_title:
                title_topic_ctx = " ".join(
                    p for p in (requested_topic, str(getattr(script, "title", "") or "")) if p
                )
                title_brief_ctx = collect_verified_brief_corpus(
                    fact_pack=fact_pack,
                    blueprint=blueprint,
                    historical_card=historical_card,
                )
                ch_event_years = (
                    collect_verified_brief_timeline_years(
                        fact_pack=fact_pack,
                        blueprint=blueprint,
                        historical_card=historical_card,
                    )
                    if effective_mode == "archive_documentary"
                    else None
                )
                bad_title_reason = is_unnatural_or_ungrammatical_chapter_title(
                    chapter_title,
                    topic=title_topic_ctx or None,
                    brief_text=title_brief_ctx or None,
                    event_years=ch_event_years,
                )
                if bad_title_reason:
                    is_blocking_title = (
                        "internal/generic record" in bad_title_reason
                        or "inconsistent year" in bad_title_reason
                        or "future year" in bad_title_reason
                    )
                    report.findings.append(
                        ScriptQAFinding(
                            severity="error" if is_blocking_title else "warning",
                            category="chapter_title_quality",
                            scene_id=scene_id,
                            samples=(chapter_title,),
                            message=f"Escena {scene_id}: chapter_title inválido ({bad_title_reason}).",
                        )
                    )

    if effective_mode == "archive_documentary":
        brief_corpus = collect_verified_brief_corpus(
            fact_pack=fact_pack,
            blueprint=blueprint,
            historical_card=historical_card,
        )
        timeline_years = collect_verified_brief_timeline_years(
            fact_pack=fact_pack,
            blueprint=blueprint,
            historical_card=historical_card,
        )
        for scene in scenes:
            scene_id = getattr(scene, "scene_id", None)
            text = str(getattr(scene, "narration_text", "") or "")
            scene_ref_years: list[int] = []
            for date_attr in (getattr(scene, "date_label", None), getattr(scene, "primary_year", None)):
                if date_attr:
                    scene_ref_years.extend(extract_signed_years(str(date_attr)))
            for hc_issue in check_historical_temporal_consistency(
                text,
                scene_id=scene_id,
                source="narration",
                reference_years=scene_ref_years,
                brief_corpus=brief_corpus,
                timeline_years=timeline_years,
            ):
                report.findings.append(
                    ScriptQAFinding(
                        severity="error" if hc_issue.kind == "historical_anachronism" else "warning",
                        category="historical_consistency",
                        scene_id=scene_id,
                        samples=(hc_issue.quote,),
                        message=f"Escena {scene_id} ({hc_issue.kind}): {hc_issue.reason}",
                    )
                )
            for bullet in (getattr(scene, "evidence_bullets", None) or ()):
                for hc_issue in check_historical_temporal_consistency(
                    str(bullet or ""),
                    scene_id=scene_id,
                    source="evidence_bullet",
                    reference_years=scene_ref_years,
                    brief_corpus=brief_corpus,
                    timeline_years=timeline_years,
                ):
                    report.findings.append(
                        ScriptQAFinding(
                            severity="error" if hc_issue.kind in {"historical_anachronism", "ungrounded_actor"} else "warning",
                            category="historical_consistency",
                            scene_id=scene_id,
                            samples=(hc_issue.quote,),
                            message=f"Escena {scene_id} evidence_bullet ({hc_issue.kind}): {hc_issue.reason}",
                        )
                    )

    if is_spanish_language(language):
        title_en_leaks = detect_english_token_leakage_in_spanish(title_text)
        if title_en_leaks:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="english_token_leakage",
                    scene_id=None,
                    samples=tuple(title_en_leaks[:6]),
                    message=(
                        f"ENGLISH_TOKEN_LEAKAGE — título del guion contiene tokens en inglés "
                        f"({', '.join(title_en_leaks[:6])})."
                    ),
                )
            )
        sb_for_leak = getattr(blueprint, "story_bible", None) if blueprint is not None else None
        sb_en_leaks = detect_story_bible_english_leakage(sb_for_leak, language=language)
        if sb_en_leaks:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="english_token_leakage",
                    scene_id=None,
                    samples=tuple(sb_en_leaks[:6]),
                    message=(
                        f"ENGLISH_TOKEN_LEAKAGE — Story Bible contiene tokens en inglés en canal español "
                        f"({'; '.join(sb_en_leaks[:6])})."
                    ),
                )
            )

    if len(scenes) >= 2:
        scene_texts = [str(getattr(sc, "narration_text", "") or "") for sc in scenes]
        scene_ids = [getattr(sc, "scene_id", idx + 1) for idx, sc in enumerate(scenes)]
        if effective_mode == "archive_documentary":
            for restart_pos, restart_snippet in detect_canned_restart_openings(
                scene_texts,
                language=language,
            ):
                curr_sid = scene_ids[restart_pos - 1] if 1 <= restart_pos <= len(scene_ids) else restart_pos
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="canned_restart_opening",
                        scene_id=curr_sid,
                        samples=(restart_snippet,),
                        message=(
                            f"Escena {curr_sid}: apertura enlatada de reinicio detectada "
                            f"({restart_snippet!r}). Retomar directamente sin reiniciar la cronología."
                        ),
                    )
                )
        for ov in detect_consecutive_scenes_overlaps(scene_texts):
            curr_sid = scene_ids[ov.scene_index - 1] if 1 <= ov.scene_index <= len(scene_ids) else ov.scene_index
            prev_sid = scene_ids[ov.prev_scene_index - 1] if 1 <= ov.prev_scene_index <= len(scene_ids) else ov.prev_scene_index
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="consecutive_scene_overlap",
                    scene_id=curr_sid,
                    samples=ov.shared_ngrams[:4],
                    message=(
                        f"Escena {curr_sid}: alto solapamiento de n-gramas con la Escena {prev_sid} "
                        f"(similitud={ov.overlap_ratio:.2f}, n-gramas compartidos={ov.shared_count}: "
                        f"{', '.join(ov.shared_ngrams[:3])})."
                    ),
                )
            )
        for rep_open in detect_repeated_scene_openings(scene_texts, threshold=0.70):
            curr_sid = (
                scene_ids[rep_open.scene_index - 1]
                if 1 <= rep_open.scene_index <= len(scene_ids)
                else rep_open.scene_index
            )
            prev_sid = (
                scene_ids[rep_open.prev_scene_index - 1]
                if 1 <= rep_open.prev_scene_index <= len(scene_ids)
                else rep_open.prev_scene_index
            )
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="repeated_scene_opening",
                    scene_id=curr_sid,
                    samples=(rep_open.curr_opening,),
                    message=(
                        f"Escena {curr_sid}: apertura repetida ({int(round(rep_open.similarity_ratio * 100))}% "
                        f"similitud con la Escena {prev_sid}): {rep_open.curr_opening!r}."
                    ),
                )
            )

        if effective_mode == "archive_documentary":
            prog_story_bible = getattr(blueprint, "story_bible", None) if blueprint is not None else None
            for prog_issue in detect_consecutive_chronological_progression_issues(
                scenes,
                story_bible=prog_story_bible,
                blueprint=blueprint,
            ):
                report.findings.append(
                    ScriptQAFinding(
                        severity=prog_issue.severity,
                        category="chronological_discipline",
                        scene_id=prog_issue.scene_index,
                        samples=tuple(str(y) for y in prog_issue.regressed_years[:4]),
                        message=(
                            f"Escena {prog_issue.scene_index} ({prog_issue.kind}): {prog_issue.reason}"
                        ),
                    )
                )

        continuity_excluded = collect_overlap_excluded_entities(
            story_bible=getattr(blueprint, "story_bible", None) if blueprint is not None else None,
            fact_sheet=getattr(blueprint, "fact_sheet", None) if blueprint is not None else None,
            topic=str(getattr(script, "title", "") or ""),
        )
        continuity_issues = detect_scene_continuity_or_restart(
            scene_texts,
            threshold=0.25,
            excluded_entities=continuity_excluded,
            channel_mode=effective_mode,
        )
        for cont_issue in continuity_issues:
            curr_sid = (
                scene_ids[cont_issue.scene_index - 1]
                if 1 <= cont_issue.scene_index <= len(scene_ids)
                else cont_issue.scene_index
            )
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="scene_continuity_or_restart",
                    scene_id=curr_sid,
                    samples=cont_issue.repeated_facts[:6],
                    message=f"SCENE_CONTINUITY_OR_RESTART_ERROR: {cont_issue.reason}",
                )
            )

        if effective_mode == "confesiones_venganza":
            # Import diferido: el módulo de coherencia reutiliza los vínculos y nombres definidos aquí.
            from src.confession_coherence import confession_aita_phrase, detect_confession_coherence_issues, resolve_protagonist_gender

            aita_phrase = confession_aita_phrase(resolve_protagonist_gender(getattr(blueprint, "cast_bible", None)))
            missing_opening_q = detect_confession_missing_opening_question(
                scenes, test_mode=test_mode, aita_phrase=aita_phrase
            )
            if missing_opening_q is not None:
                oq_sid, oq_msg = missing_opening_q
                report.findings.append(
                    ScriptQAFinding(
                        severity="error" if blueprint is not None else "warning",
                        category="confession_missing_opening_question",
                        scene_id=oq_sid,
                        samples=(f"{aita_phrase} por...?",),
                        message=oq_msg,
                    )
                )
            hook_quote = (
                find_hook_quote_in_question(normalize_spanish_dialogue_quotes(scene_texts[0])) if scene_texts else None
            )
            if hook_quote is not None:
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_hook_quote_in_question",
                        scene_id=scene_ids[0],
                        samples=(hook_quote.group(0)[-160:],),
                        message=(
                            f"Escena {scene_ids[0]}: la pregunta de apertura termina en una cita declarativa y el TTS la lee "
                            "como pregunta. Cierra la pregunta antes de la cita."
                        ),
                    )
                )
            for mis_sid, mis_msg, mis_samples in detect_confession_misplaced_updates(scenes, test_mode=test_mode):
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_misplaced_updates",
                        scene_id=mis_sid,
                        samples=mis_samples,
                        message=mis_msg,
                    )
                )
            plot_issues = [
                *detect_confession_premature_resolution(scenes, test_mode=test_mode),
                *detect_confession_repeated_outcomes(scenes, test_mode=test_mode),
                *detect_confession_role_contradictions(scenes, getattr(blueprint, "cast_bible", None)),
                *detect_confession_entity_collisions(scenes, getattr(blueprint, "cast_bible", None)),
                *detect_confession_coherence_issues(
                    scenes, getattr(blueprint, "cast_bible", None), title=str(getattr(script, "title", "") or "")
                ),
            ]
            for plot_issue in plot_issues:
                report.findings.append(
                    ScriptQAFinding(
                        severity=plot_issue.severity,
                        category=plot_issue.category,
                        scene_id=plot_issue.scene_id,
                        samples=plot_issue.samples,
                        message=plot_issue.message,
                    )
                )
            missing_updates = detect_confession_missing_updates(scenes, test_mode=test_mode)
            if missing_updates is not None:
                upd_sid, upd_msg = missing_updates
                report.findings.append(
                    ScriptQAFinding(
                        severity="error" if blueprint is not None else "warning",
                        category="confession_missing_updates",
                        scene_id=upd_sid,
                        samples=("Actualización:", "Segunda actualización"),
                        message=upd_msg,
                    )
                )
            for t_idx, t_msg, t_samples in detect_confession_temporal_contradictions(scene_texts):
                curr_sid = scene_ids[t_idx - 1] if 1 <= t_idx <= len(scene_ids) else t_idx
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="confession_temporal_contradiction",
                        scene_id=curr_sid,
                        samples=t_samples,
                        message=t_msg,
                    )
                )
            configured_min_dialogue = (
                getattr(getattr(channel_cfg, "script", None), "min_dialogue_ratio", None)
                if channel_cfg is not None
                else None
            )
            if isinstance(configured_min_dialogue, (int, float)) and configured_min_dialogue > 0.0 and not test_mode:
                dialogue_status = evaluate_confession_global_dialogue(
                    scenes, min_dialogue_ratio=float(configured_min_dialogue)
                )
                global_hard_ok = dialogue_status.hard_ok
                global_warn_ok = global_hard_ok and (dialogue_status.ratio >= dialogue_status.channel_target)

                per_scene_low = detect_confession_low_dialogue_ratio(
                    scenes,
                    min_dialogue_ratio=float(configured_min_dialogue),
                    test_mode=test_mode,
                )

                if not global_hard_ok and len(scenes) >= 2:
                    # Apuntar el error global a la primera escena que conviene reescribir para permitir auto-repair
                    repair_positions = select_confession_dialogue_repair_positions(
                        scenes, min_dialogue_ratio=float(configured_min_dialogue)
                    )
                    report.findings.append(
                        ScriptQAFinding(
                            severity="error",
                            category="confession_low_dialogue_global",
                            scene_id=scene_ids[repair_positions[0]] if repair_positions else None,
                            samples=('"diálogo directo"',),
                            message=(
                                f"{dialogue_status.describe_failure()} "
                                'Incorporá más diálogo textual real entre comillas dobles ("...") en las escenas centrales.'
                            ),
                        )
                    )
                elif not global_warn_ok and len(scenes) >= 2:
                    report.findings.append(
                        ScriptQAFinding(
                            severity="warning",
                            category="confession_low_dialogue_global",
                            message=(
                                f"Diálogo directo global dentro de la tolerancia ({dialogue_status.ratio * 100:.1f}% entre "
                                f"{dialogue_status.hard_floor * 100:g}% y {dialogue_status.channel_target * 100:g}%, "
                                f"{dialogue_status.scenes_with_dialogue}/{dialogue_status.total_scenes} escenas con diálogo; "
                                "aviso no bloqueante)."
                            ),
                        )
                    )

                for d_sid, d_ratio, d_quotes, d_msg in per_scene_low:
                    # A nivel por escena:
                    # - 0 citas en escena central -> ERROR bloqueante (dispara auto-repair).
                    # - >= 1 cita -> WARNING si el guion completo cumple `min_dialogue_ratio`; si no, ERROR.
                    finding_sev: Literal["error", "warning"] = (
                        "error" if (d_quotes == 0 or not global_hard_ok) else "warning"
                    )
                    report.findings.append(
                        ScriptQAFinding(
                            severity=finding_sev,
                            category="confession_low_dialogue",
                            scene_id=d_sid,
                            samples=('"diálogo directo"',),
                            message=d_msg,
                        )
                    )

    if test_mode:
        if total_words > 260:
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="section_length",
                    message=(
                        f"Guion en --test-mode excede el rango corto esperado "
                        f"({total_words} palabras; objetivo 30–45s)."
                    ),
                )
            )
    elif channel_cfg is not None:
        script_cfg = getattr(channel_cfg, "script", None)
        min_words = getattr(script_cfg, "min_words", None)
        max_words = getattr(script_cfg, "max_words", None)
        if isinstance(min_words, int) and min_words > 0 and total_words < int(min_words * 0.65):
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="section_length",
                    message=(
                        f"Longitud total del guion por debajo de lo esperado "
                        f"({total_words} palabras vs min_words={min_words})."
                    ),
                )
            )
        if isinstance(max_words, int) and max_words > 0 and total_words > int(max_words * 1.35):
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="section_length",
                    message=(
                        f"Longitud total del guion por encima de lo esperado "
                        f"({total_words} palabras vs max_words={max_words})."
                    ),
                )
            )

    if requested_topic or blueprint is not None:
        from src.topic_guard import collect_zocalo_texts, validate_topic_alignment

        narrations = [str(getattr(sc, "narration_text", "") or "") for sc in scenes]
        zocalos = None
        if (
            channel_cfg is not None
            and getattr(channel_cfg, "channel_mode", None) == "archive_documentary"
            and getattr(getattr(channel_cfg, "visual", None), "enable_doc_overlays", False)
        ):
            zocalos = collect_zocalo_texts(
                narrations,
                historical_card=historical_card,
                blueprint=blueprint,
            )
        entities = (
            [e.name for e in blueprint.fact_sheet.entities]
            if blueprint is not None and getattr(blueprint, "fact_sheet", None) is not None
            else []
        )
        topic_result = validate_topic_alignment(
            topic=requested_topic,
            title=str(getattr(script, "title", "") or ""),
            narrations=narrations,
            entities=entities,
            zocalo_texts=zocalos,
        )
        if not topic_result.ok:
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="topic_mismatch",
                    message=f"Guion fuera de tema: {'; '.join(topic_result.problems)}",
                )
            )

    effective_mode = (
        normalize_channel_mode(getattr(channel_cfg, "channel_mode", None))
        if channel_cfg is not None
        else "archive_documentary"
    )
    if scenes:
        sb_for_consistency = getattr(blueprint, "story_bible", None) if blueprint is not None else None
        fs_for_consistency = getattr(blueprint, "fact_sheet", None) if blueprint is not None else None
        if effective_mode == "archive_documentary":
            for unv_sid, unv_name, unv_msg in detect_unverified_fact_sheet_person_names(
                scenes,
                fact_sheet=fs_for_consistency,
                story_bible=sb_for_consistency,
                historical_card=historical_card,
                fact_pack=fact_pack,
                channel_mode=effective_mode,
            ):
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="unverified_historical_person",
                        scene_id=unv_sid,
                        samples=(unv_name,),
                        message=f"Escena {unv_sid}: {unv_msg}",
                    )
                )
        if effective_mode == "sleep_history":
            for tele_sid, tele_msg in detect_sleep_abrupt_spatial_teleport(scenes):
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="spatial_teleport",
                        scene_id=tele_sid,
                        message=f"Escena {tele_sid}: {tele_msg}",
                    )
                )
        if effective_mode == "relatos_nocturnos":
            for obj_sid, obj_name, obj_msg in detect_spanish_object_material_contradictions(scenes):
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="object_material_contradiction",
                        scene_id=obj_sid,
                        samples=(obj_name,),
                        message=f"Escena {obj_sid}: {obj_msg}",
                    )
                )
            for tele_sid, tele_msg in detect_spanish_abrupt_spatial_teleport(scenes):
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="spatial_teleport",
                        scene_id=tele_sid,
                        message=f"Escena {tele_sid}: {tele_msg}",
                    )
                )
            for dlg_sid, dlg_quote in detect_spanish_unpunctuated_dialogue_runons(scenes):
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="dialogue_punctuation",
                        scene_id=dlg_sid,
                        samples=(dlg_quote,),
                        message=(
                            f"Escena {dlg_sid}: diálogo sin coma ni pausa interna para TTS ({dlg_quote!r}); "
                            "insertá coma, punto o guion de pausa."
                        ),
                    )
                )
        for anchor_sid, sev, anchor_msg in detect_internal_fact_consistency_issues(
            scenes,
            story_bible=sb_for_consistency,
            channel_mode=effective_mode,
        ):
            report.findings.append(
                ScriptQAFinding(
                    severity=sev,  # type: ignore[arg-type]
                    category="internal_anchor_contradiction",
                    scene_id=anchor_sid,
                    message=f"Escena {anchor_sid}: {anchor_msg}",
                )
            )

        for fat_sid, fat_ngram in detect_cross_scene_lexical_fatigue(
            scenes,
            min_ngram=4,
            excluded_entities=allowed_proper_nouns_from_bible,
        ):
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="lexical_fatigue",
                    scene_id=fat_sid,
                    samples=(fat_ngram,),
                    message=(
                        f"Escena {fat_sid}: fatiga léxica — frase descriptiva de 4+ palabras repetida "
                        f"respecto a la escena anterior ({fat_ngram!r})."
                    ),
                )
            )

        if effective_mode != "archive_documentary":
            for ov_sid, ov_msg in detect_protagonist_name_overuse(
                scenes,
                excluded_entities=allowed_proper_nouns_from_bible,
            ):
                report.findings.append(
                    ScriptQAFinding(
                        severity="warning",
                        category="lexical_fatigue",
                        scene_id=ov_sid,
                        message=f"Escena {ov_sid}: {ov_msg}",
                    )
                )

    if effective_mode == "sleep_history" and scenes:
        configured_pov = (
            getattr(getattr(channel_cfg, "script", None), "pov_mode", None)
            if channel_cfg is not None
            else None
        )
        if configured_pov in {"second_person_pure", "third_person_intimate"}:
            allowed_sleep_locations = collect_sleep_allowed_locations(
                blueprint=blueprint,
                historical_card=historical_card,
                requested_topic=requested_topic,
            )
            for pov_sid, pov_msg in detect_sleep_pov_violations(
                scenes,
                pov_mode=configured_pov,
                allowed_locations=allowed_sleep_locations,
            ):
                quoted_names = tuple(re.findall(r"'([^']{2,60})'", pov_msg))
                pov_samples = tuple(
                    n for n in quoted_names if n not in {"second_person_pure", "third_person_intimate", "you"}
                )
                report.findings.append(
                    ScriptQAFinding(
                        severity="error",
                        category="pov_violation",
                        scene_id=pov_sid,
                        samples=pov_samples,
                        message=f"Escena {pov_sid}: {pov_msg}",
                    )
                )
        scene_text_by_id = {
            int(getattr(sc, "scene_id", idx + 1) or (idx + 1)): str(getattr(sc, "narration_text", sc) or "")
            for idx, sc in enumerate(scenes)
        }
        scene_ids_ordered = [
            int(getattr(sc, "scene_id", idx + 1) or (idx + 1))
            for idx, sc in enumerate(scenes)
        ]
        for rep_sid, rep_motif in detect_consecutive_sensory_motif_repetition(scenes):
            pos = scene_ids_ordered.index(rep_sid) if rep_sid in scene_ids_ordered else -1
            prev_txt = scene_text_by_id.get(scene_ids_ordered[pos - 1], "") if pos > 0 else ""
            curr_txt = scene_text_by_id.get(rep_sid, "")
            is_severe = is_severe_consecutive_sensory_duplication(prev_txt, curr_txt, rep_motif)
            report.findings.append(
                ScriptQAFinding(
                    severity="error" if is_severe else "warning",
                    category="consecutive_sensory_repetition",
                    scene_id=rep_sid,
                    samples=(rep_motif,),
                    message=(
                        f"Escena {rep_sid}: motivo sensorial repetido en escenas consecutivas "
                        f"({rep_motif!r})."
                    ),
                )
            )
        for conn_sid, conn_detail in detect_sleep_second_person_connector_overuse(scenes):
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="sleep_connector_overuse",
                    scene_id=conn_sid,
                    samples=(conn_detail,),
                    message=(
                        f"Escena {conn_sid}: exceso de conectores repetitivos de 2.ª persona "
                        f"({conn_detail})."
                    ),
                )
            )

    if effective_mode == "archive_documentary" and scenes:
        scene_texts_all = [str(getattr(sc, "narration_text", "") or "") for sc in scenes]
        scene_ids_all = [int(getattr(sc, "scene_id", idx)) for idx, sc in enumerate(scenes, start=1)]
        for dup in detect_duplicate_sentences_across_scenes(scene_texts_all):
            dup_sid = (
                scene_ids_all[dup.scene_index - 1]
                if 1 <= dup.scene_index <= len(scene_ids_all)
                else dup.scene_index
            )
            dup_samples = (
                (dup.sentence,)
                if not dup.origin_sentence or dup.origin_sentence == dup.sentence
                else (dup.sentence, dup.origin_sentence)
            )
            report.findings.append(
                ScriptQAFinding(
                    severity="error",
                    category="duplicate_sentence",
                    scene_id=dup_sid,
                    samples=dup_samples,
                    message=(
                        f"Oración duplicada (similitud={dup.similarity:.2f}, origen Escena {dup.origin_scene_index}): "
                        f"{dup.sentence[:140]!r}"
                    ),
                )
            )
        for weak_msg in detect_scene1_weak_opening(scene_texts_all[0]):
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="scene1_weak_opening",
                    scene_id=int(getattr(scenes[0], "scene_id", 1)),
                    message=weak_msg,
                )
            )
        for bad_idx, snippet in detect_excessive_in_period_scene_openings(scene_texts_all, max_allowed=2):
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="excessive_in_period_opening",
                    scene_id=bad_idx,
                    message=(
                        f"Escena {bad_idx} abre con '{snippet}' superando el máximo de 2 escenas con "
                        "apertura 'In <año/early/late>' en el guion."
                    ),
                )
            )

    return report


def log_script_console_qa_report(
    job_id: str,
    report: ScriptConsoleQAReport,
    *,
    stage_label: str,
    logger: Any,
) -> None:
    """Emite en consola el resultado del gate rápido de QA antes de TTS o renderizado FFmpeg."""
    if report.ok:
        logger.info(
            "[QA GATE %s] Job %s: 02_script.json OK (0 errores, 0 warnings).",
            stage_label,
            job_id,
        )
        return

    for finding in report.errors:
        logger.error("[QA GATE %s] ERROR [%s] %s", stage_label, finding.category, finding.message)
    for finding in report.warnings:
        logger.warning("[QA GATE %s] WARNING [%s] %s", stage_label, finding.category, finding.message)
    logger.warning(
        "[QA GATE %s] Job %s: resumen -> %d error(es), %d warning(s) detectado(s) en 02_script.json.",
        stage_label,
        job_id,
        len(report.errors),
        len(report.warnings),
    )


DANGLING_BLOCK_END_WORDS: frozenset[str] = frozenset(
    {
        # Artículos, preposiciones, conjunciones y relativos (EN)
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "with", "by",
        "as", "into", "onto", "upon", "about", "after", "before", "between", "through",
        "during", "under", "over", "without", "within", "along", "across", "behind",
        "beside", "beneath", "beyond", "near", "and", "or", "but", "nor", "yet", "so",
        "that", "which", "who", "whom", "whose", "where", "when", "while", "because",
        "although", "though", "if", "unless", "until", "than", "whether",
        # Participios y verbos transitivos/auxiliares colgando al corte (EN)
        "labeled", "labelled", "marked", "named", "called", "titled", "entitled",
        "bearing", "containing", "including", "featuring", "showing", "reading",
        "saying", "wearing", "carrying", "holding", "using", "making", "taking",
        "giving", "having", "being", "was", "were", "is", "are", "be", "been",
        "had", "has", "have", "would", "could", "should", "might", "may", "must",
        "will", "shall", "its", "his", "her", "their", "our", "your", "my",
        # Equivalentes en español
        "de", "del", "la", "el", "los", "las", "un", "una", "unos", "unas",
        "en", "con", "por", "para", "sin", "sobre", "entre", "hacia", "desde",
        "hasta", "y", "e", "o", "u", "pero", "que", "como", "cuando", "donde",
        "etiquetado", "etiquetada", "marcado", "marcada", "llamado", "llamada",
        "llevando", "portando", "conteniendo",
    }
)

_TERMINAL_BLOCK_CLOSING_RE = re.compile(r'(?:[.!?…]|[.!?…]["”’\'\)\»]+|["”»])$')
_DANGLING_PUNCT_END_RE = re.compile(r"[,;:\-–—(]$")


_SPANISH_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?:^|[\s\"“«(—-])(?:sr|sra|srta|dr|dra|lic|ing|arq|prof|av|nro|núm|num|tel|dep|depto|dto|ed|ej|etc|pág|pag|art|cap|inc|st|mr|mrs|ms|ee|uu|[A-ZÁÉÍÓÚÜÑ])$",
    re.IGNORECASE,
)
_CLOSING_QUOTES_OR_PARENS = frozenset({'"', "”", "»", "’", "'", ")"})
_NEXT_SENTENCE_START_RE = re.compile(r"^\s*(?:$|[A-ZÁÉÍÓÚÜÑ¿¡\"“«—-])")


def _find_spanish_clause_open_insert_pos(out_chars: list[str]) -> int:
    """Encuentra la posición de inserción de `¿`/`¡` al inicio de la oración/cláusula actual en `out_chars`."""
    cur = "".join(out_chars)
    n = len(cur)
    i = n - 1
    while i >= 0:
        ch = cur[i]
        if ch in ("?", "!", "…", ":", ";", ",", "—", "–", "“", "«"):
            pos = i + 1
            while pos < n and cur[pos].isspace():
                pos += 1
            return pos
        if ch == '"':
            # Comilla recta: si abre cita (precedida por inicio, espacio, :, — o coma), insertar justo después
            if i == 0 or cur[i - 1] in (" ", "\t", ":", ",", "—", "–", "("):
                pos = i + 1
                while pos < n and cur[pos].isspace():
                    pos += 1
                return pos
        if ch == ".":
            # Ignorar decimales (3.5) y abreviaturas conocidas (Dr. Pérez)
            is_decimal = i > 0 and cur[i - 1].isdigit() and i + 1 < n and cur[i + 1].isdigit()
            is_abbrev = i + 1 < n and cur[i + 1].isspace() and bool(_SPANISH_ABBREV_BEFORE_DOT_RE.search(cur[:i]))
            if not is_decimal and not is_abbrev:
                pos = i + 1
                while pos < n and cur[pos].isspace():
                    pos += 1
                return pos
        i -= 1
    pos = 0
    while pos < n and cur[pos].isspace():
        pos += 1
    return pos


def _normalize_spanish_paired_punctuation_paragraph(para: str) -> str:
    if not para:
        return para

    # 0) Colapsar signos repetidos (`??`, `!!`, `¿¿`, `¡¡`) antes de balancear
    para = re.sub(r"\?{2,}", "?", para)
    para = re.sub(r"!{2,}", "!", para)
    para = re.sub(r"¿{2,}", "¿", para)
    para = re.sub(r"¡{2,}", "¡", para)

    # 1) Pasada hacia adelante: si hay `¿`/`¡` abierto y la oración cierra en `.` / `...` / `…`, cerrarlo con `?`/`!`
    if para.count("¿") > para.count("?") or para.count("¡") > para.count("!"):
        open_stack: list[str] = []
        out: list[str] = []
        i = 0
        n = len(para)

        while i < n:
            ch = para[i]
            if ch == "¿":
                open_stack.append("?")
                out.append(ch)
                i += 1
                continue
            if ch == "¡":
                open_stack.append("!")
                out.append(ch)
                i += 1
                continue
            if ch in ("?", "!"):
                for idx in range(len(open_stack) - 1, -1, -1):
                    if open_stack[idx] == ch:
                        open_stack.pop(idx)
                        break
                out.append(ch)
                i += 1
                continue

            if open_stack and ch in (".", "…"):
                dot_len = 3 if (ch == "." and para[i : i + 3] == "...") else 1
                if dot_len == 1 and ch == ".":
                    if i > 0 and para[i - 1].isdigit() and i + 1 < n and para[i + 1].isdigit():
                        out.append(ch)
                        i += 1
                        continue
                    if i + 1 < n and para[i + 1].isspace() and _SPANISH_ABBREV_BEFORE_DOT_RE.search(para[:i]):
                        out.append(ch)
                        i += 1
                        continue

                j = i + dot_len
                while j < n and para[j] in _CLOSING_QUOTES_OR_PARENS:
                    j += 1
                if _NEXT_SENTENCE_START_RE.match(para[j:]):
                    out.append("".join(reversed(open_stack)))
                    open_stack.clear()
                    i += dot_len
                    continue

                out.append(para[i : i + dot_len])
                i += dot_len
                continue

            if open_stack and ch in _CLOSING_QUOTES_OR_PARENS and i + 1 < n and para[i + 1] in (".", "…"):
                dot_start = i + 1
                dot_len = 3 if (para[dot_start] == "." and para[dot_start : dot_start + 3] == "...") else 1
                after_dot = dot_start + dot_len
                if _NEXT_SENTENCE_START_RE.match(para[after_dot:]):
                    out.append("".join(reversed(open_stack)))
                    open_stack.clear()
                    out.append(ch)
                    i = after_dot
                    continue

            out.append(ch)
            i += 1

        para = "".join(out)

    # 2) Pasada de apertura: si aparece `?`/`!` sin un `¿`/`¡` abierto en la cláusula actual,
    #    insertar automáticamente `¿`/`¡` al inicio de esa oración/cláusula.
    if para.count("?") > para.count("¿") or para.count("!") > para.count("¡"):
        open_stack2: list[str] = []
        out2: list[str] = []
        for ch in para:
            if ch == "¿":
                open_stack2.append("?")
                out2.append(ch)
            elif ch == "¡":
                open_stack2.append("!")
                out2.append(ch)
            elif ch in ("?", "!"):
                matched_idx = -1
                for idx in range(len(open_stack2) - 1, -1, -1):
                    if open_stack2[idx] == ch:
                        matched_idx = idx
                        break
                if matched_idx >= 0:
                    open_stack2.pop(matched_idx)
                else:
                    opener = "¿" if ch == "?" else "¡"
                    insert_pos = _find_spanish_clause_open_insert_pos(out2)
                    out2.insert(insert_pos, opener)
                out2.append(ch)
            else:
                out2.append(ch)
        para = "".join(out2)

    return para


def normalize_spanish_paired_punctuation(text: str) -> str:
    """Normalizador determinista bidireccional de puntuación interrogativa/exclamativa en español.

    - Colapsa signos repetidos (`??`, `!!`, `¿¿`, `¡¡`).
    - Si se abrió `¿`/`¡` y la oración cierra con `.`/`...`/`…` sin su `?`/`!`, inserta o reemplaza el cierre.
    - Si aparece `?`/`!` sin `¿`/`¡` abierto en la cláusula actual, inserta `¿`/`¡` al inicio de la cláusula.
    """
    if not text or not any(ch in text for ch in ("¿", "?", "¡", "!")):
        return text
    parts = re.split(r"(\n+)", text)
    return "".join(
        _normalize_spanish_paired_punctuation_paragraph(part) if not part.startswith("\n") else part
        for part in parts
    )


# Citas en español a unificar en comillas dobles. Los tramos que ya están entre comillas dobles se consumen
# primero para no tocar citas anidadas. Un apóstrofe solo cuenta como contenido si está dentro de una palabra
# (`don't`, `l'amour`) o cierra una elisión coloquial (`pa'`, `to'`, `na'`); nunca abre ni cierra una cita.
_SPANISH_QUOTE_SPAN_RE = re.compile(
    r"""(?P<double>"[^"\n]*"|“[^“”"\n]*”)"""
    r"""|«\s*(?P<angled>[^«»\n]+?)\s*»"""
    r"""|(?<!\w)['‘](?=[^\s'’])"""
    r"""(?P<single>(?:[^'‘’"“”«»\n]|(?<=\w)['’](?=\w)|(?<=\b[PpTtNn][aAoO])['’](?=\s))+)"""
    r"""(?<=\S)['’](?!\w)"""
)


_SPEECH_VERB = (
    r"(?:(?:me|te|le|les|nos|se|lo|la)\s+){0,2}"
    r"(?:dij[eo]|dijeron|dijimos|dec[ií]a|dice|digo|respond(?:[ií]|ió|ieron|ía)|contest(?:[éó]|aron|aba)"
    r"|pregunt(?:[éó]|aron|aba)|grit(?:[éó]|aron|aba)|susurr[éó]|murmur[éó]|repliqu[eé]|replicó|exclam[éó]|agreg(?:ó|ué)"
    r"|añad(?:ió|í)|insist(?:ió|í|ía)|coment[éó]|escrib(?:ió|í)|admit(?:ió|í)|confes[éó]|expli(?:có|qué)|repet[ií]|repitió"
    r"|interrumpi?[óí]|orden[éó]|suplic(?:ó|aba)|supliqué|rog(?:ó|ué)|asegur[éó]|afirm[éó]|advert[ií]|advirtió|sentenció"
    r"|solt[éó]|continu[éó]|siguió|seguí|sollozó|intervino|intervine|aclar[éó]|ped[ií]|pidió|reclam[éó]|espetó|balbuce[éó])"
)
_SPEECH_ATTRIBUTION_RE = re.compile(rf"{_SPEECH_VERB}\b")
# `—No pienso pagar, dijo María.`: la raya abre el diálogo pero el inciso llega después de una coma.
_DASH_COMMA_ATTRIBUTION_RE = re.compile(rf"(?P<spoken>.+?[,?!…])\s+(?P<narrated>{_SPEECH_VERB}\b.*)$")
_DASH_LINE_RE = re.compile(r"(?P<head>\s*)(?P<tag>\[VOZ_[A-Z]+\]\s*)?[—–―]\s*(?=\S)(?P<body>.+)$")
# Raya en medio de un párrafo: solo es diálogo si la introduce un verbo de habla con dos puntos o si abre una oración
# y el inciso siguiente es un verbo de habla. Cualquier otra (`mi hermana —la menor— me miró`) es un inciso narrativo.
_DASH_AFTER_COLON_RE = re.compile(rf"(?:^|[\s,.;!?…]){_SPEECH_VERB}\b[^.!?…—–―\n\"]{{0,60}}:\s+(?=[—–―])")
_DASH_AT_SENTENCE_START_RE = re.compile(rf"(?<=[.!?…])\s+(?=[—–―]\s*[¿¡A-ZÁÉÍÓÚÑ][^—–―\n\"]*[—–―]\s*{_SPEECH_VERB}\b)")


def _dash_dialogue_to_quotes(body: str, tag: str) -> str:
    """Convierte el contenido de un parlamento con rayas (sin la raya inicial) en réplicas `"..."` y narración."""
    segments = [seg.strip() for seg in re.split(r"[—–―]", body)]
    if len(segments) == 1:
        match = _DASH_COMMA_ATTRIBUTION_RE.match(segments[0])
        if match:
            segments = [match.group("spoken"), match.group("narrated")]
    out = ""
    spoken = segments[0]

    def _quoted(text: str, *, before_narration: bool) -> str:
        clean = text.strip()
        if before_narration and not clean.endswith("..."):
            clean = clean.rstrip(",;:.").rstrip()
        return f'{tag}"{clean}"' if clean else ""

    for idx in range(1, len(segments), 2):
        inciso = segments[idx]
        following = segments[idx + 1] if idx + 1 < len(segments) else ""
        closes_speech = not inciso or inciso[0] in ".,;:"
        is_action = inciso[:1].isupper() and spoken[-1:] in ".?!…"
        if not (closes_speech or is_action or _SPEECH_ATTRIBUTION_RE.match(inciso)):
            # Inciso dentro de la misma réplica: `—Mi casa —la de mi abuela— no se vende`.
            spoken = ", ".join(part for part in (f"{spoken}, {inciso}", following) if part)
            continue
        if closes_speech:
            out += _quoted(spoken, before_narration=bool(inciso)) + inciso
        elif is_action:
            out += f"{_quoted(spoken, before_narration=False)} {inciso}"
        else:
            out += f"{_quoted(spoken, before_narration=True)}, {inciso}"
        # La puntuación que sigue al inciso pertenece a la narración: `—No —dijo—. Me voy.`
        lead = re.match(r"[.,;:]*", following).group(0)  # type: ignore[union-attr]
        if lead and out[-1:] not in ".,;:!?…":
            out += lead[0]
        spoken = following[len(lead) :].strip()
        if spoken:
            out += " "
    return out + _quoted(spoken, before_narration=False)


def _normalize_spanish_dash_dialogue(text: str) -> str:
    """Convierte los diálogos con raya en réplicas `"..."` y deja intactos los incisos narrativos."""

    def _line(line: str) -> str:
        opening = _DASH_LINE_RE.match(line)
        if opening and '"' not in line:
            return opening.group("head") + _dash_dialogue_to_quotes(opening.group("body"), opening.group("tag") or "")
        for pattern in (_DASH_AFTER_COLON_RE, _DASH_AT_SENTENCE_START_RE):
            inline = pattern.search(line)
            if inline and '"' not in line[inline.end() :]:
                return line[: inline.end()] + _line(line[inline.end() :])
        return line

    return "\n".join(_line(line) for line in text.split("\n"))


_CURLY_DOUBLE_QUOTES = str.maketrans(dict.fromkeys("“”„‟", '"'))


def normalize_spanish_dialogue_quotes(text: str) -> str:
    """Unifica las citas en comillas dobles ASCII (`"..."`).

    Convierte comillas tipográficas (`“...”`), angulares (`«...»`), simples (`'...'`, `‘...’`) y diálogos con raya
    (`—No voy —dijo María—. Ya te lo dije.`). Solo para textos en español. Conserva los apóstrofes dentro de palabra,
    los incisos narrativos entre rayas y las citas anidadas, que pasan a comillas simples si eran dobles.
    """
    if not text or not any(ch in text for ch in "'‘«“”„‟—–―"):
        return text

    def _nested_to_single(body: str) -> str:
        # Solo pares completos: si el modelo abre con `"` y cierra con `”`, la tipográfica suelta es un cierre real.
        return re.sub(r"“([^“”]*)”|\"([^\"]*)\"", lambda n: f"'{n.group(1) or n.group(2) or ''}'", body)

    def _to_double(m: re.Match[str]) -> str:
        quoted = m.group("double")
        if quoted is not None:
            return f'"{_nested_to_single(quoted[1:-1])}"'
        angled = m.group("angled")
        if angled is not None:
            return f'"{_nested_to_single(angled)}"' if len(angled) >= 2 else m.group(0)
        spoken = m.group("single")
        return f'"{spoken}"' if len(spoken) >= 2 else m.group(0)  # letra suelta: `rock 'n' roll`

    unified = _SPANISH_QUOTE_SPAN_RE.sub(_to_double, text).translate(_CURLY_DOUBLE_QUOTES)
    return _normalize_spanish_dash_dialogue(unified) if re.search(r"[—–―]", unified) else unified


def normalize_spanish_narration(text: str) -> str:
    """Normalización determinista de narración en español previa a los QA guards: comillas y signos `¿?`/`¡!`."""
    return normalize_spanish_paired_punctuation(normalize_spanish_dialogue_quotes(text))


def detect_unbalanced_spanish_punctuation(text: str) -> str | None:
    """Detecta signos invertidos de español (`¿`...`?`, `¡`...`!`) desbalanceados o sin abrir."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if cleaned.count("¿") != cleaned.count("?"):
        return f"signos de interrogación desbalanceados (¿={cleaned.count('¿')}, ?={cleaned.count('?')})"
    if cleaned.count("¡") != cleaned.count("!"):
        return f"signos de exclamación desbalanceados (¡={cleaned.count('¡')}, !={cleaned.count('!')})"
    return None


def detect_truncated_block_ending(text: str, *, language: str | None = None) -> str | None:
    """Detecta truncamiento mid-sentence al final de un bloque antes de enviarlo a TTS.

    Rechaza bloques que:
    - No terminan en puntuación de cierre válida (`.`, `?`, `!`, `…`, `”`).
    - Terminan en coma, punto y coma, dos puntos o guion/raya.
    - Terminan con preposición, artículo, conjunción o participio colgando (`labeled`, `marked`, `of`, `and`, `the`, etc.).
    - En español, tienen signos invertidos (`¿...?`, `¡...!`) sin abrir o sin cerrar.
    """
    cleaned = (text or "").strip()
    cleaned = re.sub(r"(?:\s*\[[^\]]{1,30}\])+\s*$", "", cleaned).strip()
    if not cleaned:
        return "el bloque está vacío"

    if _DANGLING_PUNCT_END_RE.search(cleaned):
        return f"termina en puntuación inconclusa ({cleaned[-1]!r})"

    words = cleaned.split()
    last_raw = words[-1] if words else ""
    last_word = re.sub(r'^[^\w]+|[^\w]+$', '', last_raw, flags=re.UNICODE).casefold()

    if not _TERMINAL_BLOCK_CLOSING_RE.search(cleaned):
        if last_word in DANGLING_BLOCK_END_WORDS:
            return f"termina mid-sentence sin puntuación de cierre en palabra colgante '{last_word}'"
        return "termina sin puntuación de cierre (. ? ! ”)"

    # Incluso con punto/comilla final, rechazar artículos/preposiciones/conjunciones puras colgando (ej. "... of.")
    _STRICT_FUNCTION_END_WORDS = frozenset(
        {
            "a", "an", "the", "of", "and", "or", "but", "nor", "to", "for", "from",
            "with", "by", "into", "onto", "that", "which", "whose", "because", "although",
            "de", "del", "el", "la", "los", "las", "un", "una", "y", "pero", "que", "con", "por", "para",
            "etiquetado", "etiquetada", "rotulado", "rotulada", "marcado", "marcada",
        }
    )
    if last_word in _STRICT_FUNCTION_END_WORDS and not cleaned.endswith(('"', "”", "»")):
        return f"termina en palabra funcional colgante '{last_word}'"

    if language and language.strip().lower().startswith("es"):
        es_punct_err = detect_unbalanced_spanish_punctuation(cleaned)
        if es_punct_err:
            return es_punct_err

    return None


def trim_to_last_complete_sentence(text: str, *, min_remaining_words: int = 20) -> str:
    """Recorta determinísticamente un bloque truncado hasta el último fin de oración completo.

    Solo recorta si el bloque actual falla `detect_truncated_block_ending` y el resultado
    conserva al menos `min_remaining_words` palabras y pasa `detect_truncated_block_ending`.
    """
    cleaned = (text or "").strip()
    if not cleaned or detect_truncated_block_ending(cleaned) is None:
        return cleaned

    # Buscar el último cierre de oración (. ? ! opcionalmente seguido de comilla de cierre)
    matches = list(re.finditer(r'[.!?](?:["”’\'\)\»]+)?(?=\s+|$)', cleaned))
    for m in reversed(matches):
        candidate = cleaned[: m.end()].strip()
        if len(candidate.split()) >= min_remaining_words and detect_truncated_block_ending(candidate) is None:
            return candidate
    return cleaned


_BLOCKING_QA_GATE_CATEGORIES: frozenset[str] = frozenset(
    {
        "markdown_syntax",
        "truncated_block_ending",
        "meta_commentary",
        "scene_continuity_or_restart",
        "banned_llm_name",
        "banned_cliche",
        "english_token_leakage",
        "starter_monotony",
        "repeated_scene_opening",
        "duplicate_sentence",
        "section_length",
        "chronological_discipline",
        "confession_historical_intrusion",
        "confession_temporal_contradiction",
        "confession_low_dialogue",
        "confession_low_dialogue_global",
        "confession_literary_prose",
        "confession_regionalism_leak",
        "confession_missing_updates",
        "confession_misplaced_updates",
        "confession_missing_opening_question",
        "confession_premature_resolution",
        "confession_repeated_outcome",
        "confession_role_contradiction",
        "confession_entity_collision",
        "confession_hook_quote_in_question",
        "confession_gender_mismatch",
        "confession_hook_repetition",
        "confession_illogical_hook",
        "confession_abrupt_introduction",
        "confession_cliche_company",
        "confession_unintroduced_character",
        "confession_channel_contradiction",
        "confession_ambiguous_event",
        "confession_broken_dialogue",
        "cast_bible_violation",
        "cross_genre_leak",
        "tense_consistency",
        "relatos_documentary_leak",
        "spanish_grammar_typo",
        "internal_anchor_contradiction",
        "unverified_historical_person",
        "chapter_title_quality",
        "spatial_teleport",
        "object_material_contradiction",
        "pov_violation",
        "consecutive_sensory_repetition",
        "sleep_connector_overuse",
        "period_anachronism",
    }
)


def run_post_assembly_coherence_check(
    script: Any,
    *,
    channel_cfg: Any | None = None,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
    fact_pack: Any | None = None,
    requested_topic: str | None = None,
    test_mode: bool = False,
) -> ScriptConsoleQAReport:
    """Pasada ligera determinística + chequeo de coherencia post-ensamblado sobre `02_script.json`."""
    return run_script_console_qa_gate(
        script,
        channel_cfg=channel_cfg,
        blueprint=blueprint,
        historical_card=historical_card,
        fact_pack=fact_pack,
        requested_topic=requested_topic,
        test_mode=test_mode,
    )


def enforce_no_markdown_in_text(text: str, *, context: str = "output") -> None:
    """Rechaza cualquier texto visible (guion, subtítulo o gráfico) que todavía contenga sintaxis Markdown."""
    hits = detect_markdown_syntax(text)
    if hits:
        raise DeterministicQAGateError(
            f"MARKDOWN_SYNTAX_ERROR [{context}]: sintaxis Markdown prohibida detectada ({', '.join(hits[:6])})."
        )


def enforce_script_qa_gate(
    job_id: str,
    report: ScriptConsoleQAReport,
    *,
    stage_label: str,
) -> None:
    """Falla explícitamente el pipeline (pre-TTS o pre-render) si el QA determinístico detectó errores bloqueantes."""
    blocking_errors = [
        err for err in report.errors if err.category in _BLOCKING_QA_GATE_CATEGORIES
    ]
    if not blocking_errors:
        return

    continuity_errors = [e for e in blocking_errors if e.category == "scene_continuity_or_restart"]
    if continuity_errors:
        repeated_facts: list[str] = []
        for ce in continuity_errors:
            for sample in ce.samples:
                if sample not in repeated_facts:
                    repeated_facts.append(sample)
        detail = " | ".join(e.message for e in continuity_errors)
        raise SceneContinuityOrRestartError(
            f"SCENE_CONTINUITY_OR_RESTART_ERROR [QA GATE {stage_label}] Job {job_id}: {detail}",
            issues=continuity_errors,
            forbidden_repeated_facts=repeated_facts,
        )

    detail = " | ".join(f"[{e.category}] {e.message}" for e in blocking_errors)
    raise DeterministicQAGateError(
        f"DETERMINISTIC_QA_GATE_FAILED [QA GATE {stage_label}] Job {job_id}: {detail}"
    )


# ---------------------------------------------------------------------------
# Guardarraíles anti-deriva por sección y prohibición de aperturas "In [YEAR],"
# ---------------------------------------------------------------------------

_IN_YEAR_PARAGRAPH_OPENING_RE = re.compile(
    r"^\s*(?:in|en)\s+"
    r"(?:(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"(?:\s+of|\s+de)?\s+)?"
    r"(?:1[0-9]{3}|20[0-2][0-9])\s*,",
    re.IGNORECASE,
)

_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_ENGLISH_CENTURY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)[- ]century\b", re.IGNORECASE)
_SPANISH_CENTURY_RE = re.compile(r"\bsiglo\s+([IVX]{1,5}|\d{1,2})\b", re.IGNORECASE)

_ROMAN_CENTURY_MAP: dict[str, int] = {
    "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
    "XVI": 16, "XVII": 17, "XVIII": 18, "XIX": 19, "XX": 20, "XXI": 21,
}

_MAJOR_COUNTRIES_AND_REGIONS: tuple[str, ...] = (
    "Argentina", "Australia", "Austria", "Belgium", "Bolivia", "Brazil", "Brasil",
    "Canada", "Chile", "China", "Colombia", "Cuba", "Denmark", "Egypt", "England",
    "Finland", "France", "Germany", "Greece", "Greenland", "Iceland", "India",
    "Indonesia", "Iran", "Iraq", "Ireland", "Italy", "Japan", "Korea", "Mexico",
    "Morocco", "Netherlands", "Norway", "Peru", "Poland", "Portugal", "Romania",
    "Russia", "Scotland", "Siberia", "Spain", "Sweden", "Switzerland", "Thailand",
    "Turkey", "Ukraine", "United Kingdom", "United States", "Uruguay", "Venezuela",
    "Vietnam", "Wales", "London", "Paris", "Tokyo", "Moscow", "Berlin", "Madrid",
    "Rome", "Athens", "Cairo", "Beijing", "New York", "Chicago", "Boston",
)

_ENTITY_GENERIC_WORDS = frozenset(
    {
        "case", "mystery", "incident", "event", "story", "history", "archive",
        "the", "and", "for", "from", "with", "into", "over", "under", "about",
        "north", "south", "east", "west", "new", "old", "great", "little",
        "caso", "misterio", "incidente", "historia", "archivo", "sobre",
    }
)


@dataclass(slots=True)
class SectionDriftIssue:
    """Problema de deriva factual, temporal, geográfica o de apertura detectado en una sección."""

    kind: Literal[
        "missing_fact_sheet_entity",
        "incoherent_era_or_century",
        "incoherent_location",
        "forbidden_tangent",
        "repetitive_in_year_opening",
        "weak_hook_anchor",
    ]
    quote: str
    fix_instruction: str


def paragraph_starts_with_in_year(text: str) -> bool:
    """Devuelve True si el primer párrafo de `text` empieza con `'In [YEAR],'` / `'En [AÑO],'`."""
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        cleaned = para.strip()
        if cleaned:
            return bool(_IN_YEAR_PARAGRAPH_OPENING_RE.match(cleaned))
    return False


def detect_repetitive_in_year_openings(
    text: str,
    *,
    prev_opened_with_in_year: bool = False,
) -> list[str]:
    """Detecta aperturas repetitivas de párrafo con `'In [YEAR],'` / `'In [MONTH] [YEAR],'`."""
    if not text or not text.strip():
        return []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text.strip()) if p.strip()]
    matched_openings: list[str] = []
    for idx, para in enumerate(paragraphs):
        m = _IN_YEAR_PARAGRAPH_OPENING_RE.match(para)
        if m:
            snippet = m.group(0).strip()
            if idx == 0 and prev_opened_with_in_year:
                matched_openings.append(snippet)
            elif len(matched_openings) >= 1:
                matched_openings.append(snippet)
            else:
                matched_openings.append(snippet)
    # Solo es repetitivo si hay >= 2 párrafos en el bloque, o si encadena con el bloque anterior.
    if len(matched_openings) >= 2:
        return matched_openings
    if prev_opened_with_in_year and matched_openings and _IN_YEAR_PARAGRAPH_OPENING_RE.match(paragraphs[0]):
        return matched_openings
    return []


def _collect_fact_sheet_entity_anchors(
    fact_sheet: Any | None,
    historical_card: Any | None = None,
) -> list[str]:
    """Recopila nombres/entidades ancla reales de `FactSheet` y `HistoricalCard`."""
    raw_items: list[str] = []
    if fact_sheet is not None:
        for attr in ("canonical_subject", "real_location", "exact_location"):
            val = getattr(fact_sheet, attr, None)
            if isinstance(val, str) and val.strip():
                raw_items.append(val.strip())
        for person in getattr(fact_sheet, "key_people", ()) or ():
            if isinstance(person, str) and person.strip():
                raw_items.append(person.strip())
        for ent in getattr(fact_sheet, "entities", ()) or ():
            name = getattr(ent, "name", None)
            if isinstance(name, str) and name.strip():
                raw_items.append(name.strip())
    if historical_card is not None:
        for attr in ("canonical_subject", "real_location", "specific_location"):
            val = getattr(historical_card, attr, None)
            if isinstance(val, str) and val.strip():
                raw_items.append(val.strip())
        for person in getattr(historical_card, "key_people", ()) or ():
            if isinstance(person, str) and person.strip():
                raw_items.append(person.strip())
        for ent in getattr(historical_card, "real_entities", ()) or ():
            name = getattr(ent, "name", None)
            if isinstance(name, str) and name.strip():
                raw_items.append(name.strip())

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _text_mentions_any_anchor(text: str, anchors: Sequence[str]) -> bool:
    """Comprueba si `text` menciona alguna entidad ancla (o un apellido/término distintivo de ella)."""
    if not anchors:
        return True
    lowered = text.casefold()
    for anchor in anchors:
        norm = anchor.strip().casefold()
        if len(norm) >= 3 and norm in lowered:
            return True
        # También aceptar sub-partes separadas por coma (ej. "Niterói, Brazil" -> "niterói")
        for part in re.split(r"[,;/·\-–—()]+", norm):
            p = part.strip()
            if len(p) >= 4 and p not in _ENTITY_GENERIC_WORDS and p in lowered:
                return True
        # Y apellidos / tokens distintivos de nombres de personas o sujetos (>= 5 chars)
        tokens = [
            tok for tok in _WORD_TOKEN_RE.findall(norm)
            if len(tok) >= 5 and tok not in _ENTITY_GENERIC_WORDS and tok not in _GUARD_STOPWORDS
        ]
        if any(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", lowered) for tok in tokens):
            return True
    return False


def _collect_fact_sheet_corpus(fact_sheet: Any | None, historical_card: Any | None = None) -> str:
    parts: list[str] = []
    if fact_sheet is not None:
        for attr in ("canonical_subject", "real_year", "real_location", "exact_location"):
            val = getattr(fact_sheet, attr, None)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        for seq_attr in ("key_people", "confirmed_facts", "core_mysteries", "verified_quotes", "disputed_or_unknown"):
            for item in getattr(fact_sheet, seq_attr, ()) or ():
                if isinstance(item, str):
                    parts.append(item)
        for ent in getattr(fact_sheet, "entities", ()) or ():
            parts.append(f"{getattr(ent, 'name', '')} {getattr(ent, 'verified_role_or_detail', '')}")
        for dt in (*(getattr(fact_sheet, "verified_timeline", ()) or ()), *(getattr(fact_sheet, "key_dates", ()) or ())):
            parts.append(f"{getattr(dt, 'date', '')} {getattr(dt, 'event', '')}")
    if historical_card is not None:
        for attr in ("canonical_subject", "real_year", "real_location", "exact_period", "specific_location"):
            val = getattr(historical_card, attr, None)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        for seq_attr in ("key_people", "verifiable_facts", "core_mysteries", "verified_quotes", "legend_or_unconfirmed"):
            for item in getattr(historical_card, seq_attr, ()) or ():
                if isinstance(item, str):
                    parts.append(item)
        for ent in getattr(historical_card, "real_entities", ()) or ():
            parts.append(f"{getattr(ent, 'name', '')} {getattr(ent, 'verified_role_or_detail', '')}")
        for dt in (*(getattr(historical_card, "verified_timeline", ()) or ()), *(getattr(historical_card, "key_dates", ()) or ())):
            parts.append(f"{getattr(dt, 'date', '')} {getattr(dt, 'event', '')}")
    return " ".join(parts)


def validate_section_against_fact_sheet(
    section_text: str,
    *,
    fact_sheet: Any | None,
    historical_card: Any | None = None,
    block_index: int = 1,
    prev_block_text: str | None = None,
    is_hook: bool = False,
) -> list[SectionDriftIssue]:
    """Valida una sección recién generada contra la `Episode Fact Sheet` para frenar deriva del LLM.

    Detecta:
    1. Ausencia total de entidades/personas/lugares de la `Fact Sheet`.
    2. Años o siglos incoherentes con `real_year` / `verified_timeline` sin justificación.
    3. Ubicaciones/países ajenos a `real_location` y la `Fact Sheet` o tangentes prohibidas.
    4. Aperturas repetitivas de párrafo con `'In [YEAR],'` / `'En [AÑO],'`.
    5. Hook inicial (primeros ~15s) desconectado del caso real.
    """
    issues: list[SectionDriftIssue] = []
    if not section_text or not section_text.strip():
        return issues

    anchors = _collect_fact_sheet_entity_anchors(fact_sheet, historical_card)
    fs_corpus = _collect_fact_sheet_corpus(fact_sheet, historical_card)
    fs_corpus_lower = fs_corpus.casefold()

    real_year = (
        getattr(fact_sheet, "real_year", None)
        or (getattr(historical_card, "real_year", None) if historical_card is not None else None)
        or (getattr(historical_card, "exact_period", None) if historical_card is not None else None)
    )
    real_location = (
        getattr(fact_sheet, "real_location", None)
        or getattr(fact_sheet, "exact_location", None)
        or (getattr(historical_card, "real_location", None) if historical_card is not None else None)
        or (getattr(historical_card, "specific_location", None) if historical_card is not None else None)
    )
    canonical_subject = (
        getattr(fact_sheet, "canonical_subject", None)
        or (getattr(historical_card, "canonical_subject", None) if historical_card is not None else None)
        or "the episode subject"
    )

    # 1) Mención obligatoria de al menos una entidad de la Fact Sheet
    if anchors and not _text_mentions_any_anchor(section_text, anchors):
        sample_entities = ", ".join(anchors[:5])
        issues.append(
            SectionDriftIssue(
                kind="missing_fact_sheet_entity",
                quote=section_text.strip()[:140],
                fix_instruction=(
                    f"Block {block_index} drifted away from the Episode Fact Sheet and mentions zero verified entities. "
                    f"Ground this section explicitly in {canonical_subject} using at least one real entity ({sample_entities})."
                ),
            )
        )

    # 2) Coherencia temporal (años y siglos coherentes con real_year / verified_timeline)
    anchor_years = [int(y) for y in _FOUR_DIGIT_YEAR_RE.findall(fs_corpus)]
    if anchor_years:
        min_year = min(anchor_years)
        max_year = max(anchor_years)
        allowed_years = set(anchor_years)
        allowed_centuries = {((y - 1) // 100) + 1 for y in anchor_years}
        # Permitir también el siglo inmediatamente posterior si el caso es de fines de siglo (legado/investigaciones)
        allowed_centuries.add(min(21, max(allowed_centuries) + 1))

        incoherent_years: list[str] = []
        for y_str in _FOUR_DIGIT_YEAR_RE.findall(section_text):
            y_val = int(y_str)
            if y_val in allowed_years:
                continue
            if (min_year - 60) <= y_val <= (max_year + 80):
                continue
            if y_str not in incoherent_years:
                incoherent_years.append(y_str)

        if incoherent_years:
            issues.append(
                SectionDriftIssue(
                    kind="incoherent_era_or_century",
                    quote=", ".join(incoherent_years[:3]),
                    fix_instruction=(
                        f"Remove unjustified out-of-era year(s) ({', '.join(incoherent_years[:3])}) "
                        f"that contradict real_year='{real_year or min_year}'. Stay strictly within the verified timeline of {canonical_subject}."
                    ),
                )
            )

        incoherent_centuries: list[str] = []
        for match in _ENGLISH_CENTURY_RE.finditer(section_text):
            cent = int(match.group(1))
            if cent not in allowed_centuries:
                phrase = match.group(0).strip()
                if phrase not in incoherent_centuries:
                    incoherent_centuries.append(phrase)
        for match in _SPANISH_CENTURY_RE.finditer(section_text):
            raw_c = match.group(1).upper()
            cent = int(raw_c) if raw_c.isdigit() else _ROMAN_CENTURY_MAP.get(raw_c, -1)
            if cent > 0 and cent not in allowed_centuries:
                phrase = match.group(0).strip()
                if phrase not in incoherent_centuries:
                    incoherent_centuries.append(phrase)
        if incoherent_centuries:
            issues.append(
                SectionDriftIssue(
                    kind="incoherent_era_or_century",
                    quote=", ".join(incoherent_centuries[:3]),
                    fix_instruction=(
                        f"Remove incoherent century reference(s) ({', '.join(incoherent_centuries[:3])}) "
                        f"inconsistent with real_year='{real_year or min_year}'."
                    ),
                )
            )

    # 3) Coherencia geográfica (países/ciudades mayores ajenos a real_location y Fact Sheet)
    if real_location:
        foreign_locations: list[str] = []
        for loc in _MAJOR_COUNTRIES_AND_REGIONS:
            loc_lower = loc.casefold()
            if re.search(rf"(?<!\w){re.escape(loc_lower)}(?!\w)", fs_corpus_lower):
                continue
            if re.search(rf"(?<!\w){re.escape(loc)}(?!\w)", section_text):
                if loc not in foreign_locations:
                    foreign_locations.append(loc)
        if foreign_locations:
            issues.append(
                SectionDriftIssue(
                    kind="incoherent_location",
                    quote=", ".join(foreign_locations[:3]),
                    fix_instruction=(
                        f"Remove unrelated location(s) ({', '.join(foreign_locations[:3])}) absent from "
                        f"real_location='{real_location}' and the Episode Fact Sheet. Do not drift into other countries or unrelated cases."
                    ),
                )
            )

    # 4) Tangentes prohibidas explícitas en forbidden_tangents (términos propios entre comillas o nombres propios)
    forbidden_list: list[str] = []
    if fact_sheet is not None:
        forbidden_list.extend(getattr(fact_sheet, "forbidden_tangents", ()) or ())
    if historical_card is not None:
        forbidden_list.extend(getattr(historical_card, "forbidden_tangents", ()) or ())
    for tangent in forbidden_list:
        for proper in re.findall(r"\b[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,})+\b", tangent):
            if proper.casefold() in fs_corpus_lower:
                continue
            if re.search(rf"(?<!\w){re.escape(proper)}(?!\w)", section_text, re.IGNORECASE):
                issues.append(
                    SectionDriftIssue(
                        kind="forbidden_tangent",
                        quote=proper,
                        fix_instruction=(
                            f"Remove forbidden tangent '{proper}' (explicitly banned in forbidden_tangents). "
                            f"Stay 100% focused on {canonical_subject}."
                        ),
                    )
                )
                break

    # 5) Prohibición de aperturas repetitivas "In [YEAR],"
    prev_in_year = paragraph_starts_with_in_year(prev_block_text) if prev_block_text else False
    rep_in_year = detect_repetitive_in_year_openings(section_text, prev_opened_with_in_year=prev_in_year)
    if rep_in_year:
        issues.append(
            SectionDriftIssue(
                kind="repetitive_in_year_opening",
                quote=" / ".join(rep_in_year[:3]),
                fix_instruction=(
                    f"Do not start paragraphs repetitively with 'In [YEAR],' ({', '.join(rep_in_year[:3])}). "
                    "Vary paragraph openings with concrete physical evidence, action, or direct causal transitions."
                ),
            )
        )

    # 6) Gancho fuerte en los primeros 15 segundos situado directamente en el caso real
    if is_hook and anchors:
        first_15s = " ".join(section_text.split()[:45])
        if first_15s and not _text_mentions_any_anchor(first_15s, anchors):
            issues.append(
                SectionDriftIssue(
                    kind="weak_hook_anchor",
                    quote=first_15s[:140],
                    fix_instruction=(
                        f"Anchor the opening 15 seconds (~35 words) directly in the real case ({canonical_subject}, "
                        f"{real_location or ''}) with a concrete anomaly or scene from the Episode Fact Sheet."
                    ),
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Validador determinista por escena contra `StoryBible` (Single Source of Truth)
# ---------------------------------------------------------------------------


class SceneStoryBibleError(RuntimeError):
    """Se lanza cuando una escena individual sigue fallando el QA contra `StoryBible` tras los reintentos."""


@dataclass(frozen=True, slots=True)
class SceneStoryBibleIssue:
    """Violación determinista detectada en una escena individual de `02_script.json`."""

    scene_id: int
    kind: Literal[
        "missing_canonical_entity",
        "foreign_location",
        "out_of_timeframe_year",
        "timeline_date_contradiction",
        "time_window_violation",
        "anachronistic_modern_reference",
        "chronological_arithmetic_error",
    ]
    quote: str
    reason: str
    canonical_date: str | None = None
    canonical_year: int | None = None
    canonical_month: int | None = None
    canonical_day: int | None = None


_STORY_BIBLE_EXTRA_LOCATIONS: tuple[str, ...] = (
    "Sorbonne", "Catacombs", "Vienna", "Prague", "Munich", "Hamburg", "Frankfurt",
    "Cologne", "Venice", "Florence", "Naples", "Milan", "Marseille", "Lyon",
    "Barcelona", "Seville", "Lisbon", "Dublin", "Edinburgh", "Brussels",
    "Amsterdam", "Geneva", "Zurich", "Alexandria", "Istanbul", "Constantinople",
    "San Francisco", "Los Angeles", "Washington", "Philadelphia", "Montreal",
    "Toronto", "Sydney", "Melbourne", "Rio de Janeiro", "Buenos Aires",
    "Bavaria", "Prussia", "Saxony", "Normandy", "Brittany", "Transylvania",
)

_STORY_BIBLE_GEO_LOCATIONS: tuple[str, ...] = tuple(
    dict.fromkeys((*_MAJOR_COUNTRIES_AND_REGIONS, *_STORY_BIBLE_EXTRA_LOCATIONS))
)

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1, "jan": 1, "enero": 1,
    "february": 2, "feb": 2, "febrero": 2,
    "march": 3, "mar": 3, "marzo": 3,
    "april": 4, "apr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "june": 6, "jun": 6, "junio": 6,
    "july": 7, "jul": 7, "julio": 7,
    "august": 8, "aug": 8, "agosto": 8,
    "september": 9, "sep": 9, "sept": 9, "septiembre": 9, "setiembre": 9,
    "october": 10, "oct": 10, "octubre": 10,
    "november": 11, "nov": 11, "noviembre": 11,
    "december": 12, "dec": 12, "diciembre": 12,
}

_MONTH_NUM_TO_NAME_EN: dict[int, str] = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

_MONTH_NUM_TO_NAME_ES: dict[int, str] = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril",
    5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
    9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre",
}

_EN_MONTH_PATTERN = (
    r"January|February|March|April|May|June|July|August|September|October|November|December"
)
_ES_MONTH_PATTERN = (
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre"
)

_ISO_FULL_DATE_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\b")
_ISO_YM_DATE_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])-(0[1-9]|1[0-2])\b")
_EN_MDY_DATE_RE = re.compile(
    rf"\b({_EN_MONTH_PATTERN})\s+([0-3]?[0-9])(?:st|nd|rd|th)?(?:\s*,?\s*(1[0-9]{{3}}|20[0-2][0-9]))?\b",
    re.IGNORECASE,
)
_EN_DMY_DATE_RE = re.compile(
    rf"\b([0-3]?[0-9])(?:st|nd|rd|th)?\s+(?:of\s+)?({_EN_MONTH_PATTERN})(?:\s*,?\s*(1[0-9]{{3}}|20[0-2][0-9]))?\b",
    re.IGNORECASE,
)
_ES_DMY_DATE_RE = re.compile(
    rf"\b([0-3]?[0-9])\s+de\s+({_ES_MONTH_PATTERN})(?:\s+(?:de|del)\s+(1[0-9]{{3}}|20[0-2][0-9]))?\b",
    re.IGNORECASE,
)


def _parse_single_date(raw: str) -> tuple[int | None, int | None, int | None]:
    """Parsea una fecha ISO o textual (EN/ES) a `(year, month, day)`."""
    cleaned = raw.strip()
    if not cleaned:
        return None, None, None

    m = _ISO_FULL_DATE_RE.search(cleaned)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))

    m = _EN_MDY_DATE_RE.search(cleaned)
    if m:
        month = _MONTH_NAME_TO_NUM.get(m.group(1).lower())
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else None
        if month and 1 <= day <= 31:
            return year, month, day

    m = _EN_DMY_DATE_RE.search(cleaned)
    if m:
        day = int(m.group(1))
        month = _MONTH_NAME_TO_NUM.get(m.group(2).lower())
        year = int(m.group(3)) if m.group(3) else None
        if month and 1 <= day <= 31:
            return year, month, day

    m = _ES_DMY_DATE_RE.search(cleaned)
    if m:
        day = int(m.group(1))
        month = _MONTH_NAME_TO_NUM.get(m.group(2).lower())
        year = int(m.group(3)) if m.group(3) else None
        if month and 1 <= day <= 31:
            return year, month, day

    m = _ISO_YM_DATE_RE.search(cleaned)
    if m:
        return int(m.group(1)), int(m.group(2)), None

    m_my = re.search(
        rf"\b({_EN_MONTH_PATTERN}|{_ES_MONTH_PATTERN})\s+(?:of\s+|de\s+)?(1[0-9]{{3}}|20[0-2][0-9])\b",
        cleaned,
        re.IGNORECASE,
    )
    if m_my:
        month = _MONTH_NAME_TO_NUM.get(m_my.group(1).lower())
        return int(m_my.group(2)), month, None

    m_y = _FOUR_DIGIT_YEAR_RE.search(cleaned)
    if m_y:
        return int(m_y.group(1)), None, None

    return None, None, None


def _extract_explicit_month_day_mentions(
    text: str,
) -> list[tuple[str, int | None, int, int, str]]:
    """Extrae menciones de fechas explícitas (mes + día, con año opcional) junto a su oración."""
    results: list[tuple[str, int | None, int, int, str]] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    for sentence in sentences:
        seen_spans: list[tuple[int, int]] = []

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in seen_spans)

        for match in _ISO_FULL_DATE_RE.finditer(sentence):
            if _overlaps(match.start(), match.end()):
                continue
            seen_spans.append((match.start(), match.end()))
            results.append(
                (match.group(0), int(match.group(1)), int(match.group(2)), int(match.group(3)), sentence)
            )

        for match in _EN_MDY_DATE_RE.finditer(sentence):
            if _overlaps(match.start(), match.end()):
                continue
            month = _MONTH_NAME_TO_NUM.get(match.group(1).lower())
            day = int(match.group(2))
            year = int(match.group(3)) if match.group(3) else None
            if month and 1 <= day <= 31:
                seen_spans.append((match.start(), match.end()))
                results.append((match.group(0), year, month, day, sentence))

        for match in _EN_DMY_DATE_RE.finditer(sentence):
            if _overlaps(match.start(), match.end()):
                continue
            day = int(match.group(1))
            month = _MONTH_NAME_TO_NUM.get(match.group(2).lower())
            year = int(match.group(3)) if match.group(3) else None
            if month and 1 <= day <= 31:
                seen_spans.append((match.start(), match.end()))
                results.append((match.group(0), year, month, day, sentence))

        for match in _ES_DMY_DATE_RE.finditer(sentence):
            if _overlaps(match.start(), match.end()):
                continue
            day = int(match.group(1))
            month = _MONTH_NAME_TO_NUM.get(match.group(2).lower())
            year = int(match.group(3)) if match.group(3) else None
            if month and 1 <= day <= 31:
                seen_spans.append((match.start(), match.end()))
                results.append((match.group(0), year, month, day, sentence))

    return results


def _collect_story_bible_corpus(story_bible: Any) -> str:
    parts: list[str] = [
        str(getattr(story_bible, "canonical_subject", "") or ""),
        str(getattr(story_bible, "canonical_location", "") or ""),
        str(getattr(story_bible, "canonical_timeframe", "") or ""),
    ]
    for ent in getattr(story_bible, "canonical_entities", ()) or ():
        parts.append(str(ent))
    for item in getattr(story_bible, "verified_timeline", ()) or ():
        parts.append(f"{getattr(item, 'date', '')} {getattr(item, 'event', '')}")
    for group in getattr(story_bible, "verified_facts", ()) or ():
        parts.append(str(getattr(group, "event_or_expedition", "") or ""))
        parts.append(str(getattr(group, "date_range", "") or ""))
        for person in getattr(group, "people", ()) or ():
            parts.append(str(person))
        for place_or_ship in getattr(group, "places_and_ships", ()) or ():
            parts.append(str(place_or_ship))
        for fact in getattr(group, "confirmed_facts", ()) or ():
            parts.append(str(fact))
    for outline in getattr(story_bible, "scene_outline", ()) or ():
        parts.append(
            f"{getattr(outline, 'scene_title', '')} {getattr(outline, 'narrative_focus', '')} "
            f"{getattr(outline, 'time_window', '') or ''} "
            f"{' '.join(str(ev) for ev in (getattr(outline, 'events_covered', ()) or ()))} "
            f"{getattr(outline, 'primary_milestone_date', '') or ''} "
            f"{getattr(outline, 'primary_milestone', '') or ''}"
        )
    return " ".join(p for p in parts if p)


def _format_canonical_date_human(date_str: str, year: int | None, month: int | None, day: int | None) -> str:
    if year and month and day:
        month_name = _MONTH_NUM_TO_NAME_EN.get(month, str(month))
        return f"{date_str} ({month_name} {day}, {year})"
    return date_str


def _english_ordinal_suffix(day: int) -> str:
    if 11 <= (day % 100) <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def format_date_matching_style(
    offending_text: str,
    year: int | None,
    month: int | None,
    day: int | None,
) -> str | None:
    """Formatea una fecha canónica `(year, month, day)` preservando el estilo textual de `offending_text`.

    Ejemplos:
    - `'December 24, 1930'` + `(1930, 12, 25)` -> `'December 25, 1930'`
    - `'24 December 1930'` + `(1930, 12, 25)` -> `'25 December 1930'`
    - `'24 de diciembre de 1930'` + `(1930, 12, 25)` -> `'25 de diciembre de 1930'`
    - `'1930-12-24'` + `(1930, 12, 25)` -> `'1930-12-25'`
    """
    if month is None or day is None:
        return None
    cleaned = (offending_text or "").strip()
    en_month = _MONTH_NUM_TO_NAME_EN.get(month)
    es_month = _MONTH_NUM_TO_NAME_ES.get(month)
    if not en_month or not es_month:
        return None

    if cleaned and _ISO_FULL_DATE_RE.fullmatch(cleaned) and year is not None:
        return f"{year:04d}-{month:02d}-{day:02d}"

    has_ordinal = bool(re.search(r"\b\d{1,2}(?:st|nd|rd|th)\b", cleaned, re.IGNORECASE))
    day_en = f"{day}{_english_ordinal_suffix(day)}" if has_ordinal else str(day)

    m_en_mdy = _EN_MDY_DATE_RE.fullmatch(cleaned)
    if m_en_mdy:
        if m_en_mdy.group(3) and year is not None:
            sep = ", " if "," in cleaned else " "
            return f"{en_month} {day_en}{sep}{year}"
        return f"{en_month} {day_en}"

    m_en_dmy = _EN_DMY_DATE_RE.fullmatch(cleaned)
    if m_en_dmy:
        of_part = "of " if re.search(r"\bof\b", cleaned, re.IGNORECASE) else ""
        if m_en_dmy.group(3) and year is not None:
            sep = ", " if "," in cleaned else " "
            return f"{day_en} {of_part}{en_month}{sep}{year}"
        return f"{day_en} {of_part}{en_month}"

    m_es_dmy = _ES_DMY_DATE_RE.fullmatch(cleaned)
    if m_es_dmy:
        if m_es_dmy.group(3) and year is not None:
            prep = "del" if re.search(r"\bdel\b", cleaned, re.IGNORECASE) else "de"
            return f"{day} de {es_month} {prep} {year}"
        return f"{day} de {es_month}"

    if year is not None:
        return f"{en_month} {day}, {year}"
    return f"{en_month} {day}"


_ERA_BC_SUFFIX_RE_STR = r"(?:B\.?\s*C\.?\s*E\.?|B\.?\s*C\.?|a\.?\s*C\.?)"
_ERA_AD_SUFFIX_RE_STR = r"(?:C\.?\s*E\.?|A\.?\s*D\.?|d\.?\s*C\.?)"

_BC_YEAR_GROUP_RE = re.compile(
    r"(?<![\d/#:\-$£€A-Za-z])"
    r"(\d{1,4}(?:\s*(?:–|—|-|\bto\b|\band\b|\by\b|\bhasta\b|,|,\s*and\b|,\s*y\b)\s*(?:circa\s+|c\.\s+|ca\.\s+|around\s+)?\d{1,4})+)"
    r"\s*" + _ERA_BC_SUFFIX_RE_STR + r"(?![A-Za-z])",
    re.IGNORECASE,
)
_BC_YEAR_RANGE_RE = _BC_YEAR_GROUP_RE
_BC_YEAR_SINGLE_RE = re.compile(
    r"(?<![\d/#:\-$£€A-Za-z])(\d{1,4})\s*" + _ERA_BC_SUFFIX_RE_STR + r"(?![A-Za-z])",
    re.IGNORECASE,
)
_AD_YEAR_GROUP_RE = re.compile(
    r"(?<![\d/#:\-$£€A-Za-z])"
    r"(\d{1,4}(?:\s*(?:–|—|-|\bto\b|\band\b|\by\b|\bhasta\b)\s*(?:circa\s+|c\.\s+|ca\.\s+|around\s+)?\d{1,4})+)"
    r"\s*" + _ERA_AD_SUFFIX_RE_STR + r"(?![A-Za-z])",
    re.IGNORECASE,
)
_AD_YEAR_SINGLE_RE = re.compile(
    r"(?<![\d/#:\-$£€A-Za-z])(\d{1,4})\s*" + _ERA_AD_SUFFIX_RE_STR + r"(?![A-Za-z])",
    re.IGNORECASE,
)
_AD_YEAR_PREFIX_RE = re.compile(
    r"\b" + _ERA_AD_SUFFIX_RE_STR + r"\s*(\d{1,4})(?![\d/#:\-A-Za-z])",
    re.IGNORECASE,
)
_BC_SHORT_YEAR_CANDIDATE_RE = re.compile(
    r"(?<![\d/#:\-$£€A-Za-z])(\d{2,3})(?![\d/#:\-A-Za-z])"
)


def format_signed_year(year: int, *, language: str = "en") -> str:
    """Formatea un año con signo para mensajes humanos (`-1200` -> `'1200 BC'` en EN, `'1200 a. C.'` en ES)."""
    if year < 0:
        if is_spanish_language(language):
            return f"{abs(year)} a. C."
        return f"{abs(year)} BC"
    return str(year)


def format_signed_year_range(lo: int, hi: int, *, language: str = "en") -> str:
    """Formatea un rango `(lo, hi)` de años con signo de forma legible según idioma."""
    if lo == hi:
        return format_signed_year(lo, language=language)
    return f"{format_signed_year(lo, language=language)}–{format_signed_year(hi, language=language)}"


def infer_default_era(*texts: str | None) -> str | None:
    """Infiere `'BC'` si alguno de los textos contiene años explícitos `BC`/`BCE`/`a. C.`."""
    for raw in texts:
        if not raw:
            continue
        if _BC_YEAR_SINGLE_RE.search(raw) or _BC_YEAR_GROUP_RE.search(raw):
            return "BC"
    return None


def _infer_story_bible_default_era(story_bible: Any = None, blueprint: Any = None) -> str | None:
    """Infiere la era por defecto (`'BC'` o `None`) desde `StoryBible` y/o `ScriptBlueprint`."""
    texts: list[str] = []
    sb = story_bible or (getattr(blueprint, "story_bible", None) if blueprint is not None else None)
    if sb is not None:
        tf = getattr(sb, "canonical_timeframe", None)
        if tf:
            texts.append(str(tf))
        for item in getattr(sb, "scene_outline", ()) or ():
            for attr in ("time_window", "primary_milestone_date", "scene_title"):
                val = getattr(item, attr, None)
                if val:
                    texts.append(str(val))
        for entry in getattr(sb, "verified_timeline", ()) or ():
            val = getattr(entry, "date", None)
            if val:
                texts.append(str(val))
    if blueprint is not None:
        era = getattr(blueprint, "era_and_setting", None)
        if era:
            texts.append(str(era))
        fs = getattr(blueprint, "fact_sheet", None)
        if fs is not None:
            ry = getattr(fs, "real_year", None)
            if ry:
                texts.append(str(ry))
    return infer_default_era(*texts)


def parse_year_mentions(
    text: str,
    default_era: str | None = None,
    *,
    exclude_contextual_mentions: bool = False,
) -> list[int]:
    """Parser único y compartido de años con signo (`BC`/`BCE`/`a. C.` negativos, `AD`/`CE` positivos).

    - Propaga sufijos `BC`/`BCE`/`a. C.` en rangos y listas (`'between 1237 and 1209 BC'` -> `[-1237, -1209]`).
    - Si `default_era == 'BC'`, años antiguos sin sufijo (`< 1500`) en contexto temporal o ventanas cortas
      se interpretan como negativos (`'around 1200'` -> `-1200`), mientras que años modernos (`>= 1500`)
      sin sufijo `BC` permanecen positivos (`'1817'` -> `1817`).
    - Excluye códigos/fracciones/medidas (`1171/7`, `mark 1171`, `1200 meters`) y, si
      `exclude_contextual_mentions=True`, menciones biográficas/de publicación (`born in 1905`, `1941 edition`).
    - Preserva el orden exacto de aparición en el texto.
    """
    if not text or not text.strip():
        return []

    era_norm = default_era.strip().upper() if isinstance(default_era, str) and default_era.strip() else None
    is_bc_default = era_norm in {"BC", "BCE", "B.C.", "B.C.E.", "A.C.", "A. C."}
    is_short_label = len(text.split()) <= 6

    consumed_spans: list[tuple[int, int]] = []
    positioned_years: list[tuple[int, int]] = []

    def _in_consumed(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in consumed_spans)

    def _has_non_temporal_context(start: int, end: int) -> bool:
        prefix = text[max(0, start - 60) : start]
        suffix = text[end : min(len(text), end + 40)]
        return bool(
            _YEAR_NON_TEMPORAL_PREFIX_RE.search(prefix)
            or _YEAR_NON_TEMPORAL_SUFFIX_RE.search(suffix)
        )

    def _is_excluded_contextual(start: int, end: int) -> bool:
        if not exclude_contextual_mentions:
            return False
        prefix = text[max(0, start - 60) : start]
        suffix = text[end : min(len(text), end + 40)]
        return bool(
            _YEAR_BIOGRAPHICAL_PREFIX_RE.search(prefix)
            or _YEAR_PUBLICATION_PREFIX_RE.search(prefix)
            or _YEAR_PUBLICATION_SUFFIX_RE.search(suffix)
        )

    # 1) Grupos/rangos BC/BCE/a.C. con propagación del sufijo a TODOS los años del grupo
    for match in _BC_YEAR_GROUP_RE.finditer(text):
        m_start, m_end = match.span()
        if _in_consumed(m_start, m_end):
            continue
        if _YEAR_NON_TEMPORAL_PREFIX_RE.search(text[max(0, m_start - 60) : m_start]):
            continue
        if _is_excluded_contextual(m_start, m_end):
            consumed_spans.append((m_start, m_end))
            continue
        consumed_spans.append((m_start, m_end))
        group_str = match.group(1)
        group_offset = match.start(1)
        for num_m in re.finditer(r"\d{1,4}", group_str):
            val = int(num_m.group(0))
            if 1 <= val <= 5000:
                positioned_years.append((group_offset + num_m.start(), -val))

    # 2) Años individuales BC/BCE/a.C.
    for match in _BC_YEAR_SINGLE_RE.finditer(text):
        m_start, m_end = match.span()
        if _in_consumed(m_start, m_end):
            continue
        if _YEAR_NON_TEMPORAL_PREFIX_RE.search(text[max(0, m_start - 60) : m_start]):
            continue
        consumed_spans.append((m_start, m_end))
        if _is_excluded_contextual(m_start, m_end):
            continue
        val = int(match.group(1))
        if 1 <= val <= 5000:
            positioned_years.append((match.start(1), -val))

    # 3) Grupos/rangos y años individuales explícitos AD/CE/d.C.
    for match in _AD_YEAR_GROUP_RE.finditer(text):
        m_start, m_end = match.span()
        if _in_consumed(m_start, m_end):
            continue
        if _YEAR_NON_TEMPORAL_PREFIX_RE.search(text[max(0, m_start - 60) : m_start]):
            continue
        consumed_spans.append((m_start, m_end))
        if _is_excluded_contextual(m_start, m_end):
            continue
        group_str = match.group(1)
        group_offset = match.start(1)
        for num_m in re.finditer(r"\d{1,4}", group_str):
            val = int(num_m.group(0))
            if 1 <= val <= 2099:
                positioned_years.append((group_offset + num_m.start(), val))

    for match in _AD_YEAR_SINGLE_RE.finditer(text):
        m_start, m_end = match.span()
        if _in_consumed(m_start, m_end):
            continue
        if _YEAR_NON_TEMPORAL_PREFIX_RE.search(text[max(0, m_start - 60) : m_start]):
            continue
        consumed_spans.append((m_start, m_end))
        if _is_excluded_contextual(m_start, m_end):
            continue
        val = int(match.group(1))
        if 1 <= val <= 2099:
            positioned_years.append((match.start(1), val))

    for match in _AD_YEAR_PREFIX_RE.finditer(text):
        m_start, m_end = match.span()
        if _in_consumed(m_start, m_end):
            continue
        consumed_spans.append((m_start, m_end))
        if _is_excluded_contextual(m_start, m_end):
            continue
        val = int(match.group(1))
        if 1 <= val <= 2099:
            positioned_years.append((match.start(1), val))

    # 4) Años de 4 dígitos sin sufijo explícito (1000..2099)
    for match in _CHRONO_YEAR_CANDIDATE_RE.finditer(text):
        grp_idx = 1 if match.group(1) is not None else 2
        start, end = match.start(grp_idx), match.end(grp_idx)
        if _in_consumed(start, end):
            continue
        if _has_non_temporal_context(start, end):
            continue
        if _is_excluded_contextual(start, end):
            continue

        year = int(match.group(grp_idx))
        prefix = text[max(0, start - 60) : start]
        suffix = text[end : min(len(text), end + 40)]

        if year < 1500:
            has_temporal_ctx = bool(
                _YEAR_EXPLICIT_TEMPORAL_PREFIX_RE.search(prefix)
                or _YEAR_EXPLICIT_TEMPORAL_SUFFIX_RE.search(suffix)
                or (is_bc_default and is_short_label)
            )
            if not has_temporal_ctx:
                continue
            signed = -year if is_bc_default else year
            consumed_spans.append((start, end))
            positioned_years.append((start, signed))
        else:
            consumed_spans.append((start, end))
            positioned_years.append((start, year))

    # 5) Si default_era == "BC", años cortos (50..999) con contexto temporal explícito o en ventana corta
    if is_bc_default:
        for match in _BC_SHORT_YEAR_CANDIDATE_RE.finditer(text):
            start, end = match.start(1), match.end(1)
            if _in_consumed(start, end):
                continue
            if _has_non_temporal_context(start, end):
                continue
            if _is_excluded_contextual(start, end):
                continue
            val = int(match.group(1))
            if val < 50:
                continue
            prefix = text[max(0, start - 60) : start]
            suffix = text[end : min(len(text), end + 40)]
            if (
                _YEAR_EXPLICIT_TEMPORAL_PREFIX_RE.search(prefix)
                or _YEAR_EXPLICIT_TEMPORAL_SUFFIX_RE.search(suffix)
                or is_short_label
            ):
                consumed_spans.append((start, end))
                positioned_years.append((start, -val))

    positioned_years.sort(key=lambda item: item[0])
    return [yr for _, yr in positioned_years]


def parse_time_window(
    window_str: str | None,
    default_era: str | None = None,
) -> tuple[int, int] | None:
    """Parsea una ventana temporal (`time_window`, `date_label`, `primary_year`) a `(min_year, max_year)` con signo."""
    if not window_str or not str(window_str).strip():
        return None
    raw = str(window_str).strip()
    eff_era = infer_default_era(raw) or default_era
    years = parse_year_mentions(raw, default_era=eff_era, exclude_contextual_mentions=False)
    if not years:
        return None
    return (min(years), max(years))


def extract_signed_years(text: str, *, default_era: str | None = None) -> list[int]:
    """Extrae años con signo (`BC`/`BCE`/`a. C.` negativos, `AD`/`CE` positivos) usando `parse_year_mentions`."""
    if not text:
        return []
    eff_era = infer_default_era(text) or default_era
    return parse_year_mentions(text, default_era=eff_era, exclude_contextual_mentions=False)


def _collect_fact_pack_corpus(fact_pack: Any) -> str:
    if fact_pack is None:
        return ""
    parts: list[str] = []
    for attr in ("topic", "source_title", "verified_summary"):
        val = getattr(fact_pack, attr, None)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    for entry in getattr(fact_pack, "verified_timeline", ()) or ():
        d = getattr(entry, "date", "")
        e = getattr(entry, "event", "")
        if d:
            parts.append(str(d))
        if e:
            parts.append(str(e))
    for fact in getattr(fact_pack, "key_facts", ()) or ():
        if isinstance(fact, str) and fact.strip():
            parts.append(fact.strip())
    return " ".join(parts)


_NEXT_YEAR_CONNECTOR_RE = re.compile(
    r"\b(?:the\s+(?:subsequent|following|next)\s+year|a\s+year\s+later|"
    r"(?:al|el)\s+año\s+siguiente|un\s+año\s+después)\b",
    re.IGNORECASE,
)


def detect_chronological_arithmetic_errors(
    text: str,
    *,
    default_era: str | None = None,
) -> list[tuple[str, int, int]]:
    """Detecta conectores '+1 año' ('the subsequent year', 'the following year', 'al año siguiente')
    cuando el año explícito inmediato NO cumple `año_nuevo == año_anterior + 1`."""
    if not text or not text.strip():
        return []
    eff_era = infer_default_era(text) or default_era
    hits: list[tuple[str, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    prev_years: list[int] = []

    for sent in sentences:
        sent_years = parse_year_mentions(sent, default_era=eff_era, exclude_contextual_mentions=True)
        for match in _NEXT_YEAR_CONNECTOR_RE.finditer(sent):
            connector = match.group(0).strip()
            before_years = parse_year_mentions(
                sent[: match.start()], default_era=eff_era, exclude_contextual_mentions=True
            )
            after_years = parse_year_mentions(
                sent[match.end() :], default_era=eff_era, exclude_contextual_mentions=True
            )
            anchor_prev = before_years[-1] if before_years else (prev_years[-1] if prev_years else None)
            if anchor_prev is not None and after_years:
                curr_yr = after_years[0]
                if curr_yr != anchor_prev + 1:
                    item = (connector, anchor_prev, curr_yr)
                    if item not in seen:
                        seen.add(item)
                        hits.append(item)
        if sent_years:
            prev_years = sent_years[-2:]

    return hits


def validate_scene_against_story_bible(
    scene_text: str,
    story_bible: Any,
    *,
    scene_id: int = 1,
    fact_pack: Any | None = None,
) -> list[SceneStoryBibleIssue]:
    """Valida deterministamente UNA escena individual de `02_script.json` contra `StoryBible`.

    Verifica:
    a) Debe mencionar al menos una entidad de `canonical_subject` / `canonical_entities`.
    b) No debe introducir ciudades/países ajenos a `canonical_location` (salvo que figuren en `story_bible`)
       ni años fuera de `canonical_timeframe` (salvo que figuren explícitamente en `story_bible` o `fact_pack`).
    c) Si menciona un hito de `verified_timeline` o una fecha día+mes, no debe contradecir la fecha canónica.
    """
    issues: list[SceneStoryBibleIssue] = []
    if not scene_text or not scene_text.strip() or story_bible is None:
        return issues

    canonical_subject = str(getattr(story_bible, "canonical_subject", "") or "").strip()
    canonical_location = str(getattr(story_bible, "canonical_location", "") or "").strip()
    canonical_timeframe = str(getattr(story_bible, "canonical_timeframe", "") or "").strip()
    canonical_entities = [
        str(e).strip() for e in (getattr(story_bible, "canonical_entities", ()) or ()) if str(e).strip()
    ]
    verified_timeline = list(getattr(story_bible, "verified_timeline", ()) or ())

    bible_corpus = _collect_story_bible_corpus(story_bible)
    fact_pack_corpus = _collect_fact_pack_corpus(fact_pack)
    combined_corpus = f"{bible_corpus} {fact_pack_corpus}".strip()
    bible_corpus_lower = combined_corpus.casefold()

    # a) Debe mencionar al menos una entidad de canonical_subject / canonical_entities
    anchors = [a for a in (canonical_subject, *canonical_entities) if a]
    if anchors and not _text_mentions_any_anchor(scene_text, anchors):
        issues.append(
            SceneStoryBibleIssue(
                scene_id=scene_id,
                kind="missing_canonical_entity",
                quote=scene_text.strip()[:140],
                reason=(
                    f"Scene {scene_id} does not mention canonical_subject ('{canonical_subject}') or any "
                    f"entity from canonical_entities ({', '.join(anchors[:6])}). Every scene must stay "
                    "unambiguously anchored to the episode case."
                ),
            )
        )

    # b.1) No debe introducir ciudades/países ajenos a canonical_location ni a story_bible
    if canonical_location:
        foreign_locs: list[str] = []
        for loc in _STORY_BIBLE_GEO_LOCATIONS:
            loc_lower = loc.casefold()
            if re.search(rf"(?<!\w){re.escape(loc_lower)}(?!\w)", bible_corpus_lower):
                continue
            if re.search(rf"(?<!\w){re.escape(loc)}(?!\w)", scene_text):
                if loc not in foreign_locs:
                    foreign_locs.append(loc)
        if foreign_locs:
            issues.append(
                SceneStoryBibleIssue(
                    scene_id=scene_id,
                    kind="foreign_location",
                    quote=", ".join(foreign_locs[:4]),
                    reason=(
                        f"Scene {scene_id} introduces location(s) outside canonical_location "
                        f"('{canonical_location}') and absent from story_bible: {', '.join(foreign_locs[:4])}."
                    ),
                )
            )

    # b.2) No debe introducir años fuera de canonical_timeframe (salvo los explícitos en story_bible o fact_pack)
    story_era = _infer_story_bible_default_era(story_bible) or infer_default_era(combined_corpus)
    timeframe_years = parse_year_mentions(canonical_timeframe, default_era=story_era)
    explicit_allowed_years = set(parse_year_mentions(combined_corpus, default_era=story_era))
    if timeframe_years or explicit_allowed_years:
        tf_min = min(timeframe_years) if timeframe_years else None
        tf_max = max(timeframe_years) if timeframe_years else None
        bad_years: list[str] = []
        for y_val in parse_year_mentions(scene_text, default_era=story_era):
            if y_val in explicit_allowed_years:
                continue
            if tf_min is not None and tf_max is not None and tf_min <= y_val <= tf_max:
                continue
            y_label = format_signed_year(y_val)
            if y_label not in bad_years:
                bad_years.append(y_label)
        if bad_years:
            issues.append(
                SceneStoryBibleIssue(
                    scene_id=scene_id,
                    kind="out_of_timeframe_year",
                    quote=", ".join(bad_years[:4]),
                    reason=(
                        f"Scene {scene_id} introduces year(s) outside canonical_timeframe "
                        f"('{canonical_timeframe}') and not present in story_bible/fact_pack: {', '.join(bad_years[:4])}."
                    ),
                )
            )

    # c) Verificar consistencia de fechas de hitos en verified_timeline
    parsed_timeline: list[tuple[int | None, int | None, int | None, str, str, set[str]]] = []
    exact_ymds: set[tuple[int, int, int]] = set()
    exact_mds: set[tuple[int, int]] = set()
    for entry in verified_timeline:
        raw_date = str(getattr(entry, "date", "") or "").strip()
        raw_event = str(getattr(entry, "event", "") or "").strip()
        yr, mo, dy = _parse_single_date(raw_date)
        ev_tokens = set(_content_tokens(raw_event))
        parsed_timeline.append((yr, mo, dy, raw_date, raw_event, ev_tokens))
        if mo is not None and dy is not None:
            exact_mds.add((mo, dy))
            if yr is not None:
                exact_ymds.add((yr, mo, dy))

    fact_pack_corpus_norm = re.sub(r"\s+", " ", fact_pack_corpus).casefold()
    fact_pack_ymds: set[tuple[int, int, int]] = set()
    fact_pack_mds: set[tuple[int, int]] = set()
    if fact_pack_corpus:
        for _fp_raw, fp_yr, fp_mo, fp_dy, _fp_sent in _extract_explicit_month_day_mentions(fact_pack_corpus):
            fact_pack_mds.add((fp_mo, fp_dy))
            if fp_yr is not None:
                fact_pack_ymds.add((fp_yr, fp_mo, fp_dy))

    if parsed_timeline:
        explicit_dates = _extract_explicit_month_day_mentions(scene_text)
        reported_date_quotes: set[str] = set()
        for raw_match, yr, mo, dy, sentence in explicit_dates:
            matches_exact = (
                ((yr, mo, dy) in exact_ymds) if yr is not None else ((mo, dy) in exact_mds)
            )
            if matches_exact:
                continue

            # Si la fecha aparece literalmente o parseada en el texto fuente de fact_pack, es válida y no bloquea
            raw_match_norm = re.sub(r"\s+", " ", raw_match).strip().casefold()
            in_fact_pack = bool(fact_pack_corpus_norm) and (
                (
                    bool(raw_match_norm)
                    and bool(re.search(rf"(?<!\w){re.escape(raw_match_norm)}(?!\w)", fact_pack_corpus_norm))
                )
                or (((yr, mo, dy) in fact_pack_ymds) if yr is not None else ((mo, dy) in fact_pack_mds))
            )
            if in_fact_pack:
                continue

            # Buscar el hito canónico contradicho (por solapamiento de evento, mismo día/año o mismo año)
            sent_tokens = set(_content_tokens(sentence))
            best_conflict: tuple[int, str, str, int | None, int | None, int | None] | None = None
            for t_yr, t_mo, t_dy, t_date, t_event, t_tokens in parsed_timeline:
                if t_mo is None or t_dy is None:
                    continue
                score = 0
                if yr is not None and t_yr == yr and t_dy == dy and t_mo != mo:
                    score += 5  # Mismo año y día pero distinto mes (ej. Feb 26 vs May 26, 1828)
                elif yr is not None and t_yr == yr and t_mo == mo and t_dy != dy:
                    score += 4  # Mismo año y mes pero distinto día
                elif t_dy == dy and t_mo != mo:
                    score += 3  # Mismo día pero distinto mes sin año explícito
                elif yr is not None and t_yr == yr:
                    score += 2  # Mismo año con fecha día+mes no verificada
                overlap_count = len(sent_tokens & t_tokens)
                if overlap_count >= 2:
                    score += 4 + overlap_count
                elif overlap_count == 1 and (t_yr == yr or t_dy == dy):
                    score += 2

                if score > 0 and (best_conflict is None or score > best_conflict[0]):
                    best_conflict = (score, t_date, t_event, t_yr, t_mo, t_dy)

            # Si hay hitos exactos en verified_timeline y la fecha no figura en ninguno, reportar contradicción
            if best_conflict is not None or exact_mds:
                q_key = raw_match.casefold()
                if q_key in reported_date_quotes:
                    continue
                reported_date_quotes.add(q_key)
                if best_conflict is not None:
                    _, c_date, c_event, c_yr, c_mo, c_dy = best_conflict
                    human_canon = _format_canonical_date_human(c_date, c_yr, c_mo, c_dy)
                    reason = (
                        f"Scene {scene_id} mentions date '{raw_match}', which contradicts verified_timeline "
                        f"canonical milestone {human_canon} ('{c_event}'). Use exclusively the exact "
                        "dates in story_bible.verified_timeline."
                    )
                else:
                    c_date = None
                    c_yr = None
                    c_mo = None
                    c_dy = None
                    allowed_dates_str = ", ".join(entry[3] for entry in parsed_timeline[:6])
                    reason = (
                        f"Scene {scene_id} mentions unverified date '{raw_match}' not present in "
                        f"story_bible.verified_timeline ({allowed_dates_str})."
                    )
                issues.append(
                    SceneStoryBibleIssue(
                        scene_id=scene_id,
                        kind="timeline_date_contradiction",
                        quote=raw_match,
                        reason=reason,
                        canonical_date=c_date,
                        canonical_year=c_yr,
                        canonical_month=c_mo,
                        canonical_day=c_dy,
                    )
                )

    # d) Ventana temporal cerrada (`time_window`) por escena: prohibido saltar hacia años futuros
    #    o inyectar años modernos/arqueológicos (salto BC->AD o distancia > 200 años) en escenas antiguas no finales.
    outline_items = list(getattr(story_bible, "scene_outline", ()) or ())
    curr_outline = next(
        (item for item in outline_items if int(getattr(item, "scene_index", 0) or 0) == scene_id),
        None,
    )
    max_outline_scene_id = max(
        (int(getattr(item, "scene_index", 0) or 0) for item in outline_items),
        default=0,
    )
    is_final_outline_scene = (
        curr_outline is not None and len(outline_items) >= 2 and max_outline_scene_id > 0 and scene_id >= max_outline_scene_id
    )
    is_epilogue_scene = is_final_outline_scene or bool(getattr(curr_outline, "is_epilogue", False))
    is_open_end_scene = is_epilogue_scene or bool(getattr(curr_outline, "open_end", False))
    is_scene1_overview = (scene_id == 1) and bool(getattr(curr_outline, "allow_overview", False))
    is_flashback_scene = bool(getattr(curr_outline, "is_flashback", False)) if curr_outline is not None else False
    scene_era = story_era
    raw_window = ""
    if curr_outline is not None:
        raw_window = str(getattr(curr_outline, "time_window", "") or "").strip()
        scene_era = infer_default_era(raw_window) or story_era

    if not is_flashback_scene:
        window_bounds = parse_time_window(raw_window, default_era=scene_era) if raw_window else None
        scene_years = parse_year_mentions(
            scene_text,
            default_era=scene_era,
            exclude_contextual_mentions=True,
        )
        leaked_future_years: list[str] = []
        modern_historiographic_years: list[str] = []

        if window_bounds is not None:
            win_min, win_max = window_bounds
            is_ancient_window = (win_max < 0) or (scene_era == "BC" and win_max < 1500)
            is_single_year_ancient = is_ancient_window and (win_min == win_max)
            has_approx_cue = bool(
                _APPROX_YEAR_QUALIFIER_RE.search(raw_window) or _APPROX_YEAR_QUALIFIER_RE.search(scene_text)
            )
            # Tolerancia calibrada para historia antigua: una ventana de un solo año (ej. '1200 BC')
            # o con lenguaje aproximado ('circa') tolera ±35 años (acepta 1180 BC en 1200 BC, rechaza 800 BC).
            if is_single_year_ancient:
                ancient_tolerance = 35
            elif is_ancient_window and has_approx_cue:
                ancient_tolerance = 25
            else:
                ancient_tolerance = 0
            effective_win_max = win_max + ancient_tolerance

            for y_val in scene_years:
                # Salto de era BC -> AD o referencia moderna/arqueológica (> 200 años desde ventana antigua)
                is_bc_to_ad_jump = (win_max < 0) and (y_val > 0)
                is_modern_in_ancient = (
                    win_max < 1500
                    and not is_epilogue_scene
                    and (is_bc_to_ad_jump or (y_val >= 1700 and (y_val - win_max) > 200))
                )
                if is_modern_in_ancient:
                    y_lbl = format_signed_year(y_val)
                    if y_lbl not in modern_historiographic_years:
                        modern_historiographic_years.append(y_lbl)
                elif y_val > effective_win_max and not is_open_end_scene and not is_scene1_overview:
                    y_lbl = format_signed_year(y_val)
                    if y_lbl not in leaked_future_years:
                        leaked_future_years.append(y_lbl)
        elif scene_era == "BC" and not is_epilogue_scene:
            # Incluso si la escena no tiene `time_window` explícito, en episodios BC no finales
            # cualquier año moderno/AD dispara `anachronistic_modern_reference`, salvo que el propio
            # ítem del outline asigne explícitamente ese año moderno (ej. `primary_milestone_date="1901"`).
            outline_assigned_modern_years: set[int] = set()
            if curr_outline is not None:
                assigned_probe = " ".join(
                    [
                        str(getattr(curr_outline, "primary_milestone_date", "") or ""),
                        str(getattr(curr_outline, "primary_milestone", "") or ""),
                        str(getattr(curr_outline, "narrative_focus", "") or ""),
                        *(str(e) for e in (getattr(curr_outline, "events_covered", ()) or ())),
                    ]
                )
                outline_assigned_modern_years = {
                    y for y in parse_year_mentions(assigned_probe, default_era=None) if y > 0
                }
            for y_val in scene_years:
                if y_val > 0 and y_val not in outline_assigned_modern_years:
                    y_lbl = format_signed_year(y_val)
                    if y_lbl not in modern_historiographic_years:
                        modern_historiographic_years.append(y_lbl)

        if modern_historiographic_years:
            win_desc = raw_window or (f"{scene_era} ancient scene" if scene_era else "ancient scene")
            issues.append(
                SceneStoryBibleIssue(
                    scene_id=scene_id,
                    kind="anachronistic_modern_reference",
                    quote=", ".join(modern_historiographic_years[:4]),
                    reason=(
                        f"Scene {scene_id} (ancient time_window '{win_desc}') introduces modern "
                        f"archaeological/historiographical year(s): {', '.join(modern_historiographic_years[:4])}. "
                        "Remove modern excavation/historiography references from intermediate ancient scenes "
                        "and reserve them strictly for the final legacy/archaeology scene."
                    ),
                )
            )
        if leaked_future_years:
            issues.append(
                SceneStoryBibleIssue(
                    scene_id=scene_id,
                    kind="time_window_violation",
                    quote=", ".join(leaked_future_years[:4]),
                    reason=(
                        f"Scene {scene_id} jumps forward beyond its closed time_window ('{raw_window}') "
                        f"to future year(s): {', '.join(leaked_future_years[:4])}. Keep this scene strictly "
                        "within its assigned time window and reserve later events for future scenes."
                    ),
                )
            )

    # e) Sanidad cronológica/aritmética ('the subsequent year' / 'the following year' solo si año_nuevo == año_anterior + 1)
    for connector, y_prev, y_curr in detect_chronological_arithmetic_errors(scene_text, default_era=scene_era):
        prev_lbl = format_signed_year(y_prev)
        curr_lbl = format_signed_year(y_curr)
        expected_lbl = format_signed_year(y_prev + 1)
        issues.append(
            SceneStoryBibleIssue(
                scene_id=scene_id,
                kind="chronological_arithmetic_error",
                quote=f"{connector} ({prev_lbl} -> {curr_lbl})",
                reason=(
                    f"Scene {scene_id} uses '{connector}' between {prev_lbl} and {curr_lbl}, "
                    f"which is not +1 year ({expected_lbl}). Use exact elapsed duration or explicit year."
                ),
            )
        )

    return issues


_CANONICAL_MILESTONE_PAREN_RE = re.compile(
    r"canonical milestone\s+[^(\n]+?\(([^)]+)\)",
    re.IGNORECASE,
)


def repair_timeline_date_contradictions_deterministically(
    scene_text: str,
    story_bible: Any,
    *,
    scene_id: int = 1,
    fact_pack: Any | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Reemplaza determinísticamente fechas contradictorias (`timeline_date_contradiction`) por su
    fecha canónica de `story_bible.verified_timeline` manteniendo el mismo formato textual.

    Devuelve `(texto_reparado, [(offending_text, canonical_replacement), ...])`.
    """
    if not scene_text or story_bible is None:
        return scene_text, []

    sb_issues = validate_scene_against_story_bible(
        scene_text,
        story_bible,
        scene_id=scene_id,
        fact_pack=fact_pack,
    )
    updated_text = scene_text
    replacements: list[tuple[str, str]] = []

    for issue in sb_issues:
        if issue.kind != "timeline_date_contradiction" or not issue.quote:
            continue
        c_yr, c_mo, c_dy = issue.canonical_year, issue.canonical_month, issue.canonical_day
        if c_mo is None or c_dy is None:
            if issue.canonical_date:
                c_yr, c_mo, c_dy = _parse_single_date(issue.canonical_date)
        if c_mo is None or c_dy is None:
            m_paren = _CANONICAL_MILESTONE_PAREN_RE.search(issue.reason or "")
            if m_paren:
                c_yr, c_mo, c_dy = _parse_single_date(m_paren.group(1))
        if c_mo is None or c_dy is None:
            continue

        replacement = format_date_matching_style(issue.quote, c_yr, c_mo, c_dy)
        if not replacement or replacement.casefold() == issue.quote.casefold():
            continue

        pattern = re.compile(rf"(?<!\w){re.escape(issue.quote)}(?!\w)", re.IGNORECASE)
        new_text, count = pattern.subn(replacement, updated_text)
        if count > 0 and new_text != updated_text:
            updated_text = new_text
            replacements.append((issue.quote, replacement))

    return updated_text, replacements


def validate_script_scenes_against_story_bible(
    script: Any,
    story_bible: Any,
    *,
    fact_pack: Any | None = None,
) -> dict[int, list[SceneStoryBibleIssue]]:
    """Audita CADA escena de `02_script.json` contra `StoryBible` (y `FactPack` si existe). Devuelve `{scene_id: [issues]}`."""
    if script is None or story_bible is None:
        return {}
    failures: dict[int, list[SceneStoryBibleIssue]] = {}
    for scene in getattr(script, "scenes", ()) or ():
        scene_id = int(getattr(scene, "scene_id", 1))
        text = str(getattr(scene, "narration_text", "") or "")
        scene_issues = validate_scene_against_story_bible(
            text,
            story_bible,
            scene_id=scene_id,
            fact_pack=fact_pack,
        )
        if scene_issues:
            failures[scene_id] = scene_issues
    return failures


_PREMATURE_WRAPUP_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bremains?\s+a\s+mystery\b",
        r"\bremains?\s+a\s+riddle\b",
        r"\briddle\s+wrapped\s+in\s+a\s+mystery\b",
        r"\bvanished\s+without\s+a\s+trace\b",
        r"\blasting\s+enigma\b",
        r"\bin\s+the\s+annals\s+of\s+history\b",
        r"\benduring\s+mystery\b",
        r"\bunsolved\s+to\s+this\s+day\b",
        r"\bforever\s+lost\s+to\s+history\b",
        r"\bto\s+this\s+day,?\s+no\s+one\s+knows\b",
        r"\bfor\s+generations\s+to\s+come\b",
        r"\btestament\s+to\s+the\s+ingenuity\b",
        r"\bcaptivate(?:s|d|ing)?\s+the\s+imagination\b",
        r"\bpushed\s+to\s+new\s+heights\b",
        r"\bcontinue(?:s|d)?\s+to\s+(?:fascinate|captivate|inspire|intrigue)\b",
        r"\benigma\s+puzzled\s+historians\b",
        r"\bpuzzled\s+historians(?:\s+for\s+centuries)?\b",
        r"\bleaving\s+no\s+definitive\s+answer\b",
        r"\bits\s+end\s+still\s+unknown\b",
        r"\bsigue\s+siendo\s+un\s+(?:misterio|enigma)\b",
        r"\bsigue\s+intrigando\s+a\s+(?:los\s+)?historiadores\b",
        r"\bdesapareci[oó]\s+sin\s+dejar\s+rastro\b",
    )
)

_SCENE1_OUTRO_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bremains?\s+a\s+riddle\b",
        r"\bremains?\s+a\s+mystery\b",
        r"\briddle\s+wrapped\s+in\s+a\s+mystery\b",
        r"\bcontinue(?:s|d)?\s+to\s+(?:intrigue|fascinate|captivate)\b",
        r"\benigma\s+puzzled\s+historians\b",
        r"\bpuzzled\s+historians(?:\s+for\s+centuries)?\b",
        r"\bleaving\s+no\s+definitive\s+answer\b",
        r"\bits\s+end\s+still\s+unknown\b",
        r"\bremains?\s+(?:one\s+of\s+the\s+most\s+)?(?:enduring|greatest|unsolved)\s+(?:myster(?:y|ies)|enigmas?)\b",
        r"\bunsolved\s+to\s+this\s+day\b",
        r"\bforever\s+lost\s+to\s+history\b",
        r"\bin\s+the\s+annals\s+of\s+history\b",
        r"\bvanished\s+without\s+a\s+trace\b",
        r"\bin\s+conclusion\b",
        r"\bto\s+this\s+day,?\s+(?:no\s+one\s+knows|it\s+remains)\b",
        r"\bfor\s+generations\s+to\s+come\b",
        r"\bstood\s+as\s+a\s+testament\b",
        r"\bsigue\s+siendo\s+un\s+(?:misterio|enigma)\b",
        r"\bsigue\s+intrigando\s+a\s+(?:los\s+)?historiadores\b",
        r"\ben\s+conclusi[oó]n\b",
        r"\bdesapareci[oó]\s+sin\s+dejar\s+rastro\b",
        r"\bhasta\s+el\s+d[ií]a\s+de\s+hoy\s+(?:sigue|nadie\s+sabe)\b",
        r"\bpara\s+siempre\s+perdid[oa]\s+en\s+la\s+historia\b",
    )
)

SCENE_RESTART_OVERLAP_THRESHOLD = 0.25


@dataclass(frozen=True, slots=True)
class SceneContinuityIssue:
    """Violación de continuidad narrativa, reinicio de escena o patrón de cierre/outro en Escena 1."""

    scene_index: int
    compared_scene_index: int | None
    kind: Literal[
        "scene1_outro_pattern",
        "scene_restart_duplication",
        "cross_scene_duplication",
        "confession_beat_restart",
        "confession_weekday_contradiction",
    ]
    overlap_ratio: float
    trigram_ratio: float
    fourgram_ratio: float
    fact_overlap_ratio: float
    repeated_facts: tuple[str, ...]
    reason: str


def detect_scene1_outro_patterns(scene1_text: str) -> list[str]:
    """Detecta patrones de cierre/conclusión o revelación del desenlace final prohibidos en la Escena 1."""
    if not scene1_text or not scene1_text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _SCENE1_OUTRO_PATTERNS:
        for match in pat.finditer(scene1_text):
            val = match.group(0).strip()
            key = val.casefold()
            if val and key not in seen:
                seen.add(key)
                hits.append(val)
    for spoiler in detect_early_resolution_spoiler(scene1_text, opening_words=max(120, len(scene1_text.split()))):
        val = spoiler.strip()
        key = val.casefold()
        if val and key not in seen:
            seen.add(key)
            hits.append(val)
    return hits


_KEY_FACT_NUMBER_NOUN_RE = re.compile(
    r"\b(\d{1,4}(?:,\d{3})*)\s+([a-zà-ÿ]{3,20})\b",
    re.IGNORECASE,
)
_KEY_FACT_ALLCAPS_CLUE_RE = re.compile(r"\b([A-Z]{4,20})\b")
_KEY_FACT_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")


def extract_key_fact_phrases(
    text: str,
    *,
    excluded_entities: Sequence[str] = (),
) -> list[str]:
    """Extrae firmas de datos/hechos clave (años, cantidades+sustantivo, pistas en mayúsculas y frases concretas) para medir solapamiento."""
    if not text or not text.strip():
        return []
    text = strip_dialogue_voice_tags(text)
    facts: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        cleaned = " ".join(item.strip().split()).casefold()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            facts.append(cleaned)

    # 1) Años explícitos
    for yr in _KEY_FACT_YEAR_RE.findall(text):
        _add(yr)

    # 2) Cantidades concretas + sustantivo (ej. "115 settlers", "129 men")
    for num, noun in _KEY_FACT_NUMBER_NOUN_RE.findall(text):
        noun_low = noun.casefold()
        if noun_low not in _GUARD_STOPWORDS and not _KEY_FACT_YEAR_RE.fullmatch(num):
            _add(f"{num} {noun_low}")

    # 3) Pistas o palabras talladas en mayúsculas (ej. "CROATOAN")
    for clue in _KEY_FACT_ALLCAPS_CLUE_RE.findall(text):
        if clue.casefold() not in {"HTTP", "HTTPS", "HTML", "JSON"}:
            _add(clue)

    # 4) Cláusulas/frases concretas de 3-gramas de contenido (sin entidades canónicas del título)
    for gram in sorted(_scene_content_ngrams(text, ngram_size=3, excluded_entities=excluded_entities)):
        _add(" ".join(gram))

    return facts


def _compute_ngram_and_fact_overlap(
    ref_text: str,
    curr_text: str,
    *,
    excluded_entities: Sequence[str] = (),
) -> tuple[float, float, float, list[str]]:
    """Devuelve `(trigram_ratio, fourgram_ratio, fact_overlap_ratio, repeated_facts)` entre `ref_text` y `curr_text`."""
    ref_3 = _scene_content_ngrams(ref_text, ngram_size=3, excluded_entities=excluded_entities)
    curr_3 = _scene_content_ngrams(curr_text, ngram_size=3, excluded_entities=excluded_entities)
    shared_3 = sorted(" ".join(g) for g in (ref_3 & curr_3))
    tri_ratio = (
        len(shared_3) / min(len(ref_3), len(curr_3))
        if (len(ref_3) >= 4 and len(curr_3) >= 4 and len(shared_3) >= 3)
        else 0.0
    )

    ref_4 = _scene_content_ngrams(ref_text, ngram_size=4, excluded_entities=excluded_entities)
    curr_4 = _scene_content_ngrams(curr_text, ngram_size=4, excluded_entities=excluded_entities)
    shared_4 = sorted(" ".join(g) for g in (ref_4 & curr_4))
    four_ratio = (
        len(shared_4) / min(len(ref_4), len(curr_4))
        if (len(ref_4) >= 4 and len(curr_4) >= 4 and len(shared_4) >= 2)
        else 0.0
    )

    # También medir solapamiento de hechos/datos clave sin enmascarar años ni cantidades
    ref_years = set(_KEY_FACT_YEAR_RE.findall(ref_text))
    curr_years = set(_KEY_FACT_YEAR_RE.findall(curr_text))
    ref_qty = {f"{n} {w.casefold()}" for n, w in _KEY_FACT_NUMBER_NOUN_RE.findall(ref_text) if w.casefold() not in _GUARD_STOPWORDS and not _KEY_FACT_YEAR_RE.fullmatch(n)}
    curr_qty = {f"{n} {w.casefold()}" for n, w in _KEY_FACT_NUMBER_NOUN_RE.findall(curr_text) if w.casefold() not in _GUARD_STOPWORDS and not _KEY_FACT_YEAR_RE.fullmatch(n)}
    ref_clues = {c.casefold() for c in _KEY_FACT_ALLCAPS_CLUE_RE.findall(ref_text)}
    curr_clues = {c.casefold() for c in _KEY_FACT_ALLCAPS_CLUE_RE.findall(curr_text)}

    # Unigramas/bigramas factuales de contenido (frases clave por oración)
    ref_sents = _split_scene_sentences_for_dup(ref_text)
    curr_sents = _split_scene_sentences_for_dup(curr_text)
    matched_sentences: list[str] = []
    if ref_sents and curr_sents:
        ref_sent_toks = [
            [t for t in _content_tokens(_mask_canonical_entities(s, excluded_entities)) if len(t) >= 3]
            for s in ref_sents
        ]
        for cs in curr_sents:
            ctoks = [t for t in _content_tokens(_mask_canonical_entities(cs, excluded_entities)) if len(t) >= 3]
            if len(ctoks) < 4:
                continue
            cset = set(ctoks)
            best_overlap = 0.0
            for rtoks in ref_sent_toks:
                if len(rtoks) < 4:
                    continue
                rset = set(rtoks)
                ov = len(cset & rset) / min(len(cset), len(rset))
                if ov > best_overlap:
                    best_overlap = ov
            if best_overlap >= 0.45:
                matched_sentences.append(cs.strip()[:140])

    sent_fact_ratio = (
        len(matched_sentences) / len(curr_sents)
        if len(curr_sents) >= 3 and len(matched_sentences) >= 2
        else 0.0
    )

    ref_datum_set = ref_years | ref_qty | ref_clues
    curr_datum_set = curr_years | curr_qty | curr_clues
    shared_data = sorted(ref_datum_set & curr_datum_set)
    # Solo contar datum overlap si también hay al menos 2 frases/n-gramas compartidos o >= 3 datos clave idénticos
    datum_ratio = (
        len(shared_data) / min(len(ref_datum_set), len(curr_datum_set))
        if (len(ref_datum_set) >= 2 and len(curr_datum_set) >= 2 and len(shared_data) >= 2 and (len(shared_3) >= 2 or len(matched_sentences) >= 1 or len(shared_data) >= 3))
        else 0.0
    )
    # Combinar datum overlap ponderado con frases/n-gramas para evitar falsos positivos por solo compartir 2 años sin repetir frases
    combined_fact_ratio = max(
        sent_fact_ratio,
        (datum_ratio * 0.6 + max(tri_ratio, sent_fact_ratio) * 0.4) if datum_ratio > 0 else 0.0,
    )

    repeated_facts: list[str] = []
    seen_rf: set[str] = set()
    for item in (*shared_4[:4], *shared_3[:5], *shared_data[:5], *matched_sentences[:3]):
        key = item.casefold()
        if item and key not in seen_rf:
            seen_rf.add(key)
            repeated_facts.append(item)

    return round(tri_ratio, 4), round(four_ratio, 4), round(combined_fact_ratio, 4), repeated_facts


_CONFESSION_WEEKDAYS: tuple[str, ...] = (
    "lunes",
    "martes",
    "miercoles",
    "jueves",
    "viernes",
    "sabado",
    "domingo",
)
_CONFESSION_WEEKDAY_RE = re.compile(
    r"\b(?:el\s+|del\s+)?(" + "|".join(_CONFESSION_WEEKDAYS) + r")(?:\s+(pasado|anterior|siguiente|despues|proximo))?\b"
)
_CONFESSION_TRIGGER_EVENTS: tuple[str, ...] = (
    "cena",
    "almuerzo",
    "reunion",
    "fiesta",
    "boda",
    "cumpleanos",
    "discusion",
    "pelea",
)
_CONFESSION_DISASTER_MARKERS: frozenset[str] = frozenset(
    {
        "caos",
        "desastre",
        "arruino",
        "arruinar",
        "arruinarla",
        "humillarme",
        "humillar",
        "humillacion",
        "pesadilla",
        "escandalo",
        "verguenza",
        "organizado",
        "invitado",
        "comentarios",
        "sarcasticos",
        "critico",
    }
)
_CONFESSION_ACTION_DOMAIN_NOUNS: frozenset[str] = frozenset(
    {
        "correo",
        "email",
        "mail",
        "bandeja",
        "contrato",
        "pdf",
        "alquiler",
        "arriendo",
        "recibo",
        "factura",
        "comprobante",
        "documento",
        "transferencia",
        "cuenta",
        "banco",
        "whatsapp",
        "chat",
        "captura",
        "pantallazo",
    }
)
_CONFESSION_OPENING_ACCESS_RE = re.compile(
    r"\b(?:abri|abro|revise|reviso|mire|miro|encontre|llego|envio|recibi|ahi\s+estaba|puse\s+a\s+revisar)\b"
)


def _strip_accents_lower_guard(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def _confession_opening_window(text: str, *, max_sentences: int = 2) -> str:
    sents = _split_scene_sentences_for_dup(text)
    if not sents:
        return (text or "").strip()[:320]
    return " ".join(sents[:max_sentences]).strip()[:360]


def detect_confession_beat_restart_and_weekday_contradictions(
    scene_texts: Sequence[str],
) -> list[SceneContinuityIssue]:
    """Detecta reinicios de beats entre escenas consecutivas y contradicciones de día de la semana en `confesiones_venganza`."""
    if len(scene_texts) < 2:
        return []

    issues: list[SceneContinuityIssue] = []
    # 1) Reinicio de beat en la apertura de escenas consecutivas (i-1 vs i)
    for idx in range(1, len(scene_texts)):
        prev_open_raw = _confession_opening_window(scene_texts[idx - 1], max_sentences=2)
        curr_open_raw = _confession_opening_window(scene_texts[idx], max_sentences=2)
        prev_open = _strip_accents_lower_guard(prev_open_raw)
        curr_open = _strip_accents_lower_guard(curr_open_raw)
        prev_tokens = set(re.findall(r"[a-z]{3,}", prev_open))
        curr_tokens = set(re.findall(r"[a-z]{3,}", curr_open))

        # 1a) Evento social disparador repetido como caos/desastre nuevo (ej. Esc. 1 "cena... caos" -> Esc. 2 "cena... desastre")
        shared_events = [ev for ev in _CONFESSION_TRIGGER_EVENTS if ev in prev_tokens and ev in curr_tokens]
        prev_disaster = prev_tokens & _CONFESSION_DISASTER_MARKERS
        curr_disaster = curr_tokens & _CONFESSION_DISASTER_MARKERS
        if shared_events and prev_disaster and curr_disaster:
            ev_name = shared_events[0]
            issues.append(
                SceneContinuityIssue(
                    scene_index=idx + 1,
                    compared_scene_index=idx,
                    kind="confession_beat_restart",
                    overlap_ratio=0.85,
                    trigram_ratio=0.0,
                    fourgram_ratio=0.0,
                    fact_overlap_ratio=0.85,
                    repeated_facts=(
                        curr_open_raw[:120],
                        prev_open_raw[:120],
                        ev_name,
                    ),
                    reason=(
                        f"Escena {idx + 1} reinicia el mismo evento '{ev_name}' ya narrado al inicio de la "
                        f"Escena {idx} ({', '.join(sorted(curr_disaster)[:3])}). Debe continuar directamente "
                        "después de la escena anterior sin volver a contar el evento inicial."
                    ),
                )
            )
            continue

        # 1b) Acción de apertura/revisión de documento/correo repetida (ej. Esc. 7 "Abrí el correo... contrato" -> Esc. 8 "revisé mi correo... contrato")
        shared_domain = sorted((prev_tokens & curr_tokens) & _CONFESSION_ACTION_DOMAIN_NOUNS)
        has_prev_access = bool(_CONFESSION_OPENING_ACCESS_RE.search(prev_open))
        has_curr_access = bool(_CONFESSION_OPENING_ACCESS_RE.search(curr_open))
        if len(shared_domain) >= 2 and has_prev_access and has_curr_access:
            issues.append(
                SceneContinuityIssue(
                    scene_index=idx + 1,
                    compared_scene_index=idx,
                    kind="confession_beat_restart",
                    overlap_ratio=0.80,
                    trigram_ratio=0.0,
                    fourgram_ratio=0.0,
                    fact_overlap_ratio=0.80,
                    repeated_facts=(
                        curr_open_raw[:120],
                        prev_open_raw[:120],
                        *shared_domain[:4],
                    ),
                    reason=(
                        f"Escena {idx + 1} repite la misma acción de apertura/revisión ({', '.join(shared_domain[:4])}) "
                        f"ya narrada al inicio de la Escena {idx}. Debe avanzar al siguiente paso del conflicto "
                        "sin volver a abrir el mismo correo, contrato o documento."
                    ),
                )
            )

    # 2) Contradicción de día de la semana asociado al mismo evento disparador (ej. "cena del sábado pasado" vs "martes pasado la cena")
    established_event_weekday: dict[str, tuple[str, int, str]] = {}
    for idx, text in enumerate(scene_texts):
        for sent in _split_scene_sentences_for_dup(text):
            norm_sent = _strip_accents_lower_guard(sent)
            sent_tokens = set(re.findall(r"[a-z]{3,}", norm_sent))
            ev_hits = [ev for ev in _CONFESSION_TRIGGER_EVENTS if ev in sent_tokens]
            if not ev_hits:
                continue
            for wd_match in _CONFESSION_WEEKDAY_RE.finditer(norm_sent):
                weekday = wd_match.group(1)
                modifier = (wd_match.group(2) or "").strip()
                # Ignorar referencias explícitamente posteriores ("el martes siguiente", "el lunes después")
                if modifier in {"siguiente", "despues", "proximo"}:
                    continue
                for ev in ev_hits:
                    if ev not in established_event_weekday:
                        established_event_weekday[ev] = (weekday, idx + 1, sent.strip()[:120])
                    else:
                        orig_wd, orig_scene, orig_snippet = established_event_weekday[ev]
                        if orig_wd != weekday and (idx + 1) > orig_scene:
                            issues.append(
                                SceneContinuityIssue(
                                    scene_index=idx + 1,
                                    compared_scene_index=orig_scene,
                                    kind="confession_weekday_contradiction",
                                    overlap_ratio=1.0,
                                    trigram_ratio=0.0,
                                    fourgram_ratio=0.0,
                                    fact_overlap_ratio=1.0,
                                    repeated_facts=(
                                        sent.strip()[:120],
                                        orig_snippet,
                                        f"{weekday} vs {orig_wd}",
                                    ),
                                    reason=(
                                        f"Escena {idx + 1} contradice el día de la semana del evento '{ev}': "
                                        f"fijado en '{orig_wd}' en Escena {orig_scene}, pero cambiado a '{weekday}' "
                                        f"en Escena {idx + 1}."
                                    ),
                                )
                            )

    return issues


def detect_scene_continuity_or_restart(
    scene_texts: Sequence[str],
    *,
    threshold: float = SCENE_RESTART_OVERLAP_THRESHOLD,
    excluded_entities: Sequence[str] = (),
    channel_mode: str | None = None,
) -> list[SceneContinuityIssue]:
    """Valida continuidad anti-restart comparando cada escena contra Escena 1 y la escena anterior (trigramas, 4-gramas y hechos clave).

    También detecta patrones de cierre/outro prohibidos en la Escena 1 (en guiones multi-escena).
    """
    if len(scene_texts) < 2:
        return []

    issues: list[SceneContinuityIssue] = []

    # 1) Patrones de cierre/outro prohibidos en Escena 1
    outro_hits = detect_scene1_outro_patterns(scene_texts[0])
    if outro_hits:
        issues.append(
            SceneContinuityIssue(
                scene_index=1,
                compared_scene_index=None,
                kind="scene1_outro_pattern",
                overlap_ratio=1.0,
                trigram_ratio=0.0,
                fourgram_ratio=0.0,
                fact_overlap_ratio=1.0,
                repeated_facts=tuple(outro_hits[:6]),
                reason=(
                    f"Scene 1 contains closing/outro wrap-up pattern(s) ({', '.join(repr(h) for h in outro_hits[:4])}). "
                    "Scene 1 must hook the viewer and set up the premise without concluding the mystery."
                ),
            )
        )

    # 2) Comparar cada escena i >= 2 contra Escena 1 y contra la escena inmediatamente anterior i-1
    for idx in range(1, len(scene_texts)):
        curr_text = scene_texts[idx]
        if not curr_text or len(curr_text.split()) < 15:
            continue
        compare_indices = [0] if idx == 1 else [0, idx - 1]
        for ref_idx in compare_indices:
            ref_text = scene_texts[ref_idx]
            if not ref_text or len(ref_text.split()) < 15:
                continue
            tri_r, four_r, fact_r, rep_facts = _compute_ngram_and_fact_overlap(
                ref_text,
                curr_text,
                excluded_entities=excluded_entities,
            )
            max_ratio = max(tri_r, four_r, fact_r)
            if max_ratio > threshold:
                kind: Literal["scene_restart_duplication", "cross_scene_duplication"] = (
                    "scene_restart_duplication" if ref_idx == 0 else "cross_scene_duplication"
                )
                issues.append(
                    SceneContinuityIssue(
                        scene_index=idx + 1,
                        compared_scene_index=ref_idx + 1,
                        kind=kind,
                        overlap_ratio=round(max_ratio, 4),
                        trigram_ratio=tri_r,
                        fourgram_ratio=four_r,
                        fact_overlap_ratio=fact_r,
                        repeated_facts=tuple(rep_facts[:8]),
                        reason=(
                            f"Scene {idx + 1} repeats {int(round(max_ratio * 100))}% (> {int(round(threshold * 100))}%) "
                            f"of Scene {ref_idx + 1}'s data/phrases "
                            f"(3-gram={tri_r:.2f}, 4-gram={four_r:.2f}, facts={fact_r:.2f}; "
                            f"repeated: {', '.join(rep_facts[:4])})."
                        ),
                    )
                )

    if normalize_channel_mode(channel_mode) == "confesiones_venganza":
        issues.extend(detect_confession_beat_restart_and_weekday_contradictions(scene_texts))

    return issues


_FORBIDDEN_ENTITY_TOKEN_RE = re.compile(
    r"\b([A-Z][a-z]{2,}(?:\s+(?:of\s+|the\s+)?[A-Z][a-z]{2,}){0,2})\b"
)
_FORBIDDEN_ENTITY_NON_PROPER: frozenset[str] = frozenset(
    {
        "the", "this", "that", "these", "those", "their", "there", "however", "meanwhile",
        "although", "because", "before", "after", "during", "between", "around", "about",
        "approximately", "circa", "scene", "chapter", "later", "earlier", "today", "still",
        "many", "some", "most", "several", "another", "further", "across", "within", "without",
    }
)


def extract_forbidden_entities_and_years_from_continuity_issues(
    issues: Sequence[SceneContinuityIssue],
    *,
    scene_index: int | None = None,
    default_era: str | None = None,
) -> tuple[list[str], list[str], list[int]]:
    """Extrae `(entidades_prohibidas, años_prohibidos, escenas_fuente)` de reportes `SCENE_CONTINUITY_OR_RESTART_ERROR`.

    Se inyecta explícitamente en prompts de reintento cuando una escena falla por `facts` overlap
    (aunque `3-gram=0.00`), evitando que el LLM local parafrasee el mismo dato repetido.
    """
    entities: list[str] = []
    seen_ent: set[str] = set()
    years: list[str] = []
    seen_yr: set[str] = set()
    source_scenes: list[int] = []

    raw_items: list[str] = []
    for issue in issues:
        if scene_index is not None and issue.scene_index != scene_index:
            continue
        if issue.compared_scene_index is not None and issue.compared_scene_index not in source_scenes:
            source_scenes.append(issue.compared_scene_index)
        raw_items.extend(issue.repeated_facts)

    if not raw_items:
        return [], [], source_scenes

    eff_era = default_era or infer_default_era(*raw_items)
    for item in raw_items:
        for y_val in parse_year_mentions(item, default_era=eff_era, exclude_contextual_mentions=False):
            y_lbl = format_signed_year(y_val)
            if y_lbl not in seen_yr:
                seen_yr.add(y_lbl)
                years.append(y_lbl)
        for match in _FORBIDDEN_ENTITY_TOKEN_RE.finditer(item):
            cand = match.group(1).strip()
            low = cand.casefold()
            if low in _FORBIDDEN_ENTITY_NON_PROPER or low in seen_ent:
                continue
            # Evitar capturar la primera palabra genérica si está en stopwords
            first_word = cand.split()[0].casefold()
            if len(cand.split()) == 1 and first_word in _FORBIDDEN_ENTITY_NON_PROPER:
                continue
            seen_ent.add(low)
            entities.append(cand)

    return entities[:10], years[:8], source_scenes


def build_forbidden_repeated_facts_block(
    issues: Sequence[SceneContinuityIssue],
    *,
    scene_index: int | None = None,
    default_era: str | None = None,
) -> str:
    """Construye el bloque explícito `forbidden_repeated_facts` para pasar al prompt de regeneración."""
    facts: list[str] = []
    seen: set[str] = set()
    for issue in issues:
        if scene_index is not None and issue.scene_index != scene_index:
            continue
        for item in issue.repeated_facts:
            key = item.casefold()
            if item and key not in seen:
                seen.add(key)
                facts.append(item)
    if not facts:
        return "(none)"
    ent_list, yr_list, src_scenes = extract_forbidden_entities_and_years_from_continuity_issues(
        issues, scene_index=scene_index, default_era=default_era
    )
    lines: list[str] = []
    if ent_list or yr_list:
        src_desc = (
            ", ".join(f"Scene {s}" for s in src_scenes)
            if src_scenes
            else "an earlier scene"
        )
        parts: list[str] = []
        if ent_list:
            parts.append(f"FORBIDDEN ENTITIES: {', '.join(ent_list)}")
        if yr_list:
            parts.append(f"FORBIDDEN YEARS: {', '.join(yr_list)}")
        lines.append(
            f"STRICTLY FORBIDDEN IN THIS RETRY ({' | '.join(parts)}) — already used in {src_desc}. "
            "DO NOT mention or paraphrase ANY of these entities or years; focus this scene EXCLUSIVELY on its own assigned exclusive facts."
        )
    lines.append("forbidden_repeated_facts (DO NOT REPEAT OR PARAPHRASE ANY OF THESE FACTS/PHRASES):")
    for fact in facts:
        lines.append(f"- {fact}")
    return "\n".join(lines)

_FLASHBACK_FRAMING_RE = re.compile(
    r"\b(?:years?\s+earlier|months?\s+earlier|looking\s+back|flashback|in\s+retrospect|"
    r"earlier\s+in\s+\d{3,4}|before\s+that|prior\s+to|retracing|a[ñn]os\s+antes|mirando\s+atr[aá]s)\b",
    re.IGNORECASE,
)
_CHRONO_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_CHRONO_YEAR_CANDIDATE_RE = re.compile(
    r"(?<![\d/#:\-$£€A-Za-z])(1[0-9]{3}|20[0-2][0-9])"
    r"(?=(?:-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?![\d/#\-A-Za-z])|"
    r"-(?:1[0-9]{3}|20[0-2][0-9])(?![\d/#\-A-Za-z])|"
    r"(?!(?:[\d/#\-A-Za-z]|:\d))))"
    r"|(?<=(?:1[0-9]{3}|20[0-2][0-9])-)(1[0-9]{3}|20[0-2][0-9])(?!(?:[\d/#\-A-Za-z]|:\d))"
)
_YEAR_NON_TEMPORAL_PREFIX_RE = re.compile(
    r"(?:\b(?:mark|marks|tag|tags|label|labels|code|codes|number|numbers|num|no|id|"
    r"ticket|flight|room|suite|apt|apartment|street|st|avenue|ave|road|rd|route|"
    r"highway|hwy|box|file|folio|page|pages|pp|item|lot|model|serial|patent|unit|"
    r"building|house|address|phone|tel|ext|zip|postcode|isbn|issn|ref|reference|"
    r"badge|license|plate|hull|usd|aud|gbp|eur|dollars?|pounds?|"
    r"marca|marcas|etiqueta|etiquetas|c[oó]digo|c[oó]digos|n[uú]mero|n[uú]meros|n[uú]m|nro|"
    r"boleto|vuelo|habitaci[oó]n|cuarto|departamento|calle|avenida|av|ruta|carretera|"
    r"caja|expediente|archivo|p[aá]gina|p[aá]ginas|p[aá]g|lote|modelo|serie|patente|"
    r"tel[eé]fono|direcci[oó]n|referencia|placa|matr[ií]cula|pesos|d[oó]lares|euros|libras)"
    r"\.?\s*(?:is|was|of|reading|labeled|labelled|marked|numbered|stamped|"
    r"es|era|de|con|rotulado|rotulada|etiquetado|etiquetada|marcado|marcada|numerado|numerada|sellado|sellada)?\s*[:#\"'“‘«(]?\s*|"
    r"[$£€]\s*)$",
    re.IGNORECASE,
)
_YEAR_NON_TEMPORAL_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:meters?|metres?|metros?|feet|ft\.?|pies|miles?|millas?|km|kilometers?|kilometres?|kil[oó]metros?|yards?|"
    r"tons?|tonnes?|toneladas?|lbs\.?|kg|kilos?|kilogramos?|grams?|gramos?|dollars?|d[oó]lares?|pesos?|euros?|pounds?|libras?|"
    r"hours?|horas?|hrs\.?|minutos?|am|pm|a\.m\.|p\.m\.)\b|"
    r"(?:[A-Z][a-z]+\s+)?(?:Street|Avenue|Road|Boulevard|Lane|Drive)\b)",
)
_YEAR_EXPLICIT_TEMPORAL_PREFIX_RE = re.compile(
    r"(?:\b(?:in|year|around|circa|c\.|ca\.|about|approximately|roughly|by|from|until|since|before|after|during|"
    r"between|to|and|late|early|mid-?|dated|dating\s+to|of\s+the\s+year|"
    r"en|a[ñn]o|hacia|alrededor\s+de|entre|desde|hasta|antes\s+de|despu[eé]s\s+de|durante|del\s+a[ñn]o|fechado\s+en|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"(?:\s+(?:the\s+year|el\s+a[ñn]o|de))?\s+)$",
    re.IGNORECASE,
)
_YEAR_EXPLICIT_TEMPORAL_SUFFIX_RE = re.compile(
    r"^\s*(?:AD|A\.D\.|BC|B\.C\.|BCE|B\.C\.E\.|CE|C\.E\.|a\.?\s*C\.?|d\.?\s*C\.?|century|siglo)\b",
    re.IGNORECASE,
)
_YEAR_BIOGRAPHICAL_PREFIX_RE = re.compile(
    r"(?:\b(?:born(?:\s+(?:in|on|around|circa|c\.))?|b\.|"
    r"nacid[oa](?:\s+(?:en|el|hacia|alrededor\s+de|c\.))?|naci[oó](?:\s+(?:en|el|hacia|alrededor\s+de))?)\s+"
    r"(?:(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+|"
    r"\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+|"
    r"\d{1,2}(?:°|º)?\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+de\s+)?|"
    r"\(\s*b\.\s*)$",
    re.IGNORECASE,
)
_YEAR_PUBLICATION_PREFIX_RE = re.compile(
    r"\b(?:(?:first|originally|originalmente)\s+)?(?:published|printed|translated|written|composed|released|issued|copyrighted|"
    r"(?:date\s+)?stamp(?:ed)?|postmarked|dated\s+copy|"
    r"publicad[oa]|impres[oa]|traducid[oa]|escrit[oa]|editad[oa]|reimpres[oa]|"
    r"traducci[oó]n|edici[oó]n|publicaci[oó]n|reimpresi[oó]n|ejemplar|copia|versi[oó]n|"
    r"sello(?:\s+de\s+fecha)?|matasellos|fechad[oa])"
    r"(?:\s+(?:in|from|of|circa|around|c\.|en|de|del|desde|hacia))?\s+$",
    re.IGNORECASE,
)
_YEAR_PUBLICATION_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:first|second|third|pocket|revised|original|primera|segunda|tercera|de\s+bolsillo|revisada)\s+)?"
    r"(?:edition|printing|reprint|translation|publication|volume|copy|imprint|release|version|paperback|hardcover|"
    r"edici[oó]n|impresi[oó]n|reimpresi[oó]n|traducci[oó]n|publicaci[oó]n|volumen|ejemplar|copia|versi[oó]n)\b",
    re.IGNORECASE,
)


def extract_chronological_years(
    text: str,
    *,
    exclude_contextual_mentions: bool = False,
    default_era: str | None = None,
) -> list[int]:
    """Extrae años cronológicos reales con signo (`BC`/`BCE` negativos, `AD`/`CE` positivos) excluyendo códigos y menciones contextuales."""
    if not text:
        return []
    return parse_year_mentions(
        text,
        default_era=default_era,
        exclude_contextual_mentions=exclude_contextual_mentions,
    )


def detect_premature_wrapup_cliches(text: str, *, is_final_scene: bool = False) -> list[str]:
    """Detecta frases de conclusión o clichés de cierre en escenas no finales."""
    if is_final_scene or not text or not text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _PREMATURE_WRAPUP_CLICHE_PATTERNS:
        for match in pat.finditer(text):
            val = match.group(0).strip()
            key = val.casefold()
            if val and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


@dataclass(frozen=True)
class ChronologicalProgressionIssue:
    """Fallo de progresión cronológica entre escenas consecutivas en un outline cronológico."""

    scene_index: int
    prev_scene_index: int
    kind: str  # "backward_year_jump" | "resolved_event_rewind"
    reason: str
    regressed_years: tuple[int, ...] = ()
    severity: Literal["error", "warning"] = "error"


_RESOLVED_EVENT_RE = re.compile(
    r"\b(?:"
    r"rescue\s+mission\s+(?:then\s+|finally\s+)?(?:departed|launched|set\s+out|reached|arrived)|"
    r"(?:were|was)\s+(?:finally\s+)?rescued|"
    r"survivors?\s+(?:were\s+)?(?:finally\s+)?rescued|"
    r"reached\s+(?:safety|civilization|land|stromness|whaling\s+station)|"
    r"upon\s+landing\s+at|"
    r"arrived\s+safely|"
    r"evacuation\s+(?:was\s+)?completed|"
    r"case\s+(?:was\s+)?(?:finally\s+)?solved|"
    r"misi[oó]n\s+de\s+rescate\s+(?:parti[oó]|zarp[oó]|lleg[oó])|"
    r"fueron\s+(?:finalmente\s+)?rescatados|"
    r"llegaron\s+a\s+salvo"
    r")\b",
    re.IGNORECASE,
)

_EARLIER_CRISIS_REWIND_RE = re.compile(
    r"\b(?:"
    r"following\s+the\s+(?:disastrous\s+|catastrophic\s+|tragic\s+)?(?:loss|sinking|destruction)\s+of|"
    r"sought\s+refuge\s+on|"
    r"trapped\s+in\s+(?:the\s+)?pack\s+ice|"
    r"abandoned\s+(?:the\s+)?(?:ship|vessel)|"
    r"(?:ship|vessel)\s+(?:sank|was\s+crushed)|"
    r"tras\s+(?:el\s+hundimiento|la\s+p[eé]rdida)\s+de|"
    r"buscaron\s+refugio\s+en"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OutlineValidationIssue:
    """Violación determinista detectada en el outline/Story Bible ANTES de expandir escenas."""

    scene_index: int
    kind: Literal[
        "non_monotonic_time_window",
        "duplicate_or_overlapping_window",
        "modern_archaeology_not_at_end",
    ]
    reason: str


_MODERN_ARCHAEOLOGY_CUE_RE = re.compile(
    r"\b(?:archaeolog\w*|excavat\w*|rediscover\w*|historiograph\w*|modern\s+research|"
    r"modern\s+scholar\w*|museum|decipher\w*|arqueolog\w*|excavaci[oó]n\w*|redescubr\w*)\b",
    re.IGNORECASE,
)

_EPILOGUE_CUE_RE = re.compile(
    r"\b(?:legacy|epilogue|aftermath|long[- ]term|centuries\s+later|dark\s+age|iron\s+age|"
    r"enduring|conclusion|reflection|outro|echoes|modern|legado|ep[ií]logo|secuelas|cierre)\b",
    re.IGNORECASE,
)


def normalize_story_bible_outline(
    story_bible: Any,
    *,
    blueprint: Any = None,
    language: str = "en",
) -> tuple[Any, bool]:
    """Normaliza la escena final (epílogo/legado) del `StoryBible.scene_outline` antes de expandir escenas.

    Garantiza que la última escena:
    - Nunca tenga un `time_window` anterior al cierre de la penúltima escena (ej. `'1200 BC'`
      cuando la Escena 7 terminó en `'1180 BC'`).
    - Se marque automáticamente con `is_epilogue=True` y `open_end=True` cuando corresponde a
      cierre/legado o su ventana queda por detrás del cierre previo, ajustando `time_window` a
      una ventana abierta hacia adelante (`'<prev_end>+'` o `'<prev_end>–<end>'`).
    """
    if story_bible is None:
        return story_bible, False
    outline_items = list(getattr(story_bible, "scene_outline", ()) or ())
    if len(outline_items) < 2:
        return story_bible, False

    default_era = _infer_story_bible_default_era(story_bible, blueprint)
    changed = False
    new_outline = list(outline_items)

    # 1) Hilos paralelos regionales en historia antigua (BC):
    #    Si dos escenas consecutivas tienen ventanas antiguas que se solapan o presentan un desfase
    #    pequeño dentro del mismo macro-período (<= 150 años, ej. Scene 4: 1250 BC–1190 BC -> Scene 5: 1237 BC–1209 BC),
    #    marcar automáticamente `is_parallel_thread=True` y `parallel_era=True` en la escena paralela.
    if default_era == "BC":
        prev_ancient_bounds: tuple[int, int] | None = None
        for idx, item in enumerate(new_outline):
            if bool(getattr(item, "is_flashback", False)) or bool(getattr(item, "allow_overview", False)):
                continue
            raw_tw = str(
                getattr(item, "time_window", None) or getattr(item, "primary_milestone_date", None) or ""
            ).strip()
            b = parse_time_window(raw_tw, default_era=infer_default_era(raw_tw) or default_era) if raw_tw else None
            if b is None or b[1] >= 0:
                continue
            if prev_ancient_bounds is not None and idx < len(new_outline) - 1:
                prev_lo, prev_hi = prev_ancient_bounds
                curr_lo, curr_hi = b
                overlaps_or_small_step_back = (
                    curr_lo < prev_hi
                    and (prev_hi - curr_lo) <= 150
                    and (prev_hi - curr_hi) <= 150
                )
                if overlaps_or_small_step_back:
                    p_updates: dict[str, Any] = {}
                    if not bool(getattr(item, "is_parallel_thread", False)):
                        p_updates["is_parallel_thread"] = True
                    if not bool(getattr(item, "parallel_era", False)):
                        p_updates["parallel_era"] = True
                    if p_updates:
                        new_outline[idx] = item.model_copy(update=p_updates)
                        changed = True
            prev_ancient_bounds = (
                (min(prev_ancient_bounds[0], b[0]), max(prev_ancient_bounds[1], b[1]))
                if prev_ancient_bounds is not None
                else b
            )

    # 1b) Normalización automática de `is_flashback: true` en outline:
    #     Si el año inicial asignado a la Escena `i` es menor al año máximo alcanzado en
    #     CUALQUIER escena previa `1..i-1` (no solo `i-1`), marcar `is_flashback=True`
    #     automáticamente (respetando hilos paralelos antiguos BC y epílogo final).
    max_prev_year_reached: int | None = None
    for idx in range(len(new_outline) - 1):
        item = new_outline[idx]
        raw_tw = str(
            getattr(item, "time_window", None)
            or getattr(item, "primary_milestone_date", None)
            or ""
        ).strip()
        item_era = infer_default_era(raw_tw) or default_era
        b = parse_time_window(raw_tw, default_era=item_era) if raw_tw else None
        if b is None:
            fallback_text = " ".join(
                str(x)
                for x in (
                    getattr(item, "scene_title", "") or "",
                    *(getattr(item, "events_covered", ()) or ()),
                )
            )
            fb_years = parse_year_mentions(fallback_text, default_era=item_era, exclude_contextual_mentions=True)
            if fb_years:
                b = (min(fb_years), max(fb_years))
        if b is None:
            continue
        # En historia antigua (BC), ignorar menciones modernas anacrónicas (>= 1700) para no envenenar el techo previo
        if default_era == "BC" and b[0] >= 1700:
            continue

        is_ancient_parallel = (
            default_era == "BC"
            and (bool(getattr(item, "is_parallel_thread", False)) or bool(getattr(item, "parallel_era", False)))
        )
        if (
            idx >= 1
            and max_prev_year_reached is not None
            and b[0] < max_prev_year_reached
            and not bool(getattr(item, "is_flashback", False))
            and not bool(getattr(item, "allow_overview", False))
            and not bool(getattr(item, "is_epilogue", False))
            and not bool(getattr(item, "open_end", False))
            and not is_ancient_parallel
        ):
            new_outline[idx] = item.model_copy(update={"is_flashback": True})
            changed = True

        max_prev_year_reached = (
            max(max_prev_year_reached, b[1]) if max_prev_year_reached is not None else b[1]
        )

    # 2) Escena final (epílogo / legado): nunca puede tener `time_window` anterior al cierre de la previa.
    last_item = new_outline[-1]
    if not bool(getattr(last_item, "is_flashback", False)):
        prev_bounds_list: list[tuple[int, int]] = []
        for item in new_outline[:-1]:
            if bool(getattr(item, "is_flashback", False)) or bool(getattr(item, "allow_overview", False)):
                continue
            raw_tw = str(getattr(item, "time_window", None) or getattr(item, "primary_milestone_date", None) or "").strip()
            if not raw_tw:
                continue
            b = parse_time_window(raw_tw, default_era=infer_default_era(raw_tw) or default_era)
            if b is not None:
                if default_era == "BC" and b[0] >= 1700:
                    continue
                prev_bounds_list.append(b)

        prev_end: int | None = max((b[1] for b in prev_bounds_list), default=None)

        raw_last_tw = str(getattr(last_item, "time_window", None) or "").strip()
        last_era = infer_default_era(raw_last_tw) or default_era
        last_bounds = parse_time_window(raw_last_tw, default_era=last_era) if raw_last_tw else None

        last_title_focus = (
            f"{getattr(last_item, 'scene_title', '') or ''} {getattr(last_item, 'narrative_focus', '') or ''}"
        ).strip()
        last_block_purpose = ""
        if blueprint is not None:
            bp_blocks = list(getattr(blueprint, "blocks", ()) or ())
            if bp_blocks:
                last_block_purpose = str(getattr(bp_blocks[-1], "purpose", "") or "").strip().lower()

        is_closing_epilogue = (
            bool(getattr(last_item, "is_epilogue", False))
            or bool(getattr(last_item, "open_end", False))
            or last_block_purpose in {"reflection_outro", "aftermath"}
            or bool(_EPILOGUE_CUE_RE.search(last_title_focus))
            or (prev_end is not None and last_bounds is not None and last_bounds[0] < prev_end)
        )
        if is_closing_epilogue:
            updates: dict[str, Any] = {}
            if not bool(getattr(last_item, "is_epilogue", False)):
                updates["is_epilogue"] = True
            if not bool(getattr(last_item, "open_end", False)):
                updates["open_end"] = True

            if prev_end is not None:
                if last_bounds is None or last_bounds[1] < prev_end:
                    updates["time_window"] = f"{format_signed_year(prev_end, language=language)}+"
                elif last_bounds[0] < prev_end:
                    updates["time_window"] = (
                        f"{format_signed_year(prev_end, language=language)}–"
                        f"{format_signed_year(last_bounds[1], language=language)}"
                    )

            # Limpiar `primary_milestone_date` obsoleto del epílogo si apunta a una ventana anterior
            raw_last_pmd = str(getattr(last_item, "primary_milestone_date", None) or "").strip()
            if raw_last_pmd and prev_end is not None:
                pmd_b = parse_time_window(raw_last_pmd, default_era=last_era)
                if pmd_b is not None and pmd_b[1] < prev_end:
                    updates["primary_milestone_date"] = updates.get("time_window") or None

            if updates:
                new_outline[-1] = last_item.model_copy(update=updates)
                changed = True

    # 3) Sincronizar beats/resúmenes (`events_covered`, `narrative_focus`, `primary_milestone`,
    #    `primary_milestone_date`) de cada escena no-final con su `time_window` cerrado:
    #    mover eventos cuyos años caen fuera de la ventana a escenas posteriores o al epílogo,
    #    y limpiar años fuera de ventana de `narrative_focus` / `primary_milestone`.
    def _find_target_later_idx(from_idx: int, yrs: list[int]) -> int:
        for cand_idx in range(from_idx + 1, len(new_outline)):
            cand_item = new_outline[cand_idx]
            if (
                cand_idx == len(new_outline) - 1
                or bool(getattr(cand_item, "is_epilogue", False))
                or bool(getattr(cand_item, "open_end", False))
            ):
                return cand_idx
            cand_tw = str(getattr(cand_item, "time_window", None) or "").strip()
            if not cand_tw:
                continue
            cand_era = infer_default_era(cand_tw) or default_era
            cand_b = parse_time_window(cand_tw, default_era=cand_era)
            if cand_b is not None and all(cand_b[0] <= y <= cand_b[1] for y in yrs):
                return cand_idx
        return len(new_outline) - 1

    moved_events_by_idx: dict[int, list[str]] = {}
    for idx in range(len(new_outline) - 1):
        item = new_outline[idx]
        if (
            bool(getattr(item, "is_epilogue", False))
            or bool(getattr(item, "open_end", False))
            or bool(getattr(item, "allow_overview", False))
            or bool(getattr(item, "is_flashback", False))
        ):
            continue
        raw_tw = str(getattr(item, "time_window", None) or "").strip()
        if not raw_tw:
            continue
        item_era = infer_default_era(raw_tw) or default_era
        tw_b = parse_time_window(raw_tw, default_era=item_era)
        if tw_b is None:
            continue
        tw_lo, tw_hi = tw_b
        item_updates: dict[str, Any] = {}

        # 3a) `events_covered`: mover hechos fuera de ventana a una escena posterior o al epílogo
        raw_events = list(getattr(item, "events_covered", ()) or ())
        if raw_events:
            kept_events: list[str] = []
            removed_any_event = False
            for ev in raw_events:
                ev_yrs = parse_year_mentions(str(ev), default_era=item_era, exclude_contextual_mentions=True)
                if ev_yrs and any(y < tw_lo or y > tw_hi for y in ev_yrs):
                    target_idx = _find_target_later_idx(idx, ev_yrs)
                    moved_events_by_idx.setdefault(target_idx, []).append(str(ev))
                    removed_any_event = True
                else:
                    kept_events.append(str(ev))
            if removed_any_event:
                item_updates["events_covered"] = kept_events

        # 3b) `primary_milestone_date`: si cae fuera de ventana, alinear a `raw_tw`
        raw_pmd = str(getattr(item, "primary_milestone_date", None) or "").strip()
        if raw_pmd:
            pmd_yrs = parse_year_mentions(raw_pmd, default_era=item_era, exclude_contextual_mentions=True)
            if pmd_yrs and any(y < tw_lo or y > tw_hi for y in pmd_yrs):
                item_updates["primary_milestone_date"] = raw_tw

        # 3c) `narrative_focus` y `primary_milestone`: limpiar menciones explícitas de años fuera de ventana
        raw_focus = str(getattr(item, "narrative_focus", None) or "").strip()
        if raw_focus:
            cleaned_focus = strip_out_of_window_years_from_beat(
                raw_focus, tw_lo, tw_hi, default_era=item_era
            )
            if cleaned_focus != raw_focus:
                item_updates["narrative_focus"] = cleaned_focus or str(
                    getattr(item, "scene_title", "") or raw_tw
                ).strip()

        raw_pm = str(getattr(item, "primary_milestone", None) or "").strip()
        if raw_pm:
            cleaned_pm = strip_out_of_window_years_from_beat(
                raw_pm, tw_lo, tw_hi, default_era=item_era
            )
            if cleaned_pm != raw_pm:
                item_updates["primary_milestone"] = cleaned_pm or None

        if item_updates:
            new_outline[idx] = item.model_copy(update=item_updates)
            changed = True

    for target_idx, moved_list in moved_events_by_idx.items():
        if 0 <= target_idx < len(new_outline) and moved_list:
            target_item = new_outline[target_idx]
            existing_evs = list(getattr(target_item, "events_covered", ()) or ())
            seen_ev_keys = {e.strip().casefold() for e in existing_evs if e.strip()}
            added = False
            for mv in moved_list:
                key = mv.strip().casefold()
                if key and key not in seen_ev_keys:
                    seen_ev_keys.add(key)
                    existing_evs.append(mv)
                    added = True
            if added:
                new_outline[target_idx] = target_item.model_copy(update={"events_covered": existing_evs})
                changed = True

    if not changed:
        return story_bible, False
    return story_bible.model_copy(update={"scene_outline": new_outline}), True


def strip_out_of_window_years_from_beat(
    text: str,
    tw_lo: int,
    tw_hi: int,
    *,
    default_era: str | None = None,
) -> str:
    """Limpia menciones explícitas de años fuera de `[tw_lo, tw_hi]` en un beat/resumen de outline."""
    if not text or not text.strip():
        return text
    yrs = parse_year_mentions(text, default_era=default_era, exclude_contextual_mentions=True)
    out_years = [y for y in yrs if y < tw_lo or y > tw_hi]
    if not out_years:
        return text

    cleaned = text
    for y in sorted(set(out_years), key=lambda v: -abs(v)):
        abs_y = abs(y)
        era_pat = r"(?:\s*(?:B\.?C\.?E?\.?|a\.?\s*C\.?|A\.?D\.?|C\.?E\.?))?"
        # Eliminar primero parentéticos que contengan el año fuera de ventana, ej. "(1180 BC)" o "(1180–800 BC)"
        cleaned = re.sub(
            rf"\s*\([^)]*\b{abs_y}\b[^)]*\)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Eliminar cláusulas cortas conectadas por "and"/"to"/"through"/"until"/"by"/"in" + año fuera de ventana
        cleaned = re.sub(
            rf"(?:,\s*|\s+)(?:and|or|to|through|until|by|in|circa|c\.|around|after|before)\s+(?:circa\s+|c\.\s*|around\s+)?\b{abs_y}\b{era_pat}",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Eliminar el token de año restante (con posible rango previo/posterior)
        cleaned = re.sub(
            rf"(?:[–—-]\s*)?\b{abs_y}\b{era_pat}",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\s*([,.;:])", r"\2", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-–—")
    return cleaned


def validate_story_bible_outline(
    story_bible: Any,
    *,
    blueprint: Any = None,
    language: str = "en",
) -> list[OutlineValidationIssue]:
    """Valida deterministamente el outline (`StoryBible.scene_outline`) ANTES de expandir escenas.

    Verifica:
    a) Orden cronológico monotónico de los `time_window` (respetando signo BC/AD), salvo escenas
       marcadas explícitamente con `is_flashback: true` o Escena 1 con `allow_overview: true`.
    b) Ventanas temporales sin duplicados ni solapamientos absurdos entre escenas distintas.
    c) Escenas sobre arqueología moderna, excavaciones o historiografía (ej. siglo XIX/XX, `1817`)
       ubicadas SIEMPRE al final del outline, nunca en el medio antes de escenas antiguas (`1180 BC`).
    """
    if story_bible is None:
        return []
    outline_items = list(getattr(story_bible, "scene_outline", ()) or ())
    if len(outline_items) < 2:
        return []

    default_era = _infer_story_bible_default_era(story_bible, blueprint)

    parsed_items: list[dict[str, Any]] = []
    for pos, item in enumerate(outline_items):
        sid = int(getattr(item, "scene_index", pos + 1) or (pos + 1))
        is_flashback = bool(getattr(item, "is_flashback", False))
        allow_overview = bool(getattr(item, "allow_overview", False)) and (pos == 0 or sid == 1)
        parallel_era = bool(getattr(item, "parallel_era", False)) or bool(getattr(item, "is_parallel_thread", False))
        is_epilogue = bool(getattr(item, "is_epilogue", False))
        open_end = bool(getattr(item, "open_end", False))
        raw_window = str(
            getattr(item, "time_window", None)
            or getattr(item, "primary_milestone_date", None)
            or ""
        ).strip()
        scene_era = infer_default_era(raw_window) or default_era
        bounds = parse_time_window(raw_window, default_era=scene_era)
        title_and_focus = (
            f"{getattr(item, 'scene_title', '') or ''} {getattr(item, 'narrative_focus', '') or ''}"
        ).strip()
        events_text = " ".join(str(e) for e in (getattr(item, "events_covered", ()) or ()))
        item_all_years = parse_year_mentions(
            f"{raw_window} {title_and_focus} {events_text}",
            default_era=scene_era,
            exclude_contextual_mentions=True,
        )
        parsed_items.append(
            {
                "pos": pos,
                "sid": sid,
                "is_flashback": is_flashback,
                "allow_overview": allow_overview,
                "parallel_era": parallel_era,
                "is_epilogue": is_epilogue,
                "open_end": open_end,
                "raw_window": raw_window,
                "bounds": bounds,
                "title_and_focus": title_and_focus,
                "item_all_years": item_all_years,
            }
        )

    all_bounds = [p["bounds"] for p in parsed_items if p["bounds"] is not None]
    has_ancient_scenes = any(b[1] < 1500 for b in all_bounds) or default_era == "BC"

    issues: list[OutlineValidationIssue] = []

    # 0) En español (`language == 'es'`), prohibir tokens filtrados en inglés en StoryBible (`BC`, `AD`, `BCE`, `Evidence`, `Scene`, etc.)
    if is_spanish_language(language):
        sb_leaks = detect_story_bible_english_leakage(story_bible, language=language)
        if sb_leaks:
            issues.append(
                OutlineValidationIssue(
                    scene_index=None,
                    kind="english_token_leakage",
                    reason=(
                        "Story Bible contains forbidden English tokens in a Spanish channel "
                        f"({'; '.join(sb_leaks[:6])}). Use Spanish dates (`1250 a. C.`, `siglo XIII a. C.`) "
                        "and Spanish labels only."
                    ),
                )
            )

    # c) Arqueología moderna / excavaciones / historiografía SIEMPRE al final del outline
    if has_ancient_scenes:
        for idx, p in enumerate(parsed_items):
            if p["is_flashback"] or p["allow_overview"]:
                continue
            b = p["bounds"]
            modern_years_in_item = [y for y in p["item_all_years"] if y >= 1700]
            is_modern_scene = (
                (b is not None and b[0] >= 1700)
                or (b is not None and b[0] >= 1600 and bool(_MODERN_ARCHAEOLOGY_CUE_RE.search(p["title_and_focus"])))
                or (bool(modern_years_in_item) and idx < len(parsed_items) - 1)
            )
            if not is_modern_scene:
                continue
            later_ancient = [
                q
                for q in parsed_items[idx + 1 :]
                if not q["is_flashback"] and q["bounds"] is not None and q["bounds"][1] < 1500
            ]
            if later_ancient:
                first_later = later_ancient[0]
                mod_desc = (
                    format_signed_year_range(*b)
                    if (b is not None and b[0] >= 1600)
                    else ", ".join(format_signed_year(y) for y in modern_years_in_item[:3])
                )
                issues.append(
                    OutlineValidationIssue(
                        scene_index=p["sid"],
                        kind="modern_archaeology_not_at_end",
                        reason=(
                            f"Scene {p['sid']} covers modern archaeology/historiography "
                            f"({mod_desc}) before ancient Scene {first_later['sid']} "
                            f"({format_signed_year_range(*first_later['bounds'])}). Move all modern "
                            "excavation/historiography scenes to the very end of the outline."
                        ),
                    )
                )

    # a) Orden cronológico monotónico de `time_window`
    prev_entry: dict[str, Any] | None = None
    for p in parsed_items:
        if p["is_flashback"] or p["allow_overview"] or p["bounds"] is None:
            continue
        curr_lo, curr_hi = p["bounds"]
        if prev_entry is not None:
            prev_lo, prev_hi = prev_entry["bounds"]
            # Si la escena está marcada como hilo paralelo (`parallel_era` / `is_parallel_thread`) dentro
            # del mismo macro-período antiguo (<= 150 años), permitir el solapamiento regional.
            is_allowed_parallel_step = (
                p["parallel_era"]
                and prev_hi < 0
                and curr_hi < 0
                and (prev_hi - curr_lo) <= 150
            )
            # Retroceso cronológico real: la escena actual inicia o termina antes que la anterior
            if not is_allowed_parallel_step and (curr_lo < prev_lo or curr_hi < prev_lo):
                issues.append(
                    OutlineValidationIssue(
                        scene_index=p["sid"],
                        kind="non_monotonic_time_window",
                        reason=(
                            f"Scene {p['sid']} time_window ({format_signed_year_range(curr_lo, curr_hi)}) "
                            f"moves backward relative to Scene {prev_entry['sid']} "
                            f"({format_signed_year_range(prev_lo, prev_hi)}) without `is_flashback: true`."
                        ),
                    )
                )
        prev_entry = p

    # b) Ventanas temporales sin duplicados ni solapamientos absurdos entre escenas distintas
    #    (Si todo el episodio ocurre en un único año, o si la escena está marcada `parallel_era: true`
    #     para capítulos paralelos por región dentro de la misma crisis, compartir ventana es válido.)
    distinct_years_in_outline = {yr for b in all_bounds for yr in b}
    if len(distinct_years_in_outline) >= 2:
        seen_windows: list[dict[str, Any]] = []
        for p in parsed_items:
            if p["is_flashback"] or p["allow_overview"] or p["is_epilogue"] or p["open_end"] or p["bounds"] is None:
                continue
            curr_lo, curr_hi = p["bounds"]
            for prior in seen_windows:
                if p["parallel_era"] or prior["parallel_era"]:
                    continue
                prior_lo, prior_hi = prior["bounds"]
                # Duplicado exacto de ventana entre escenas distintas (ej. Scene 1: 1200 BC y Scene 3: 1200 BC)
                if (curr_lo, curr_hi) == (prior_lo, prior_hi):
                    issues.append(
                        OutlineValidationIssue(
                            scene_index=p["sid"],
                            kind="duplicate_or_overlapping_window",
                            reason=(
                                f"Scene {p['sid']} duplicates the exact time_window "
                                f"({format_signed_year_range(curr_lo, curr_hi)}) already assigned to "
                                f"Scene {prior['sid']}. Assign distinct, non-overlapping time windows."
                            ),
                        )
                    )
                    break
                # Solapamiento real (no mero toque de frontera creciente A..B -> B..C)
                overlaps_interior = curr_lo < prior_hi and curr_hi > prior_lo
                contained_in_prior = prior_lo <= curr_lo and curr_hi <= prior_hi
                contains_prior = curr_lo <= prior_lo and prior_hi <= curr_hi
                if overlaps_interior or contained_in_prior or contains_prior:
                    issues.append(
                        OutlineValidationIssue(
                            scene_index=p["sid"],
                            kind="duplicate_or_overlapping_window",
                            reason=(
                                f"Scene {p['sid']} time_window ({format_signed_year_range(curr_lo, curr_hi)}) "
                                f"overlaps with Scene {prior['sid']} ({format_signed_year_range(prior_lo, prior_hi)}). "
                                "Keep every scene's time_window distinct and non-overlapping."
                            ),
                        )
                    )
                    break
            seen_windows.append(p)

    return issues


def is_outline_chronological(
    story_bible: Any = None,
    blueprint: Any = None,
) -> bool:
    """Devuelve True si el outline/blueprint sigue progresión cronológica (por defecto True)."""
    outline = getattr(story_bible, "scene_outline", None) if story_bible is not None else None
    if outline is None and blueprint is not None:
        sb = getattr(blueprint, "story_bible", None)
        outline = getattr(sb, "scene_outline", None) if sb is not None else None
    if not outline:
        return True
    default_era = _infer_story_bible_default_era(story_bible, blueprint)
    dated_non_flashback: list[int] = []
    for item in outline:
        if getattr(item, "is_flashback", False):
            continue
        raw_dt = getattr(item, "time_window", None) or getattr(item, "primary_milestone_date", None)
        if not raw_dt:
            continue
        bounds = parse_time_window(str(raw_dt), default_era=default_era)
        if bounds is not None:
            dated_non_flashback.append(bounds[0])
    if len(dated_non_flashback) < 3:
        return True
    backward_steps = sum(
        1 for i in range(1, len(dated_non_flashback)) if dated_non_flashback[i] < dated_non_flashback[i - 1]
    )
    # Solo consideramos un outline explícitamente no-cronológico si la mayoría de los pasos datados van hacia atrás
    return backward_steps <= (len(dated_non_flashback) - 1) // 2


def _is_scene_marked_flashback(
    scene_id: int,
    pos_0based: int,
    *,
    story_bible: Any = None,
    blueprint: Any = None,
) -> bool:
    """Devuelve True solo si el outline (`StoryBible.scene_outline` o `ScriptBlueprint.blocks`) marca `is_flashback=True`."""
    sb = story_bible or (getattr(blueprint, "story_bible", None) if blueprint is not None else None)
    if sb is not None:
        outline = getattr(sb, "scene_outline", None) or ()
        for item in outline:
            if getattr(item, "scene_index", None) == scene_id:
                return bool(getattr(item, "is_flashback", False))
        if 0 <= pos_0based < len(outline):
            return bool(getattr(outline[pos_0based], "is_flashback", False))
    if blueprint is not None:
        blocks = getattr(blueprint, "blocks", None) or ()
        for blk in blocks:
            if getattr(blk, "block_index", None) == scene_id:
                return bool(getattr(blk, "is_flashback", False))
        if 0 <= pos_0based < len(blocks):
            return bool(getattr(blocks[pos_0based], "is_flashback", False))
    return False


_FORESHADOW_YEAR_CLAUSE_RE = re.compile(
    r",?\s*\b(?:foreshadow(?:ing|ed)?|anticipating|prefiguring|decades\s+later|centuries\s+later|would\s+later)\b[^.?!]{0,80}",
    re.IGNORECASE,
)


def detect_consecutive_chronological_progression_issues(
    scenes: Sequence[Any],
    *,
    story_bible: Any = None,
    blueprint: Any = None,
) -> list[ChronologicalProgressionIssue]:
    """Detecta saltos cronológicos fuertes hacia atrás y rebobinados de eventos ya resueltos entre escenas consecutivas.

    Respeta signo BC/AD (`-1250 < -1200 < -1180 < 1817`) e `is_flashback: true` en
    `StoryBible.scene_outline` o `ScriptBlueprint.blocks`.
    """
    if len(scenes) < 2 or not is_outline_chronological(story_bible, blueprint):
        return []

    default_era = _infer_story_bible_default_era(story_bible, blueprint)
    if default_era is None:
        default_era = infer_default_era(
            *(str(getattr(sc, "date_label", "") or getattr(sc, "primary_year", "") or "") for sc in scenes),
            *(str(getattr(sc, "narration_text", "") or "") for sc in scenes),
        )

    sb = story_bible or (getattr(blueprint, "story_bible", None) if blueprint is not None else None)
    outline_by_id: dict[int, Any] = {}
    if sb is not None:
        for item in getattr(sb, "scene_outline", ()) or ():
            outline_by_id[int(getattr(item, "scene_index", 0) or 0)] = item

    def _scene_era(sc_obj: Any, sid: int) -> str | None:
        ol = outline_by_id.get(sid)
        tw = str(getattr(ol, "time_window", "") or "") if ol is not None else ""
        dt = str(getattr(sc_obj, "date_label", None) or getattr(sc_obj, "primary_year", None) or "")
        return infer_default_era(tw, dt) or default_era

    def _scene_outline_bounds(sid: int) -> tuple[int, int] | None:
        ol = outline_by_id.get(sid)
        if ol is None:
            return None
        tw = str(getattr(ol, "time_window", "") or "")
        return parse_time_window(tw, default_era=infer_default_era(tw) or default_era) if tw else None

    bp_blocks_by_id: dict[int, Any] = {}
    if blueprint is not None:
        for b_idx, blk in enumerate(getattr(blueprint, "blocks", ()) or (), start=1):
            bp_blocks_by_id[int(getattr(blk, "block_index", b_idx) or b_idx)] = blk

    def _scene_assigned_years_in_story_bible(sid: int, scene_era: str | None) -> tuple[tuple[int, int] | None, set[int]]:
        """Devuelve `(ventana_bounds, conjunto_años_asignados)` desde Story Bible / outline para la Escena `sid`."""
        ol = outline_by_id.get(sid)
        tw_bounds = _scene_outline_bounds(sid)
        assigned_years: set[int] = set()
        if tw_bounds is not None:
            assigned_years.add(tw_bounds[0])
            assigned_years.add(tw_bounds[1])
        texts_to_scan: list[str] = []
        if ol is not None:
            for field_val in (
                getattr(ol, "time_window", None),
                getattr(ol, "primary_milestone_date", None),
                getattr(ol, "scene_title", None),
                getattr(ol, "narrative_focus", None),
                getattr(ol, "primary_milestone", None),
                *(getattr(ol, "events_covered", ()) or ()),
            ):
                if field_val:
                    texts_to_scan.append(str(field_val))
        blk = bp_blocks_by_id.get(sid)
        if blk is not None:
            for field_val in (
                getattr(blk, "title", None),
                *(getattr(blk, "exclusive_facts", ()) or ()),
                *(getattr(blk, "beats", ()) or ()),
            ):
                if field_val:
                    texts_to_scan.append(str(field_val))
        if texts_to_scan:
            parsed = parse_year_mentions(
                " ".join(texts_to_scan),
                default_era=scene_era,
                exclude_contextual_mentions=True,
            )
            assigned_years.update(parsed)
        return tw_bounds, assigned_years

    def _scene_outline_is_ancient(sid: int) -> bool:
        b = _scene_outline_bounds(sid)
        if b is not None:
            return b[1] < 1500
        return default_era == "BC"

    def _strip_anachronistic_modern_years(years: list[int], sid: int, pos_0based: int) -> list[int]:
        """Elimina años modernos anacrónicos (>= 1700 o salto BC->AD) en escenas con `time_window` antiguo explícito
        para impedir que envenenen `prev_max_year` / `high_water_year` de escenas posteriores.
        Si la escena previa tiene `time_window` moderno explícito (ej. `1817`), se conserva para detectar saltos AD -> BC."""
        is_final = pos_0based >= len(scenes) - 1
        if is_final:
            return years
        b = _scene_outline_bounds(sid)
        if b is not None and b[1] < 1500:
            if b[1] < 0:
                return [y for y in years if y <= 0 or (y < 1700 and (y - b[1]) <= 200)]
            return [y for y in years if y < 1700 or (y - b[1]) <= 200]
        return years

    issues: list[ChronologicalProgressionIssue] = []
    high_water_year: int | None = None

    for idx in range(len(scenes)):
        sc = scenes[idx]
        curr_sid = int(getattr(sc, "scene_id", idx + 1) or (idx + 1))
        curr_era = _scene_era(sc, curr_sid)
        curr_narr = str(getattr(sc, "narration_text", "") or "").strip()
        curr_date_str = str(getattr(sc, "date_label", None) or getattr(sc, "primary_year", None) or "")
        curr_vp = str(getattr(sc, "visual_prompt", "") or "")
        curr_narr_no_foreshadow = _FORESHADOW_YEAR_CLAUSE_RE.sub("", curr_narr)
        curr_narr_years = parse_year_mentions(
            curr_narr_no_foreshadow, default_era=curr_era, exclude_contextual_mentions=True
        )
        curr_meta_years = parse_year_mentions(curr_date_str, default_era=curr_era, exclude_contextual_mentions=False)
        curr_vp_years = parse_year_mentions(curr_vp, default_era=curr_era, exclude_contextual_mentions=False)
        curr_all_years = curr_narr_years or curr_meta_years

        if idx == 0:
            # Escena 1 puede ser Hook; no bloqueamos Escena 1->2 por flash-forward del Hook.
            continue

        prev_sc = scenes[idx - 1]
        prev_sid = int(getattr(prev_sc, "scene_id", idx) or idx)
        prev_era = _scene_era(prev_sc, prev_sid)
        prev_narr = str(getattr(prev_sc, "narration_text", "") or "").strip()
        prev_narr_no_foreshadow = _FORESHADOW_YEAR_CLAUSE_RE.sub("", prev_narr)
        prev_date_str = str(getattr(prev_sc, "date_label", None) or getattr(prev_sc, "primary_year", None) or "")
        prev_vp = str(getattr(prev_sc, "visual_prompt", "") or "")
        prev_years_raw = (
            parse_year_mentions(prev_narr_no_foreshadow, default_era=prev_era, exclude_contextual_mentions=True)
            + parse_year_mentions(prev_date_str, default_era=prev_era, exclude_contextual_mentions=False)
            + parse_year_mentions(prev_vp, default_era=prev_era, exclude_contextual_mentions=False)
        )
        # Nunca permitir que años modernos anacrónicos (ej. 1817 en Escena 5 antigua) envenenen `high_water_year`
        prev_years = _strip_anachronistic_modern_years(prev_years_raw, prev_sid, idx - 1)
        prev_outline_bounds = _scene_outline_bounds(prev_sid)
        if not prev_years and prev_outline_bounds is not None and prev_outline_bounds[1] < 1700:
            prev_years = [prev_outline_bounds[0], prev_outline_bounds[1]]
        prev_max_year = max(prev_years) if prev_years else high_water_year
        prev_min_year = (
            min(prev_outline_bounds[0], min(prev_years))
            if (prev_outline_bounds is not None and prev_years)
            else (prev_outline_bounds[0] if prev_outline_bounds is not None else (min(prev_years) if prev_years else None))
        )
        if prev_max_year is not None:
            high_water_year = max(high_water_year, prev_max_year) if high_water_year is not None else prev_max_year

        if _is_scene_marked_flashback(curr_sid, idx, story_bible=story_bible, blueprint=blueprint):
            continue

        # A partir de Escena 3 (idx >= 2), prev_sc ya no es el Hook inicial: validar progresión
        if idx >= 2:
            curr_ol = outline_by_id.get(curr_sid)
            curr_is_parallel = (
                bool(getattr(curr_ol, "parallel_era", False))
                or bool(getattr(curr_ol, "is_parallel_thread", False))
            ) if curr_ol is not None else False
            curr_is_epilogue = (
                (idx == len(scenes) - 1)
                or bool(getattr(curr_ol, "is_epilogue", False))
                or bool(getattr(curr_ol, "open_end", False))
            )
            curr_ol_bounds = _scene_outline_bounds(curr_sid)
            if prev_max_year is not None and curr_all_years:
                curr_max = max(curr_all_years)
                curr_min = min(curr_all_years)
                curr_first = curr_all_years[0]
                curr_start = curr_ol_bounds[0] if curr_ol_bounds is not None else curr_min
                is_era_change_ad_to_bc = prev_max_year > 0 and curr_max < 0
                is_ancient_pair = prev_max_year < 0 and curr_max < 0
                ancient_backward_gap = (prev_max_year - curr_min) if is_ancient_pair else 0
                # Capítulos paralelos por región dentro del mismo período macro-histórico:
                # si Escena N empieza en o después del inicio de Escena N-1 (`scene_start >= prev_scene_start`)
                # y cubre el mismo tramo (o está marcada `parallel_era`/`is_parallel_thread`), NO es retroceso prohibido.
                is_same_parallel_period = (
                    not is_era_change_ad_to_bc
                    and prev_min_year is not None
                    and curr_start >= prev_min_year
                    and curr_min >= prev_min_year
                    and curr_max >= prev_max_year - 2
                )
                # Regla de no-contradicción Outline vs Scene QA: si todos los años de la escena
                # están contenidos dentro de la ventana (`time_window`) o los hechos explícitamente
                # asignados a la Escena `i` en su Story Bible / outline, NUNCA marcar `backward_year_jump`.
                assigned_tw_bounds, assigned_years_set = _scene_assigned_years_in_story_bible(curr_sid, curr_era)
                obeys_own_outline_window = (
                    assigned_tw_bounds is not None
                    and curr_min >= assigned_tw_bounds[0]
                    and curr_max <= assigned_tw_bounds[1]
                )
                obeys_own_assigned_facts = (
                    bool(assigned_years_set)
                    and curr_min >= min(assigned_years_set)
                    and curr_max <= max(assigned_years_set)
                )
                obeys_own_story_bible_scope = (
                    not is_era_change_ad_to_bc
                    and (obeys_own_outline_window or obeys_own_assigned_facts)
                )

                issue_severity: Literal["error", "warning"] = "error"
                if is_era_change_ad_to_bc:
                    # Cambio de era AD -> BC (ej. 1817 AD -> 1180 BC): SIEMPRE HARD FAIL
                    is_backward_jump = True
                    issue_severity = "error"
                elif obeys_own_story_bible_scope:
                    # Los años de la Escena `i` están explícitamente asignados a ella en Story Bible/outline
                    is_backward_jump = False
                elif curr_is_epilogue and curr_max >= prev_max_year - 2:
                    # La escena final (epílogo/legado) puede referenciar brevemente la fecha central
                    # del evento (ej. `1200 BC`) al resumir el legado hacia años posteriores (`720 BC`, `586 BC`).
                    is_backward_jump = False
                elif curr_is_parallel:
                    # Con `parallel_era`/`is_parallel_thread`, solo fallar ante retroceso > 150 años
                    if is_ancient_pair and ancient_backward_gap <= 150:
                        is_backward_jump = False
                    else:
                        is_backward_jump = prev_min_year is not None and curr_max < prev_min_year - 150
                        issue_severity = "error"
                elif is_same_parallel_period:
                    is_backward_jump = False
                elif is_ancient_pair:
                    # Historia antigua (BC/BCE):
                    # - Retrocesos > 150 años sin `is_flashback`/`is_parallel_thread` -> HARD FAIL ("error")
                    # - Solapamientos chicos <= 150 años dentro del mismo macro-período (ej. 1190 BC -> 1237 BC–1209 BC)
                    #   -> solo WARNING (nunca HARD FAIL; si además respeta su `time_window` paralelo, nunca bloquea).
                    if ancient_backward_gap > 150:
                        is_backward_jump = True
                        issue_severity = "error"
                    elif curr_max < prev_max_year - 2 or (
                        prev_min_year is not None
                        and curr_min < prev_min_year
                        and curr_min <= prev_max_year - 5
                        and curr_first < prev_max_year - 2
                    ):
                        is_backward_jump = True
                        issue_severity = "warning"
                    else:
                        is_backward_jump = False
                else:
                    # Historia moderna (AD):
                    # - Si el salto hacia atrás cae dentro del mismo período histórico central (<= 25 años
                    #   desde el año del descubrimiento/incidente principal para explicar antecedentes),
                    #   emitir `warning` en lugar de `error`.
                    # - Retrocesos > 25 años sin `is_flashback: true` ni asignación en Story Bible -> HARD FAIL ("error").
                    modern_gap_max = prev_max_year - curr_max
                    modern_gap_min = prev_max_year - curr_min
                    is_backward_jump = modern_gap_max > 5 or (
                        modern_gap_max > 2 and not obeys_own_outline_window
                    ) or (
                        prev_min_year is not None
                        and curr_min < prev_min_year
                        and modern_gap_min > 5
                        and curr_first < prev_max_year - 2
                    )
                    if is_backward_jump:
                        issue_severity = "warning" if modern_gap_min <= 25 else "error"

                if is_backward_jump:
                    regressed = tuple(sorted({y for y in curr_all_years if y < prev_max_year}))
                    curr_range_str = format_signed_year_range(curr_min, curr_max)
                    prev_max_str = format_signed_year(prev_max_year)
                    issues.append(
                        ChronologicalProgressionIssue(
                            scene_index=curr_sid,
                            prev_scene_index=prev_sid,
                            kind="backward_year_jump",
                            reason=(
                                f"Scene {curr_sid} jumps backward to {curr_range_str} after Scene {prev_sid} "
                                f"already reached {prev_max_str} without `is_flashback: true` in outline"
                            ),
                            regressed_years=regressed,
                            severity=issue_severity,
                        )
                    )

            prev_resolved = _RESOLVED_EVENT_RE.search(prev_narr)
            curr_rewind = _EARLIER_CRISIS_REWIND_RE.search(curr_narr)
            if prev_resolved and curr_rewind:
                issues.append(
                    ChronologicalProgressionIssue(
                        scene_index=curr_sid,
                        prev_scene_index=prev_sid,
                        kind="resolved_event_rewind",
                        reason=(
                            f"Scene {curr_sid} rewinds to an earlier crisis ({curr_rewind.group(0)!r}) "
                            f"after Scene {prev_sid} already narrated a resolved/rescue milestone "
                            f"({prev_resolved.group(0)!r}) without `is_flashback: true`"
                        ),
                        regressed_years=tuple(sorted(set(curr_all_years)))[:4],
                    )
                )

        if curr_all_years:
            cand_years = curr_all_years + curr_vp_years if curr_vp_years else curr_all_years
            cand_years = _strip_anachronistic_modern_years(cand_years, curr_sid, idx)
            if cand_years:
                cand_max = max(cand_years)
                high_water_year = max(high_water_year, cand_max) if high_water_year is not None else cand_max

    return issues


def detect_chronological_regression(
    block_texts: Sequence[str],
    *,
    default_era: str | None = None,
) -> list[tuple[int, int, int]]:
    """Detecta saltos cronológicos hacia atrás entre escenas consecutivas sin enmarcar flashback.

    Devuelve tuplas `(block_pos_1based, regressed_year, prior_max_year)`.
    Ignora el Bloque 1 (Hook) y bloques que incluyan encuadre explícito de flashback.
    """
    eff_era = default_era or infer_default_era(*(t for t in block_texts if t))
    regressions: list[tuple[int, int, int]] = []
    high_water_year: int | None = None

    for idx, raw_text in enumerate(block_texts):
        if idx == 0:
            # El Hook puede mencionar un evento posterior brevemente; la cronología estricta inicia en Bloque 2+.
            continue
        text = (raw_text or "").strip()
        if not text:
            continue
        years = parse_year_mentions(text, default_era=eff_era, exclude_contextual_mentions=True)
        if eff_era == "BC" and idx < len(block_texts) - 1:
            years = [y for y in years if y <= 0]
        if not years:
            continue
        primary_year = years[0]
        if (
            high_water_year is not None
            and primary_year < high_water_year
            and max(years) < high_water_year
            and not _FLASHBACK_FRAMING_RE.search(text)
        ):
            regressions.append((idx + 1, primary_year, high_water_year))
        high_water_year = max(high_water_year, max(years)) if high_water_year is not None else max(years)

    return regressions


_SIMULTANEITY_CONNECTOR_RE = re.compile(
    r"\b(?:simultaneously|meanwhile|at\s+the\s+same\s+time|at\s+that\s+(?:exact\s+|very\s+)?moment|"
    r"in\s+parallel|mientras\s+tanto|al\s+mismo\s+tiempo|simult[aá]neamente)\b",
    re.IGNORECASE,
)
_APPROX_YEAR_QUALIFIER_RE = re.compile(
    r"\b(?:circa|c\.|ca\.|around|about|approximately|roughly|hacia|alrededor\s+de|aproximadamente)\b",
    re.IGNORECASE,
)

_UNGRAMMATICAL_TITLE_LEAD_WORDS: frozenset[str] = frozenset(
    {
        "passed", "remained", "added", "became", "continued", "followed", "yielded",
        "revealed", "claimed", "reported", "suggested", "believed", "seemed", "appeared",
        "triggered", "prompted", "highlighted", "indicated", "confirmed", "failed",
        "emerged", "resurfaced", "began", "started", "ended", "occurred", "happened",
        "pointed", "sparked", "noted", "stated", "showed", "proved", "left", "made",
        "took", "gave", "went", "came", "later", "earlier", "simultaneously", "meanwhile",
        "however", "although", "despite", "following", "during", "around", "within",
        "without", "beneath", "across", "through", "years", "months", "days", "decades",
    }
)

_TITLE_GENERIC_SUFFIXES: frozenset[str] = frozenset(
    {"record", "records", "findings", "events", "notes", "report", "case", "theory"}
)

_TITLE_DANGLING_TAIL_WORDS: frozenset[str] = frozenset(
    {
        "of", "the", "in", "on", "at", "to", "for", "with", "by", "and", "or", "but",
        "a", "an", "from", "into", "onto", "upon", "as", "that", "which", "who",
        "de", "del", "el", "la", "los", "las", "un", "una", "en", "con", "por", "para",
        "y", "o", "pero", "sin", "sobre", "desde", "hasta", "hacia", "que",
    }
)


_GENERIC_EMPTY_CHAPTER_TITLE_RE = re.compile(
    r"^(?:(?:events|history|story|chronicle|timeline|overview|summary)\s+of\s+(?:1\d{3}|20\d{2})(?:\s+part\s+\d+)?|"
    r"(?:eventos|historia|cr[oó]nica|resumen)\s+de\s+(?:1\d{3}|20\d{2})(?:\s+parte\s+\d+)?)$",
    re.IGNORECASE,
)

_SUBGENRE_TITLE_CONTAMINATION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "disappearance",
        ("disappear", "vanish", "missing", "unaccounted", "lost without a trace", "desaparici"),
    ),
    (
        "investigation",
        (
            "investigat", "police", "detective", "coroner", "inquest", "murder", "homicide",
            "crime", "mystery", "unsolved", "unexplained", "disappear", "vanish", "missing",
            "forensic", "autopsy", "suspect", "cold case",
            "investigaci", "polic", "crimen", "misterio", "desaparici",
        ),
    ),
    ("murder", ("murder", "homicide", "kill", "assassinat", "slaying", "asesinat", "homicidio")),
    ("homicide", ("murder", "homicide", "kill", "slaying", "homicidio")),
    ("coroner", ("coroner", "inquest", "autopsy", "body", "corpse", "morgue", "forensic")),
    ("inquest", ("coroner", "inquest", "autopsy", "inquiry", "tribunal", "body", "corpse")),
    ("autopsy", ("autopsy", "coroner", "forensic", "post-mortem", "postmortem", "body", "corpse")),
    ("cold case", ("cold case", "unsolved", "police", "detective", "murder", "disappear")),
    ("crime scene", ("crime", "murder", "homicide", "police", "detective", "forensic")),
    ("suspect", ("suspect", "murder", "homicide", "police", "detective", "crime")),
)


_INTERNAL_RECORD_CHAPTER_TITLE_RE = re.compile(
    r"^(?:(?:1\d{3}|20\d{2})\s*[:–—-]\s*)?"
    r"(?:compound\s+record|archive\s+record|archival\s+record|evidence\s+file|case\s+file|"
    r"dossier|record|segment|block|scene|chapter|entry|section|part)\s*(?:#|no\.?\s*)?\d+\b",
    re.IGNORECASE,
)


def is_unnatural_or_ungrammatical_chapter_title(
    title: str,
    *,
    topic: str | None = None,
    brief_text: str | None = None,
    event_years: Sequence[int] | None = None,
    max_year_deviation: int = 50,
) -> str | None:
    """Valida que `chapter_title` sea una frase natural, específica y coherente con el subgénero del tema.

    Rechaza artefactos truncados o gramaticalmente rotos (`"1978: Passed Record"`), nombres internos/genéricos
    (`"Compound Record 1"`, `"Record 3"`, `"Block 2"`), años inconsistentes con el evento, finales colgantes
    sin recortar años finales (`"Events of 1874"` NO dispara `dangling tail word 'of'`), títulos genéricos
    vacíos (`"Events of 1874"`, `"History of 1912"`) y contaminación de subgénero (`"Disappearance Investigation"`
    en temas que no tratan sobre desapariciones ni investigaciones policiales).
    Devuelve una razón textual si es inválido, o `None` si es válido.
    """
    cleaned = " ".join((title or "").split()).strip()
    if not cleaned:
        return "empty chapter_title"
    if _INTERNAL_RECORD_CHAPTER_TITLE_RE.match(cleaned):
        return f"internal/generic record chapter_title: {cleaned!r}"
    if "..." in cleaned or "…" in cleaned:
        return f"truncated chapter_title with ellipsis: {cleaned!r}"
    if cleaned.endswith((":", ";", ",", "-", "–", "—")):
        return f"dangling punctuation in chapter_title: {cleaned!r}"

    # Validar años en el título del capítulo contra años verificados del evento y año actual
    title_years = [int(y) for y in re.findall(r"\b(1\d{3}|20\d{2})\b", cleaned)]
    if title_years:
        curr_year = datetime.now(timezone.utc).year
        for ty in title_years:
            if ty > curr_year:
                return f"future year {ty} in chapter_title: {cleaned!r}"
        if event_years:
            valid_ev = [int(y) for y in event_years if isinstance(y, int) and y > 0]
            if valid_ev:
                lo_ev, hi_ev = min(valid_ev), max(valid_ev)
                for ty in title_years:
                    if ty < lo_ev - max_year_deviation or ty > hi_ev + max_year_deviation:
                        return (
                            f"inconsistent year {ty} in chapter_title (event span {lo_ev}–{hi_ev}): {cleaned!r}"
                        )

    # Separar prefijo opcional de año (ej. "1978: Passed Record" o "1978 Passed Record")
    year_prefix_match = re.match(r"^(?:1\d{3}|20\d{2})(?:\s*[:–—-]\s*|\s+)(.+)$", cleaned)
    body = year_prefix_match.group(1).strip() if year_prefix_match else cleaned

    # Preservar dígitos/años en los tokens reales antes de chequear la última palabra
    # para no generar falsos positivos como `dangling tail word 'of'` en `'Events of 1874'`.
    raw_tokens = [re.sub(r"^[^A-Za-zÀ-ÿ0-9]+|[^A-Za-zÀ-ÿ0-9'-]+$", "", tok) for tok in body.split()]
    raw_tokens = [tok for tok in raw_tokens if tok]
    word_tokens = [re.sub(r"^[^A-Za-zÀ-ÿ]+|[^A-Za-zÀ-ÿ'-]+$", "", tok) for tok in body.split()]
    word_tokens = [tok for tok in word_tokens if tok]
    if not word_tokens:
        return f"chapter_title has no descriptive words: {cleaned!r}"

    last_raw_low = raw_tokens[-1].lower()
    if last_raw_low in _TITLE_DANGLING_TAIL_WORDS:
        return f"dangling tail word '{raw_tokens[-1]}' in chapter_title: {cleaned!r}"

    if _GENERIC_EMPTY_CHAPTER_TITLE_RE.match(cleaned):
        return f"generic empty chapter_title: {cleaned!r}"

    # Contaminación de subgénero (ej. "1907 Disappearance Investigation" en una historia de expedición/supervivencia)
    context_cf = f"{topic or ''} {brief_text or ''}".casefold().strip()
    if context_cf:
        cleaned_cf = cleaned.casefold()
        for subgenre_term, required_cues in _SUBGENRE_TITLE_CONTAMINATION_RULES:
            if re.search(rf"\b{re.escape(subgenre_term)}\b", cleaned_cf):
                if not any(cue in context_cf for cue in required_cues):
                    return (
                        f"off-genre subgenre contamination ({subgenre_term!r}) in chapter_title: {cleaned!r}"
                    )

    first_low = word_tokens[0].lower()
    last_word_low = word_tokens[-1].lower()
    # Ej. "1978: Passed Record", "1978 Passed Findings", "Passed Record"
    if first_low in _UNGRAMMATICAL_TITLE_LEAD_WORDS:
        if year_prefix_match or (len(word_tokens) <= 3 and last_word_low in _TITLE_GENERIC_SUFFIXES):
            return (
                f"ungrammatical lead token '{word_tokens[0]}' in chapter_title: {cleaned!r}"
            )
        if len(word_tokens) == 1:
            return f"single non-noun token '{word_tokens[0]}' in chapter_title: {cleaned!r}"

    return None


def detect_simultaneity_across_different_years(
    text: str,
    *,
    default_era: str | None = None,
    time_window: str | None = None,
) -> list[str]:
    """Detecta conectores de simultaneidad ('Simultaneously', 'Meanwhile', 'At the same time')
    solo cuando unen directamente dos años distintos en la misma oración/cláusula, con tolerancia
    para períodos aproximados de historia antigua (`circa`/`c.` o dentro del `time_window` asignado)."""
    if not text or not text.strip():
        return []
    eff_era = infer_default_era(time_window, text) or default_era
    window_bounds = parse_time_window(time_window, default_era=eff_era) if time_window else None
    hits: list[str] = []
    seen: set[str] = set()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        recent_years: list[int] = []
        for sent in sentences:
            sent_years = parse_year_mentions(sent, default_era=eff_era, exclude_contextual_mentions=True)
            has_approx_qualifier = bool(_APPROX_YEAR_QUALIFIER_RE.search(sent))
            for match in _SIMULTANEITY_CONNECTOR_RE.finditer(sent):
                connector = match.group(0).strip()
                before_text = sent[: match.start()]
                after_text = sent[match.end() :]
                before_years = parse_year_mentions(
                    before_text, default_era=eff_era, exclude_contextual_mentions=True
                )
                after_years = parse_year_mentions(
                    after_text, default_era=eff_era, exclude_contextual_mentions=True
                )

                # Caso 1: el conector une directamente dos años distintos en la misma oración/cláusula
                if before_years and after_years:
                    y1, y2 = before_years[-1], after_years[0]
                    if y1 == y2:
                        continue
                    # Tolerancia si ambos años pertenecen al time_window asignado a la escena
                    if (
                        window_bounds is not None
                        and window_bounds[0] <= y1 <= window_bounds[1]
                        and window_bounds[0] <= y2 <= window_bounds[1]
                    ):
                        continue
                    # Tolerancia para períodos aproximados de historia antigua (BC con circa/c. o década aproximada)
                    if y1 < 0 and y2 < 0:
                        diff = abs(y2 - y1)
                        if (has_approx_qualifier and diff <= 25) or diff <= 10:
                            continue
                    msg = (
                        f"{connector!r} bridges different years "
                        f"({format_signed_year(y1)} vs {format_signed_year(y2)})"
                    )
                    if msg.casefold() not in seen:
                        seen.add(msg.casefold())
                        hits.append(msg)
                    continue

                # Caso 2: 'Simultaneously'/'At the same time' al inicio de oración salta entre años modernos muy distantes
                if (
                    match.start() <= 20
                    and connector.casefold() not in {"meanwhile", "mientras tanto"}
                    and after_years
                    and recent_years
                ):
                    y_prev, y_curr = recent_years[-1], after_years[0]
                    if y_prev > 0 and y_curr > 0 and abs(y_curr - y_prev) >= 5:
                        if (
                            window_bounds is not None
                            and window_bounds[0] <= y_prev <= window_bounds[1]
                            and window_bounds[0] <= y_curr <= window_bounds[1]
                        ):
                            continue
                        msg = (
                            f"{connector!r} bridges different years "
                            f"({format_signed_year(y_prev)} vs {format_signed_year(y_curr)})"
                        )
                        if msg.casefold() not in seen:
                            seen.add(msg.casefold())
                            hits.append(msg)

            if sent_years:
                recent_years = sent_years[-2:]

    return hits


def detect_intra_scene_chronological_chaos(
    text: str,
    *,
    is_final_scene: bool = False,
    is_first_scene: bool = False,
    scene_index: int | None = None,
    default_era: str | None = None,
    time_window: str | None = None,
) -> list[str]:
    """Detecta saltos caóticos entre múltiples décadas dentro de una misma escena intermedia.

    - Exime a la Escena 1 (`is_first_scene=True` / `scene_index == 1`, hook/introducción de contexto)
      y a la escena final (`is_final_scene=True`, epílogo/legado).
    - Para escenas intermedias en historia antigua (`BC` / `< 1500`), tolera 2–3 hitos dentro de una
      misma ventana de ~50–100 años (`span <= 110`) y reserva el fallo para ping-pong real entre
      siglos/eras fuera de la ventana (ej. `1180 BC -> 1200 BC -> 800 BC`).
    """
    if is_final_scene or is_first_scene or scene_index == 1 or not text or not text.strip():
        return []

    eff_era = infer_default_era(time_window, text) or default_era
    tw_bounds = parse_time_window(time_window, default_era=eff_era) if time_window else None
    hits: list[str] = []

    def _ordered_unique_consecutive(years: list[int]) -> list[int]:
        out: list[int] = []
        for y in years:
            if not out or out[-1] != y:
                out.append(y)
        return out

    def _is_non_monotonic(years: list[int]) -> bool:
        if len(years) < 3:
            return False
        has_up = any(years[i] > years[i - 1] for i in range(1, len(years)))
        has_down = any(years[i] < years[i - 1] for i in range(1, len(years)))
        return has_up and has_down

    def _triggers_chaos(years_seq: list[int]) -> tuple[bool, int]:
        distinct_years = sorted(set(years_seq))
        distinct_decades = {y // 10 for y in distinct_years}
        if len(distinct_years) < 3:
            return False, len(distinct_decades)
        span = distinct_years[-1] - distinct_years[0]
        is_ancient_context = (eff_era == "BC") or all(y < 1500 for y in distinct_years)
        if is_ancient_context:
            # Si todos los hitos están dentro de la ventana antigua asignada (±35 años), no es caos
            if tw_bounds is not None and all((tw_bounds[0] - 35) <= y <= (tw_bounds[1] + 35) for y in distinct_years):
                return False, len(distinct_decades)
            # En historia antigua intermedia, tolerar 2–3 hitos dentro de ~100 años;
            # disparar solo ante ping-pong real entre siglos/eras (> 110 años de span)
            if span <= 110:
                return False, len(distinct_decades)
            triggered = len(distinct_decades) >= 4 or (
                len(distinct_decades) >= 3 and _is_non_monotonic(years_seq)
            )
            return triggered, len(distinct_decades)
        triggered = len(distinct_decades) >= 4 or (
            len(distinct_decades) >= 3 and span >= 25 and _is_non_monotonic(years_seq)
        )
        return triggered, len(distinct_decades)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for p_idx, para in enumerate(paragraphs, start=1):
        p_years = _ordered_unique_consecutive(
            parse_year_mentions(para, default_era=eff_era, exclude_contextual_mentions=True)
        )
        triggered, n_decades = _triggers_chaos(p_years)
        if triggered:
            seq = " -> ".join(format_signed_year(y) for y in p_years[:6])
            hits.append(
                f"paragraph {p_idx} jumps chaotically across {n_decades} decades ({seq})"
            )

    if not hits:
        all_years = _ordered_unique_consecutive(
            parse_year_mentions(text, default_era=eff_era, exclude_contextual_mentions=True)
        )
        triggered, n_decades = _triggers_chaos(all_years)
        if triggered:
            seq = " -> ".join(format_signed_year(y) for y in all_years[:6])
            hits.append(
                f"scene jumps chaotically across {n_decades} decades ({seq})"
            )

    return hits


# ---------------------------------------------------------------------------
# Detectores pre-TTS de meta-comentarios de guion y solapamiento entre escenas
# ---------------------------------------------------------------------------


def detect_script_meta_commentary(text: str) -> list[str]:
    """Detecta meta-comentarios o resúmenes estructurales dentro de `narration_text`.

    Bloquea frases como 'this scene', 'this chapter', 'setting the stage',
    'in this section', 'introduces the' y sus equivalentes en español.
    """
    if not text or not text.strip():
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _SCRIPT_META_COMMENTARY_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            key = snippet.casefold()
            if snippet and key not in seen:
                seen.add(key)
                matches.append(snippet)
    return matches


def strip_script_meta_sentences(text: str) -> tuple[str, list[str]]:
    """Elimina oraciones que contengan meta-comentarios de guion como fallback determinista.

    Devuelve `(texto_limpio, meta_frases_encontradas)`. Si todas las oraciones contenían
    meta-comentarios, devuelve las frases detectadas sin vaciar el texto original.
    """
    if not text or not text.strip():
        return text, []
    found = detect_script_meta_commentary(text)
    if not found:
        return text, []

    cleaned_paragraphs: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para.strip()) if s.strip()]
        kept = [s for s in sentences if not detect_script_meta_commentary(s)]
        if kept:
            cleaned_paragraphs.append(" ".join(kept))

    if not cleaned_paragraphs:
        return text.strip(), found
    return "\n\n".join(cleaned_paragraphs), found


_ENTITY_MASK_SENTINEL = "\u241e"
CONSECUTIVE_OVERLAP_WARNING_THRESHOLD = 0.15
CONSECUTIVE_OVERLAP_BLOCKING_THRESHOLD = 0.30


@dataclass(frozen=True, slots=True)
class ConsecutiveSceneOverlap:
    """Solapamiento de n-gramas entre dos escenas consecutivas (warning 0.15–0.21, blocker >= 0.22)."""

    prev_scene_index: int
    scene_index: int
    overlap_ratio: float
    opening_overlap_ratio: float
    shared_count: int
    shared_ngrams: tuple[str, ...]
    severity: Literal["warning", "blocker"] = "blocker"


def collect_overlap_excluded_entities(
    *,
    story_bible: Any | None = None,
    fact_pack: Any | None = None,
    fact_sheet: Any | None = None,
    topic: str | None = None,
    extra_entities: Sequence[str] = (),
) -> list[str]:
    """Recopila entidades canónicas del tema (título, museos, lugares, entidades) a enmascarar antes de medir overlap."""
    raw: list[str] = []

    def _add(value: str | None) -> None:
        if not value or not isinstance(value, str):
            return
        cleaned = re.sub(r"\s+", " ", value).strip(" ,.;:()[]\"'’")
        if len(cleaned) < 3:
            return
        raw.append(cleaned)
        # Si es título con subtítulo ("The Antikythera Mechanism: ..."), incluir también la cabeza
        for sep in (":", "—", " - "):
            if sep in cleaned:
                head = cleaned.split(sep, 1)[0].strip()
                if len(head) >= 3:
                    raw.append(head)
                break
        # Quitar artículo inicial ("The Antikythera Mechanism" -> "Antikythera Mechanism")
        no_article = re.sub(r"^(?:the|a|an|el|la|los|las)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        if len(no_article) >= 3 and no_article != cleaned:
            raw.append(no_article)

    _add(topic)
    if story_bible is not None:
        _add(getattr(story_bible, "canonical_subject", None))
        loc = getattr(story_bible, "canonical_location", None)
        _add(loc)
        if isinstance(loc, str):
            for part in re.split(r"[,/]", loc):
                _add(part)
        for ent in getattr(story_bible, "canonical_entities", ()) or ():
            _add(str(ent))

    if fact_pack is not None:
        _add(getattr(fact_pack, "topic", None))
        _add(getattr(fact_pack, "source_title", None))
        for ent in getattr(fact_pack, "verified_entities", ()) or ():
            _add(str(ent))

    if fact_sheet is not None:
        _add(getattr(fact_sheet, "canonical_subject", None))
        for loc_attr in ("real_location", "exact_location"):
            loc_val = getattr(fact_sheet, loc_attr, None)
            _add(loc_val)
            if isinstance(loc_val, str):
                for part in re.split(r"[,/]", loc_val):
                    _add(part)
        for person in getattr(fact_sheet, "key_people", ()) or ():
            _add(str(person))
        for ent_obj in getattr(fact_sheet, "entities", ()) or ():
            _add(getattr(ent_obj, "name", None))

    for extra in extra_entities:
        _add(extra)

    dedup: list[str] = []
    seen: set[str] = set()
    for item in raw:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            dedup.append(item)
    dedup.sort(key=len, reverse=True)
    return dedup


def _mask_canonical_entities(text: str, excluded_entities: Sequence[str] = ()) -> str:
    """Enmascara entidades canónicas con un separador de segmento para no inflar n-gramas compartidos."""
    if not text or not excluded_entities:
        return text
    masked = text
    candidates = sorted(
        {re.sub(r"\s+", " ", str(e)).strip() for e in excluded_entities if str(e).strip() and len(str(e).strip()) >= 3},
        key=len,
        reverse=True,
    )
    for ent in candidates:
        pattern = re.compile(rf"(?<!\w){re.escape(ent)}(?!\w)", re.IGNORECASE)
        masked = pattern.sub(f" {_ENTITY_MASK_SENTINEL} ", masked)
    return masked


def _scene_content_ngrams(
    text: str,
    ngram_size: int = 3,
    *,
    excluded_entities: Sequence[str] = (),
) -> set[tuple[str, ...]]:
    masked = _mask_canonical_entities(text, excluded_entities) if excluded_entities else text
    segments = masked.split(_ENTITY_MASK_SENTINEL)
    grams: set[tuple[str, ...]] = set()
    for seg in segments:
        tokens = _WORD_TOKEN_RE.findall(seg.lower())
        if len(tokens) < ngram_size:
            continue
        for i in range(len(tokens) - ngram_size + 1):
            gram = tuple(tokens[i : i + ngram_size])
            content_hits = sum(
                1 for tok in gram if (len(tok) >= 3 or tok.isdigit()) and tok not in _GUARD_STOPWORDS
            )
            if content_hits >= 2:
                grams.add(gram)
    return grams


def detect_consecutive_scene_overlap(
    prev_text: str,
    curr_text: str,
    *,
    prev_scene_index: int = 1,
    scene_index: int = 2,
    ngram_size: int = 3,
    similarity_threshold: float = CONSECUTIVE_OVERLAP_BLOCKING_THRESHOLD,
    warning_threshold: float = CONSECUTIVE_OVERLAP_WARNING_THRESHOLD,
    opening_similarity_threshold: float = CONSECUTIVE_OVERLAP_BLOCKING_THRESHOLD,
    min_shared_ngrams: int = 3,
    opening_words: int = 80,
    excluded_entities: Sequence[str] = (),
) -> ConsecutiveSceneOverlap | None:
    """Detecta si una escena repite el contenido/introducción de la escena anterior mediante n-gram overlap.

    - Enmascara `excluded_entities` antes de extraer n-gramas para eliminar falsos positivos por entidades del tema.
    - `overlap >= similarity_threshold` (0.22 por defecto) -> `severity="blocker"`.
    - `warning_threshold <= overlap < similarity_threshold` (0.15–0.21) -> `severity="warning"` (no bloqueante).
    """
    if not prev_text or not curr_text:
        return None
    prev_grams = _scene_content_ngrams(prev_text, ngram_size=ngram_size, excluded_entities=excluded_entities)
    curr_grams = _scene_content_ngrams(curr_text, ngram_size=ngram_size, excluded_entities=excluded_entities)
    if not prev_grams or not curr_grams:
        return None

    shared = sorted(" ".join(g) for g in (prev_grams & curr_grams))
    overlap_ratio = len(shared) / min(len(prev_grams), len(curr_grams))

    curr_head_text = " ".join(curr_text.split()[:opening_words])
    curr_head_grams = _scene_content_ngrams(
        curr_head_text,
        ngram_size=ngram_size,
        excluded_entities=excluded_entities,
    )
    head_shared = sorted(" ".join(g) for g in (prev_grams & curr_head_grams)) if curr_head_grams else []
    opening_overlap_ratio = (len(head_shared) / len(curr_head_grams)) if curr_head_grams else 0.0

    min_count = max(2, min(min_shared_ngrams, 3))
    effective_full = overlap_ratio if len(shared) >= min_count else 0.0
    effective_head = opening_overlap_ratio if len(head_shared) >= min_count else 0.0
    effective_ratio = max(effective_full, effective_head)

    is_blocker = (effective_full >= similarity_threshold) or (effective_head >= opening_similarity_threshold)
    is_warning = (not is_blocker) and (effective_ratio >= warning_threshold)

    if not (is_blocker or is_warning):
        return None

    reported = tuple((head_shared if (effective_head > effective_full and head_shared) else shared)[:6])
    return ConsecutiveSceneOverlap(
        prev_scene_index=prev_scene_index,
        scene_index=scene_index,
        overlap_ratio=round(effective_ratio, 4),
        opening_overlap_ratio=round(opening_overlap_ratio, 4),
        shared_count=max(len(shared), len(head_shared)),
        shared_ngrams=reported,
        severity="blocker" if is_blocker else "warning",
    )


def detect_consecutive_scenes_overlaps(
    scene_texts: Sequence[str],
    *,
    ngram_size: int = 3,
    similarity_threshold: float = CONSECUTIVE_OVERLAP_BLOCKING_THRESHOLD,
    warning_threshold: float = CONSECUTIVE_OVERLAP_WARNING_THRESHOLD,
    opening_similarity_threshold: float = CONSECUTIVE_OVERLAP_BLOCKING_THRESHOLD,
    min_shared_ngrams: int = 3,
    opening_words: int = 80,
    excluded_entities: Sequence[str] = (),
) -> list[ConsecutiveSceneOverlap]:
    """Evalúa todos los pares consecutivos `(escena i, escena i+1)` buscando solapamiento de n-gramas."""
    overlaps: list[ConsecutiveSceneOverlap] = []
    for idx in range(len(scene_texts) - 1):
        hit = detect_consecutive_scene_overlap(
            scene_texts[idx],
            scene_texts[idx + 1],
            prev_scene_index=idx + 1,
            scene_index=idx + 2,
            ngram_size=ngram_size,
            similarity_threshold=similarity_threshold,
            warning_threshold=warning_threshold,
            opening_similarity_threshold=opening_similarity_threshold,
            min_shared_ngrams=min_shared_ngrams,
            opening_words=opening_words,
            excluded_entities=excluded_entities,
        )
        if hit is not None:
            overlaps.append(hit)
    return overlaps


# ---------------------------------------------------------------------------
# Anti-looping de aperturas, guard de entidades contra FactPack, citas y pulp
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepeatedSceneOpening:
    """Detecta que una escena abre con >60% de similitud respecto de una escena anterior."""

    prev_scene_index: int
    scene_index: int
    similarity_ratio: float
    match_kind: Literal["first_sentence", "opening_tokens"]
    prev_opening: str
    curr_opening: str


def _normalize_ascii_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.casefold()


def _opening_tokens(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(_normalize_ascii_lower(text))


def _first_sentence_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    parts = _SENTENCE_SPLIT_RE.split(stripped, maxsplit=1)
    return parts[0].strip()


def _token_sequence_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    seq_ratio = SequenceMatcher(None, tokens_a, tokens_b).ratio()
    counter_a = Counter(tokens_a)
    counter_b = Counter(tokens_b)
    overlap = sum((counter_a & counter_b).values())
    bag_ratio = overlap / max(len(tokens_a), len(tokens_b))
    return max(seq_ratio, bag_ratio)


def scene_text_similarity(text_a: str, text_b: str) -> float:
    """Calcula similitud global normalizada (0.0–1.0) entre dos escenas para detectar clonado literal."""
    if not text_a or not text_b:
        return 0.0
    norm_a = " ".join(_opening_tokens(text_a))
    norm_b = " ".join(_opening_tokens(text_b))
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    return round(SequenceMatcher(None, norm_a, norm_b).ratio(), 4)


def detect_repeated_scene_opening(
    prev_text: str,
    curr_text: str,
    *,
    prev_scene_index: int = 1,
    scene_index: int = 2,
    threshold: float = 0.70,
    prefix_tokens: int = 10,
) -> RepeatedSceneOpening | None:
    """Bloquea si la 1.ª oración o los primeros 8-10 tokens normalizados coinciden en >= threshold (0.70)."""
    if not prev_text or not curr_text:
        return None

    prev_sent = _first_sentence_text(prev_text)
    curr_sent = _first_sentence_text(curr_text)
    prev_sent_toks = _opening_tokens(prev_sent)
    curr_sent_toks = _opening_tokens(curr_sent)

    sent_ratio = (
        _token_sequence_similarity(prev_sent_toks, curr_sent_toks)
        if len(prev_sent_toks) >= 4 and len(curr_sent_toks) >= 4
        else 0.0
    )

    prev_all_toks = _opening_tokens(prev_text)
    curr_all_toks = _opening_tokens(curr_text)
    win = max(8, min(prefix_tokens, len(prev_all_toks), len(curr_all_toks)))
    prefix_ratio = (
        _token_sequence_similarity(prev_all_toks[:win], curr_all_toks[:win])
        if len(prev_all_toks) >= 6 and len(curr_all_toks) >= 6
        else 0.0
    )

    if sent_ratio < threshold and prefix_ratio < threshold:
        return None

    if sent_ratio >= prefix_ratio:
        return RepeatedSceneOpening(
            prev_scene_index=prev_scene_index,
            scene_index=scene_index,
            similarity_ratio=round(sent_ratio, 4),
            match_kind="first_sentence",
            prev_opening=prev_sent[:160],
            curr_opening=curr_sent[:160],
        )
    return RepeatedSceneOpening(
        prev_scene_index=prev_scene_index,
        scene_index=scene_index,
        similarity_ratio=round(prefix_ratio, 4),
        match_kind="opening_tokens",
        prev_opening=" ".join(prev_all_toks[:win]),
        curr_opening=" ".join(curr_all_toks[:win]),
    )


def detect_repeated_scene_openings(
    scene_texts: Sequence[str],
    *,
    threshold: float = 0.70,
    prefix_tokens: int = 10,
) -> list[RepeatedSceneOpening]:
    """Compara la apertura de cada escena i contra TODAS las escenas anteriores j < i."""
    findings: list[RepeatedSceneOpening] = []
    for curr_idx in range(1, len(scene_texts)):
        best_hit: RepeatedSceneOpening | None = None
        for prev_idx in range(curr_idx):
            hit = detect_repeated_scene_opening(
                scene_texts[prev_idx],
                scene_texts[curr_idx],
                prev_scene_index=prev_idx + 1,
                scene_index=curr_idx + 1,
                threshold=threshold,
                prefix_tokens=prefix_tokens,
            )
            if hit is not None and (best_hit is None or hit.similarity_ratio > best_hit.similarity_ratio):
                best_hit = hit
        if best_hit is not None:
            findings.append(best_hit)
    return findings


@dataclass(frozen=True, slots=True)
class UnverifiedEntityFinding:
    """Nombre propio de persona detectado fuera de `fact_pack.verified_entities`."""

    entity: str
    location: Literal["chapter_title", "narration_text"]
    context: str


_PERSON_CANDIDATE_RE = re.compile(
    r"\b([A-ZÀ-Ý][a-zà-ÿ'’-]{1,22}"
    r"(?:\s+(?:(?:de|da|di|del|della|van|von|der|den|la|le)\s+)?"
    r"[A-ZÀ-Ý][a-zà-ÿ'’-]{1,22}){1,3})\b"
)

_PERSON_LEADING_NON_NAMES = frozenset(
    {
        "in", "on", "at", "by", "for", "from", "with", "into", "after", "before",
        "during", "however", "although", "while", "when", "where", "since", "until",
        "within", "through", "amidst", "among", "according", "including", "near",
        "off", "under", "over", "about", "around", "recognizing", "realizing",
        "discovered", "found", "examined", "published", "over", "each", "these",
        "this", "that", "those", "one", "some", "many", "most", "now", "as",
        "and", "but", "yet", "still", "even", "here", "there", "the", "a", "an",
        "its", "his", "her", "their", "our", "initial", "detailed", "modern",
        "historical", "ancient", "early", "late", "further", "later", "final",
    }
)

_NON_PERSON_PHRASE_TOKENS = frozenset(
    {
        "sea", "ocean", "island", "islands", "museum", "university", "institute",
        "academy", "college", "library", "archive", "archives", "ministry",
        "department", "empire", "kingdom", "republic", "century", "era", "age",
        "period", "war", "battle", "expedition", "mechanism", "device", "computer",
        "calendar", "cycle", "shipwreck", "wreck", "coast", "bay", "gulf", "strait",
        "river", "lake", "mountain", "mountains", "valley", "desert", "forest",
        "harbor", "harbour", "port", "city", "town", "street", "square", "palace",
        "temple", "church", "cathedral", "basilica", "bridge", "tower", "castle",
        "fort", "park", "station", "hotel", "hospital", "prison", "court",
        "council", "committee", "society", "foundation", "project", "program",
        "research", "team", "group", "greece", "greek", "hellenistic", "roman",
        "byzantine", "mediterranean", "aegean", "atlantic", "pacific", "european",
        "american", "british", "french", "german", "italian", "spanish", "egyptian",
        "world", "national", "royal", "archaeological", "scientific", "astronomical",
        "solar", "lunar", "olympic", "corinthian", "athenian", "spartan", "macedonian",
        "ptolemaic", "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "sunday", "spring", "summer",
        "autumn", "winter", "north", "south", "east", "west", "core", "mystery",
        "discovery", "analysis", "context", "significance", "design", "components",
        "interpretations", "symbol", "ingenuity", "function", "examination",
        "investigation", "evidence", "theories", "legacy", "athens", "antikythera",
        "rhodes", "syracuse", "paris", "london", "rome", "berlin", "nuremberg",
        "brazil", "egypt", "france", "germany", "italy", "spain", "england",
        "bronze", "gold", "silver", "iron", "copper", "stone", "wood", "wooden",
        "gear", "gears", "wheel", "wheels", "dial", "dials", "fragment", "fragments",
        "artifact", "artifacts", "artefact", "artefacts", "recovery", "voyage",
        "wreckage", "depths", "secret", "secrets", "hidden", "lost", "first",
        "last", "second", "third", "new", "old", "great", "dark", "deep", "silent",
        "forgotten", "unknown", "unexplained", "strange", "true", "real", "shadow",
        "shadows", "light", "night", "dawn", "dusk", "storm", "fog", "mist", "water",
        "waters", "fire", "ice", "snow", "mask", "masks", "lead", "letter", "letters",
        "note", "notes", "map", "maps", "chart", "charts", "log", "logs", "file",
        "files", "case", "trail", "path", "road", "door", "room", "hall", "box",
        "chest", "coin", "coins", "helmet", "crown", "sword", "ship", "boat",
        "vessel", "crew", "diver", "divers", "captain", "king", "queen", "prince",
        "emperor", "pharaoh", "oracle", "eclipse", "eclipses", "star", "stars",
        "moon", "sun", "planet", "planets", "sky", "heavens", "time", "clock",
        "clockwork", "engine", "machine", "instrument", "tool", "code", "script",
        "inscription", "inscriptions", "text", "book", "scroll", "manuscript",
        "record", "records", "report", "reports", "study", "theory", "debate",
        "answer", "question", "truth", "aftermath", "origin", "origins", "birth",
        "rise", "fall", "collapse", "decline", "death", "end", "fate", "return",
        "search", "hunt", "quest", "journey", "crossing", "arrival", "departure",
        "disappearance", "vanishing", "custody", "cellar", "attack",
    }
)

_CHAPTER_TITLE_COMMON_DOC_WORDS = frozenset(
    {
        "key", "discoveries", "discovery", "analysis", "historical", "context",
        "modern", "ancient", "research", "legacy", "origins", "findings",
        "mystery", "evidence", "secret", "hidden", "early", "initial", "final",
        "first", "last", "rise", "fall", "lost", "great", "new", "scientific",
        "technological", "detailed", "overview", "conclusion", "introduction",
        "chapter", "part", "the", "of", "in", "and",
    }
)

_PERSON_HONORIFICS = frozenset(
    {
        "sir", "dr", "prof", "professor", "king", "queen", "emperor",
        "lord", "lady", "saint", "st", "mr", "mrs", "ms",
    }
)

_PERSON_LEADING_ROLE_WORDS = frozenset(
    {
        "archaeologist", "historian", "curator", "researcher", "scholar",
        "professor", "doctor", "scientist", "diver", "captain", "physicist",
        "astronomer", "mathematician", "engineer", "investigator", "detective",
        "inspector", "director", "author", "writer", "king", "queen", "emperor",
        "lord", "lady", "saint", "st", "dr", "prof", "mr", "mrs", "ms", "sir",
    }
)

_POSSESSIVE_SUFFIX_RE = re.compile(r"(?:['’]s\b|(?<=s)['’](?!\w))", re.IGNORECASE)

_CHAPTER_TITLE_PERSON_PREFIX_RE = re.compile(
    r"(?:\bby|\bdr\.?|\bprof\.?|\bmr\.?|\bmrs\.?|\bms\.?|\bsir|"
    r"\barchaeologist|\bhistorian|\bcurator|\bresearcher|\bscholar|"
    r"\bprofessor|\bdoctor|\bscientist|\bking|\bqueen|\bemperor|"
    r"\bcaptain|\bdiver|\bphysicist|\bastronomer)\s+$",
    re.IGNORECASE,
)

_NARRATION_PERSON_ROLE_PREFIX_RE = re.compile(
    r"\b(?:archaeologist|historian|curator|researcher|scholar|professor|doctor|"
    r"dr\.?|prof\.?|scientist|diver|captain|physicist|astronomer|mathematician|"
    r"engineer|investigator|detective|inspector|director|author|writer|"
    r"king|queen|emperor)\s+$",
    re.IGNORECASE,
)

_NARRATION_PERSON_ACTION_SUFFIX_RE = re.compile(
    r"^(?:['’]s\b|\s+(?:(?:also|later|famously|allegedly|first|subsequently|then|eventually)\s+)?"
    r"(?:argued|argues|discovered|discovers|claimed|claims|noted|notes|"
    r"explained|explains|wrote|writes|examined|examines|published|publishes|"
    r"concluded|concludes|found|finds|said|says|believed|believes|"
    r"reported|reports|stated|states|studied|studies|analyzed|analysed|"
    r"proposed|suggested|theorized|hypothesized|identified)\b)",
    re.IGNORECASE,
)

_NAME_PARTICLES = frozenset({"de", "da", "di", "del", "della", "van", "von", "der", "den", "la", "le", "of", "the"})


def normalize_person_entity_name(raw: str) -> str:
    """Normaliza un nombre propio eliminando posesivos ('s, ’s, s'), puntuación y títulos/honoríficos."""
    norm = _normalize_ascii_lower(str(raw or ""))
    norm = _POSSESSIVE_SUFFIX_RE.sub("", norm)
    norm = re.sub(r"[^\w\s-]", " ", norm)
    tokens = [tok for tok in norm.split() if tok]
    while tokens and tokens[0].rstrip(".") in _PERSON_HONORIFICS:
        tokens.pop(0)
    return " ".join(tokens).strip()


def _normalize_entity_tokens(entity: str) -> list[str]:
    norm = normalize_person_entity_name(entity)
    return [
        tok
        for tok in _WORD_TOKEN_RE.findall(norm)
        if tok and tok not in _NAME_PARTICLES and tok not in _PERSON_HONORIFICS
    ]


def _is_entity_verified(
    candidate: str,
    verified_entities_norm: Sequence[tuple[str, set[str]]],
    *,
    fact_pack_corpus_norm: str = "",
) -> bool:
    cand_norm = normalize_person_entity_name(candidate)
    cand_tokens = set(_normalize_entity_tokens(candidate))
    if not cand_norm or not cand_tokens:
        return True
    for ver_norm, ver_tokens in verified_entities_norm:
        if not ver_norm:
            continue
        if cand_norm == ver_norm:
            return True
        if re.search(rf"\b{re.escape(cand_norm)}\b", ver_norm):
            return True
        if len(ver_tokens) >= 2 and re.search(rf"\b{re.escape(ver_norm)}\b", cand_norm):
            return True
        # Todos los tokens significativos del candidato aparecen en la MISMA entidad verificada
        # (ej. "Derek Price" coincide con "Derek de Solla Price", pero "Marie Thymara Rãe" no coincide con "Marie Curie")
        if ver_tokens and cand_tokens.issubset(ver_tokens):
            return True
        if len(ver_tokens) >= 2 and ver_tokens.issubset(cand_tokens):
            return True
    if fact_pack_corpus_norm and re.search(rf"\b{re.escape(cand_norm)}\b", fact_pack_corpus_norm):
        return True
    return False


def _clean_person_candidate(raw: str) -> tuple[str | None, bool]:
    stripped = _POSSESSIVE_SUFFIX_RE.sub("", raw.strip(" ,.;:()[]\"'’")).strip(" ,.;:()[]\"'’")
    words = stripped.split()
    had_leading_role = False
    while words:
        first_norm = _normalize_ascii_lower(words[0]).rstrip(".")
        if first_norm in _PERSON_LEADING_ROLE_WORDS:
            had_leading_role = True
            words.pop(0)
        elif first_norm in _PERSON_LEADING_NON_NAMES:
            words.pop(0)
        else:
            break
    if len(words) < 2:
        return None, had_leading_role
    norm_words = [_normalize_ascii_lower(w) for w in words]
    if any(w in _NON_PERSON_PHRASE_TOKENS for w in norm_words):
        return None, had_leading_role
    # Al menos dos palabras sustantivas (sin contar partículas) de longitud >= 2
    substantive = [w for w in norm_words if w not in _NAME_PARTICLES]
    if len(substantive) < 2 or any(len(w) < 2 for w in substantive):
        return None, had_leading_role
    return " ".join(words), had_leading_role


_CHAPTER_TITLE_BY_AUTHOR_RE = re.compile(
    r"\bby\s+([A-ZÀ-Ý][a-zà-ÿ-]+(?:\s+(?:(?:de|da|di|del|della|van|von|der|den|la|le)\s+)?[A-ZÀ-Ý][a-zà-ÿ-]+)+)(?:['’]s)?\b"
)

_CHAPTER_TITLE_EXPLICIT_PERSON_TITLE_RE = re.compile(
    r"\b(?:Dr\.?|Prof\.?|Professor|Archaeologist|Historian|Curator|King|Emperor|Pharaoh)\s+"
    r"([A-ZÀ-Ý][a-zà-ÿ-]+(?:\s+(?:(?:de|da|di|del|della|van|von|der|den|la|le)\s+)?[A-ZÀ-Ý][a-zà-ÿ-]+)*)(?:['’]s)?\b"
)


def detect_unverified_person_entities(
    text: str,
    verified_entities: Sequence[str],
    *,
    chapter_title: str | None = None,
    extra_allowed: Sequence[str] = (),
    fact_pack: Any = None,
    fact_pack_text: str | None = None,
) -> list[UnverifiedEntityFinding]:
    """Detecta nombres propios de personas ausentes de `fact_pack.verified_entities`.

    - Normaliza ambos lados eliminando sufijos posesivos (`'s`, `’s`, `s'`), puntuación y
      títulos/honoríficos (`Sir`, `Dr.`, `Prof.`, `Professor`, `King`, `Queen`, `Emperor`,
      `Lord`, `Lady`, `Saint`, `St.`), con comparación case-insensitive y coincidencia parcial válida.
    - Verifica además si el nombre normalizado aparece literalmente en el texto fuente crudo
      de `fact_pack` antes de declararlo inventado.
    - En `chapter_title`: SIN heurísticas de Title Case ni `<Word>'s` sobre sustantivos inanimados.
      Solo dispara si aparece un patrón inequívoco de autoría (`by <Nombre Apellido>`) o un título
      explícito de persona (`Dr.`, `Prof.`, `Professor`, `Archaeologist`, `Historian`, `Curator`,
      `King`, `Emperor`, `Pharaoh`) seguido de nombre propio.
    - En `narration_text`: restringe la detección a contextos reales de persona
      (precedidos por rol/título o seguidos de posesivo/verbo de atribución o acción humana).
    """
    all_verified = [e for e in (*verified_entities, *extra_allowed) if e and str(e).strip()]
    corpus_parts: list[str] = []
    if fact_pack is not None:
        corpus_parts.append(_collect_fact_pack_corpus(fact_pack))
    if fact_pack_text:
        corpus_parts.append(str(fact_pack_text))
    raw_corpus = " ".join(p for p in corpus_parts if p)
    fact_pack_corpus_norm = (
        re.sub(
            r"\s+",
            " ",
            re.sub(r"[^\w\s-]", " ", _POSSESSIVE_SUFFIX_RE.sub("", _normalize_ascii_lower(raw_corpus))),
        ).strip()
        if raw_corpus
        else ""
    )

    if not all_verified and not fact_pack_corpus_norm:
        return []

    verified_norm: list[tuple[str, set[str]]] = [
        (normalize_person_entity_name(str(e)), set(_normalize_entity_tokens(str(e))))
        for e in all_verified
    ]

    findings: list[UnverifiedEntityFinding] = []
    seen_keys: set[tuple[str, str]] = set()

    # 1) Revisión estricta de chapter_title (solo patrones inequívocos de autoría o título de persona)
    if chapter_title and chapter_title.strip():
        for pattern in (_CHAPTER_TITLE_BY_AUTHOR_RE, _CHAPTER_TITLE_EXPLICIT_PERSON_TITLE_RE):
            for match in pattern.finditer(chapter_title):
                raw_name = _POSSESSIVE_SUFFIX_RE.sub(
                    "", match.group(1).strip(" ,.;:()[]\"'’")
                ).strip(" ,.;:()[]\"'’")
                if not raw_name:
                    continue
                if _is_entity_verified(
                    raw_name,
                    verified_norm,
                    fact_pack_corpus_norm=fact_pack_corpus_norm,
                ):
                    continue
                key = ("chapter_title", normalize_person_entity_name(raw_name))
                if key not in seen_keys:
                    seen_keys.add(key)
                    findings.append(
                        UnverifiedEntityFinding(
                            entity=raw_name,
                            location="chapter_title",
                            context=chapter_title.strip()[:120],
                        )
                    )

    # 2) Revisión en narration_text restringida a contextos reales de persona
    if text and text.strip():
        for match in _PERSON_CANDIDATE_RE.finditer(text):
            raw_match = match.group(1)
            had_possessive = bool(_POSSESSIVE_SUFFIX_RE.search(raw_match))
            cleaned, had_leading_role = _clean_person_candidate(raw_match)
            if not cleaned:
                continue
            if _is_entity_verified(
                cleaned,
                verified_norm,
                fact_pack_corpus_norm=fact_pack_corpus_norm,
            ):
                continue
            prefix_before = text[max(0, match.start() - 40) : match.start()]
            suffix_after = text[match.end() : min(len(text), match.end() + 45)]
            has_person_context = (
                had_leading_role
                or had_possessive
                or bool(_NARRATION_PERSON_ROLE_PREFIX_RE.search(prefix_before))
                or bool(_NARRATION_PERSON_ACTION_SUFFIX_RE.match(suffix_after))
            )
            if not has_person_context:
                continue
            norm_key = normalize_person_entity_name(cleaned)
            key = ("narration_text", norm_key)
            if key not in seen_keys:
                seen_keys.add(key)
                snippet = text[max(0, match.start() - 45) : min(len(text), match.end() + 55)].strip()
                findings.append(
                    UnverifiedEntityFinding(
                        entity=cleaned,
                        location="narration_text",
                        context=re.sub(r"\s+", " ", snippet)[:140],
                    )
                )

    return findings


_LONG_SINGLE_QUOTE_RE = re.compile(r"(?<!\w)'([^'\n]{35,350})'(?!\w)")
_DOUBLE_QUOTE_CONTENT_RE = re.compile(r'["“«]([^"”»\n]{20,350})["”»]')
_TYPOGRAPHIC_DOUBLE_QUOTES_TRANS = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
    }
)
_TYPOGRAPHIC_SINGLE_QUOTES_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
    }
)
_SHORT_LABEL_CONTEXT_PREFIX_RE = re.compile(
    r"\b(?:marked|labeled|labelled|stamped|inscribed|printed|stenciled|stencilled|"
    r"reading|reads|bearing|tagged|bearing\s+the\s+(?:words?|name|mark|code|label|inscription)|"
    r"laundry\s+mark|dry[- ]cleaning\s+mark|code|tag|label|inscription)\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_SHORT_LABEL_CONTEXT_SUFFIX_RE = re.compile(
    r"^\s*(?:printed|stamped|inscribed|written|stenciled|stencilled|sewn|stitched|marked)\b",
    re.IGNORECASE,
)


def _normalize_quotes_for_parsing(text: str) -> str:
    return text.translate(_TYPOGRAPHIC_DOUBLE_QUOTES_TRANS).translate(_TYPOGRAPHIC_SINGLE_QUOTES_TRANS)


def detect_unbalanced_quotes(text: str) -> list[str]:
    """Detecta párrafos con número impar de comillas dobles (`\"`) tras normalizar comillas tipográficas."""
    if not text:
        return []
    normalized = _normalize_quotes_for_parsing(text)
    issues: list[str] = []
    paragraphs = [p for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    for p_idx, para in enumerate(paragraphs, start=1):
        count = para.count('"')
        if count % 2 != 0:
            issues.append(
                f"unbalanced_quote: paragraph {p_idx} has an odd number of double quotes ({count})"
            )
    return issues


def _extract_safe_single_quoted_speech(paragraph: str) -> list[str]:
    """Extrae solo citas directas largas entre comillas simples sin colisionar con apóstrofes/posesivos."""
    if "'" not in paragraph:
        return []
    # Enmascarar apóstrofes intra-palabra (man's, don't, curator's), posesivos plurales (trousers')
    # y elisiones de décadas ('48) para que nunca se confundan con delimitadores de citas.
    chars = list(paragraph)
    n = len(chars)
    for idx, ch in enumerate(chars):
        if ch != "'":
            continue
        prev_ch = chars[idx - 1] if idx > 0 else ""
        next_ch = chars[idx + 1] if idx + 1 < n else ""
        # Contracción o posesivo intra-palabra: man's, don't, O'Brien
        if prev_ch.isalnum() and next_ch.isalnum():
            chars[idx] = "\x00"
            continue
        # Posesivo plural: trousers', detectives'
        if prev_ch in ("s", "S") and idx >= 2 and chars[idx - 2].isalpha() and (not next_ch or not next_ch.isalnum()):
            chars[idx] = "\x00"
            continue
        # Elisión de año/década: '48, '70s
        if (not prev_ch or not prev_ch.isalnum()) and next_ch.isdigit():
            chars[idx] = "\x00"
            continue

    masked = "".join(chars)
    positions = [i for i, ch in enumerate(masked) if ch == "'"]
    if len(positions) < 2 or len(positions) % 2 != 0:
        return []

    quotes: list[str] = []
    for k in range(0, len(positions), 2):
        start, end = positions[k], positions[k + 1]
        prev_before_open = paragraph[start - 1] if start > 0 else ""
        first_inside = paragraph[start + 1] if start + 1 < end else ""
        last_inside = paragraph[end - 1] if end - 1 > start else ""
        next_after_close = paragraph[end + 1] if end + 1 < n else ""

        # Exigir límites estrictos de cita directa en inglés (apertura tras espacio/inicio/puntuación,
        # interior iniciado en mayúscula y cierre tras puntuación final de oración o palabra).
        if prev_before_open and prev_before_open not in " \t([—–:,":
            continue
        if not first_inside.isupper():
            continue
        if last_inside not in ".!?" and not last_inside.isalnum():
            continue
        if next_after_close and next_after_close not in " \t,.;:!?])—–":
            continue

        raw_quote = paragraph[start + 1 : end].strip()
        if len(raw_quote.split()) >= 6:
            quotes.append(raw_quote)
    return quotes


def _collect_fact_pack_corpus(fact_pack: Any) -> str:
    if fact_pack is None:
        return ""
    parts: list[str] = [
        str(getattr(fact_pack, "topic", "") or ""),
        str(getattr(fact_pack, "source_title", "") or ""),
        str(getattr(fact_pack, "verified_summary", "") or ""),
    ]
    for item in getattr(fact_pack, "verified_timeline", ()) or ():
        parts.append(f"{getattr(item, 'date', '')} {getattr(item, 'event', '')}")
    for ent in getattr(fact_pack, "verified_entities", ()) or ():
        parts.append(str(ent))
    for fact in getattr(fact_pack, "key_facts", ()) or ():
        parts.append(str(fact))
    for quote in getattr(fact_pack, "verified_quotes", ()) or ():
        parts.append(str(quote))
    return " ".join(p for p in parts if p)


def detect_unverified_quotes_against_fact_pack(
    text: str,
    fact_pack: Any,
) -> list[str]:
    """Detecta citas textuales inventadas entre comillas que no existen en `fact_pack`.

    - Normaliza primero comillas tipográficas (`“ ”` -> `"`).
    - Verifica paridad de comillas dobles por párrafo: si es impar, reporta `unbalanced_quote`
      en vez de emparejar el cierre de una etiqueta con la apertura de la siguiente.
    - Extrae pares exactos de comillas dobles (consumiendo etiquetas cortas `<= 4` palabras
      y validándolas contra el corpus de `fact_pack` sin exigir comillas literales en el brief).
    - Para comillas simples, exige límites estrictos sin colisión con apóstrofes/posesivos.
    """
    if not text or fact_pack is None:
        return []
    normalized_text = _normalize_quotes_for_parsing(text)
    corpus_norm = re.sub(r"\W+", " ", _normalize_ascii_lower(_collect_fact_pack_corpus(fact_pack))).strip()
    verified_quotes_norm = [
        re.sub(r"\W+", " ", _normalize_ascii_lower(str(q))).strip()
        for q in (getattr(fact_pack, "verified_quotes", ()) or ())
        if str(q).strip()
    ]

    fabricated: list[str] = []
    seen: set[str] = set()

    def _is_verified_in_fact_pack(q_norm: str) -> bool:
        if not q_norm:
            return True
        if any(q_norm in v or v in q_norm for v in verified_quotes_norm):
            return True
        if q_norm in corpus_norm:
            return True
        return False

    paragraphs = [p for p in re.split(r"\n\s*\n", normalized_text) if p.strip()]
    for p_idx, para in enumerate(paragraphs, start=1):
        # 1) Comillas dobles: verificar paridad antes de emparejar
        dquote_positions = [i for i, ch in enumerate(para) if ch == '"']
        if len(dquote_positions) % 2 != 0:
            msg = f"unbalanced_quote: paragraph {p_idx} has an odd number of double quotes ({len(dquote_positions)})"
            if msg not in seen:
                seen.add(msg)
                fabricated.append(msg)
        else:
            for k in range(0, len(dquote_positions), 2):
                start, end = dquote_positions[k], dquote_positions[k + 1]
                raw_quote = para[start + 1 : end].strip()
                if not raw_quote:
                    continue
                words = raw_quote.split()
                q_norm = re.sub(r"\W+", " ", _normalize_ascii_lower(raw_quote)).strip()
                if not q_norm:
                    continue

                if len(words) <= 4:
                    # Etiqueta corta, inscripción, código o nombre propio: validar contra corpus de fact_pack
                    # sin exigir comillas literales en el brief.
                    if _is_verified_in_fact_pack(q_norm):
                        continue
                    prefix_ctx = para[max(0, start - 50) : start]
                    suffix_ctx = para[end + 1 : min(len(para), end + 35)]
                    is_code_or_label = (
                        any(ch.isdigit() for ch in raw_quote)
                        or bool(_SHORT_LABEL_CONTEXT_PREFIX_RE.search(prefix_ctx))
                        or bool(_SHORT_LABEL_CONTEXT_SUFFIX_RE.search(suffix_ctx))
                    )
                    if is_code_or_label and q_norm not in seen:
                        seen.add(q_norm)
                        fabricated.append(raw_quote[:160])
                    continue

                if len(words) < 6:
                    continue
                if _is_verified_in_fact_pack(q_norm):
                    continue
                if q_norm not in seen:
                    seen.add(q_norm)
                    fabricated.append(raw_quote[:160])

        # 2) Comillas simples: solo citas directas largas sin colisión con apóstrofes/posesivos
        for raw_single in _extract_safe_single_quoted_speech(para):
            q_norm = re.sub(r"\W+", " ", _normalize_ascii_lower(raw_single)).strip()
            if not q_norm or _is_verified_in_fact_pack(q_norm):
                continue
            if q_norm not in seen:
                seen.add(q_norm)
                fabricated.append(raw_single[:160])

    return fabricated


_TECH_QUANTITY_CLAIM_RE = re.compile(
    r"\b(?:over\s+|more\s+than\s+|at\s+least\s+|nearly\s+|about\s+|approximately\s+)?"
    r"(\d{1,3}(?:,\d{3})+|\d{2,})\s+(?:interlocking\s+|meshing\s+|bronze\s+|metal\s+|intricate\s+)?"
    r"(gears?|parts?|components?|pieces?|teeth|fragments?|dials?|waterwheels?|levers?|wheels?|pulleys?)\b",
    re.IGNORECASE,
)

_ALIEN_MECHANISM_TERMS: tuple[str, ...] = (
    "waterwheel",
    "waterwheels",
    "steam engine",
    "steam-powered",
    "pendulum clock",
    "catacombs",
    "crypt",
    "crypts",
)


def detect_fact_pack_contradictions(
    text: str,
    fact_pack: Any,
) -> list[str]:
    """Detecta cifras técnicas o mecanismos ajenos/contradictorios respecto del `fact_pack`."""
    if not text or fact_pack is None:
        return []
    corpus = _collect_fact_pack_corpus(fact_pack)
    corpus_lower = _normalize_ascii_lower(corpus)
    corpus_numbers = {n.replace(",", "") for n in re.findall(r"\b\d+(?:,\d{3})*\b", corpus)}

    violations: list[str] = []
    seen: set[str] = set()

    for match in _TECH_QUANTITY_CLAIM_RE.finditer(text):
        num_str = match.group(1).replace(",", "")
        unit = match.group(2).lower()
        if num_str not in corpus_numbers:
            msg = f"Unverified numeric/mechanism claim '{match.group(0)}' (number {match.group(1)} for '{unit}' not in fact_pack)"
            key = msg.casefold()
            if key not in seen:
                seen.add(key)
                violations.append(msg)

    text_lower = _normalize_ascii_lower(text)
    for term in _ALIEN_MECHANISM_TERMS:
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text_lower) and not re.search(
            rf"(?<!\w){re.escape(term)}(?!\w)", corpus_lower
        ):
            msg = f"Alien mechanism/setting term '{term}' not present in fact_pack"
            key = msg.casefold()
            if key not in seen:
                seen.add(key)
                violations.append(msg)

    return violations


_PULP_FICTIONALIZATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\beyes?\s+(?:sparkled|glinted|widened|gleamed|shone)\b",
        r"\btattered\s+(?:coat|cloak|jacket|clothes)\b",
        r"\bwearing\s+a\s+flashlight\b",
        r"\bscent\s+of\s+decay\b",
        r"\bthick\s+with\s+the\s+scent\s+of\b",
        r"\b(?:could\s+almost\s+hear|can\s+almost\s+hear)\s+the\s+(?:whispers|echoes)\b",
        r"\bfelt\s+a\s+sense\s+of\s+(?:awe|excitement|wonder|dread)\b",
        r"\bair\s+was\s+heavy\s+with\s+the\s+weight\s+of\b",
    )
)


def detect_pulp_fictionalization(text: str) -> list[str]:
    """Detecta narración novelada/pulp prohibida en documentales objetivos (`archive_documentary`)."""
    if not text or not text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _PULP_FICTIONALIZATION_PATTERNS:
        for match in pat.finditer(text):
            val = match.group(0).strip()
            key = val.casefold()
            if val and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


# ---------------------------------------------------------------------------
# Hard Fact Partitioning (`scope_leak`), `duplicate_sentence` y aperturas
# ---------------------------------------------------------------------------

DUPLICATE_SENTENCE_MIN_WORDS = 10
DUPLICATE_SENTENCE_SIMILARITY_THRESHOLD = 0.70

_SCENE1_IN_DIGIT_OPENING_RE = re.compile(r"^\s*In\s+(?:the\s+)?\d", re.IGNORECASE)
_SCENE1_ENCYCLOPEDIC_DEF_RE = re.compile(
    r"^\s*(?:The\s+)?[A-ZÀ-Ý][^.,!?]{2,55}\s+(?:is|was)\s+(?:an?|the)\s+"
    r"(?:ancient|historical|famous|well-known|greek|roman|mechanical|archaeological|"
    r"medieval|mysterious|remarkable|notable|prominent|major|significant)\b",
    re.IGNORECASE,
)
_SCENE_IN_PERIOD_OPENING_RE = re.compile(
    r"^\s*In\s+(?:the\s+)?(?:\d{1,4}|early|late|"
    r"(?:spring|summer|autumn|fall|winter)\s+of\s+\d{1,4}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(?:of\s+)?\d{1,4})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ScopeLeakIssue:
    """Fuga de alcance: Escena `i` menciona un año exclusivo asignado a una escena posterior `j > i`."""

    scene_index: int
    leaked_year: str
    owner_scene_index: int
    reason: str


def _format_signed_year_label(year: int) -> str:
    return f"{abs(year)} BC" if year < 0 else str(year)


def detect_scene_scope_leak(
    scene_text: str,
    *,
    scene_index: int,
    scene_assigned_years: dict[int, Sequence[str]],
) -> list[ScopeLeakIssue]:
    """Bloquea si la Escena `i` menciona años exclusivos asignados a escenas posteriores (`j > i`)."""
    if not scene_text or not scene_text.strip() or not scene_assigned_years:
        return []

    own_and_prior_years: set[int] = set()
    for idx, year_labels in scene_assigned_years.items():
        if idx <= scene_index:
            for lbl in year_labels:
                own_and_prior_years.update(extract_signed_years(str(lbl)))

    future_year_owner: dict[int, int] = {}
    for idx in sorted(scene_assigned_years):
        if idx <= scene_index:
            continue
        for lbl in scene_assigned_years[idx]:
            for yr in extract_signed_years(str(lbl)):
                if yr not in own_and_prior_years and yr not in future_year_owner:
                    future_year_owner[yr] = idx

    if not future_year_owner:
        return []

    issues: list[ScopeLeakIssue] = []
    seen_years: set[int] = set()
    for yr in extract_signed_years(scene_text):
        if yr in future_year_owner and yr not in seen_years:
            seen_years.add(yr)
            owner_idx = future_year_owner[yr]
            yr_label = _format_signed_year_label(yr)
            issues.append(
                ScopeLeakIssue(
                    scene_index=scene_index,
                    leaked_year=yr_label,
                    owner_scene_index=owner_idx,
                    reason=(
                        f"Scene {scene_index} mentions year '{yr_label}', which is exclusively assigned "
                        f"to later Scene {owner_idx} (scope_leak). Remove '{yr_label}' and all events "
                        f"reserved for Scene {owner_idx}."
                    ),
                )
            )
    return issues


@dataclass(frozen=True, slots=True)
class DuplicateSentenceIssue:
    """Oración (>= 10 palabras) duplicada dentro de la misma escena o respecto de una escena previa."""

    scene_index: int
    origin_scene_index: int
    sentence: str
    origin_sentence: str
    similarity: float
    within_same_scene: bool


def _split_scene_sentences_for_dup(text: str) -> list[str]:
    sentences: list[str] = []
    for para in _PARAGRAPH_SPLIT_RE.split(text.strip()):
        cleaned_para = para.strip()
        if not cleaned_para:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(cleaned_para):
            s = " ".join(sent.split()).strip()
            if s:
                sentences.append(s)
    return sentences


def _normalized_sentence_tokens(sentence: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(_normalize_ascii_lower(sentence))


def sentence_duplicate_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    """Devuelve `max(Jaccard(tokens), SequenceMatcher ratio)` sobre oraciones normalizadas sin puntuación."""
    if not tokens_a or not tokens_b:
        return 0.0
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    union_len = len(set_a | set_b)
    jaccard = (len(set_a & set_b) / union_len) if union_len else 0.0
    seq_ratio = SequenceMatcher(None, " ".join(tokens_a), " ".join(tokens_b)).ratio()
    return max(jaccard, seq_ratio)


def detect_duplicate_sentences_in_scene(
    scene_text: str,
    *,
    scene_index: int,
    previous_scenes: Sequence[tuple[int, str]] = (),
    min_words: int = DUPLICATE_SENTENCE_MIN_WORDS,
    similarity_threshold: float = DUPLICATE_SENTENCE_SIMILARITY_THRESHOLD,
) -> list[DuplicateSentenceIssue]:
    """Detecta oraciones (>= `min_words`) con similitud >= `similarity_threshold` (Jaccard o difflib).

    Compara cada oración de `scene_text` contra todas las oraciones previas de la MISMA
    escena y de TODAS las escenas anteriores (`previous_scenes`).
    """
    if not scene_text or not scene_text.strip():
        return []

    prior_entries: list[tuple[int, str, list[str]]] = []
    for prev_idx, prev_text in previous_scenes:
        if not prev_text:
            continue
        for prev_sent in _split_scene_sentences_for_dup(prev_text):
            prev_tokens = _normalized_sentence_tokens(prev_sent)
            if len(prev_tokens) >= min_words:
                prior_entries.append((prev_idx, prev_sent, prev_tokens))

    seen_in_same_scene: list[tuple[str, list[str]]] = []
    issues: list[DuplicateSentenceIssue] = []
    reported_norm: set[str] = set()

    for sent in _split_scene_sentences_for_dup(scene_text):
        tokens = _normalized_sentence_tokens(sent)
        if len(tokens) < min_words:
            continue

        norm_key = " ".join(tokens)
        best_match: tuple[float, int, str, bool] | None = None

        for prev_idx, prev_sent, prev_tokens in prior_entries:
            sim = sentence_duplicate_similarity(tokens, prev_tokens)
            if sim >= similarity_threshold and (best_match is None or sim > best_match[0]):
                best_match = (sim, prev_idx, prev_sent, False)

        for same_sent, same_tokens in seen_in_same_scene:
            sim = sentence_duplicate_similarity(tokens, same_tokens)
            if sim >= similarity_threshold and (best_match is None or sim > best_match[0]):
                best_match = (sim, scene_index, same_sent, True)

        if best_match is not None and norm_key not in reported_norm:
            reported_norm.add(norm_key)
            sim, origin_idx, origin_sent, within_same = best_match
            issues.append(
                DuplicateSentenceIssue(
                    scene_index=scene_index,
                    origin_scene_index=origin_idx,
                    sentence=sent,
                    origin_sentence=origin_sent,
                    similarity=round(sim, 4),
                    within_same_scene=within_same,
                )
            )
        seen_in_same_scene.append((sent, tokens))

    return issues


def detect_duplicate_sentences_across_scenes(
    scene_texts: Sequence[str],
    *,
    min_words: int = DUPLICATE_SENTENCE_MIN_WORDS,
    similarity_threshold: float = DUPLICATE_SENTENCE_SIMILARITY_THRESHOLD,
) -> list[DuplicateSentenceIssue]:
    """Audita todas las escenas `1..N` buscando oraciones duplicadas intra-escena o entre escenas."""
    all_issues: list[DuplicateSentenceIssue] = []
    previous: list[tuple[int, str]] = []
    for idx, text in enumerate(scene_texts, start=1):
        hits = detect_duplicate_sentences_in_scene(
            text,
            scene_index=idx,
            previous_scenes=previous,
            min_words=min_words,
            similarity_threshold=similarity_threshold,
        )
        all_issues.extend(hits)
        previous.append((idx, text))
    return all_issues


def scene_starts_with_in_period(scene_text: str) -> str | None:
    """Devuelve el fragmento inicial si la escena arranca con `^In\\s+(the\\s+)?(\\d{1,4}|early|late)`."""
    if not scene_text or not scene_text.strip():
        return None
    first_sent = _first_sentence_text(scene_text)
    if not first_sent:
        return None
    match = _SCENE_IN_PERIOD_OPENING_RE.match(first_sent)
    if match:
        return first_sent[:80].strip()
    return None


def detect_scene1_weak_opening(scene_text: str) -> list[str]:
    """Valida que Escena 1 abra con un hook concreto de intriga (no `^In\\s+(the\\s+)?\\d` ni definición enciclopédica)."""
    if not scene_text or not scene_text.strip():
        return []
    first_sent = _first_sentence_text(scene_text)
    if not first_sent:
        return []

    violations: list[str] = []
    if _SCENE1_IN_DIGIT_OPENING_RE.match(first_sent):
        violations.append(
            f"Scene 1 starts with a dry date/century formula ({first_sent[:80]!r}). "
            "Scene 1 MUST open with a concrete intrigue hook (a paradox, mystery, or vivid physical detail), "
            "never with 'In <year/century>...'."
        )
    elif _SCENE1_ENCYCLOPEDIC_DEF_RE.match(first_sent):
        violations.append(
            f"Scene 1 starts with an encyclopedic definition ({first_sent[:90]!r}). "
            "Scene 1 MUST open with a concrete intrigue hook instead of a textbook definition."
        )
    generic_hits = detect_generic_documentary_opening(first_sent)
    for hit in generic_hits:
        violations.append(
            f"Scene 1 uses a generic/Wikipedia-style opening ({hit!r}). "
            "Open with a sharp, specific intrigue hook instead."
        )
    return violations


def detect_excessive_in_period_scene_openings(
    scene_texts: Sequence[str],
    *,
    max_allowed: int = 2,
    exclude_scene1: bool = True,
) -> list[tuple[int, str]]:
    """Detecta si más de `max_allowed` (2 por defecto) escenas arrancan con `^In\\s+(the\\s+)?(\\d{1,4}|early|late)`.

    Por defecto excluye Escena 1 (`exclude_scene1=True`), que se valida por separado con `detect_scene1_weak_opening`.
    Devuelve lista de `(scene_index_1based, opening_snippet)` para cada escena excedente.
    """
    matched: list[tuple[int, str]] = []
    for idx, text in enumerate(scene_texts, start=1):
        if exclude_scene1 and idx == 1:
            continue
        snippet = scene_starts_with_in_period(text)
        if snippet is not None:
            matched.append((idx, snippet))
    if len(matched) <= max_allowed:
        return []
    return matched[max_allowed:]


# ---------------------------------------------------------------------------
# Contratos de alcance, aperturas enlatadas de reinicio, relleno enciclopédico
# y chequeo rápido de consistencia histórica/temporal (guion + Evidence Cards)
# ---------------------------------------------------------------------------

_CANNED_RESTART_OPENING_RE = re.compile(
    r"^\s*(?:"
    r"The\s+year\s+was\s+\d{3,4}\b"
    r"|It\s+was\s+(?:the\s+year\s+)?\d{3,4}\b"
    r"|Back\s+in\s+(?:the\s+year\s+)?\d{3,4}\b"
    r"|El\s+a[ñn]o\s+era\s+\d{3,4}\b"
    r"|Corr[ií]a\s+el\s+a[ñn]o\s+\d{3,4}\b"
    r")",
    re.IGNORECASE,
)


def detect_canned_restart_opening(
    scene_text: str,
    *,
    language: str | None = None,
) -> str | None:
    """Detecta aperturas enlatadas o prohibidas por idioma (`en` / `es`) al inicio de una escena o párrafo."""
    if not scene_text or not scene_text.strip():
        return None
    hits = detect_banned_openings(scene_text, language=language)
    if hits:
        return hits[0]
    for para in _PARAGRAPH_SPLIT_RE.split(scene_text.strip()):
        cleaned = para.strip()
        if not cleaned:
            continue
        first_sent = _first_sentence_text(cleaned)
        if first_sent and _CANNED_RESTART_OPENING_RE.match(first_sent):
            return first_sent[:100].strip()
    return None


def detect_canned_restart_openings(
    scene_texts: Sequence[str],
    *,
    exclude_scene1: bool = True,
    language: str | None = None,
) -> list[tuple[int, str]]:
    """Detecta escenas (por defecto 2..N) que usan aperturas enlatadas de reinicio por idioma (`en` / `es`)."""
    hits: list[tuple[int, str]] = []
    for idx, text in enumerate(scene_texts, start=1):
        if exclude_scene1 and idx == 1:
            continue
        snippet = detect_canned_restart_opening(text, language=language)
        if snippet is not None:
            hits.append((idx, snippet))
    return hits


_ENCYCLOPEDIC_FILLER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\b(?:radio\s+transmissions?|maritime\s+radio|wireless\s+telegraphy|telegraphy|shipping\s+lanes?|maritime\s+communications?)\s+(?:were|was)\s+(?:critical|vital|crucial|essential)\s+for\s+(?:maritime\s+safety|navigation|global\s+trade|communication|safety)\b",
        r"\bthe\s+timing\s+(?:is|was)\s+(?:especially\s+|particularly\s+)?significant\b",
        r"\b(?:europe|the\s+world|the\s+continent)\s+was\s+(?:deeply\s+)?(?:embroiled|engulfed|locked)\s+in\s+(?:world\s+war|war|conflict|turmoil)\b",
        r"\b(?:played|plays)\s+a\s+(?:crucial|vital|pivotal|critical|essential)\s+role\s+in\s+(?:maritime\s+safety|global\s+trade|navigation|shaping\s+history|human\s+history)\b",
        r"\b(?:it\s+is\s+(?:important|worth)\s+(?:to\s+note|noting)\s+that|to\s+understand\s+this\s+(?:case|mystery|event|story),?\s+one\s+must)\b",
        r"\b(?:was|were)\s+(?:a\s+)?(?:critical|vital|essential|crucial)\s+(?:lifeline|component|backbone)\s+(?:of|for)\s+(?:maritime|modern|daily|commercial|global)\b",
    )
)


def detect_encyclopedic_filler(text: str) -> list[str]:
    """Detecta párrafos/frases de relleno enciclopédico genérico que no aportan pistas concretas al caso."""
    if not text or not text.strip():
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _ENCYCLOPEDIC_FILLER_PATTERNS:
        for match in pat.finditer(text):
            val = match.group(0).strip()
            key = val.casefold()
            if val and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


@dataclass(frozen=True, slots=True)
class HistoricalConsistencyIssue:
    """Hallazgo determinista de inconsistencia histórica/temporal en guion o tarjetas de evidencia."""

    scene_id: int | None
    source: Literal["narration", "evidence_bullet", "evidence_card"]
    kind: Literal["historical_anachronism", "ungrounded_actor", "timeline_year_contradiction"]
    quote: str
    reason: str


# Instituciones y entidades con año mínimo histórico verificable (evita anacronismos graves como Deutsche Bundespost en 1940)
_INSTITUTION_MIN_YEAR_RULES: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("Deutsche Bundespost", re.compile(r"\bDeutsche\s+Bundespost\b", re.IGNORECASE), 1950),
    ("NATO", re.compile(r"\b(?:NATO|North\s+Atlantic\s+Treaty\s+Organization)\b", re.IGNORECASE), 1949),
    ("CIA", re.compile(r"\b(?:CIA|Central\s+Intelligence\s+Agency)\b", re.IGNORECASE), 1947),
    ("United Nations", re.compile(r"\bUnited\s+Nations\b", re.IGNORECASE), 1945),
    ("Federal Republic of Germany / West Germany", re.compile(r"\b(?:Federal\s+Republic\s+of\s+Germany|West\s+Germany|East\s+Germany)\b", re.IGNORECASE), 1949),
    ("European Union", re.compile(r"\bEuropean\s+Union\b", re.IGNORECASE), 1993),
    ("Cold War", re.compile(r"\bCold\s+War\b", re.IGNORECASE), 1946),
    ("Soviet Union / USSR", re.compile(r"\b(?:Soviet\s+Union|USSR)\b", re.IGNORECASE), 1922),
)

# Patrones de actividad bélica de la Segunda Guerra Mundial anacrónicos en años >= 1946
_WWII_ACTIVE_COMBAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "active Allied patrols intercepting Japanese vessels/forces",
        re.compile(
            r"\b(?:Allies|Allied\s+(?:forces?|patrols?|ships?|vessels?|navy))\b[^.!?]{0,90}"
            r"\b(?:patrol(?:l?ing|s|led)?|intercept(?:ing|ed|s)?|hunt(?:ing|ed)?)\b[^.!?]{0,70}"
            r"\b(?:Japanese|Axis|Imperial\s+Japanese)\s+(?:ships?|vessels?|submarines?|forces?|fleet|raiders?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "intercepting Japanese ships/forces",
        re.compile(
            r"\b(?:patrol(?:l?ing|s|led)?|intercept(?:ing|ed|s)?)\b[^.!?]{0,60}"
            r"\b(?:Japanese|Imperial\s+Japanese)\s+(?:ships?|vessels?|submarines?|forces?|fleet)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ongoing World War II combat",
        re.compile(
            r"\bWorld\s+War\s+(?:II|2|Two)\s+(?:was\s+)?(?:raging|underway|ongoing|in\s+full\s+swing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "active Nazi patrols/occupation",
        re.compile(
            r"\bNazi\s+(?:patrols?|submarines?|U-boats?|occupation\s+forces?)\s+(?:were\s+)?(?:active|patrolling|operating|hunting)\b",
            re.IGNORECASE,
        ),
    ),
)

_RETROSPECTIVE_WAR_FRAMING_RE = re.compile(
    r"\b(?:during\s+World\s+War|during\s+the\s+war|wartime|former|years?\s+earlier|before\s+1945|in\s+194[0-5]|after\s+the\s+war\s+ended)\b",
    re.IGNORECASE,
)

# Actores geopolíticos/institucionales de alto riesgo que NO deben inventarse en fichas/bullets si no están en el brief
_HIGH_RISK_GROUNDED_ACTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Deutsche Bundespost", re.compile(r"\bDeutsche\s+Bundespost\b", re.IGNORECASE)),
    ("Gestapo", re.compile(r"\bGestapo\b", re.IGNORECASE)),
    ("KGB", re.compile(r"\bKGB\b")),
    ("CIA", re.compile(r"\b(?:CIA|Central\s+Intelligence\s+Agency)\b", re.IGNORECASE)),
    ("MI6", re.compile(r"\bMI6\b")),
    ("NATO", re.compile(r"\bNATO\b")),
    ("Allied patrols / forces", re.compile(r"\bAllied\s+(?:patrols?|forces?|vessels?|ships?|navy)\b", re.IGNORECASE)),
    ("Japanese ships / forces", re.compile(r"\bJapanese\s+(?:ships?|vessels?|submarines?|forces?|fleet)\b", re.IGNORECASE)),
    ("Axis forces", re.compile(r"\bAxis\s+(?:forces?|ships?|powers?|vessels?)\b", re.IGNORECASE)),
)


def collect_verified_brief_corpus(
    *,
    fact_pack: Any | None = None,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
    fact_sheet: Any | None = None,
    story_bible: Any | None = None,
) -> str:
    """Combina el texto verificado del dossier/brief del job (`fact_pack`, `fact_sheet`, `historical_card`, `story_bible`)."""
    parts: list[str] = []
    if fact_pack is not None:
        parts.append(_collect_fact_pack_corpus(fact_pack))
    eff_fs = fact_sheet or (getattr(blueprint, "fact_sheet", None) if blueprint is not None else None)
    if eff_fs is not None or historical_card is not None:
        parts.append(_collect_fact_sheet_corpus(eff_fs, historical_card))
    eff_sb = story_bible or (getattr(blueprint, "story_bible", None) if blueprint is not None else None)
    if eff_sb is not None:
        parts.append(_collect_story_bible_corpus(eff_sb))
    return " ".join(p.strip() for p in parts if p and p.strip())


def collect_verified_brief_timeline_years(
    *,
    fact_pack: Any | None = None,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
    fact_sheet: Any | None = None,
    story_bible: Any | None = None,
) -> list[int]:
    """Extrae todos los años verificados del timeline del brief (`fact_pack`, `fact_sheet`, `historical_card`, `story_bible`)."""
    years: set[int] = set()
    corpus = collect_verified_brief_corpus(
        fact_pack=fact_pack,
        blueprint=blueprint,
        historical_card=historical_card,
        fact_sheet=fact_sheet,
        story_bible=story_bible,
    )
    if corpus:
        years.update(extract_signed_years(corpus))
    return sorted(years)


def check_historical_temporal_consistency(
    text: str,
    *,
    scene_id: int | None = None,
    source: Literal["narration", "evidence_bullet", "evidence_card"] = "narration",
    reference_years: Sequence[int] = (),
    brief_corpus: str = "",
    timeline_years: Sequence[int] = (),
) -> list[HistoricalConsistencyIssue]:
    """Chequeo rápido determinista de consistencia histórica y temporal para guion y tarjetas de evidencia.

    Verifica:
    1. Anacronismos institucionales (ej. `Deutsche Bundespost` fundada en 1950 citada en contexto <= 1949).
    2. Anacronismos bélicos activos (ej. patrullas Aliadas interceptando barcos japoneses en 1948 tras el fin de la WWII en 1945).
    3. Actores institucionales/geopolíticos de alto riesgo ausentes del brief verificado (`brief_corpus`).
    4. En `evidence_bullet` / `evidence_card`, años citados que contradicen `timeline_years` del brief.
    """
    if not text or not text.strip():
        return []

    issues: list[HistoricalConsistencyIssue] = []
    seen_keys: set[tuple[str, str]] = set()
    brief_lower = _normalize_ascii_lower(brief_corpus) if brief_corpus else ""

    text_years = extract_signed_years(text)
    effective_years = sorted(set(text_years) | {int(y) for y in reference_years if isinstance(y, int)})

    def _add(
        kind: Literal["historical_anachronism", "ungrounded_actor", "timeline_year_contradiction"],
        quote: str,
        reason: str,
    ) -> None:
        key = (kind, quote.casefold())
        if key not in seen_keys:
            seen_keys.add(key)
            issues.append(
                HistoricalConsistencyIssue(
                    scene_id=scene_id,
                    source=source,
                    kind=kind,
                    quote=quote,
                    reason=reason,
                )
            )

    # 1) Anacronismos por año de fundación de instituciones/entidades conocidas
    if effective_years:
        min_context_year = min(effective_years)
        max_context_year = max(effective_years)
        for inst_label, pat, founded_year in _INSTITUTION_MIN_YEAR_RULES:
            match = pat.search(text)
            if not match:
                continue
            # Si la institución ya figura literalmente en el brief verificado, respetarla
            if brief_lower and pat.search(brief_corpus):
                continue
            if max_context_year < founded_year:
                _add(
                    "historical_anachronism",
                    match.group(0),
                    (
                        f"Anachronism: '{match.group(0)}' ({inst_label}) did not exist until {founded_year}, "
                        f"contradicting the context year(s) ({min_context_year}–{max_context_year})."
                    ),
                )

        # 2) Anacronismos de combates/patrullas activas de la WWII en años posteriores a 1945
        if min_context_year >= 1946 and not _RETROSPECTIVE_WAR_FRAMING_RE.search(text):
            for desc, pat in _WWII_ACTIVE_COMBAT_PATTERNS:
                match = pat.search(text)
                if not match:
                    continue
                if brief_lower and pat.search(brief_corpus):
                    continue
                _add(
                    "historical_anachronism",
                    match.group(0)[:140],
                    (
                        f"Historical anachronism ({desc}) in post-1945 context (year {min_context_year}): "
                        "World War II ended in 1945; do not invent wartime patrols or enemies absent from the brief."
                    ),
                )

    # 3) Actores institucionales/geopolíticos de alto riesgo ausentes del brief verificado
    if brief_lower:
        for actor_label, pat in _HIGH_RISK_GROUNDED_ACTOR_PATTERNS:
            match = pat.search(text)
            if not match:
                continue
            if pat.search(brief_corpus):
                continue
            _add(
                "ungrounded_actor",
                match.group(0),
                (
                    f"Ungrounded historical actor/institution '{match.group(0)}' ({actor_label}) "
                    "is not present in the verified job brief/dossier."
                ),
            )

    # 4) En bullets/tarjetas, verificar que los años citados no contradigan el timeline del brief
    if source in {"evidence_bullet", "evidence_card"} and timeline_years and text_years:
        allowed_set = set(int(y) for y in timeline_years)
        min_tl = min(allowed_set)
        max_tl = max(allowed_set)
        for yr in text_years:
            if yr not in allowed_set and not (min_tl <= yr <= max_tl):
                yr_disp = _format_signed_year_label(yr)
                _add(
                    "timeline_year_contradiction",
                    yr_disp,
                    (
                        f"Year '{yr_disp}' in {source} falls outside the verified brief timeline "
                        f"({_format_signed_year_label(min_tl)}–{_format_signed_year_label(max_tl)})."
                    ),
                )

    return issues
