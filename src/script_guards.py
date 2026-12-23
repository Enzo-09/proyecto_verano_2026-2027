"""Guardias deterministas de separación de modos, perspectiva y tono narrativo.

Compartidas entre la Etapa 01 (QA determinista del guion) y la Etapa 02 (compuerta
previa a la síntesis TTS para impedir que filtraciones de estilo o cambios de
perspectiva prohibidos lleguen al pipeline de audio).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from src.tts_text_normalizer import (
    detect_broken_possessives,
    detect_suspicious_glued_tokens,
    normalize_typographic_quotes,
)


class PerspectiveViolationError(RuntimeError):
    """Se lanza cuando un guion viola las reglas de perspectiva del modo de canal."""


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
    )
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


def _strip_quoted_spans(text: str) -> str:
    return _QUOTED_SPAN_RE.sub(" ", text)


def detect_second_person_perspective(text: str) -> list[str]:
    """Detecta pronombres o giros en 2.ª persona fuera de citas textuales directas."""
    unquoted = _strip_quoted_spans(text)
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


def detect_sleep_world_state_contradictions(
    prev_state: Any | None,
    curr_state: Any | None,
    curr_text: str,
) -> list[tuple[str, str, str]]:
    """Valida continuidad de `world_state` entre escena N y escena N+1 (ubicación, vestimenta, transición, luz).

    Devuelve lista de `(issue_type, quote, fix_instruction)`.
    """
    if prev_state is None:
        return []

    violations: list[tuple[str, str, str]] = []
    prev_loc = _get_world_state_field(prev_state, "current_location")
    curr_loc = _get_world_state_field(curr_state, "current_location")
    prev_clothing = _get_world_state_field(prev_state, "clothing_worn")
    curr_clothing = _get_world_state_field(curr_state, "clothing_worn")
    prev_pos = _get_world_state_field(prev_state, "last_physical_position")
    prev_light = _get_world_state_field(prev_state, "lighting")
    curr_light = _get_world_state_field(curr_state, "lighting")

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

    # 2. Consistencia de ubicación y transición física explícita desde `last_physical_position`
    opening_paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(curr_text.strip()) if p.strip()]
    opening_head = ""
    if opening_paras:
        first_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(opening_paras[0]) if s.strip()]
        opening_head = " ".join(first_sents[:3])

    prev_domain = _infer_paragraph_scene_domain(f"{prev_loc} {prev_pos}")
    curr_domain = _infer_paragraph_scene_domain(f"{curr_loc} {opening_head}")
    if prev_domain and curr_domain and prev_domain != curr_domain:
        if frozenset({prev_domain, curr_domain}) in _INCOMPATIBLE_SENTENCE_DOMAINS:
            violations.append(
                (
                    "continuity_reset",
                    f"location teleport: '{prev_loc}' ({prev_domain}) -> '{curr_loc or opening_head[:80]}' ({curr_domain})",
                    (
                        f"Teleportation detected between incompatible environments ('{prev_loc}' -> '{curr_loc}'). "
                        f"Stay in the same continuous setting or narrate a smooth, explicit physical transition "
                        f"starting directly from last_physical_position: '{prev_pos}'."
                    ),
                )
            )
        elif not _PHYSICAL_TRANSITION_WORDS_RE.search(opening_head):
            violations.append(
                (
                    "continuity_reset",
                    f"missing transition: '{prev_pos}' -> '{curr_loc}'",
                    (
                        f"Scene changed location from '{prev_loc}' to '{curr_loc}' without an explicit physical transition. "
                        f"Open with 2-3 smooth sentences moving physically from '{prev_pos}'."
                    ),
                )
            )
    elif prev_loc and curr_loc:
        prev_tokens = set(_content_tokens(prev_loc))
        curr_tokens = set(_content_tokens(curr_loc))
        overlap = (len(prev_tokens & curr_tokens) / max(1, min(len(prev_tokens), len(curr_tokens)))) if (prev_tokens and curr_tokens) else 1.0
        if overlap < 0.35 and opening_head and not _PHYSICAL_TRANSITION_WORDS_RE.search(opening_head):
            violations.append(
                (
                    "continuity_reset",
                    f"missing transition: '{prev_loc}' -> '{curr_loc}'",
                    (
                        f"Location shifted from '{prev_loc}' to '{curr_loc}' without an explicit physical transition. "
                        f"Begin this scene by moving smoothly from '{prev_pos}'."
                    ),
                )
            )

    # 3. Consistencia de iluminación (no saltar de lámpara/hogar a antorchas sin transición de lugar)
    if prev_light and curr_light:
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


def detect_structural_markers(text: str) -> list[str]:
    """Detecta encabezados Markdown, numeración de capítulos/escenas o corchetes de acotación."""
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in _STRUCTURAL_MARKER_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            key = snippet.lower()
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


def detect_mixed_language(text: str, *, expected_language: str) -> list[str]:
    """Detecta mezcla de idioma (ej. palabras en español/portugués en guion EN o viceversa)."""
    return detect_foreign_language_and_charset(text, expected_language=expected_language)


def run_script_console_qa_gate(
    script: Any,
    *,
    channel_cfg: Any | None = None,
    blueprint: Any | None = None,
    historical_card: Any | None = None,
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
    scenes = getattr(script, "scenes", None) or []
    language = getattr(script, "language", "en") or "en"
    total_words = 0

    for scene in scenes:
        scene_id = getattr(scene, "scene_id", None)
        text = str(getattr(scene, "narration_text", "") or "")
        word_count = len(text.split())
        total_words += word_count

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

        mixed = detect_mixed_language(text, expected_language=language)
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
        elif word_count > 600:
            report.findings.append(
                ScriptQAFinding(
                    severity="warning",
                    category="section_length",
                    scene_id=scene_id,
                    message=f"Escena {scene_id}: sección excesivamente larga ({word_count} palabras).",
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
    ]
    quote: str
    reason: str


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
    for outline in getattr(story_bible, "scene_outline", ()) or ():
        parts.append(
            f"{getattr(outline, 'scene_title', '')} {getattr(outline, 'narrative_focus', '')} "
            f"{getattr(outline, 'primary_milestone_date', '') or ''} "
            f"{getattr(outline, 'primary_milestone', '') or ''}"
        )
    return " ".join(p for p in parts if p)


def _format_canonical_date_human(date_str: str, year: int | None, month: int | None, day: int | None) -> str:
    if year and month and day:
        month_name = _MONTH_NUM_TO_NAME_EN.get(month, str(month))
        return f"{date_str} ({month_name} {day}, {year})"
    return date_str


def validate_scene_against_story_bible(
    scene_text: str,
    story_bible: Any,
    *,
    scene_id: int = 1,
) -> list[SceneStoryBibleIssue]:
    """Valida deterministamente UNA escena individual de `02_script.json` contra `StoryBible`.

    Verifica:
    a) Debe mencionar al menos una entidad de `canonical_subject` / `canonical_entities`.
    b) No debe introducir ciudades/países ajenos a `canonical_location` (salvo que figuren en `story_bible`)
       ni años fuera de `canonical_timeframe` (salvo que figuren explícitamente en `story_bible`).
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
    bible_corpus_lower = bible_corpus.casefold()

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

    # b.2) No debe introducir años fuera de canonical_timeframe (salvo los explícitos en story_bible)
    timeframe_years = [int(y) for y in _FOUR_DIGIT_YEAR_RE.findall(canonical_timeframe)]
    explicit_bible_years = {int(y) for y in _FOUR_DIGIT_YEAR_RE.findall(bible_corpus)}
    if timeframe_years or explicit_bible_years:
        tf_min = min(timeframe_years) if timeframe_years else None
        tf_max = max(timeframe_years) if timeframe_years else None
        bad_years: list[str] = []
        for y_str in _FOUR_DIGIT_YEAR_RE.findall(scene_text):
            y_val = int(y_str)
            if y_val in explicit_bible_years:
                continue
            if tf_min is not None and tf_max is not None and tf_min <= y_val <= tf_max:
                continue
            if y_str not in bad_years:
                bad_years.append(y_str)
        if bad_years:
            issues.append(
                SceneStoryBibleIssue(
                    scene_id=scene_id,
                    kind="out_of_timeframe_year",
                    quote=", ".join(bad_years[:4]),
                    reason=(
                        f"Scene {scene_id} introduces year(s) outside canonical_timeframe "
                        f"('{canonical_timeframe}') and not present in story_bible: {', '.join(bad_years[:4])}."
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

    if parsed_timeline:
        explicit_dates = _extract_explicit_month_day_mentions(scene_text)
        reported_date_quotes: set[str] = set()
        for raw_match, yr, mo, dy, sentence in explicit_dates:
            matches_exact = (
                ((yr, mo, dy) in exact_ymds) if yr is not None else ((mo, dy) in exact_mds)
            )
            if matches_exact:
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
                    )
                )

    return issues


def validate_script_scenes_against_story_bible(
    script: Any,
    story_bible: Any,
) -> dict[int, list[SceneStoryBibleIssue]]:
    """Audita CADA escena de `02_script.json` contra `StoryBible`. Devuelve `{scene_id: [issues]}`."""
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
        )
        if scene_issues:
            failures[scene_id] = scene_issues
    return failures


_PREMATURE_WRAPUP_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bremains?\s+a\s+mystery\b",
        r"\bvanished\s+without\s+a\s+trace\b",
        r"\blasting\s+enigma\b",
        r"\bin\s+the\s+annals\s+of\s+history\b",
        r"\benduring\s+mystery\b",
        r"\bunsolved\s+to\s+this\s+day\b",
        r"\bforever\s+lost\s+to\s+history\b",
        r"\bto\s+this\s+day,?\s+no\s+one\s+knows\b",
        r"\bsigue\s+siendo\s+un\s+misterio\b",
        r"\bdesapareci[oó]\s+sin\s+dejar\s+rastro\b",
    )
)

_FLASHBACK_FRAMING_RE = re.compile(
    r"\b(?:years?\s+earlier|months?\s+earlier|looking\s+back|flashback|in\s+retrospect|"
    r"earlier\s+in\s+\d{3,4}|before\s+that|prior\s+to|retracing|a[ñn]os\s+antes|mirando\s+atr[aá]s)\b",
    re.IGNORECASE,
)
_CHRONO_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")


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


def detect_chronological_regression(block_texts: Sequence[str]) -> list[tuple[int, int, int]]:
    """Detecta saltos cronológicos hacia atrás entre escenas consecutivas sin enmarcar flashback.

    Devuelve tuplas `(block_pos_1based, regressed_year, prior_max_year)`.
    Ignora el Bloque 1 (Hook) y bloques que incluyan encuadre explícito de flashback.
    """
    regressions: list[tuple[int, int, int]] = []
    high_water_year: int | None = None

    for idx, raw_text in enumerate(block_texts):
        if idx == 0:
            # El Hook puede mencionar un evento posterior brevemente; la cronología estricta inicia en Bloque 2+.
            continue
        text = (raw_text or "").strip()
        if not text:
            continue
        years = [int(y) for y in _CHRONO_YEAR_RE.findall(text)]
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
