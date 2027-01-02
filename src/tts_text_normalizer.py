"""Normalización de texto efímera previa a la síntesis TTS.

Transforma texto únicamente en memoria antes de enviarlo al motor TTS (Kokoro),
sin modificar jamás los artefactos persistidos para subtítulos o metadatos.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable
import unicodedata

import yaml

_ONES: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_TENS: dict[int, str] = {
    2: "twenty",
    3: "thirty",
    4: "forty",
    5: "fifty",
    6: "sixty",
    7: "seventy",
    8: "eighty",
    9: "ninety",
}

_DAY_ORDINALS: dict[int, str] = {
    1: "first",
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
    11: "eleventh",
    12: "twelfth",
    13: "thirteenth",
    14: "fourteenth",
    15: "fifteenth",
    16: "sixteenth",
    17: "seventeenth",
    18: "eighteenth",
    19: "nineteenth",
    20: "twentieth",
    21: "twenty-first",
    22: "twenty-second",
    23: "twenty-third",
    24: "twenty-fourth",
    25: "twenty-fifth",
    26: "twenty-sixth",
    27: "twenty-seventh",
    28: "twenty-eighth",
    29: "twenty-ninth",
    30: "thirtieth",
    31: "thirty-first",
}

_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n+")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")

_MARKDOWN_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.*)$")
_MARKDOWN_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
_MARKDOWN_BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s*)+", re.MULTILINE)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((?:[^()\s\n]+|\([^()\s\n]*\))*(?:\s+\"[^\"\n]*\")?\)")
_MARKDOWN_FENCED_CODE_RE = re.compile(r"```[A-Za-z0-9_+-]*\s*\n?([\s\S]*?)```")
_MARKDOWN_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_ASTERISK_WRAPPED_RE = re.compile(r"\*{1,3}([^*\n]+?)\*{1,3}")
_MD_UNDERSCORE_WRAPPED_RE = re.compile(r"(?<!\w)_{1,3}([^_\n]+?)_{1,3}(?!\w)")
_MD_BULLET_LINE_RE = re.compile(r"^\s*\*\s+", re.MULTILINE)
_CHAPTER_SCENE_PREFIX_RE = re.compile(
    r"^\s*(?:chapter|scene|part|act|section|block|cap[ií]tulo|escena|parte|secci[oó]n|bloque)"
    r"\s+(?:\d+|[IVXLCDM]+)\s*(?:[:.\-–—]\s*|\s*$)",
    re.IGNORECASE,
)
_NUMBERED_LINE_PREFIX_RE = re.compile(r"^\s*\d{1,3}[.)]\s+")
_BRACKET_STAGE_DIR_RE = re.compile(r"\[[^\]\n]{1,80}\]")
# Etiquetas de segunda voz. Son las únicas acotaciones entre corchetes que llegan hasta el segmentador de TTS.
# `REPLICA_n` es interna (`src/dialogue_voices.py`): ningún guion la lleva.
DIALOGUE_VOICE_TAG_RE = re.compile(
    r"\[[ \t]*(VOZ[_ ]FEMENINA|VOZ[_ ]MASCULINA|ANTAGONISTA|VOZ[_ ]SECUNDARIA|REPLICA_\d+)[ \t]*\](?:[ \t]*:)?[ \t]*",
    re.IGNORECASE,
)
_DIALOGUE_VOICE_PLACEHOLDER_RE = re.compile(r"\bxttsvoicetag(\d+)x\b[ \t]*", re.IGNORECASE)
# La comilla debe abrir la cita: `"Hola." [VOZ_FEMENINA]"Chau."` no se toca.
_QUOTED_DIALOGUE_VOICE_TAG_RE = re.compile(rf"(?<![^\s(:])([\"“«'‘])({DIALOGUE_VOICE_TAG_RE.pattern})", re.IGNORECASE)
# `"[VOZ_FEMENINA]"Hola."`: `gemma3:12b` abre la comilla antes y después de la etiqueta; la primera sobra.
_DOUBLE_OPENED_VOICE_TAG_RE = re.compile(
    rf"(?<![^\s(:])[\"“«]({DIALOGUE_VOICE_TAG_RE.pattern})[\"“”«](?=[^\s\"“”»])", re.IGNORECASE
)
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__")
_MD_DETECT_UNDERSCORE_RE = re.compile(r"(?<!\w)_{1,3}[^\s_\n](?:[^_\n]*?[^\s_\n])?_{1,3}(?!\w)")
_MD_DETECT_HEADING_RE = re.compile(r"(?:^|\n)\s*#{1,6}\s+\S")
_MD_DETECT_BLOCKQUOTE_RE = re.compile(r"(?:^|\n)\s*>\s+\S")
_MD_DETECT_LINK_RE = re.compile(r"\[[^\]\n]+\]\([^)\n]+\)")
_MD_DETECT_ASTERISK_RE = re.compile(r"\*[^*\n]{0,80}\*|\*")
_MD_DETECT_BACKTICK_RE = re.compile(r"`[^`\n]{0,80}`|`")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_SENTENCE_END_PUNCT_RE = re.compile(r"[.!?…]")
# Divide únicamente por fin de oración completa (`.`, `?`, `!`).
# Evita partir en puntos suspensivos seguidos de minúscula (ej. `"rise... and fall"`).
_SENTENCE_SPLIT_RAW_RE = re.compile(
    r'(?:(?<=[!?]["”’\'\)\]])|(?<=[!?])|(?<=(?<!\.)\.["”’\'\)\]])|(?<=(?<!\.)\.))\s+'
)
_ELLIPSIS_SENTENCE_BREAK_RE = re.compile(r'(?:(?<=…)|(?<=\.\.\.))\s+(?=[A-ZÁÉÍÓÚÜÑ¡¿"“])')

# Normalización de comillas tipográficas y apóstrofes antes de sanitizar/sintetizar.
_TYPOGRAPHIC_APOSTROPHE_TABLE = str.maketrans(
    {
        "\u2019": "'",  # ’
        "\u2018": "'",  # ‘
        "\u02bc": "'",  # ʼ
        "\u2032": "'",  # ′
        "\u0060": "'",  # `
        "\u00b4": "'",  # ´
    }
)
_TYPOGRAPHIC_DOUBLE_QUOTE_TABLE = str.maketrans(
    {
        "\u201c": '"',  # “
        "\u201d": '"',  # ”
    }
)

# Posesivos y contracciones rotos por espacios o `S` suelta en mayúscula (ej. `farol S light`, `farol 's light`, `farol' s`).
_SPACED_POSSESSIVE_OR_CONTRACTION_RE = re.compile(
    r"\b([A-Za-zÀ-ÿ]+)(?:\s+'\s*|\s*'\s+)(s|t|re|ve|ll|d|m)\b",
    re.IGNORECASE,
)
_BROKEN_UPPER_S_POSSESSIVE_RE = re.compile(
    r"\b([A-Za-zÀ-ÿ][a-zà-ÿ]+)\s+S\b(?!\.)"
)
_NON_POSSESSIVE_BEFORE_S: frozenset[str] = frozenset(
    {
        "model",
        "class",
        "type",
        "section",
        "block",
        "exhibit",
        "grade",
        "tier",
        "level",
        "point",
        "plan",
        "series",
        "vitamin",
        "phase",
        "sector",
        "station",
        "ward",
        "zone",
        "wing",
        "gate",
        "pier",
        "deck",
        "bunker",
        "route",
        "highway",
        "line",
        "track",
        "category",
        "group",
        "rank",
        "harry",
        "ulysses",
        "john",
        "william",
        "george",
        "charles",
        "robert",
        "james",
        "thomas",
        "edward",
        "henry",
        "richard",
        "arthur",
        "franklin",
        "letter",
        "mark",
        "variant",
        "version",
        "code",
        "unit",
        "form",
        "room",
        "hall",
        "building",
        "tower",
        "hangar",
        "berth",
    }
)

# Tokens camelCase / pegados sospechosos dentro de prosa narrativa (ej. `EstMasks`, `farolLight`).
_CAMEL_CASE_TOKEN_RE = re.compile(r"\b[A-Za-zÀ-ÿ]*[a-zà-ÿ][A-ZÀ-Ý][A-Za-zÀ-ÿ]*\b")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-zà-ÿ])([A-ZÀ-Ý])")
_LEGIT_CAMEL_PREFIX_RE = re.compile(
    r"^(?:Mc|Mac|De|Di|Du|La|Le|Van|Von|Fitz)[A-ZÀ-Ý][a-zà-ÿ]+$"
)
_LEGIT_CAMEL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "youtube",
        "iphone",
        "ipad",
        "ios",
        "macos",
        "ebay",
        "paypal",
        "phd",
        "powerpoint",
        "javascript",
        "typescript",
        "openai",
        "chatgpt",
        "deepmind",
        "linkedin",
        "github",
        "playstation",
        "spacex",
        "tiktok",
        "whatsapp",
        "wordpress",
        "wifi",
        "scifi",
        "mckinsey",
    }
)

# Comillas simples literales alrededor de términos/frases comunes (sin tocar contracciones ni posesivos plurales).
_LITERAL_SINGLE_QUOTED_RE = re.compile(
    r"(?<![A-Za-z0-9À-ÿ])"
    r"'(?!(?:tis|twas|em|cause|til|round|\d{2}s)\b)"
    r"([^\s'\n][^'\n]{0,120}?(?:'[A-Za-zÀ-ÿ]+[^'\n]{0,80}?)*)"
    r"'(?![A-Za-z0-9À-ÿ])",
    re.IGNORECASE,
)
_STRAY_SINGLE_QUOTE_RE = re.compile(r"(?:^|\s)'(?=\s|$)")

# Repeticiones tartamudeadas o cortes de palabra antes de TTS (ej. "The catacomb... The catacombs", "catacomb... catacombs", "the the").
_STUTTER_PHRASE_RE = re.compile(
    r"\b([A-Za-zÀ-ÿ]+)\s+([A-Za-zÀ-ÿ]{3,})(?:\.{2,}|…|\s*[—–-]+\s*)\s*\1\s+(\2[A-Za-zÀ-ÿ]*)\b",
    re.IGNORECASE,
)
_STUTTER_SINGLE_WORD_RE = re.compile(
    r"\b([A-Za-zÀ-ÿ]{3,})(?:\.{2,}|…|\s*[—–-]+\s*)\s*(\1[A-Za-zÀ-ÿ]*)\b",
    re.IGNORECASE,
)
_DUPLICATE_CONSECUTIVE_WORD_RE = re.compile(
    r"\b([A-Za-zÀ-ÿ]+)\s+\1\b",
    re.IGNORECASE,
)

# Abreviaturas comunes que NUNCA deben disparar un corte de oración en el splitter TTS.
_ABBREV_DOT_TOKENS: tuple[str, ...] = (
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Mx",
    "St",
    "Prof",
    "Rev",
    "Gen",
    "Col",
    "Maj",
    "Capt",
    "Lt",
    "Sgt",
    "Cpl",
    "Pvt",
    "Cmdr",
    "Adm",
    "Gov",
    "Sen",
    "Rep",
    "Pres",
    "Hon",
    "Fr",
    "Sr",
    "Jr",
    "Esq",
    "No",
    "Nos",
    "Vol",
    "Ch",
    "Fig",
    "Eq",
    "vs",
    "etc",
    "approx",
    "ca",
    "Mt",
    "Ft",
    "Ave",
    "Blvd",
    "Rd",
    "Dept",
    "Est",
    "Inc",
    "Ltd",
    "Corp",
    "Co",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Aug",
    "Sept",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_ABBREV_PROTECT_RE = re.compile(
    r"\b(" + "|".join(_ABBREV_DOT_TOKENS) + r")\.(?=\s)",
    re.IGNORECASE,
)
_MULTI_DOT_ACRONYM_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}(?=\s|$|[,;:])")
_SINGLE_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DOT_SENTINEL = "\uE000"

# Expansiones seguras en inglés para abreviaturas con punto antes de sintetizar.
_EN_ABBREVIATION_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDr\.(?=\s)", re.IGNORECASE), "Doctor"),
    (re.compile(r"\bMr\.(?=\s)", re.IGNORECASE), "Mister"),
    (re.compile(r"\bMrs\.(?=\s)", re.IGNORECASE), "Missus"),
    (re.compile(r"\bMs\.(?=\s)", re.IGNORECASE), "Miss"),
    (re.compile(r"\bProf\.(?=\s)", re.IGNORECASE), "Professor"),
    (re.compile(r"\bRev\.(?=\s)", re.IGNORECASE), "Reverend"),
    (re.compile(r"\bCapt\.(?=\s)", re.IGNORECASE), "Captain"),
    (re.compile(r"\bSgt\.(?=\s)", re.IGNORECASE), "Sergeant"),
    (re.compile(r"\bSt\.(?=\s+[A-Z])"), "Saint"),
    (re.compile(r"\bU\.S\.(?=\s|$|[,;:])"), "U S"),
    (re.compile(r"\bU\.K\.(?=\s|$|[,;:])"), "U K"),
    (re.compile(r"\bCmdr\.(?=\s)", re.IGNORECASE), "Commander"),
    (re.compile(r"\bAdm\.(?=\s)", re.IGNORECASE), "Admiral"),
    (re.compile(r"\bLt\.(?=\s)", re.IGNORECASE), "Lieutenant"),
    (re.compile(r"\bCol\.(?=\s)", re.IGNORECASE), "Colonel"),
    (re.compile(r"\bGen\.(?=\s)", re.IGNORECASE), "General"),
    (re.compile(r"\bJr\.(?=\s|$|[,;:])"), "Junior"),
    (re.compile(r"\bSr\.(?=\s|$|[,;:])"), "Senior"),
    (re.compile(r"\bLt\.(?=\s)", re.IGNORECASE), "Lieutenant"),
    (re.compile(r"\bCol\.(?=\s)", re.IGNORECASE), "Colonel"),
    (re.compile(r"\bGen\.(?=\s)", re.IGNORECASE), "General"),
    (re.compile(r"\bCmdr\.(?=\s)", re.IGNORECASE), "Commander"),
    (re.compile(r"\bSt\.(?=\s+[A-Z])"), "Saint"),
    (re.compile(r"\bMt\.(?=\s+[A-Z])"), "Mount"),
    (re.compile(r"\bFt\.(?=\s+[A-Z])"), "Fort"),
    (re.compile(r"\bU\.S\.A\."), "USA"),
    (re.compile(r"\bU\.S\."), "US"),
    (re.compile(r"\bU\.K\."), "UK"),
)

# Reglas contextuales para homógrafos problemáticos en TTS (en particular `lead` metal /lɛd/ vs verbo /liːd/).
_LEAD_METAL_BEFORE_RE = re.compile(
    r"\b("
    r"made\s+of|cast\s+in|cast\s+of|lined\s+with|filled\s+with|coated\s+in|coated\s+with|"
    r"wrapped\s+in|sealed\s+with|forged\s+from|forged\s+of|built\s+of|composed\s+of|"
    r"poisoned\s+by|contaminated\s+with|high\s+levels\s+of|traces\s+of|amounts\s+of|"
    r"sheets?\s+of|bars?\s+of|blocks?\s+of|pipes?\s+of|ingots?\s+of|chunks?\s+of|pieces?\s+of|"
    r"heavy|solid|molten|melted|pure|raw|toxic|soft|gray|grey|dull|oxidized|metallic|"
    r"tin\s+and|zinc\s+and|copper\s+and|iron\s+and|silver\s+and|gold\s+and|mercury\s+and|arsenic\s+and"
    r")\s+(lead)\b",
    re.IGNORECASE,
)
_LEAD_METAL_AFTER_RE = re.compile(
    r"\b(lead)(?=(?:[\s-]+(?:"
    r"pipe|pipes|piping|solder|soldered|poisoning|poisoned|paint|weight|weights|weighted|"
    r"bullet|bullets|shot|ball|balls|sheet|sheets|plate|plates|box|boxes|coffin|coffins|"
    r"seal|seals|sealed|lining|lined|shield|shielding|ore|mine|mines|mining|ingot|ingots|"
    r"bar|bars|block|blocks|wire|casing|core|sinker|sinkers|plumbing|glaze|glazed|dust|"
    r"fumes|oxide|content|levels?|contamination|toxicity|alloy|metal|mask|masks|apron|"
    r"foil|type|ballast|keel|acid|acidic|isotope|isotopes|crystal|glass|pipework"
    r"))\b)",
    re.IGNORECASE,
)

# Diccionario fonético / de reemplazo por defecto extensible por usuario o etapa.
DEFAULT_TTS_PHONETIC_LEXICON: dict[str, str] = {}
DEFAULT_PRONUNCIATION_OVERRIDES_PATH = Path("config") / "pronunciation_overrides.yaml"
DEFAULT_PRONUNCIATION_LEXICON_PATH = Path("config") / "pronunciation_lexicon.json"
JOB_PRONUNCIATION_LEXICON_FILENAME = "pronunciation_lexicon.json"

_TTS_PHONETIC_HOOKS: list[Callable[[str, str], str]] = []


def register_tts_phonetic_hook(hook: Callable[[str, str], str]) -> None:
    """Registra un hook extensible aplicado SOLO sobre `tts_text` (nunca sobre `display_text`)."""
    if hook not in _TTS_PHONETIC_HOOKS:
        _TTS_PHONETIC_HOOKS.append(hook)


def clear_tts_phonetic_hooks() -> None:
    """Limpia los hooks fonéticos globales registrados (útil para tests)."""
    _TTS_PHONETIC_HOOKS.clear()

_ROMAN_TO_ORDINAL_EN: dict[str, str] = {
    "I": "first",
    "II": "second",
    "III": "third",
    "IV": "fourth",
    "V": "fifth",
    "VI": "sixth",
    "VII": "seventh",
    "VIII": "eighth",
    "IX": "ninth",
    "X": "tenth",
    "XI": "eleventh",
    "XII": "twelfth",
    "XIII": "thirteenth",
    "XIV": "fourteenth",
    "XV": "fifteenth",
    "XVI": "sixteenth",
    "XVII": "seventeenth",
    "XVIII": "eighteenth",
    "XIX": "nineteenth",
    "XX": "twentieth",
    "XXI": "twenty-first",
    "XXII": "twenty-second",
    "XXIII": "twenty-third",
    "XXIV": "twenty-fourth",
    "XXV": "twenty-fifth",
}

_ROMAN_TO_CARDINAL_EN: dict[str, str] = {
    "II": "Two",
    "III": "Three",
    "IV": "Four",
    "V": "Five",
    "VI": "Six",
    "VII": "Seven",
    "VIII": "Eight",
    "IX": "Nine",
    "X": "Ten",
    "XI": "Eleven",
    "XII": "Twelve",
    "XIII": "Thirteen",
    "XIV": "Fourteen",
    "XV": "Fifteen",
    "XVI": "Sixteen",
    "XVII": "Seventeen",
    "XVIII": "Eighteen",
    "XIX": "Nineteen",
    "XX": "Twenty",
}

# Ordenados de mayor a menor longitud para evitar matches parciales en regex.
_ROMAN_ALL_PATTERN = "|".join(sorted(_ROMAN_TO_ORDINAL_EN.keys(), key=len, reverse=True))
_ROMAN_GE2_PATTERN = "|".join(
    sorted((k for k in _ROMAN_TO_ORDINAL_EN if k != "I"), key=len, reverse=True)
)
_ROMAN_CARDINAL_PATTERN = "|".join(sorted(_ROMAN_TO_CARDINAL_EN.keys(), key=len, reverse=True))

_REGNAL_TITLES_PATTERN = (
    r"King|Queen|Emperor|Empress|Pope|Pharaoh|Tsar|Czar|Sultan|Prince|Princess|"
    r"Duke|Duchess|Archduke|Kaiser|Shah|Caliph|Grand\s+Duke|Elector|Margrave|Landgrave"
)

_NON_REGNAL_PREFIXES: tuple[str, ...] = (
    "World War",
    "War",
    "Chapter",
    "Part",
    "Act",
    "Scene",
    "Book",
    "Volume",
    "Section",
    "Phase",
    "Stage",
    "Type",
    "Class",
    "Grade",
    "Tier",
    "Level",
    "Mark",
    "Model",
    "Apollo",
    "Voyager",
    "Gemini",
    "Mercury",
    "Saturn",
    "Division",
    "Corps",
    "Army",
    "Legion",
    "Article",
    "Amendment",
    "Figure",
    "Table",
    "Appendix",
    "Block",
    "Sector",
    "Zone",
    "Deck",
    "Pier",
    "Bunker",
    "Episode",
    "Series",
)
_NON_REGNAL_PREFIX_RE = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in _NON_REGNAL_PREFIXES) + r")\s+(" + _ROMAN_CARDINAL_PATTERN + r")\b"
)

# Título monárquico/papal + 1-2 nombres propios capitalizados + número romano (incluyendo I -> the First).
_TITLED_MONARCH_ROMAN_RE = re.compile(
    rf"\b(?P<title>{_REGNAL_TITLES_PATTERN})\s+"
    rf"(?P<name>[A-ZÀ-Ý][a-zà-ÿ]{{2,}}(?:\s+[A-ZÀ-Ý][a-zà-ÿ]{{2,}})?)\s+"
    rf"(?P<roman>{_ROMAN_ALL_PATTERN})(?P<poss>'s)?\b"
)

# Nombre propio capitalizado + número romano >= II (excluyendo el pronombre "I" y palabras no-nombre).
_STANDALONE_MONARCH_ROMAN_RE = re.compile(
    rf"\b(?P<name>[A-ZÀ-Ý][a-zà-ÿ]{{2,}})\s+(?P<roman>{_ROMAN_GE2_PATTERN})(?P<poss>'s)?\b"
)

_NON_MONARCH_CAPITALIZED_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "but", "for", "nor", "yet", "from", "with", "into", "onto", "over",
        "under", "after", "before", "during", "when", "where", "while", "since", "until",
        "this", "that", "these", "those", "there", "here", "then", "now", "soon", "still",
        "just", "only", "even", "each", "every", "some", "many", "most", "all", "however",
        "although", "because", "meanwhile", "inside", "outside", "beneath", "beyond",
        "across", "through", "around", "behind", "beside", "between", "against", "toward",
        "towards", "first", "second", "third", "one", "two", "three", "yesterday", "today",
        "tomorrow", "war", "chapter", "part", "act", "scene", "book", "volume", "section",
        "phase", "stage", "type", "class", "grade", "tier", "level", "mark", "model",
        "apollo", "voyager", "gemini", "mercury", "saturn", "division", "corps", "army",
        "legion", "article", "amendment", "figure", "table", "appendix", "block", "sector",
        "zone", "deck", "pier", "bunker", "episode", "series",
    }
)

_MONTH_DATE_RE = re.compile(
    r"\b("
    r"January|February|March|April|May|June|July|August|September|October|November|December"
    r")\s+(\d{1,2})(?:st|nd|rd|th)?\s*,\s*(1[1-9]\d{2}|20\d{2})\b",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(
    r"(?<![A-Za-z\d$€£#.])"
    r"(1[1-9]\d{2}|20\d{2})"
    r"(?![A-Za-z\d%]|[.,]\d)"
    r"(?!\s+(?:feet|ft|meters|metres|miles|kilometers|km|pounds|lbs|kg|dollars|euros|tons|degrees|percent)\b)",
    re.IGNORECASE,
)


def _two_digit_to_english(value: int) -> str:
    if value < 20:
        return _ONES[value]
    tens_part = _TENS[value // 10]
    ones_part = value % 10
    if ones_part == 0:
        return tens_part
    return f"{tens_part}-{_ONES[ones_part]}"


def day_to_english_ordinal(day: int) -> str:
    """Convierte un número de día (1–31) a su ordinal hablado en inglés."""
    if day not in _DAY_ORDINALS:
        raise ValueError(f"Día fuera de rango (1–31): {day}")
    return _DAY_ORDINALS[day]


def year_to_english_words(year: int) -> str:
    """Convierte un año de 4 dígitos (1100–2099) a lectura natural hablada en inglés.

    Ejemplos:
        1959 -> "nineteen fifty-nine"
        1975 -> "nineteen seventy-five"
        1525 -> "fifteen twenty-five"
        1905 -> "nineteen oh-five"
        1900 -> "nineteen hundred"
        2004 -> "two thousand four"
        2024 -> "twenty twenty-four"
    """
    if 1100 <= year <= 1999:
        century = year // 100
        remainder = year % 100
        century_word = _ONES[century]
        if remainder == 0:
            return f"{century_word} hundred"
        if remainder < 10:
            return f"{century_word} oh-{_ONES[remainder]}"
        return f"{century_word} {_two_digit_to_english(remainder)}"

    if 2000 <= year <= 2099:
        remainder = year - 2000
        if remainder == 0:
            return "two thousand"
        if remainder < 10:
            return f"two thousand {_ONES[remainder]}"
        return f"twenty {_two_digit_to_english(remainder)}"

    return str(year)


def _balance_paired_quotes(text: str, open_q: str, close_q: str) -> str:
    """Elimina comillas apareadas (`“`/`”` o `«`/`»`) mal cerradas o huérfanas."""
    chars = list(text)
    stack: list[int] = []
    remove_indices: set[int] = set()
    for idx, ch in enumerate(chars):
        if ch == open_q:
            stack.append(idx)
        elif ch == close_q:
            if stack:
                stack.pop()
            else:
                remove_indices.add(idx)
    remove_indices.update(stack)
    if not remove_indices:
        return text
    return "".join(ch for idx, ch in enumerate(chars) if idx not in remove_indices)


def _balance_straight_double_quotes(text: str) -> str:
    """Elimina comillas dobles rectas (`"`) mal cerradas cuando la cantidad es impar."""
    quote_positions = [idx for idx, ch in enumerate(text) if ch == '"']
    if len(quote_positions) % 2 == 0:
        return text

    chars = list(text)
    stack: list[int] = []
    remove_indices: set[int] = set()
    length = len(chars)
    for pos in quote_positions:
        prev_ch = chars[pos - 1] if pos > 0 else ""
        next_ch = chars[pos + 1] if pos + 1 < length else ""
        is_open = (pos == 0 or prev_ch.isspace() or prev_ch in "([{-—") and bool(next_ch and not next_ch.isspace())
        is_close = (pos == length - 1 or next_ch.isspace() or next_ch in ",.;:!?)]}-—") and bool(prev_ch and not prev_ch.isspace())
        if is_open and not is_close:
            stack.append(pos)
        elif is_close and not is_open:
            if stack:
                stack.pop()
            else:
                remove_indices.add(pos)
        else:
            if stack:
                stack.pop()
            else:
                stack.append(pos)
    remove_indices.update(stack)

    if not remove_indices:
        remove_indices.add(quote_positions[-1])
    result = "".join(ch for idx, ch in enumerate(chars) if idx not in remove_indices)
    # Garantizar paridad final incluso en casos ambiguos
    if result.count('"') % 2 == 1:
        last_pos = result.rfind('"')
        result = result[:last_pos] + result[last_pos + 1 :]
    return result


def normalize_dialogue_voice_tags(text: str) -> str:
    """Unifica las etiquetas de voz como `[VOZ_FEMENINA]"réplica"`.

    Van pegadas a la comilla para no sumar palabras en los conteos por espacios. Corrige variantes del LLM:
    minúsculas, `[VOZ FEMENINA]`, dos puntos, la etiqueta escrita dentro de la cita y la comilla de apertura doble.
    """
    if not text or not DIALOGUE_VOICE_TAG_RE.search(text):
        return text
    text = _DOUBLE_OPENED_VOICE_TAG_RE.sub(lambda m: f'{m.group(1)}"', text)
    moved = _QUOTED_DIALOGUE_VOICE_TAG_RE.sub(lambda m: f"{m.group(2)}{m.group(1)}", text)

    def _canonical(match: re.Match[str]) -> str:
        glue = "" if moved[match.end() : match.end() + 1] in tuple("\"“«'‘\n") else " "
        return f"[{match.group(1).upper().replace(' ', '_')}]{glue}"

    return DIALOGUE_VOICE_TAG_RE.sub(_canonical, moved)


def strip_dialogue_voice_tags(text: str) -> str:
    """Quita las etiquetas de voz sin tocar el resto del texto."""
    return DIALOGUE_VOICE_TAG_RE.sub("", text) if text else text


def protect_dialogue_voice_tags(text: str) -> tuple[str, list[str]]:
    """Reemplaza las etiquetas de voz por marcadores que sobreviven a los sanitizadores de corchetes."""
    if not text or not DIALOGUE_VOICE_TAG_RE.search(text):
        return text, []
    tags: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        tags.append(match.group(1))
        return f"xttsvoicetag{len(tags) - 1}x "

    return DIALOGUE_VOICE_TAG_RE.sub(_repl, normalize_dialogue_voice_tags(text)), tags


def restore_dialogue_voice_tags(text: str, tags: list[str]) -> str:
    """Restaura las etiquetas de voz protegidas tras la sanitización."""
    if not tags or not text:
        return text

    def _repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return f"[{tags[idx]}] " if idx < len(tags) else ""

    return normalize_dialogue_voice_tags(_DIALOGUE_VOICE_PLACEHOLDER_RE.sub(_repl, text))


def strip_script_dialogue_voice_tags(script: Any) -> Any:
    """Copia de un `ScriptDocument` sin etiquetas de voz, para subtítulos, QA, video y metadatos.

    Devuelve el mismo objeto si no hay etiquetas.
    """
    if not any(DIALOGUE_VOICE_TAG_RE.search(scene.narration_text or "") for scene in script.scenes):
        return script
    scenes = [
        scene.model_copy(update={"narration_text": strip_dialogue_voice_tags(scene.narration_text)})
        for scene in script.scenes
    ]
    return script.model_copy(update={"scenes": scenes})


def _normalize_spoken_text(text: str, *, language: str) -> str:
    """Texto hablado estable: volver a normalizarlo (como hace cada proveedor TTS) ya no cambia ninguna palabra."""
    spoken = normalize_text_for_tts(text, language=language)
    for _ in range(3):
        again = normalize_text_for_tts(spoken, language=language)
        if again == spoken:
            break
        spoken = again
    return spoken


def resolve_spoken_title(title: str, *, language: str) -> str:
    """Título único para la tarjeta inicial y la voz.

    Conserva la puntuación original si la voz lee las mismas palabras; si no (`CEO`, `$5,000`), usa las habladas.
    """
    display = sanitize_display_text(title, language=language, drop_heading_lines=False).strip()
    spoken = _normalize_spoken_text(display, language=language)
    same_words = re.findall(r"\w+", display.casefold()) == re.findall(r"\w+", spoken.casefold())
    return display if same_words or not spoken else spoken


def build_spoken_script(script: Any) -> Any:
    """Copia de un `ScriptDocument` con el texto que realmente pronuncia la voz (`CEO` -> `director general`).

    Es la fuente única para síntesis, alineación, subtítulos y tarjeta. Conserva las etiquetas de voz y no incluye
    el léxico fonético (`WiFi` -> `Guai-fai`), que cambia la pronunciación pero no las palabras.
    """
    scenes = []
    for scene in script.scenes:
        protected, tags = protect_dialogue_voice_tags(scene.narration_text)
        spoken = restore_dialogue_voice_tags(_normalize_spoken_text(protected, language=script.language), tags)
        scenes.append(scene.model_copy(update={"narration_text": spoken or scene.narration_text}))
    title = resolve_spoken_title(script.title, language=script.language) or script.title
    return script.model_copy(update={"title": title, "scenes": scenes})


def strip_markdown_formatting(text: str, *, drop_heading_lines: bool = False) -> str:
    """Elimina de forma determinística todo formato Markdown dejando solo texto plano limpio.

    Limpia:
    - Links `[texto](url)` -> `texto`
    - Bloques de código ```` ```...``` ```` y código inline `` `texto` `` -> `texto`
    - Citas blockquote `> texto` -> `texto`
    - Encabezados `#`, `##`, ... (eliminando la línea si `drop_heading_lines=True` o el prefijo `# `)
    - Negritas/itálicas `*texto*`, `**texto**`, `***texto***`, `_texto_`, `__texto__`, `___texto___`
      (incluyendo posesivos adyacentes como `*Il Piccolo*'s` -> `Il Piccolo's`)
    - Asteriscos y backticks residuales sueltos.
    """
    if not text:
        return ""
    result = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1. Links Markdown [texto](url) -> texto (antes de cualquier limpieza de corchetes)
    result = _MARKDOWN_LINK_RE.sub(r"\1", result)

    # 2. Bloques de código y código inline (antes de normalizar apóstrofes donde ` -> ')
    result = _MARKDOWN_FENCED_CODE_RE.sub(r"\1", result)
    result = _MARKDOWN_INLINE_CODE_RE.sub(r"\1", result)
    result = result.replace("`", "")

    # 3. Blockquotes (`> `) y encabezados (`# `)
    result = _MARKDOWN_BLOCKQUOTE_PREFIX_RE.sub("", result)
    if drop_heading_lines:
        kept: list[str] = []
        for line in result.split("\n"):
            if _MARKDOWN_HEADING_RE.match(line):
                continue
            kept.append(line)
        result = "\n".join(kept)
    else:
        result = _MARKDOWN_HEADING_PREFIX_RE.sub("", result)

    # 4. Bullets de lista con `* `
    result = _MD_BULLET_LINE_RE.sub("", result)

    # 5. Envoltorios `*...*` y `_..._` (iterativo para anidados como `**_texto_**`)
    for _ in range(4):
        prev = result
        result = _MD_ASTERISK_WRAPPED_RE.sub(r"\1", result)
        result = _MD_UNDERSCORE_WRAPPED_RE.sub(r"\1", result)
        if result == prev:
            break

    # 6. Cualquier asterisco suelto remanente
    result = result.replace("*", "")

    # 7. Compactar espacios horizontales por línea preservando saltos de párrafo
    cleaned_lines = [
        _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _HORIZONTAL_WS_RE.sub(" ", line).strip())
        for line in result.split("\n")
    ]
    return "\n".join(cleaned_lines).strip()


def detect_markdown_syntax(text: str) -> list[str]:
    """Detecta cualquier sintaxis Markdown remanente (`*`, `_palabra_`, `` ` ``, `#`, `>`, `[t](url)`)."""
    if not text:
        return []
    findings: list[str] = []
    seen: set[str] = set()

    def _add(sample: str) -> None:
        cleaned = sample.strip().replace("\n", " ")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            findings.append(cleaned)

    for match in _MD_DETECT_LINK_RE.finditer(text):
        _add(match.group(0))
    for match in _MD_DETECT_ASTERISK_RE.finditer(text):
        _add(match.group(0))
    for match in _MD_DETECT_UNDERSCORE_RE.finditer(text):
        _add(match.group(0))
    for match in _MD_DETECT_BACKTICK_RE.finditer(text):
        _add(match.group(0))
    for match in _MD_DETECT_HEADING_RE.finditer(text):
        _add(match.group(0))
    for match in _MD_DETECT_BLOCKQUOTE_RE.finditer(text):
        _add(match.group(0))

    return findings


_ENGLISH_MONTHS_PATTERN = (
    r"January|February|March|April|May|June|July|August|September|October|November|December"
)
_ORDINAL_WORD_TO_DAY: dict[str, int] = {v: k for k, v in _DAY_ORDINALS.items()}
_ORDINAL_WORD_PATTERN = "|".join(
    sorted((re.escape(w) for w in _ORDINAL_WORD_TO_DAY), key=len, reverse=True)
).replace(r"\-", r"[-\s]")

_WORD_TO_ONE: dict[str, int] = {word: idx for idx, word in enumerate(_ONES)}
_WORD_TO_TEN: dict[str, int] = {word: val * 10 for val, word in _TENS.items()}

_CENTURY_11_19_WORDS = "|".join(_ONES[11:20])
_TENS_WORDS = "|".join(_TENS.values())
_ONES_1_9_WORDS = "|".join(_ONES[1:10])
_TEENS_10_19_WORDS = "|".join(_ONES[10:20])

_SPELLED_YEAR_1100_1999_RE = re.compile(
    rf"\b(?P<century>{_CENTURY_11_19_WORDS})\s+"
    rf"(?:"
    rf"(?P<hundred>hundred)"
    rf"|oh[-\s](?P<oh_one>{_ONES_1_9_WORDS})"
    rf"|(?P<teen>{_TEENS_10_19_WORDS})"
    rf"|(?P<tens>{_TENS_WORDS})(?:[-\s](?P<ones>{_ONES_1_9_WORDS}))?"
    rf")\b",
    re.IGNORECASE,
)

_SPELLED_YEAR_2010_2099_RE = re.compile(
    rf"\b(?P<century>twenty)\s+"
    rf"(?:"
    rf"(?P<teen>{_TEENS_10_19_WORDS})"
    rf"|(?P<tens>{_TENS_WORDS})(?:[-\s](?P<ones>{_ONES_1_9_WORDS}))?"
    rf")\b",
    re.IGNORECASE,
)

_SPELLED_YEAR_2000_2009_RE = re.compile(
    rf"\b(?P<prefix>in|of|by|since|until|from|around|circa|after|before|during)\s+"
    rf"two\s+thousand(?:\s+(?:and\s+)?(?P<ones>{_ONES_1_9_WORDS}))?\b"
    rf"(?!\s+(?:years?|months?|days?|miles?|feet|meters?|metres|kilometers?|km|men|women|people|soldiers|crew|ships?|vessels?|tons?|pounds?|dollars?|euros?)\b)",
    re.IGNORECASE,
)

_SPELLED_MONTH_DAY_YEAR_RE = re.compile(
    rf"\b(?P<month>{_ENGLISH_MONTHS_PATTERN})\s+"
    rf"(?:(?P<ord_day>{_ORDINAL_WORD_PATTERN})|(?P<num_day>\d{{1,2}})(?:st|nd|rd|th)?)"
    rf"\s*,\s*(?P<year>1[1-9]\d{{2}}|20\d{{2}})\b",
    re.IGNORECASE,
)


def _parse_spelled_year_match(match: re.Match[str]) -> str:
    century_word = match.group("century").lower()
    century = 20 if century_word == "twenty" else _WORD_TO_ONE[century_word]
    if match.groupdict().get("hundred"):
        return str(century * 100)
    if match.groupdict().get("oh_one"):
        return str(century * 100 + _WORD_TO_ONE[match.group("oh_one").lower()])
    if match.group("teen"):
        return str(century * 100 + _WORD_TO_ONE[match.group("teen").lower()])
    tens = _WORD_TO_TEN[match.group("tens").lower()]
    ones = _WORD_TO_ONE[match.group("ones").lower()] if match.group("ones") else 0
    return str(century * 100 + tens + ones)


def normalize_spelled_english_dates_to_digits(text: str) -> str:
    """Convierte años y fechas deletreados en inglés (`nineteen forty`, `June fifth, nineteen forty-seven`) a dígitos (`1940`, `June 5, 1947`).

    Se usa exclusivamente para `display_text` (guion final, subtítulos, Evidence Files, Timelines y HUDs),
    evitando que expansiones fonéticas o años escritos en palabras por el LLM se filtren en pantalla.
    """
    if not text:
        return ""
    result = _SPELLED_YEAR_1100_1999_RE.sub(_parse_spelled_year_match, text)
    result = _SPELLED_YEAR_2010_2099_RE.sub(_parse_spelled_year_match, result)
    result = _SPELLED_YEAR_2000_2009_RE.sub(
        lambda m: f"{m.group('prefix')} {2000 + (_WORD_TO_ONE[m.group('ones').lower()] if m.group('ones') else 0)}",
        result,
    )

    def _replace_month_day_year(match: re.Match[str]) -> str:
        month = match.group("month")
        year = match.group("year")
        if match.group("ord_day"):
            ord_key = re.sub(r"\s+", "-", match.group("ord_day").strip().lower())
            day_num = _ORDINAL_WORD_TO_DAY.get(ord_key)
            if day_num is None:
                return match.group(0)
            return f"{month} {day_num}, {year}"
        return f"{month} {int(match.group('num_day'))}, {year}"

    result = _SPELLED_MONTH_DAY_YEAR_RE.sub(_replace_month_day_year, result)
    return result


def _strip_structural_markers_from_paragraph(raw_para: str, *, has_other_paragraphs: bool = False) -> str:
    """Limpia encabezados Markdown, numeración de capítulos/escenas, corchetes, formato Markdown y comillas rotas."""
    # Limpiar links y código inline primero para que `[texto](url)` no sea borrado por `_BRACKET_STAGE_DIR_RE`
    # ni `` `texto` `` sea convertido en comillas simples por `_TYPOGRAPHIC_APOSTROPHE_TABLE`.
    pre_cleaned = _MARKDOWN_LINK_RE.sub(r"\1", raw_para)
    pre_cleaned = _MARKDOWN_FENCED_CODE_RE.sub(r"\1", pre_cleaned)
    pre_cleaned = _MARKDOWN_INLINE_CODE_RE.sub(r"\1", pre_cleaned).replace("`", "")

    lines = [line.strip() for line in pre_cleaned.splitlines() if line.strip()]
    if not lines:
        return ""

    kept_lines: list[str] = []
    can_drop_heading = len(lines) > 1 or has_other_paragraphs

    for line in lines:
        # 0. Eliminar blockquotes (`> `) y acotaciones entre corchetes antes de evaluar encabezados/puntuación
        line = _MARKDOWN_BLOCKQUOTE_PREFIX_RE.sub("", line)
        line = _BRACKET_STAGE_DIR_RE.sub(" ", line)
        line = _HORIZONTAL_WS_RE.sub(" ", line).strip()
        if not line:
            continue

        # 1. Encabezados Markdown (`#`, `##`, etc.)
        md_match = _MARKDOWN_HEADING_RE.match(line)
        if md_match:
            continue

        # 2. Prefijos de capítulo/escena al inicio de línea (`Chapter 2:`, `Scene 1:`, etc.)
        chap_match = _CHAPTER_SCENE_PREFIX_RE.match(line)
        if chap_match:
            remainder = line[chap_match.end() :].strip()
            if not remainder:
                continue
            if can_drop_heading and not _SENTENCE_END_PUNCT_RE.search(remainder) and len(remainder.split()) <= 10:
                continue
            line = remainder

        # 3. Numeración al inicio de línea (`1.`, `2.`, `1)`, `2)`)
        num_match = _NUMBERED_LINE_PREFIX_RE.match(line)
        if num_match:
            remainder = line[num_match.end() :].strip()
            if not remainder:
                continue
            if can_drop_heading and not _SENTENCE_END_PUNCT_RE.search(remainder) and len(remainder.split()) <= 10:
                continue
            line = remainder

        # Re-chequear si tras quitar numeración quedó `Chapter X:` o `Scene X:`
        chap_match_after = _CHAPTER_SCENE_PREFIX_RE.match(line)
        if chap_match_after:
            remainder = line[chap_match_after.end() :].strip()
            if not remainder:
                continue
            if can_drop_heading and not _SENTENCE_END_PUNCT_RE.search(remainder) and len(remainder.split()) <= 10:
                continue
            line = remainder

        kept_lines.append(line)

    if not kept_lines:
        return ""

    joined = " ".join(kept_lines)
    # 4. Acotaciones entre corchetes (`[pause]`, `[music]`, etc.)
    joined = _BRACKET_STAGE_DIR_RE.sub(" ", joined)
    # 5. Todo formato Markdown residual (`*...*`, `**...**`, `_..._`, `__...__`, `` `...` ``, `#`, `>`, links)
    joined = strip_markdown_formatting(joined, drop_heading_lines=False)
    # 6. Comillas tipográficas, mal cerradas, posesivos rotos, comillas simples literales y tokens pegados
    joined = _balance_paired_quotes(joined, "“", "”")
    joined = _balance_paired_quotes(joined, "«", "»")
    joined = normalize_typographic_quotes(joined)
    joined = _balance_straight_double_quotes(joined)
    joined = repair_broken_possessives(joined)
    joined = strip_literal_single_quotes(joined)
    joined = split_suspicious_glued_tokens(joined)
    # 7. Compactar espacios y puntuación
    joined = _HORIZONTAL_WS_RE.sub(" ", joined).strip()
    joined = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", joined)
    return joined.strip()


def normalize_typographic_quotes(text: str) -> str:
    """Normaliza apóstrofes y comillas tipográficas (`’`, `‘`, `“`, `”`) a ASCII estándar."""
    if not text:
        return ""
    return text.translate(_TYPOGRAPHIC_APOSTROPHE_TABLE).translate(_TYPOGRAPHIC_DOUBLE_QUOTE_TABLE)


def detect_broken_possessives(text: str) -> list[str]:
    """Detecta posesivos rotos como `farol S light` o espacios antes/después del apóstrofe (`farol 's`)."""
    if not text:
        return []
    normalized = normalize_typographic_quotes(text)
    findings: list[str] = []
    seen: set[str] = set()

    for match in _SPACED_POSSESSIVE_OR_CONTRACTION_RE.finditer(normalized):
        snippet = match.group(0).strip()
        key = snippet.lower()
        if key not in seen:
            seen.add(key)
            findings.append(snippet)

    for match in _BROKEN_UPPER_S_POSSESSIVE_RE.finditer(normalized):
        stem = match.group(1)
        if stem.lower() in _NON_POSSESSIVE_BEFORE_S:
            continue
        snippet = match.group(0).strip()
        key = snippet.lower()
        if key not in seen:
            seen.add(key)
            findings.append(snippet)

    return findings


def repair_broken_possessives(text: str) -> str:
    """Repara posesivos/contracciones rotos (`farol S light` -> `farol's light`, `farol 's` -> `farol's`)."""
    if not text:
        return ""
    result = _SPACED_POSSESSIVE_OR_CONTRACTION_RE.sub(
        lambda m: f"{m.group(1)}'{m.group(2).lower()}",
        text,
    )

    def _replace_upper_s(match: re.Match[str]) -> str:
        stem = match.group(1)
        if stem.lower() in _NON_POSSESSIVE_BEFORE_S:
            return match.group(0)
        return f"{stem}'s"

    return _BROKEN_UPPER_S_POSSESSIVE_RE.sub(_replace_upper_s, result)


def detect_suspicious_glued_tokens(text: str) -> list[str]:
    """Detecta tokens camelCase/pegados sospechosos en prosa narrativa (ej. `EstMasks`, `farolLight`)."""
    if not text:
        return []
    findings: list[str] = []
    seen: set[str] = set()
    for match in _CAMEL_CASE_TOKEN_RE.finditer(text):
        token = match.group(0)
        if token.lower() in _LEGIT_CAMEL_ALLOWLIST:
            continue
        if _LEGIT_CAMEL_PREFIX_RE.match(token):
            continue
        if token not in seen:
            seen.add(token)
            findings.append(token)
    return findings


def split_suspicious_glued_tokens(text: str) -> str:
    """Separa tokens camelCase/pegados sospechosos (`EstMasks` -> `Est Masks`) sin tocar apellidos/marcas legítimas."""
    if not text:
        return ""

    def _replace_token(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.lower() in _LEGIT_CAMEL_ALLOWLIST or _LEGIT_CAMEL_PREFIX_RE.match(token):
            return token
        return _CAMEL_BOUNDARY_RE.sub(r"\1 \2", token)

    return _CAMEL_CASE_TOKEN_RE.sub(_replace_token, text)


def strip_literal_single_quotes(text: str) -> str:
    """Elimina comillas simples literales alrededor de términos comunes (`'EstMasks'`, `'rise'`) sin romper contracciones."""
    if not text or "'" not in text:
        return text

    def _unwrap(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        return inner

    result = _LITERAL_SINGLE_QUOTED_RE.sub(_unwrap, text)
    result = _STRAY_SINGLE_QUOTE_RE.sub(" ", result)
    return result


class PreTTSSanitizationError(ValueError):
    """Error lanzado cuando un fragmento de texto queda vacío o ilegible tras la sanitización pre-TTS."""


_PARENTHETICAL_STAGE_DIR_RE = re.compile(
    r"\(\s*(?:pausa(?:\s+larga|\s+breve|\s+corta)?|pause(?:\s+briefly)?|silencio|silence|"
    r"suspiro|sigh|risas|laughter|m[uú]sica|music|voz\s+baja|whisper(?:ing)?|efectos?\s+de\s+sonido|"
    r"sfx|fade\s+(?:in|out)|corte|cut|escena\s+\d+|scene\s+\d+)\s*\)",
    re.IGNORECASE,
)
_SPEAKER_LABEL_PREFIX_RE = re.compile(
    r"^\s*(?:narrador(?:a)?|narrator|locutor(?:a)?|host|speaker|voz\s+en\s+off|voiceover)\s*:\s*",
    re.IGNORECASE | re.MULTILINE,
)
_RARE_TTS_CHARS_RE = re.compile(
    r"[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u2028\u2029•▪▫◆◇■□●○★☆►▸▶◄◂◀→←↑↓⇒⇐⇔|~^`\\#]|"
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF]"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_STRAY_SSML_ANGLE_RE = re.compile(r"[<>]+")
_STRAY_AMPERSAND_RE = re.compile(r"\s*&\s*")
_DUP_CONSECUTIVE_WORD_UNICODE_RE = re.compile(
    r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,})\s+\1\b",
    re.IGNORECASE,
)
_SEMICOLON_UPPER_RE = re.compile(r"\s*;\s*(?=[A-ZÁÉÍÓÚÑ¡¿])")
_SEMICOLON_LOWER_RE = re.compile(r"\s*;\s*")
_ANY_EMDASH_RE = re.compile(r"\s*[—–]+\s*")
_MULTI_ELLIPSIS_RE = re.compile(r"(?:\.{2,}|…)(?:\s*(?:\.{2,}|…))+")
_CURRENCY_SCALED_RE = re.compile(
    r"(?:US\$|USD\s*|\$|€|£)\s*(\d+(?:[.,]\d+)?)\s*([KMB])\b",
    re.IGNORECASE,
)
_CURRENCY_PLAIN_RE = re.compile(
    r"(US\$|\$|€|£)\s*(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)\b"
)
_PERCENT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_AMPERSAND_BETWEEN_WORDS_RE = re.compile(r"(?<=\w)\s*&\s*(?=\w)")


def detect_duplicate_consecutive_words(text: str) -> list[str]:
    """Detecta palabras duplicadas consecutivas (ej. `'el el'`, `'the the'`)."""
    if not text:
        return []
    return [m.group(0) for m in _DUP_CONSECUTIVE_WORD_UNICODE_RE.finditer(text)]


def strip_stage_directions_and_speaker_labels(text: str) -> str:
    """Elimina acotaciones escénicas `[Escena 1]`, `(pausa)` y etiquetas `Narrador:`/`Narrator:`."""
    if not text:
        return ""
    cleaned = _BRACKET_STAGE_DIR_RE.sub(" ", text)
    cleaned = _PARENTHETICAL_STAGE_DIR_RE.sub(" ", cleaned)
    cleaned = _SPEAKER_LABEL_PREFIX_RE.sub("", cleaned)
    return cleaned


def count_alnum_chars(text: str) -> int:
    """Cuenta caracteres alfanuméricos Unicode (incluyendo tildes y `ñ`)."""
    if not text:
        return 0
    return sum(1 for ch in text if ch.isalnum())


def strip_invisible_and_control_chars(text: str) -> str:
    """Elimina caracteres de control (`\\x00-\\x1f` salvo `\\n`, `\\r`, `\\t`) e invisibles Unicode (`Cf`/`Cc`, ej. `\\u2060`)."""
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    out: list[str] = []
    for ch in cleaned:
        if ch in ("\n", "\r", "\t"):
            out.append(ch)
            continue
        if ch in ("\u2028", "\u2029"):
            out.append("\n")
            continue
        if unicodedata.category(ch) in {"Cf", "Cc"}:
            continue
        out.append(ch)
    return "".join(out)


def sanitize_ssml_unsafe_chars(text: str, *, language: str = "en") -> str:
    """Limpia caracteres que rompen el SSML de EdgeTTS (`&`, `<`, `>`, `\\x00-\\x1f`, invisibles Unicode) sin borrar texto real."""
    if not text:
        return ""
    cleaned = strip_invisible_and_control_chars(text)
    if "&" in cleaned:
        conj = " y " if _is_spanish_language(language) else " and "
        cleaned = _STRAY_AMPERSAND_RE.sub(conj, cleaned)
    if "<" in cleaned or ">" in cleaned:
        cleaned = _STRAY_SSML_ANGLE_RE.sub(" ", cleaned)
    return cleaned


_UNSUPPORTED_SUBTITLE_AND_TTS_CHAR_RE = re.compile(
    r"[^\x09\x0a\x0d\x20-\x29\x2b-\x3b\x3d\x3f-\x5a\x61-\x7a"
    r"\u00a1\u00a3\u00aa\u00ab\u00b0\u00b7\u00ba\u00bb\u00bf"
    r"\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f"
    r"\u2013\u2014\u2018\u2019\u201c\u201d\u2026\u20ac]"
)
_STRAY_PROBLEM_SYMBOLS_RE = re.compile(r"[*_~`^|\\\[\]]+")
_STRAY_HASH_NON_NUMERIC_RE = re.compile(r"#(?!\d)")
_ANY_HASH_RE = re.compile(r"#")
_QUEST_EXCL_DOT_RE = re.compile(r"([?!])\s*\.+")


def sanitize_unicode_and_symbols_common(text: str, *, strip_all_hashes: bool = True) -> str:
    """Sanitizador común pre-TTS y pre-subtítulos:
    - Elimina emojis, viñetas Unicode (`☐`, `•`, etc.) y caracteres fuera del rango soportado
      por las fuentes de subtítulos (Latin-1/español estándar + puntuación básica).
    - Elimina/normaliza símbolos problemáticos para TTS (`#` aislado o hashtag que el TTS lee
      como 'Número.', `*`, `_`, `~`, corchetes `[`/`]`, y colisiones `?.` -> `?`, `!.` -> `!`).
    """
    if not text:
        return ""
    cleaned = strip_invisible_and_control_chars(text)
    cleaned = _RARE_TTS_CHARS_RE.sub(" ", cleaned) if strip_all_hashes else _RARE_TTS_CHARS_RE.sub(
        lambda m: "#" if m.group(0) == "#" else " ", cleaned
    )
    cleaned = _ANY_HASH_RE.sub(" ", cleaned) if strip_all_hashes else _STRAY_HASH_NON_NUMERIC_RE.sub(" ", cleaned)
    cleaned = _STRAY_PROBLEM_SYMBOLS_RE.sub(" ", cleaned)
    cleaned = _UNSUPPORTED_SUBTITLE_AND_TTS_CHAR_RE.sub(" ", cleaned)
    cleaned = _QUEST_EXCL_DOT_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def strip_rare_tts_characters(text: str) -> str:
    """Elimina caracteres decorativos, emojis, invisibles, control y símbolos raros que confunden al TTS."""
    if not text:
        return ""
    return sanitize_unicode_and_symbols_common(text)


def normalize_symbols_and_currencies_for_tts(text: str, *, language: str = "en") -> str:
    """Normaliza símbolos de moneda (`$500`), porcentajes (`45%`) y `&` a lectura natural según `en`/`es`."""
    if not text:
        return ""
    is_es = _is_spanish_language(language)

    def _unit_name(symbol: str, singular: bool) -> str:
        sym = symbol.strip().upper()
        if sym in {"$", "US$", "USD"}:
            if is_es:
                return "dólar" if singular else "dólares"
            return "dollar" if singular else "dollars"
        if sym == "€":
            return "euro" if singular else "euros"
        if sym == "£":
            if is_es:
                return "libra" if singular else "libras"
            return "pound" if singular else "pounds"
        return ""

    def _replace_scaled(match: re.Match[str]) -> str:
        full = match.group(0)
        sym = "€" if "€" in full else ("£" if "£" in full else "$")
        num = match.group(1)
        scale = match.group(2).upper()
        if is_es:
            scale_map = {"K": "mil", "M": "millones de", "B": "mil millones de"}
            unit = _unit_name(sym, False)
            return f"{num} {scale_map[scale]} {unit}"
        scale_map_en = {"K": "thousand", "M": "million", "B": "billion"}
        unit = _unit_name(sym, False)
        return f"{num} {scale_map_en[scale]} {unit}"

    def _replace_plain(match: re.Match[str]) -> str:
        sym = match.group(1)
        raw_num = match.group(2)
        numeric_check = raw_num.replace(",", "")
        singular = numeric_check in {"1", "1.0", "1.00"}
        unit = _unit_name(sym, singular)
        return f"{raw_num} {unit}" if unit else match.group(0)

    result = _CURRENCY_SCALED_RE.sub(_replace_scaled, text)
    result = _CURRENCY_PLAIN_RE.sub(_replace_plain, result)
    if is_es:
        result = _PERCENT_RE.sub(r"\1 por ciento", result)
        result = _AMPERSAND_BETWEEN_WORDS_RE.sub(" y ", result)
        result = re.sub(r"\bEE\.\s*UU\.?", "Estados Unidos", result)
    else:
        result = _PERCENT_RE.sub(r"\1 percent", result)
        result = _AMPERSAND_BETWEEN_WORDS_RE.sub(" and ", result)
        result = re.sub(r"\bU\.S\.A\.?", "United States", result)
        result = re.sub(r"\bU\.S\.(?!\w)", "United States", result)
    return result


def clean_stuttered_word_repetitions(text: str) -> str:
    """Elimina cortes o repeticiones tartamudeadas de palabras antes de TTS (ej. 'The catacomb... The catacombs', 'el el')."""
    if not text:
        return ""
    result = text
    # 1) Frase corta cortada + repetición completa: "The catacomb... The catacombs" -> "The catacombs"
    result = _STUTTER_PHRASE_RE.sub(lambda m: f"{m.group(1)} {m.group(3)}", result)
    # 2) Palabra suelta cortada + repetición completa: "catacomb... catacombs" -> "catacombs"
    result = _STUTTER_SINGLE_WORD_RE.sub(lambda m: m.group(2), result)
    # 3) Palabra duplicada consecutiva accidental (incluyendo tildes/ñ): "the the", "el el" -> "the", "el"
    for _ in range(3):
        prev = result
        result = _DUPLICATE_CONSECUTIVE_WORD_RE.sub(lambda m: m.group(1), result)
        result = _DUP_CONSECUTIVE_WORD_UNICODE_RE.sub(lambda m: m.group(1), result)
        if result == prev:
            break
    return result


_TTS_THINK_CLOSED_RE = re.compile(r"<think\b[^>]*>[\s\S]*?</think>", re.IGNORECASE)
_TTS_THINK_UNCLOSED_RE = re.compile(r"<think\b[^>]*>[\s\S]*$", re.IGNORECASE)
_TTS_THINK_STRAY_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def sanitize_text_for_tts(text: str) -> str:
    """Post-procesador obligatorio previo al TTS.

    Elimina marcadores estructurales, bloques `<think>...</think>` y repeticiones/cortes que nunca deben locutarse:
    - Bloques de razonamiento `<think>...</think>` (cerrados o truncados)
    - Encabezados Markdown (`#`, `##`, etc.)
    - Numeración de capítulos/escenas al inicio de línea (`1.`, `2.`, `Chapter 2:`, `Scene 1:`)
    - Corchetes de acotación (`[pause]`, `[music]`, etc.)
    - Comillas mal cerradas (`"`, `“`/`”`, `«`/`»`)
    - Cortes o repeticiones tartamudeadas de palabras (`"The catacomb... The catacombs"`)
    """
    if not text:
        return ""
    stripped = _TTS_THINK_CLOSED_RE.sub("", text)
    stripped = _TTS_THINK_UNCLOSED_RE.sub("", stripped)
    stripped = _TTS_THINK_STRAY_CLOSE_RE.sub("", stripped)
    stripped = strip_invisible_and_control_chars(stripped)
    normalized = stripped.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = [p for p in _PARAGRAPH_BREAK_RE.split(normalized) if p.strip()]
    has_other = len(raw_paragraphs) > 1
    paragraphs: list[str] = []
    for raw_para in raw_paragraphs:
        cleaned = _strip_structural_markers_from_paragraph(raw_para, has_other_paragraphs=has_other)
        cleaned = clean_stuttered_word_repetitions(cleaned)
        if cleaned:
            paragraphs.append(cleaned)
    return "\n\n".join(paragraphs)


_TERMINAL_PARA_END_RE = re.compile(r'[.!?…:]["”’\'\)\]]*$')
_MID_SENTENCE_CONT_END_RE = re.compile(r"[,;—–-]$")
_LOWERCASE_START_RE = re.compile(r"^[a-zà-ÿ]")

_MID_SENTENCE_ELLIPSIS_RE = re.compile(
    r"\s*(?:\.\s*\.\s*\.|…)\s+(?=[a-zà-ÿ])"
)
_COMMA_ELLIPSIS_RE = re.compile(r",\s*(?:\.\s*\.\s*\.|…)\s*|\s*(?:\.\s*\.\s*\.|…)\s*,")
_TRAILING_ELLIPSIS_RE = re.compile(r"\s*(?:\.\s*\.\s*\.|…)(?=\s*$|\s+[A-ZÁÉÍÓÚÑ\"“'¡¿])")
_DUPLICATE_COMMA_RE = re.compile(r",\s*,+")
_COMMA_PUNCT_COLLISION_RE = re.compile(r",\s*([.!?;:])|([.!?;:])\s*,")
_SPACED_DASH_PAUSE_RE = re.compile(r"\s+(?:--+|—|–)\s+")
_TIGHT_MID_PUNCT_RE = re.compile(r"([,;:])([A-Za-zÀ-ÿ])")


def normalize_tts_punctuation(text: str) -> str:
    """Normaliza puntuación intra-oración y elipsis sueltas para evitar pausas artificiales (~1.5s) en TTS.

    - Elimina elipsis en medio de una frase (`"breathe in the cool ... forest air"` -> `"breathe in the cool forest air"`).
    - Convierte elipsis de fin de oración a punto simple `.`.
    - Colapsa comas duplicadas (`,,`, `, ,`), colisiones de puntuación (`.,`, `,.`, `;,`) y guiones espaciados (` -- `, ` — `).
    - Preserva saltos de párrafo (`\\n\\n`) y comas gramaticales normales.
    """
    if not text:
        return ""
    paragraphs: list[str] = []
    for raw_para in _PARAGRAPH_BREAK_RE.split(text):
        para = raw_para.strip()
        if not para:
            continue
        para = _MULTI_ELLIPSIS_RE.sub("...", para)
        para = _COMMA_ELLIPSIS_RE.sub(", ", para)
        para = _MID_SENTENCE_ELLIPSIS_RE.sub(" ", para)
        para = _TRAILING_ELLIPSIS_RE.sub(".", para)
        para = _SPACED_DASH_PAUSE_RE.sub(", ", para)
        para = _ANY_EMDASH_RE.sub(", ", para)
        para = _SEMICOLON_UPPER_RE.sub(". ", para)
        para = _SEMICOLON_LOWER_RE.sub(", ", para)
        para = _DUPLICATE_COMMA_RE.sub(",", para)
        para = _QUEST_EXCL_DOT_RE.sub(r"\1", para)
        para = _COMMA_PUNCT_COLLISION_RE.sub(lambda m: m.group(1) or m.group(2) or "", para)
        para = re.sub(r"^\s*[,;:.]+\s*", "", para)
        para = _TIGHT_MID_PUNCT_RE.sub(r"\1 \2", para)
        para = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", para)
        para = _HORIZONTAL_WS_RE.sub(" ", para).strip()
        if para:
            paragraphs.append(para)
    return "\n\n".join(paragraphs)


def clean_single_newlines(text: str) -> str:
    """Une saltos de línea simples y saltos dobles accidentales a mitad de frase, preservando párrafos reales (`\\n\\n`)."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs: list[str] = []
    for raw_para in _PARAGRAPH_BREAK_RE.split(normalized):
        joined = raw_para.replace("\n", " ")
        compact = _HORIZONTAL_WS_RE.sub(" ", joined).strip()
        if compact:
            raw_paragraphs.append(compact)

    merged: list[str] = []
    for para in raw_paragraphs:
        if merged:
            prev = merged[-1]
            prev_unterminated = not _TERMINAL_PARA_END_RE.search(prev)
            if (prev_unterminated and _LOWERCASE_START_RE.match(para)) or _MID_SENTENCE_CONT_END_RE.search(prev):
                merged[-1] = f"{prev} {para}"
                continue
        merged.append(para)
    return "\n\n".join(merged)


def normalize_english_dates_and_years(text: str) -> str:
    """Convierte fechas con coma y años de 4 dígitos en inglés a forma hablada natural."""
    if not text:
        return ""

    def _replace_date(match: re.Match[str]) -> str:
        month = match.group(1)
        day = int(match.group(2))
        year = int(match.group(3))
        if not (1 <= day <= 31):
            return match.group(0)
        return f"{month} {day_to_english_ordinal(day)}, {year_to_english_words(year)}"

    result = _MONTH_DATE_RE.sub(_replace_date, text)
    result = _YEAR_RE.sub(lambda m: year_to_english_words(int(m.group(1))), result)
    return result


def _is_english_language(language: str | None) -> bool:
    if not language:
        return True
    norm = language.strip().lower().replace("_", "-")
    return norm == "en" or norm.startswith("en-")


def split_sentences_safe(text: str) -> list[str]:
    """Divide texto en oraciones completas (`.`, `?`, `!`) sin cortar en abreviaturas ni en elipsis internas."""
    if not text or not text.strip():
        return []
    protected = _MULTI_DOT_ACRONYM_RE.sub(lambda m: m.group(0).replace(".", _DOT_SENTINEL), text)
    protected = _ABBREV_PROTECT_RE.sub(lambda m: f"{m.group(1)}{_DOT_SENTINEL}", protected)
    protected = _SINGLE_INITIAL_RE.sub(lambda m: f"{m.group(1)}{_DOT_SENTINEL}", protected)
    # Dividir primero por fin de oración estricta (`.`, `?`, `!`), luego por elipsis solo si inicia oración con mayúscula.
    primary_parts = _SENTENCE_SPLIT_RAW_RE.split(protected)
    parts: list[str] = []
    for part in primary_parts:
        for sub in _ELLIPSIS_SENTENCE_BREAK_RE.split(part):
            cleaned = sub.replace(_DOT_SENTINEL, ".").strip()
            if cleaned and any(ch.isalnum() for ch in cleaned):
                parts.append(cleaned)
    return parts


_ES_ABBREVIATION_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDra\.\s*", re.IGNORECASE), "Doctora "),
    (re.compile(r"\bDr\.\s*", re.IGNORECASE), "Doctor "),
    (re.compile(r"\bSra\.\s*", re.IGNORECASE), "Señora "),
    (re.compile(r"\bSrta\.\s*", re.IGNORECASE), "Señorita "),
    (re.compile(r"\bSr\.\s*", re.IGNORECASE), "Señor "),
    (re.compile(r"\bProf\.\s*", re.IGNORECASE), "Profesor "),
    (re.compile(r"\bLic\.\s*", re.IGNORECASE), "Licenciado "),
    (re.compile(r"\bIng\.\s*", re.IGNORECASE), "Ingeniero "),
    (re.compile(r"\bArq\.\s*", re.IGNORECASE), "Arquitecto "),
    (re.compile(r"\bAbg\.\s*", re.IGNORECASE), "Abogado "),
    (re.compile(r"\b(?:Depto|Dpto)\.\s*", re.IGNORECASE), "departamento "),
    (re.compile(r"\bTel\.\s*", re.IGNORECASE), "teléfono "),
    (re.compile(r"\bP[aá]g\.\s*", re.IGNORECASE), "página "),
    (re.compile(r"\bAv\.\s*", re.IGNORECASE), "Avenida "),
    (re.compile(r"\b(?:Nro\.|Núm\.|N°|N\.º)\s*", re.IGNORECASE), "número "),
    (re.compile(r"\bp\.\s*ej\.", re.IGNORECASE), "por ejemplo"),
    (re.compile(r"\bej\.", re.IGNORECASE), "ejemplo"),
    (re.compile(r"\bvs\.?(?=\s|$|[,;:!?])", re.IGNORECASE), "contra"),
    (re.compile(r"\baprox\.", re.IGNORECASE), "aproximadamente"),
    (re.compile(r"\betc\.", re.IGNORECASE), "etcétera"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*km/h\b", re.IGNORECASE), r"\1 kilómetros por hora"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*m/s\b", re.IGNORECASE), r"\1 metros por segundo"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*km\b", re.IGNORECASE), r"\1 kilómetros"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:mts\.?|m)\b(?!\w)", re.IGNORECASE), r"\1 metros"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*cm\b", re.IGNORECASE), r"\1 centímetros"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*kg\b", re.IGNORECASE), r"\1 kilogramos"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:hrs\.?|hs\.)(?=\s|$|[,;:!?])", re.IGNORECASE), r"\1 horas"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*min\.(?=\s|$|[,;:!?])", re.IGNORECASE), r"\1 minutos"),
    (re.compile(r"\b(\d+(?:[.,]\d+)?)\s*seg\.(?=\s|$|[,;:!?])", re.IGNORECASE), r"\1 segundos"),
)
_ES_NESTED_PARENS_RE = re.compile(r"\(([^()]*)\(([^()]*)\)([^()]*)\)")
_ES_EXCESS_EMDASH_RE = re.compile(r"\s*—\s*")

_ES_UNITS: tuple[str, ...] = (
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
)
_ES_TWENTIES: tuple[str, ...] = (
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
)
_ES_TENS: dict[int, str] = {
    3: "treinta",
    4: "cuarenta",
    5: "cincuenta",
    6: "sesenta",
    7: "setenta",
    8: "ochenta",
    9: "noventa",
}
_ES_HUNDREDS: dict[int, str] = {
    1: "ciento",
    2: "doscientos",
    3: "trescientos",
    4: "cuatrocientos",
    5: "quinientos",
    6: "seiscientos",
    7: "setecientos",
    8: "ochocientos",
    9: "novecientos",
}


def number_to_spanish_words(value: int, *, apocope: bool = False) -> str:
    """Convierte un entero no negativo a español hablado natural (hasta miles de millones)."""
    if value < 0:
        return f"menos {number_to_spanish_words(-value, apocope=apocope)}"
    if value < 20:
        if value == 1 and apocope:
            return "un"
        return _ES_UNITS[value]
    if value < 30:
        if value == 21 and apocope:
            return "veintiún"
        return _ES_TWENTIES[value - 20]
    if value < 100:
        tens = value // 10
        ones = value % 10
        if ones == 0:
            return _ES_TENS[tens]
        ones_word = "un" if (ones == 1 and apocope) else _ES_UNITS[ones]
        return f"{_ES_TENS[tens]} y {ones_word}"
    if value == 100:
        return "cien"
    if value < 1000:
        hundreds = value // 100
        rest = value % 100
        if rest == 0:
            return _ES_HUNDREDS[hundreds]
        return f"{_ES_HUNDREDS[hundreds]} {number_to_spanish_words(rest, apocope=apocope)}"
    if value < 1_000_000:
        thousands = value // 1000
        rest = value % 1000
        prefix = "mil" if thousands == 1 else f"{number_to_spanish_words(thousands, apocope=True)} mil"
        if rest == 0:
            return prefix
        return f"{prefix} {number_to_spanish_words(rest, apocope=apocope)}"
    if value < 1_000_000_000:
        millions = value // 1_000_000
        rest = value % 1_000_000
        prefix = "un millón" if millions == 1 else f"{number_to_spanish_words(millions, apocope=True)} millones"
        if rest == 0:
            return prefix
        return f"{prefix} {number_to_spanish_words(rest, apocope=apocope)}"
    billions = value // 1_000_000_000
    rest = value % 1_000_000_000
    prefix = "mil millones" if billions == 1 else f"{number_to_spanish_words(billions, apocope=True)} mil millones"
    if rest == 0:
        return prefix
    return f"{prefix} {number_to_spanish_words(rest, apocope=apocope)}"


def _parse_numeric_string(raw_num: str) -> tuple[int, str | None]:
    """Parsea un número con separadores de miles/decimales (`12,500`, `5.000`, `12,500.50`, `12.5`)."""
    token = raw_num.strip()
    if "," in token and "." in token:
        last_comma = token.rfind(",")
        last_dot = token.rfind(".")
        dec_sep = "," if last_comma > last_dot else "."
        thou_sep = "." if dec_sep == "," else ","
        int_part_str, dec_part_str = token.rsplit(dec_sep, 1)
        int_val = int(int_part_str.replace(thou_sep, ""))
        return int_val, dec_part_str
    if "," in token:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
            return int(token.replace(",", "")), None
        int_part_str, dec_part_str = token.rsplit(",", 1)
        return int(int_part_str or "0"), dec_part_str
    if "." in token:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
            return int(token.replace(".", "")), None
        int_part_str, dec_part_str = token.rsplit(".", 1)
        return int(int_part_str or "0"), dec_part_str
    return int(token), None


def _format_spanish_currency_amount(raw_num: str, unit_singular: str, unit_plural: str) -> str:
    int_val, dec_str = _parse_numeric_string(raw_num)
    if int_val == 1 and not dec_str:
        return f"un {unit_singular}"
    int_words = number_to_spanish_words(int_val, apocope=True)
    if int_val >= 1_000_000 and int_val % 1_000_000 == 0:
        base = f"{int_words} de {unit_plural}"
    else:
        base = f"{int_words} {unit_plural}"
    if dec_str:
        dec_clean = dec_str.rstrip("0")
        if not dec_clean:
            return base
        if len(dec_str) == 2:
            cents_val = int(dec_str)
            if cents_val == 1:
                return f"{base} con un centavo"
            return f"{base} con {number_to_spanish_words(cents_val)} centavos"
        return f"{int_words} punto {number_to_spanish_words(int(dec_clean))} {unit_plural}"
    return base


_ES_CODE_CURRENCY_RE = re.compile(
    r"\b(USD|US\$|EUR|MXN|ARS|COP)\s*(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)\b"
)
_ES_SPOKEN_CURRENCY_RE = re.compile(
    r"\b(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)\s+"
    r"(d[oó]lares?|euros?|pesos?|libras?)\b",
    re.IGNORECASE,
)
_ES_SCALED_SPOKEN_CURRENCY_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s+(mil|millones\s+de|mil\s+millones\s+de)\s+(d[oó]lares?|euros?|pesos?|libras?)\b",
    re.IGNORECASE,
)
_ES_SPOKEN_PERCENT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s+por\s+ciento\b",
    re.IGNORECASE,
)
_ES_FRACTION_SLASH_RE = re.compile(r"\b(\d{1,4})\s*/\s*(\d{1,4})\b")
_ES_WORD_SLASH_RE = re.compile(r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)\s*/\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)\b")
_ES_PARENS_CONTENT_RE = re.compile(r"\(([^()\n]+)\)")
_ES_ACRONYM_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bOP\b"), "yo"),
    (re.compile(r"\bDMs\b"), "mensajes directos"),
    (re.compile(r"\bDM\b"), "mensaje directo"),
    (re.compile(r"\bAITA\b"), "soy el malo"),
    (re.compile(r"\bDIY\b"), "hecho en casa"),
    (re.compile(r"\bCEO\b"), "director general"),
    (re.compile(r"\bRR\.?\s*HH\.?\b"), "recursos humanos"),
    (re.compile(r"\b(?:RH|HR)\b"), "recursos humanos"),
    (re.compile(r"\bUSD\b"), "dólares"),
    (re.compile(r"\bEUR\b"), "euros"),
)
_ES_SPECIAL_NUMERIC_SLASHES: dict[tuple[str, str], str] = {
    ("50", "50"): "cincuenta y cincuenta",
    ("24", "7"): "veinticuatro siete",
    ("1", "2"): "un medio",
    ("1", "3"): "un tercio",
    ("2", "3"): "dos tercios",
    ("1", "4"): "un cuarto",
    ("3", "4"): "tres cuartos",
}


def normalize_spanish_tts_spoken_forms(text: str) -> str:
    """Normaliza fracciones, barras, montos, porcentajes, paréntesis y siglas en español solo para TTS.

    Ejemplos:
    - `"50/50"` -> `"cincuenta y cincuenta"`
    - `"24/7"` -> `"veinticuatro siete"`
    - `"$12,500"` / `"12,500 dólares"` -> `"doce mil quinientos dólares"`
    - `"USD 5.000"` -> `"cinco mil dólares"`
    - `"(mi hermano)"` -> `", mi hermano,"` (sin paréntesis)
    - `"OP"` -> `"yo"` (preservando `"WhatsApp"` pronunciable)
    """
    if not text:
        return ""
    result = text

    # 0. Montos crudos con `$` (`$12,500`, `$500`) y porcentajes crudos (`100%`, `15%`)
    result = re.sub(
        r"\$\s*(\d[\d.,]*)",
        lambda m: _format_spanish_currency_amount(m.group(1), "dólar", "dólares"),
        result,
    )
    def _replace_raw_percent(match: re.Match[str]) -> str:
        int_val, dec_str = _parse_numeric_string(match.group(1))
        if dec_str and dec_str.rstrip("0"):
            return f"{number_to_spanish_words(int_val)} punto {number_to_spanish_words(int(dec_str.rstrip('0')))} por ciento"
        return f"{number_to_spanish_words(int_val)} por ciento"

    result = re.sub(r"(\d[\d.,]*)\s*%", _replace_raw_percent, result)

    # 1. Montos con código de moneda (`USD 5.000`, `EUR 3.000`, `MXN 20,000`, etc.)
    def _replace_code_currency(match: re.Match[str]) -> str:
        code = match.group(1).upper()
        raw_num = match.group(2)
        if code in {"USD", "US$"}:
            return _format_spanish_currency_amount(raw_num, "dólar", "dólares")
        if code == "EUR":
            return _format_spanish_currency_amount(raw_num, "euro", "euros")
        return _format_spanish_currency_amount(raw_num, "peso", "pesos")

    result = _ES_CODE_CURRENCY_RE.sub(_replace_code_currency, result)

    # 2. Montos escalados ya convertidos por `normalize_symbols_and_currencies_for_tts` (`1.5 millones de dólares`)
    def _replace_scaled_currency(match: re.Match[str]) -> str:
        int_val, dec_str = _parse_numeric_string(match.group(1))
        scale = match.group(2)
        unit = match.group(3)
        if dec_str and dec_str.rstrip("0"):
            num_words = f"{number_to_spanish_words(int_val)} punto {number_to_spanish_words(int(dec_str.rstrip('0')))}"
        else:
            num_words = number_to_spanish_words(int_val, apocope=True)
        return f"{num_words} {scale} {unit}"

    result = _ES_SCALED_SPOKEN_CURRENCY_RE.sub(_replace_scaled_currency, result)

    # 3. Montos con unidad hablada (`12,500 dólares`, `500 dólares`, `100 euros`, `20.000 pesos`)
    def _replace_spoken_currency(match: re.Match[str]) -> str:
        raw_num = match.group(1)
        unit_raw = match.group(2).lower()
        if unit_raw.startswith("d"):
            return _format_spanish_currency_amount(raw_num, "dólar", "dólares")
        if unit_raw.startswith("e"):
            return _format_spanish_currency_amount(raw_num, "euro", "euros")
        if unit_raw.startswith("l"):
            return _format_spanish_currency_amount(raw_num, "libra", "libras")
        return _format_spanish_currency_amount(raw_num, "peso", "pesos")

    result = _ES_SPOKEN_CURRENCY_RE.sub(_replace_spoken_currency, result)

    # 4. Porcentajes (`15 por ciento`, `12.5 por ciento`)
    def _replace_percent(match: re.Match[str]) -> str:
        int_val, dec_str = _parse_numeric_string(match.group(1))
        if dec_str and dec_str.rstrip("0"):
            return f"{number_to_spanish_words(int_val)} punto {number_to_spanish_words(int(dec_str.rstrip('0')))} por ciento"
        return f"{number_to_spanish_words(int_val)} por ciento"

    result = _ES_SPOKEN_PERCENT_RE.sub(_replace_percent, result)

    # 5. Fracciones y barras numéricas (`50/50`, `24/7`, `1/2`, `10/10`)
    def _replace_num_slash(match: re.Match[str]) -> str:
        a, b = match.group(1), match.group(2)
        special = _ES_SPECIAL_NUMERIC_SLASHES.get((a, b))
        if special is not None:
            return special
        return f"{number_to_spanish_words(int(a))} de {number_to_spanish_words(int(b))}"

    result = _ES_FRACTION_SLASH_RE.sub(_replace_num_slash, result)

    # 6. Barras entre palabras (`y/o`, `el/ella`, `casa/departamento`) y cualquier `/` residual
    def _replace_word_slash(match: re.Match[str]) -> str:
        w1, w2 = match.group(1), match.group(2)
        pair = (w1.lower(), w2.lower())
        if pair == ("y", "o"):
            return "y o"
        if pair == ("o", "y"):
            return "o y"
        return f"{w1} o {w2}"

    result = _ES_WORD_SLASH_RE.sub(_replace_word_slash, result)
    result = result.replace("/", " ")

    # 7. Eliminar paréntesis manteniendo el texto interno natural
    for _ in range(3):
        prev = result
        result = _ES_PARENS_CONTENT_RE.sub(lambda m: f", {m.group(1).strip()}, ", result)
        if result == prev:
            break
    result = result.replace("(", " ").replace(")", " ")

    # 8. Siglas en inglés / corporativas sin adaptar (`OP` -> `yo`, etc., preservando `WhatsApp`)
    for pattern, replacement in _ES_ACRONYM_REPLACEMENTS:
        result = pattern.sub(replacement, result)

    # 8b. Eliminar guiones sueltos y cualquier símbolo residual no pronunciable (`$`, `%`, `/`, `*`, `#`)
    result = re.sub(r"(?:^|\n)\s*[-–—]+\s+", "\n", result)
    result = re.sub(r"\s+[-–—]+\s+", ", ", result)
    result = result.replace("$", " ").replace("%", " ").replace("/", " ").replace("*", " ").replace("#", " ")

    # 9. Limpieza final de puntuación y espacios
    result = normalize_tts_punctuation(result)
    result = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", result)
    return result.strip()


def _is_spanish_language(language: str | None) -> bool:
    if not language:
        return False
    norm = language.strip().lower().replace("_", "-")
    return norm == "es" or norm.startswith("es-")


_SPANISH_CENTURY_ROMAN_SPOKEN: dict[str, str] = {
    "I": "primero",
    "II": "segundo",
    "III": "tercero",
    "IV": "cuarto",
    "V": "quinto",
    "VI": "sexto",
    "VII": "séptimo",
    "VIII": "octavo",
    "IX": "noveno",
    "X": "décimo",
    "XI": "once",
    "XII": "doce",
    "XIII": "trece",
    "XIV": "catorce",
    "XV": "quince",
    "XVI": "dieciséis",
    "XVII": "diecisiete",
    "XVIII": "dieciocho",
    "XIX": "diecinueve",
    "XX": "veinte",
    "XXI": "veintiuno",
    "XXII": "veintidós",
    "XXIII": "veintitrés",
    "XXIV": "veinticuatro",
    "XXV": "veinticinco",
}
_ES_CENTURY_ROMAN_PAT = "|".join(sorted(_SPANISH_CENTURY_ROMAN_SPOKEN.keys(), key=len, reverse=True))
_ES_SIGLOS_RANGE_RE = re.compile(
    rf"\b(siglos)\s+({_ES_CENTURY_ROMAN_PAT})\s*(y|e|a|al|[-–—])\s*({_ES_CENTURY_ROMAN_PAT})\b",
    re.IGNORECASE,
)
_ES_SIGLO_SINGLE_RE = re.compile(
    rf"\b(siglo)\s+({_ES_CENTURY_ROMAN_PAT})\b",
    re.IGNORECASE,
)
_ES_ERA_AC_RE = re.compile(r"\ba\.\s*(?:de\s+)?C\.(?=$|\s|[,;:?!\)\"”»—–-])", re.IGNORECASE)
_ES_ERA_DC_RE = re.compile(r"\bd\.\s*(?:de\s+)?C\.(?=$|\s|[,;:?!\)\"”»—–-])", re.IGNORECASE)
_ES_ERA_AEC_RE = re.compile(r"\ba\.\s*(?:e|n)\.\s*c\.(?=$|\s|[,;:?!\)\"”»—–-])", re.IGNORECASE)
_ES_ERA_DEC_RE = re.compile(r"\bd\.\s*(?:e|n)\.\s*c\.(?=$|\s|[,;:?!\)\"”»—–-])", re.IGNORECASE)


def normalize_spanish_historical_for_tts(text: str) -> str:
    """Normaliza abreviaturas históricas y siglos romanos en español solo para lectura hablada TTS.

    Ejemplos:
    - `"1250 a. C."` -> `"1250 antes de Cristo"` (preservando punto final si cierra oración)
    - `"79 d. C."` -> `"79 después de Cristo"`
    - `"siglo XIII a. C."` -> `"siglo trece antes de Cristo"`
    - `"siglos XII y XIII"` -> `"siglos doce y trece"`
    """
    if not text:
        return ""

    def _spoken_roman(raw: str) -> str:
        return _SPANISH_CENTURY_ROMAN_SPOKEN.get(raw.upper(), raw)

    def _replace_siglos(m: re.Match[str]) -> str:
        word = m.group(1)
        r1 = _spoken_roman(m.group(2))
        sep = m.group(3)
        r2 = _spoken_roman(m.group(4))
        spoken_sep = " al " if sep in {"-", "–", "—"} else f" {sep} "
        return f"{word} {r1}{spoken_sep}{r2}"

    result = _ES_SIGLOS_RANGE_RE.sub(_replace_siglos, text)
    result = _ES_SIGLO_SINGLE_RE.sub(lambda m: f"{m.group(1)} {_spoken_roman(m.group(2))}", result)

    def _replace_era(pattern: re.Pattern[str], spoken: str, src: str) -> str:
        def _sub(match: re.Match[str]) -> str:
            tail = src[match.end() :]
            # Si cierra el texto/párrafo (sin otra puntuación inmediata), conservar punto final
            if not tail or tail.startswith("\n"):
                return f"{spoken}."
            return spoken

        return pattern.sub(_sub, src)

    result = _replace_era(_ES_ERA_AC_RE, "antes de Cristo", result)
    result = _replace_era(_ES_ERA_DC_RE, "después de Cristo", result)
    result = _replace_era(_ES_ERA_AEC_RE, "antes de nuestra era", result)
    result = _replace_era(_ES_ERA_DEC_RE, "de nuestra era", result)
    return result


def normalize_tts_abbreviations(text: str, *, language: str = "en") -> str:
    """Expande abreviaturas comunes con punto (`Dr.`, `Mr.`, `km`, `nro.`, etc.) a forma hablada natural."""
    if not text:
        return text
    result = text
    if _is_english_language(language):
        for pattern, replacement in _EN_ABBREVIATION_EXPANSIONS:
            result = pattern.sub(replacement, result)
        # Quitar el punto de iniciales de nombre (`Richard W. Wright` -> `Richard W Wright`,
        # `J. R. R. Tolkien` -> `J R R Tolkien`) para que el motor TTS nunca lo trate como fin de oración.
        result = _SINGLE_INITIAL_RE.sub(r"\1", result)
        return result
    if _is_spanish_language(language):
        # Aplanar paréntesis anidados para lectura natural en TTS
        for _ in range(3):
            prev = result
            result = _ES_NESTED_PARENS_RE.sub(r"(\1, \2\3)", result)
            if result == prev:
                break
        for pattern, replacement in _ES_ABBREVIATION_EXPANSIONS:
            result = pattern.sub(replacement, result)
        # Suavizar exceso de rayas (—) dentro de una misma oración para evitar pausas robóticas
        if result.count("—") >= 2:
            result = _ES_EXCESS_EMDASH_RE.sub(", ", result)
        return result
    return result


def normalize_english_roman_numerals(text: str) -> str:
    """Normaliza números romanos en inglés a lectura hablada natural solo para TTS.

    - Nombres de monarcas/papas/gobernantes: `Suryavarman II` -> `Suryavarman the Second`,
      `King Henry I` -> `King Henry the First`, `Pope John Paul II` -> `Pope John Paul the Second`,
      `Suryavarman II's` -> `Suryavarman the Second's`.
    - Prefijos estructurales/no monárquicos: `World War II` -> `World War Two`, `Part III` -> `Part Three`.
    - Nunca altera el pronombre `"I"` ni siglas/acrónimos (`CIA`, `USA`, `an IV drip`).
    """
    if not text:
        return ""

    # 1. Prefijos no monárquicos (World War II -> World War Two, Part III -> Part Three)
    result = _NON_REGNAL_PREFIX_RE.sub(
        lambda m: f"{m.group(1)} {_ROMAN_TO_CARDINAL_EN[m.group(2)]}",
        text,
    )

    # 2. Título explícito + Nombre + número romano (incluye I -> the First)
    def _replace_titled(match: re.Match[str]) -> str:
        title = match.group("title")
        name = match.group("name")
        roman = match.group("roman")
        poss = match.group("poss") or ""
        ordinal = _ROMAN_TO_ORDINAL_EN[roman]
        return f"{title} {name} the {ordinal.capitalize()}{poss}"

    result = _TITLED_MONARCH_ROMAN_RE.sub(_replace_titled, result)

    # 3. Nombre propio capitalizado + número romano >= II (sin tocar el pronombre "I")
    def _replace_standalone(match: re.Match[str]) -> str:
        name = match.group("name")
        if name.lower() in _NON_MONARCH_CAPITALIZED_WORDS:
            return match.group(0)
        roman = match.group("roman")
        poss = match.group("poss") or ""
        ordinal = _ROMAN_TO_ORDINAL_EN[roman]
        return f"{name} the {ordinal.capitalize()}{poss}"

    result = _STANDALONE_MONARCH_ROMAN_RE.sub(_replace_standalone, result)
    return result


def load_global_pronunciation_overrides(
    path: str | Path | None = None,
) -> dict[str, str]:
    """Carga el diccionario global opcional de `pronunciation_overrides` desde YAML."""
    target = Path(path) if path is not None else DEFAULT_PRONUNCIATION_OVERRIDES_PATH
    if not target.is_file():
        return {}
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    mapping = raw.get("pronunciation_overrides", raw)
    if not isinstance(mapping, dict):
        return {}
    overrides: dict[str, str] = {}
    for key, val in mapping.items():
        if isinstance(key, str) and isinstance(val, str):
            k = key.strip()
            v = val.strip()
            if k and v:
                overrides[k] = v
    return overrides


def _parse_pronunciation_lexicon_json_file(path: Path, *, language: str = "en") -> dict[str, str]:
    """Lee un `pronunciation_lexicon.json` opcional en formato plano `{term: phonetic}` o por idioma `{lang: {term: phonetic}}`."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}

    norm_lang = (language or "en").strip().lower().replace("_", "-")
    base_lang = norm_lang.split("-", 1)[0]

    entries: dict[str, str] = {}
    # 1) Entradas planas (término -> pronunciación) o sección global `default`
    default_section = raw.get("default")
    if isinstance(default_section, dict):
        for k, v in default_section.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                entries[k.strip()] = v.strip()

    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
            entries[k.strip()] = v.strip()

    # 2) Secciones por idioma (`en`, `en-us`, `es`, etc.)
    for candidate_lang in dict.fromkeys((base_lang, norm_lang)):
        for section_key, section_val in raw.items():
            if (
                isinstance(section_key, str)
                and section_key.strip().lower().replace("_", "-") == candidate_lang
                and isinstance(section_val, dict)
            ):
                for k, v in section_val.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        entries[k.strip()] = v.strip()

    return entries


def load_pronunciation_lexicon(
    language: str = "en",
    *,
    job_dir: str | Path | None = None,
    lexicon_path: str | Path | None = None,
    yaml_path: str | Path | None = None,
    extra_overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Combina el lexicón fonético pre-TTS por idioma y por job (sin tocar subtítulos ni `02_script.json`).

    Precedencia (de menor a mayor):
    1. `config/pronunciation_overrides.yaml`
    2. `config/pronunciation_lexicon.json` (sección del idioma y/o entradas planas)
    3. `config/pronunciation_lexicon.<lang>.json` (opcional por idioma)
    4. `extra_overrides` (por ejemplo, `channel.tts.pronunciation_overrides`)
    5. `<job_dir>/pronunciation_lexicon.json` (override específico del job)
    """
    merged: dict[str, str] = {}
    merged.update(load_global_pronunciation_overrides(yaml_path))

    base_lexicon = Path(lexicon_path) if lexicon_path is not None else DEFAULT_PRONUNCIATION_LEXICON_PATH
    merged.update(_parse_pronunciation_lexicon_json_file(base_lexicon, language=language))

    lang_base = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
    if lang_base:
        lang_specific = base_lexicon.parent / f"{base_lexicon.stem}.{lang_base}{base_lexicon.suffix}"
        merged.update(_parse_pronunciation_lexicon_json_file(lang_specific, language=language))

    if extra_overrides:
        for k, v in extra_overrides.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                merged[k.strip()] = v.strip()

    if job_dir is not None:
        job_lexicon = Path(job_dir) / JOB_PRONUNCIATION_LEXICON_FILENAME
        merged.update(_parse_pronunciation_lexicon_json_file(job_lexicon, language=language))

    return merged


def _match_case(source: str, replacement: str) -> str:
    if source.isupper() and "-" not in replacement:
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def apply_tts_phonetic_lexicon(
    text: str,
    *,
    language: str = "en",
    custom_lexicon: dict[str, str] | None = None,
) -> str:
    """Aplica reglas de homógrafos (ej. `lead` metal -> `led`) y un diccionario fonético opcional para TTS."""
    if not text:
        return ""
    result = text

    if _is_english_language(language):
        result = _LEAD_METAL_BEFORE_RE.sub(
            lambda m: f"{m.group(1)} {_match_case(m.group(2), 'led')}",
            result,
        )
        result = _LEAD_METAL_AFTER_RE.sub(
            lambda m: _match_case(m.group(1), "led"),
            result,
        )

    merged_lexicon: dict[str, str] = {}
    merged_lexicon.update(DEFAULT_TTS_PHONETIC_LEXICON)
    if custom_lexicon:
        merged_lexicon.update(custom_lexicon)

    for term, replacement in sorted(merged_lexicon.items(), key=lambda kv: len(kv[0]), reverse=True):
        clean_term = term.strip()
        clean_repl = replacement.strip()
        if not clean_term or not clean_repl:
            continue
        pattern = re.compile(rf"\b{re.escape(clean_term)}\b", re.IGNORECASE)
        result = pattern.sub(lambda m, r=clean_repl: _match_case(m.group(0), r), result)

    return result


def sanitize_display_text(
    text: str,
    *,
    language: str = "en",
    drop_heading_lines: bool = False,
) -> str:
    """Sanitizador determinístico obligatorio para `display_text` (guion, subtítulos, Evidence Files, Timelines y HUDs).

    - Elimina bloques `<think>...</think>` y todo formato Markdown (`*`, `**`, `_`, `__`, `` ` ``, `#`, `>`, `[t](url)`).
    - Limpia posesivos/comillas/acotaciones sin mutar ni expandir años/fechas a palabras.
    - En inglés, convierte años y fechas deletreados por el LLM (`nineteen forty`, `June fifth, nineteen forty-seven`)
      de vuelta a dígitos normales (`1940`, `June 5, 1947`).
    """
    if not text:
        return ""
    stripped = _TTS_THINK_CLOSED_RE.sub("", text)
    stripped = _TTS_THINK_UNCLOSED_RE.sub("", stripped)
    stripped = _TTS_THINK_STRAY_CLOSE_RE.sub("", stripped)
    stripped = strip_invisible_and_control_chars(stripped)
    if drop_heading_lines:
        cleaned = sanitize_text_for_tts(stripped)
    else:
        normalized = stripped.replace("\r\n", "\n").replace("\r", "\n")
        raw_paragraphs = [p for p in _PARAGRAPH_BREAK_RE.split(normalized) if p.strip()]
        paragraphs: list[str] = []
        for raw_para in raw_paragraphs:
            para = strip_markdown_formatting(raw_para, drop_heading_lines=False)
            para = _BRACKET_STAGE_DIR_RE.sub(" ", para)
            para = _balance_paired_quotes(para, "“", "”")
            para = _balance_paired_quotes(para, "«", "»")
            para = normalize_typographic_quotes(para)
            para = _balance_straight_double_quotes(para)
            para = repair_broken_possessives(para)
            para = strip_literal_single_quotes(para)
            para = split_suspicious_glued_tokens(para)
            para = clean_stuttered_word_repetitions(para)
            para = _HORIZONTAL_WS_RE.sub(" ", para).strip()
            para = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", para).strip()
            if para:
                paragraphs.append(para)
        cleaned = "\n\n".join(paragraphs)

    if _is_english_language(language):
        cleaned = normalize_spelled_english_dates_to_digits(cleaned)
    cleaned = "\n\n".join(
        line
        for p in _PARAGRAPH_BREAK_RE.split(cleaned)
        if (line := sanitize_unicode_and_symbols_common(p, strip_all_hashes=False))
    )
    return cleaned


def sanitize_pre_tts_text(
    text: str,
    *,
    language: str = "en",
    strict: bool = False,
) -> str:
    """Sanitizador determinístico pre-TTS por idioma (`en`/`es`).

    Elimina Markdown, etiquetas de escena (`[Escena 1]`, `(pausa)`, `Narrador:`), caracteres raros,
    normaliza puntuación (`—`, `;`, elipsis), expande monedas/porcentajes/siglas y elimina
    palabras duplicadas consecutivas (`el el`, `the the`). Si `strict=True`, rechaza frases vacías.
    """
    if not text or not text.strip():
        if strict:
            raise PreTTSSanitizationError("Texto vacío o sin contenido legible antes del TTS.")
        return ""
    cleaned = strip_stage_directions_and_speaker_labels(text)
    cleaned = strip_markdown_formatting(cleaned, drop_heading_lines=False)
    cleaned = strip_rare_tts_characters(cleaned)
    cleaned = sanitize_text_for_tts(cleaned)
    cleaned = clean_single_newlines(cleaned)
    cleaned = normalize_symbols_and_currencies_for_tts(cleaned, language=language)
    cleaned = sanitize_ssml_unsafe_chars(cleaned, language=language)
    cleaned = normalize_tts_punctuation(cleaned)
    cleaned = clean_stuttered_word_repetitions(cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned).strip()

    has_words = count_alnum_chars(cleaned) > 0
    if not has_words:
        if strict:
            raise PreTTSSanitizationError("El texto quedó sin palabras legibles tras la sanitización pre-TTS.")
        return ""
    return cleaned


def normalize_text_for_tts(
    text: str,
    *,
    language: str = "en",
    phonetic_lexicon: dict[str, str] | None = None,
    phonetic_hook: Callable[[str, str], str] | None = None,
) -> str:
    """Construye una copia efímera `tts_text` justo antes de enviarla al motor TTS, sin mutar `display_text`.

    1. Ejecuta la sanitización determinística pre-TTS por idioma (`Markdown`, acotaciones,
       etiquetas de narrador, caracteres raros, puntuación `—`/`;`/elipsis, monedas/porcentajes,
       palabras duplicadas consecutivas).
    2. Une saltos de línea simples dentro de cada párrafo (preservando `\\n\\n`).
    3. En inglés, normaliza números romanos de monarcas/títulos (`Suryavarman II` -> `Suryavarman the Second`),
       convierte fechas con coma y años de 4 dígitos, expande abreviaturas (Dr., Mr., etc.)
       y aplica el diccionario fonético/homógrafos (`lead` metal -> `led`, `pronunciation_overrides`)
       más cualquier hook fonético extensible solo en memoria para TTS.
    """
    cleaned = sanitize_pre_tts_text(text, language=language, strict=False)
    if not cleaned:
        return ""
    if _is_english_language(language):
        cleaned = normalize_english_roman_numerals(cleaned)
        cleaned = normalize_english_dates_and_years(cleaned)
        cleaned = normalize_tts_abbreviations(cleaned, language=language)
    elif _is_spanish_language(language):
        cleaned = normalize_spanish_historical_for_tts(cleaned)
        cleaned = normalize_tts_abbreviations(cleaned, language=language)
        cleaned = normalize_spanish_tts_spoken_forms(cleaned)
    cleaned = apply_tts_phonetic_lexicon(cleaned, language=language, custom_lexicon=phonetic_lexicon)
    for registered_hook in _TTS_PHONETIC_HOOKS:
        cleaned = registered_hook(cleaned, language)
    if phonetic_hook is not None:
        cleaned = phonetic_hook(cleaned, language)
    return cleaned


def build_tts_text(
    display_text: str,
    *,
    language: str = "en",
    phonetic_lexicon: dict[str, str] | None = None,
    phonetic_hook: Callable[[str, str], str] | None = None,
) -> str:
    """Alias explícito que produce la copia efímera `tts_text` desde `display_text` solo para el motor TTS."""
    return normalize_text_for_tts(
        display_text,
        language=language,
        phonetic_lexicon=phonetic_lexicon,
        phonetic_hook=phonetic_hook,
    )
