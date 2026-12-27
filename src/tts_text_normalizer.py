"""Normalización de texto efímera previa a la síntesis TTS.

Transforma texto únicamente en memoria antes de enviarlo al motor TTS (Kokoro),
sin modificar jamás los artefactos persistidos para subtítulos o metadatos.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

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
_CHAPTER_SCENE_PREFIX_RE = re.compile(
    r"^\s*(?:chapter|scene|part|act|section|block|cap[ií]tulo|escena|parte|secci[oó]n|bloque)"
    r"\s+(?:\d+|[IVXLCDM]+)\s*(?:[:.\-–—]\s*|\s*$)",
    re.IGNORECASE,
)
_NUMBERED_LINE_PREFIX_RE = re.compile(r"^\s*\d{1,3}[.)]\s+")
_BRACKET_STAGE_DIR_RE = re.compile(r"\[[^\]\n]{1,80}\]")
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_SENTENCE_END_PUNCT_RE = re.compile(r"[.!?…]")
# Divide únicamente por fin de oración completa (`.`, `?`, `!`).
# Evita partir en puntos suspensivos seguidos de minúscula (ej. `"rise... and fall"`).
_SENTENCE_SPLIT_RAW_RE = re.compile(
    r'(?:(?<=[!?]["”’\'\)\]])|(?<=[!?])|(?<=(?<!\.)\.["”’\'\)\]])|(?<=(?<!\.)\.))\s+'
)
_ELLIPSIS_SENTENCE_BREAK_RE = re.compile(r'(?:(?<=…)|(?<=\.\.\.))\s+(?=[A-ZÁÉÍÓÚÑ¡¿"“])')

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


def _strip_structural_markers_from_paragraph(raw_para: str, *, has_other_paragraphs: bool = False) -> str:
    """Limpia encabezados Markdown, numeración de capítulos/escenas, corchetes y comillas rotas."""
    lines = [line.strip() for line in raw_para.splitlines() if line.strip()]
    if not lines:
        return ""

    kept_lines: list[str] = []
    can_drop_heading = len(lines) > 1 or has_other_paragraphs

    for line in lines:
        # 0. Eliminar acotaciones entre corchetes antes de evaluar encabezados/puntuación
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
    # 5. Negritas Markdown residuales
    joined = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", joined)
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


def clean_stuttered_word_repetitions(text: str) -> str:
    """Elimina cortes o repeticiones tartamudeadas de palabras antes de TTS (ej. 'The catacomb... The catacombs')."""
    if not text:
        return ""
    result = text
    # 1) Frase corta cortada + repetición completa: "The catacomb... The catacombs" -> "The catacombs"
    result = _STUTTER_PHRASE_RE.sub(lambda m: f"{m.group(1)} {m.group(3)}", result)
    # 2) Palabra suelta cortada + repetición completa: "catacomb... catacombs" -> "catacombs"
    result = _STUTTER_SINGLE_WORD_RE.sub(lambda m: m.group(2), result)
    # 3) Palabra duplicada consecutiva accidental: "the the" -> "the"
    result = _DUPLICATE_CONSECUTIVE_WORD_RE.sub(lambda m: m.group(1), result)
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
        para = _COMMA_ELLIPSIS_RE.sub(", ", para)
        para = _MID_SENTENCE_ELLIPSIS_RE.sub(" ", para)
        para = _TRAILING_ELLIPSIS_RE.sub(".", para)
        para = _SPACED_DASH_PAUSE_RE.sub(", ", para)
        para = _DUPLICATE_COMMA_RE.sub(",", para)
        para = _COMMA_PUNCT_COLLISION_RE.sub(lambda m: m.group(1) or m.group(2) or "", para)
        para = re.sub(r"^\s*,\s*", "", para)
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
            if cleaned:
                parts.append(cleaned)
    return parts


def normalize_tts_abbreviations(text: str, *, language: str = "en") -> str:
    """Expande abreviaturas comunes con punto (Dr., Mr., St., U.S.) a forma hablada natural."""
    if not text or not _is_english_language(language):
        return text
    result = text
    for pattern, replacement in _EN_ABBREVIATION_EXPANSIONS:
        result = pattern.sub(replacement, result)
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


def normalize_text_for_tts(
    text: str,
    *,
    language: str = "en",
    phonetic_lexicon: dict[str, str] | None = None,
) -> str:
    """Normaliza y sanitiza texto justo antes de enviarlo al motor TTS.

    1. Elimina encabezados Markdown, numeración de capítulos/escenas, acotaciones `[...]` y comillas rotas.
    2. Une saltos de línea simples dentro de cada párrafo (preservando `\\n\\n`).
    3. En inglés, normaliza números romanos de monarcas/títulos (`Suryavarman II` -> `Suryavarman the Second`),
       convierte fechas con coma y años de 4 dígitos, expande abreviaturas (Dr., Mr., etc.)
       y aplica el diccionario fonético/homógrafos (`lead` metal -> `led`, `pronunciation_overrides`)
       solo en memoria para TTS.
    """
    sanitized = sanitize_text_for_tts(text)
    cleaned = clean_single_newlines(sanitized)
    cleaned = normalize_tts_punctuation(cleaned)
    if not cleaned:
        return ""
    if _is_english_language(language):
        cleaned = normalize_english_roman_numerals(cleaned)
        cleaned = normalize_english_dates_and_years(cleaned)
        cleaned = normalize_tts_abbreviations(cleaned, language=language)
    cleaned = apply_tts_phonetic_lexicon(cleaned, language=language, custom_lexicon=phonetic_lexicon)
    return cleaned
