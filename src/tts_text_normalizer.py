"""Normalización de texto efímera previa a la síntesis TTS.

Transforma texto únicamente en memoria antes de enviarlo al motor TTS (Kokoro),
sin modificar jamás los artefactos persistidos para subtítulos o metadatos.
"""

from __future__ import annotations

import re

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


def clean_single_newlines(text: str) -> str:
    """Une saltos de línea simples dentro de un mismo párrafo y preserva párrafos (`\\n\\n`)."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: list[str] = []
    for raw_para in _PARAGRAPH_BREAK_RE.split(normalized):
        joined = raw_para.replace("\n", " ")
        compact = _HORIZONTAL_WS_RE.sub(" ", joined).strip()
        if compact:
            paragraphs.append(compact)
    return "\n\n".join(paragraphs)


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


def normalize_text_for_tts(text: str, *, language: str = "en") -> str:
    """Normaliza texto justo antes de enviarlo al motor TTS.

    1. Une saltos de línea simples dentro de cada párrafo (preservando `\\n\\n`).
    2. En inglés, convierte fechas con coma y años de 4 dígitos a lectura natural hablada.
    """
    cleaned = clean_single_newlines(text)
    if not cleaned:
        return ""
    if _is_english_language(language):
        cleaned = normalize_english_dates_and_years(cleaned)
    return cleaned
