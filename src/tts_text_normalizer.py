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
    # 6. Comillas mal cerradas
    joined = _balance_paired_quotes(joined, "“", "”")
    joined = _balance_paired_quotes(joined, "«", "»")
    joined = _balance_straight_double_quotes(joined)
    # 7. Compactar espacios y puntuación
    joined = _HORIZONTAL_WS_RE.sub(" ", joined).strip()
    joined = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", joined)
    return joined.strip()


def sanitize_text_for_tts(text: str) -> str:
    """Post-procesador obligatorio previo al TTS.

    Elimina marcadores estructurales que nunca deben locutarse:
    - Encabezados Markdown (`#`, `##`, etc.)
    - Numeración de capítulos/escenas al inicio de línea (`1.`, `2.`, `Chapter 2:`, `Scene 1:`)
    - Corchetes de acotación (`[pause]`, `[music]`, etc.)
    - Comillas mal cerradas (`"`, `“`/`”`, `«`/`»`)
    """
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = [p for p in _PARAGRAPH_BREAK_RE.split(normalized) if p.strip()]
    has_other = len(raw_paragraphs) > 1
    paragraphs: list[str] = []
    for raw_para in raw_paragraphs:
        cleaned = _strip_structural_markers_from_paragraph(raw_para, has_other_paragraphs=has_other)
        if cleaned:
            paragraphs.append(cleaned)
    return "\n\n".join(paragraphs)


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
    """Normaliza y sanitiza texto justo antes de enviarlo al motor TTS.

    1. Elimina encabezados Markdown, numeración de capítulos/escenas, acotaciones `[...]` y comillas rotas.
    2. Une saltos de línea simples dentro de cada párrafo (preservando `\\n\\n`).
    3. En inglés, convierte fechas con coma y años de 4 dígitos a lectura natural hablada.
    """
    sanitized = sanitize_text_for_tts(text)
    cleaned = clean_single_newlines(sanitized)
    if not cleaned:
        return ""
    if _is_english_language(language):
        cleaned = normalize_english_dates_and_years(cleaned)
    return cleaned
