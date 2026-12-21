"""Generador de metadatos y capítulos reales para `06_metadata.json`.

Calcula los capítulos cruzando `02_script.json` (`chapter_title`) con
`03_audio_manifest.json` (`start_ms`) sin inventar timestamps, invoca a
`LLMProvider` usando el prompt externo `prompts/packaging_metadata.md` con
validación Pydantic estricta, persiste `06_metadata.json` y acumula el costo
estimado en SQLite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, Field, ValidationError, model_validator

from src.db import create_job, get_job, init_db, update_job_stage
from src.models import (
    AudioManifest,
    ChannelConfig,
    Chapter,
    HistoricalCard,
    MetadataDocument,
    NonBlankStr,
    ScriptBlueprint,
    ScriptDocument,
    StrictModel,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, OpenAICompatibleLLM
from src.utils import get_logger, load_effective_channel_config

SCRIPT_FILENAME = "02_script.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
METADATA_FILENAME = "06_metadata.json"
DEFAULT_THUMBNAIL_FILENAME = "thumbnail.png"
PROMPT_PACKAGING_METADATA = "04_package_metadata.md"

DEFAULT_AUTO_CHAPTER_INTERVAL_SEC = 300
MIN_EYEBROW_WORDS = 2
MAX_EYEBROW_WORDS = 5
MIN_HOOK_WORDS = 2
MAX_HOOK_WORDS = 4
EXPECTED_THUMBNAIL_HOOKS = 3
DEFAULT_MAX_TAGS = 15
MAX_METADATA_SCRIPT_CHARS = 6800
DEFAULT_METADATA_MAX_TOKENS = 2048
DEFAULT_METADATA_TIMEOUT_SEC = 180.0
MAX_VALIDATION_RETRIES = 1

BLACKLISTED_THUMBNAIL_HOOKS: tuple[str, ...] = (
    "the hidden room",
    "don't look",
    "dont look",
    "who is there",
    "secret door",
    "the dark truth",
)

_FALLBACK_HOOKS_EN: tuple[str, ...] = (
    "WHAT REALLY HAPPENED",
    "LOST IN TIME",
    "THE UNTOLD STORY",
)
_FALLBACK_HOOKS_ES: tuple[str, ...] = (
    "QUÉ PASÓ REALMENTE",
    "PERDIDO EN EL TIEMPO",
    "LA HISTORIA REAL",
)

_TIMESTAMP_LINE_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?\s+\S")
_CHAPTER_HEADER_RE = re.compile(r"^(?:chapters|capítulos|capitulos)\s*:?\s*$", re.IGNORECASE)
_ENCLOSING_QUOTES = "\"'“”‘’"
_TRAILING_HOOK_PUNCT = ".,;:!?…—–-"
_TRAILING_CONNECTORS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "from",
        "by",
        "and",
        "or",
        "but",
        "if",
        "as",
        "that",
        "when",
        "while",
        "de",
        "del",
        "la",
        "el",
        "los",
        "las",
        "un",
        "una",
        "en",
        "con",
        "sin",
        "por",
        "para",
        "y",
        "o",
        "pero",
        "que",
        "si",
        "como",
        "cuando",
    }
)


def sanitize_thumbnail_hook(value: str) -> str:
    """Limpia puntuación final y recorta `thumbnail_hook` a un máximo de 4 palabras significativas."""
    cleaned = value.strip().strip(_ENCLOSING_QUOTES).strip()
    if not cleaned:
        return ""

    # Los modelos locales a veces devuelven slugs en snake_case (ej. "franklin_expedition").
    cleaned = re.sub(r"_+", " ", cleaned).strip()
    words = [tok for tok in cleaned.split() if any(ch.isalnum() for ch in tok)]
    if not words:
        return ""

    truncated = len(words) > MAX_HOOK_WORDS
    if truncated:
        words = words[:MAX_HOOK_WORDS]
        while (
            len(words) > MIN_HOOK_WORDS
            and words[-1].rstrip(_TRAILING_HOOK_PUNCT).casefold() in _TRAILING_CONNECTORS
        ):
            words.pop()

    words[-1] = words[-1].rstrip(_TRAILING_HOOK_PUNCT)
    result = " ".join(tok for tok in words if tok).rstrip(_TRAILING_HOOK_PUNCT).strip()
    return result


def _validate_thumbnail_hook(value: str) -> str:
    normalized_raw = re.sub(r"_+", " ", value.strip().strip(_ENCLOSING_QUOTES))
    raw_words = [
        tok
        for tok in normalized_raw.split()
        if any(ch.isalnum() for ch in tok)
    ]
    cleaned = sanitize_thumbnail_hook(value)
    if not cleaned:
        raise ValueError("`thumbnail_hook` no puede estar vacío.")
    word_count = len(cleaned.split(" "))
    if word_count < MIN_HOOK_WORDS:
        raise ValueError(
            f"`thumbnail_hook` debe tener entre {MIN_HOOK_WORDS} y {MAX_HOOK_WORDS} palabras "
            f"(recibido: {word_count})."
        )
    if len(raw_words) > MAX_HOOK_WORDS:
        get_logger(__name__).warning(
            "`thumbnail_hook` excedió %d palabras (%d); recortado a: %r",
            MAX_HOOK_WORDS,
            len(raw_words),
            cleaned,
        )
    return cleaned


ThumbnailHookStr = Annotated[str, AfterValidator(_validate_thumbnail_hook)]


def _is_valid_hook_length(cleaned: str) -> bool:
    if not cleaned:
        return False
    words = [tok for tok in cleaned.split(" ") if tok]
    return MIN_HOOK_WORDS <= len(words) <= MAX_HOOK_WORDS


def _hook_candidates_from_text(text: str) -> list[str]:
    """Extrae candidatos de hook cortos (2–4 palabras) a partir de un título o frase."""
    segments = re.split(r"[:—–\-|?!]+", text)
    candidates: list[str] = []
    for seg in (text, *segments):
        cleaned = sanitize_thumbnail_hook(seg)
        if _is_valid_hook_length(cleaned):
            candidates.append(cleaned.upper())
    return candidates


def normalize_thumbnail_hooks(
    raw_hooks: list[str] | tuple[str, ...],
    *,
    primary_hook: str | None = None,
    title_options: list[str] | None = None,
    story_title: str = "",
    language: str = "en",
    count: int = EXPECTED_THUMBNAIL_HOOKS,
) -> list[str]:
    """Sanitiza hooks con `sanitize_thumbnail_hook()` y garantiza exactamente `count` hooks únicos."""
    logger = get_logger(__name__)
    result: list[str] = []
    seen: set[str] = set()

    def _add(raw_value: str | None) -> bool:
        if not raw_value:
            return False
        cleaned = sanitize_thumbnail_hook(raw_value)
        if not _is_valid_hook_length(cleaned):
            return False
        key = cleaned.casefold()
        if key in seen:
            return False
        seen.add(key)
        result.append(cleaned)
        return len(result) >= count

    if primary_hook and not raw_hooks:
        _add(primary_hook)

    for candidate in raw_hooks:
        if _add(candidate):
            return result

    if primary_hook and len(result) < count:
        _add(primary_hook)

    if len(result) < count:
        logger.warning(
            "El LLM devolvió solo %d/%d `thumbnail_hooks` válidos; completando con fallback seguro.",
            len(result),
            count,
        )
        for title in (*(title_options or ()), story_title):
            for derived in _hook_candidates_from_text(title):
                if _add(derived):
                    return result

        defaults = _FALLBACK_HOOKS_EN if language.strip().lower().startswith("en") else _FALLBACK_HOOKS_ES
        for fallback in defaults:
            if _add(fallback):
                return result

    return result[:count]


class PackageMetadataLLMOutput(StrictModel):
    """Schema Pydantic esperado de `prompts/04_package_metadata.md`."""

    title: NonBlankStr
    title_variants: list[NonBlankStr] = Field(min_length=2, max_length=4)
    thumbnail_eyebrow: NonBlankStr
    thumbnail_hook: NonBlankStr
    thumbnail_anchor_entities: list[NonBlankStr] = Field(min_length=1)
    thumbnail_bg_prompt: NonBlankStr
    description: NonBlankStr
    tags: list[NonBlankStr] = Field(min_length=1)


_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9À-ÿ]+(?:['’][A-Za-z0-9À-ÿ]+)?")
_EYEBROW_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:[·•|/]|\s[-–—]\s)\s*")
_BARE_NUMBER_SEGMENT_RE = re.compile(r"^#?\s*(\d+(?:[.,]\d+)?)\s*$")
_BC_TO_AD_RANGE_RE = re.compile(
    r"\b\d{1,4}\s*(?:BC|BCE)\s*[-–—]\s*\d{1,4}\s*(?:AD|CE|BC|BCE)\b",
    re.IGNORECASE,
)
_CENTURY_RANGE_RE = re.compile(
    r"\b\d{1,2}(?:st|nd|rd|th)?\s*(?:century\s*)?(?:BC|BCE|AD|CE)?\s*[-–—]\s*\d{1,2}(?:st|nd|rd|th)?\s*centur(?:y|ies)\b",
    re.IGNORECASE,
)
_NUMERIC_YEAR_RANGE_RE = re.compile(r"\b(\d{3,4})\s*(?:BC|BCE|AD|CE)?\s*[-–—]\s*(\d{3,4})\b", re.IGNORECASE)
_ESSAY_DOCUMENTARY_TITLE_RE = re.compile(
    r":\s*(?:"
    r"theories\s+and\s+evidence|"
    r"evidence\s+and\s+theories|"
    r"history\s+and\s+theories|"
    r"facts\s+and\s+theories|"
    r"theories\s+and\s+facts|"
    r"theories\s+explained|"
    r"mystery\s+explained|"
    r"an?\s+analysis|"
    r"a\s+historical\s+overview|"
    r"teor[ií]as\s+y\s+evidencia(?:s)?|"
    r"evidencia(?:s)?\s+y\s+teor[ií]as|"
    r"historia\s+y\s+teor[ií]as|"
    r"hechos\s+y\s+teor[ií]as|"
    r"an[aá]lisis\s+hist[oó]rico"
    r")\b",
    re.IGNORECASE,
)
_TITLE_LEADING_META_MIDDOT_RE = re.compile(
    r"^\s*(?:c\.\s*)?\d{1,4}(?:\s*(?:BC|BCE|AD|CE))?\s*[·•]\s*",
    re.IGNORECASE,
)
_TITLE_META_MIDDOT_RE = re.compile(r"\s[·•]\s")
_TRAILING_DASH_YEAR_RANGE_RE = re.compile(
    r"\s*[—–-]\s*(?:[^—–-]{0,36},\s*)?(?:c\.\s*)?\d{3,4}\s*(?:BC|BCE|AD|CE)?\s*[-–—]\s*\d{2,4}(?:\s*(?:BC|BCE|AD|CE))?\s*$",
    re.IGNORECASE,
)
_SLEEP_HISTORY_SUFFIX = "| Sleep History"
_SLEEP_HISTORY_SUFFIX_RE = re.compile(r"\s*\|\s*sleep\s+history\s*$", re.IGNORECASE)
_SLEEP_ALT_SUFFIX_RE = re.compile(r"\s*(?:\||[-–—])\s*(?:bedtime\s+history|history\s+for\s+sleep|sleep\s+story)\s*$", re.IGNORECASE)
_GENERIC_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:the\s+)?echo(?:es)?\s+of\s+\d{3,4}\b", re.IGNORECASE),
    re.compile(r"^(?:a\s+)?mystery\s+on\s+the\s+high\s+seas\b", re.IGNORECASE),
    re.compile(r"^(?:an?\s+)?unsolved\s+mystery\s+(?:of|from)\s+\d{3,4}\b", re.IGNORECASE),
    re.compile(r"^(?:the\s+)?(?:forgotten|untold|dark)\s+(?:story|mystery|secret)\s+of\s+\d{3,4}\b", re.IGNORECASE),
)
_GENERIC_SUBJECT_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "into", "over", "under", "about", "that", "this",
        "what", "why", "how", "who", "when", "where", "did", "was", "were", "has", "have",
        "had", "its", "their", "our", "your", "his", "her", "not", "never", "still", "only",
        "story", "stories", "history", "sleep", "bedtime", "mystery", "mysteries", "secret",
        "secrets", "echo", "echoes", "high", "seas", "lost", "untold", "forgotten", "true",
        "real", "ancient", "quiet", "night", "dark", "last", "final", "strange", "eerie",
        "unsolved", "unexplained", "vanished", "disappeared", "incident", "case", "tale",
        "tales", "archive", "documentary", "century", "era", "period", "years", "year",
        "los", "las", "una", "uno", "del", "con", "por", "para", "sin", "sobre", "historia",
        "misterio", "secreto", "noche", "caso", "relato",
    }
)
MAX_PRIMARY_TITLE_CHARS = 60
MAX_SHORT_TITLE_CHARS = 45


def _has_broad_date_range(text: str) -> bool:
    if _BC_TO_AD_RANGE_RE.search(text):
        return True
    if _CENTURY_RANGE_RE.search(text):
        return True
    for match in _NUMERIC_YEAR_RANGE_RE.finditer(text):
        start_yr, end_yr = int(match.group(1)), int(match.group(2))
        if abs(end_yr - start_yr) > 50:
            return True
    return False


def _historical_date_tokens(historical_card: HistoricalCard) -> set[str]:
    """Extrae tokens significativos de fecha/época (números o siglos) de la ficha histórica."""
    raw = f"{historical_card.thumbnail_date_label} {historical_card.exact_period}"
    tokens = {
        tok.casefold()
        for tok in _WORD_TOKEN_RE.findall(raw)
        if any(ch.isdigit() for ch in tok)
    }
    if not tokens:
        tokens = {
            tok.casefold()
            for tok in _WORD_TOKEN_RE.findall(raw)
            if len(tok) >= 3 and tok.casefold() not in _TRAILING_CONNECTORS
        }
    return tokens


def build_historical_eyebrow(historical_card: HistoricalCard) -> str:
    """Construye un badge superior verificado (2–5 palabras) desde `02a_historical_card.json`.

    Ejemplo: `"c. 250 BCE · ALEXANDRIA"` o `"1845 · ARCTIC CIRCLE"`.
    """
    date_label = " ".join(historical_card.thumbnail_date_label.strip().split())
    if not date_label or _has_broad_date_range(date_label):
        date_label = " ".join(historical_card.exact_period.strip().split())

    loc_raw = historical_card.specific_location.strip()
    short_loc = ""
    if loc_raw:
        first_part = loc_raw.split(",")[0].strip()
        loc_words = _extract_word_tokens(first_part)
        short_loc = " ".join(loc_words[:2]).upper()

    date_words = _extract_word_tokens(date_label)
    if short_loc and short_loc.casefold() not in date_label.casefold():
        loc_words = _extract_word_tokens(short_loc)
        if len(date_words) + len(loc_words) <= MAX_EYEBROW_WORDS:
            return f"{date_label} · {short_loc}"
        if len(date_words) + 1 <= MAX_EYEBROW_WORDS and loc_words:
            return f"{date_label} · {loc_words[0].upper()}"

    if len(date_words) >= MIN_EYEBROW_WORDS:
        return " ".join(date_label.split()[:MAX_EYEBROW_WORDS])
    if short_loc:
        return f"{date_label} · {short_loc}"
    return date_label


def _has_bare_number_without_unit(eyebrow: str) -> str | None:
    """Detecta números sueltos sin unidad en el badge (ej. `'1937 · 25 · OURANG MEDAN'`).

    Permite un único año calendario de 4 dígitos (`1000..2099`) como segmento propio
    (ej. `'OAK ISLAND · 1795'`, `'1845 · 129 MEN VANISHED'`), pero rechaza cualquier número
    suelto sin unidad (`'25'`, `'3'`, `'129'`) o múltiples segmentos puramente numéricos.
    """
    segments = [seg.strip() for seg in _EYEBROW_SEGMENT_SPLIT_RE.split(eyebrow.strip()) if seg.strip()]
    bare_year_count = 0
    for seg in segments:
        match = _BARE_NUMBER_SEGMENT_RE.match(seg)
        if not match:
            continue
        raw_num = match.group(1)
        if raw_num.isdigit() and len(raw_num) == 4 and 1000 <= int(raw_num) <= 2099:
            bare_year_count += 1
            if bare_year_count > 1:
                return seg
            continue
        return seg
    return None


def _strip_bare_number_segments(eyebrow: str) -> str:
    """Elimina segmentos puramente numéricos sin unidad preservando fecha y lugar legibles."""
    segments = [seg.strip() for seg in _EYEBROW_SEGMENT_SPLIT_RE.split(eyebrow.strip()) if seg.strip()]
    kept: list[str] = []
    bare_year_seen = False
    for seg in segments:
        match = _BARE_NUMBER_SEGMENT_RE.match(seg)
        if match:
            raw_num = match.group(1)
            if raw_num.isdigit() and len(raw_num) == 4 and 1000 <= int(raw_num) <= 2099 and not bare_year_seen:
                bare_year_seen = True
                kept.append(seg)
            continue
        kept.append(seg)
    return " · ".join(kept)


def resolve_verified_eyebrow(
    eyebrow: str | None,
    *,
    historical_card: HistoricalCard | None = None,
) -> str:
    """Garantiza que el badge superior sea legible, sin números sueltos sin unidad y con fecha verificada."""
    cleaned = " ".join((eyebrow or "").strip().split())
    if cleaned and _has_bare_number_without_unit(cleaned) is not None:
        if historical_card is not None:
            return build_historical_eyebrow(historical_card)
        cleaned = _strip_bare_number_segments(cleaned)
    if historical_card is None:
        return cleaned
    if not cleaned or _has_broad_date_range(cleaned):
        return build_historical_eyebrow(historical_card)
    card_tokens = _historical_date_tokens(historical_card)
    eyebrow_tokens = {tok.casefold() for tok in _WORD_TOKEN_RE.findall(cleaned)}
    if card_tokens and not (card_tokens & eyebrow_tokens):
        return build_historical_eyebrow(historical_card)
    return cleaned


def _ensure_sleep_history_suffix(title: str) -> str:
    """Garantiza que un título de `sleep_history` termine consistentemente en `| Sleep History`."""
    cleaned = " ".join(title.strip().split())
    if not cleaned:
        return cleaned
    if _SLEEP_HISTORY_SUFFIX_RE.search(cleaned):
        base = _SLEEP_HISTORY_SUFFIX_RE.sub("", cleaned).strip(" |-—–:")
        return f"{base} {_SLEEP_HISTORY_SUFFIX}" if base else cleaned
    base = _SLEEP_ALT_SUFFIX_RE.sub("", cleaned).strip(" |-—–:")
    return f"{base} {_SLEEP_HISTORY_SUFFIX}" if base else cleaned


def _strip_trailing_dash_year_range(title: str) -> str:
    """Elimina guiones largos con rangos de años innecesarios al final (ej. `— 1845–1848`)."""
    cleaned = _TRAILING_DASH_YEAR_RANGE_RE.sub("", title.strip()).strip(" -–—:")
    return cleaned or title.strip()


def _extract_subject_tokens(
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    anchor_entities: list[str] | None = None,
    script_title: str = "",
) -> set[str]:
    """Extrae tokens concretos del sujeto principal para detectar títulos genéricos sin sujeto."""
    raw_parts: list[str] = [script_title]
    if anchor_entities:
        raw_parts.extend(anchor_entities)
    if historical_card is not None:
        raw_parts.append(historical_card.specific_location)
        for ent in historical_card.real_entities:
            raw_parts.append(ent.name)
    if blueprint is not None:
        raw_parts.extend([blueprint.working_topic, blueprint.era_and_setting, blueprint.core_angle])
        for ent in blueprint.fact_sheet.entities:
            raw_parts.append(ent.name)

    tokens: set[str] = set()
    for part in raw_parts:
        for tok in _WORD_TOKEN_RE.findall(part):
            low = tok.casefold()
            if len(low) < 3 or low.isdigit() or low in _GENERIC_SUBJECT_STOPWORDS:
                continue
            tokens.add(low)
    return tokens


def validate_documentary_titles(titles: list[str], channel_cfg: ChannelConfig) -> list[str]:
    """Rechaza títulos tipo ensayo académico y guiones largos con rangos de años en `archive_documentary`."""
    if channel_cfg.channel_mode != "archive_documentary":
        return []
    errors: list[str] = []
    for title in titles:
        if _ESSAY_DOCUMENTARY_TITLE_RE.search(title):
            errors.append(
                f"El título {title!r} usa un subtítulo tipo ensayo prohibido en `archive_documentary`; "
                "reescribilo con tensión narrativa o una pregunta concreta alineada al `thumbnail_hook`."
            )
        if _TRAILING_DASH_YEAR_RANGE_RE.search(title):
            errors.append(
                f"El título {title!r} termina con un guion largo y rango de años innecesario; "
                "eliminalo para mantener un título limpio de YouTube."
            )
    return errors


def validate_title_options(
    titles: list[str],
    channel_cfg: ChannelConfig,
    *,
    thumbnail_eyebrow: str = "",
    anchor_entities: list[str] | None = None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    script_title: str = "",
) -> list[str]:
    """Valida reglas de calidad editorial para las opciones de título de YouTube."""
    errors: list[str] = []
    errors.extend(validate_documentary_titles(titles, channel_cfg))

    norm_eyebrow = _normalize_match_text(thumbnail_eyebrow) if thumbnail_eyebrow else ""
    check_subject = blueprint is not None or historical_card is not None
    subject_tokens = (
        _extract_subject_tokens(
            blueprint=blueprint,
            historical_card=historical_card,
            anchor_entities=anchor_entities,
            script_title=script_title,
        )
        if check_subject
        else set()
    )

    for idx, raw_title in enumerate(titles):
        title = " ".join(raw_title.strip().split())
        if not title:
            continue

        if _TITLE_LEADING_META_MIDDOT_RE.search(title) or _TITLE_META_MIDDOT_RE.search(title):
            errors.append(
                f"El título #{idx + 1} ({title!r}) parece metadata concatenada con puntos medios (`·`); "
                "escribí un título real de YouTube orientado a CTR y búsqueda."
            )

        title_without_sleep = _SLEEP_HISTORY_SUFFIX_RE.sub("", title).strip()
        norm_title = _normalize_match_text(title_without_sleep)
        if norm_eyebrow and norm_title == norm_eyebrow:
            errors.append(
                f"El título #{idx + 1} ({title!r}) duplica exactamente `thumbnail_eyebrow` ({thumbnail_eyebrow!r}); "
                "el título debe complementar la miniatura sin repetir el badge."
            )

        if any(pat.search(title_without_sleep) for pat in _GENERIC_TITLE_PATTERNS):
            errors.append(
                f"El título #{idx + 1} ({title!r}) es demasiado genérico y omite el sujeto principal del episodio."
            )
        elif subject_tokens:
            title_tokens = {
                tok.casefold()
                for tok in _WORD_TOKEN_RE.findall(title_without_sleep)
                if len(tok) >= 3 and not tok.isdigit() and tok.casefold() not in _GENERIC_SUBJECT_STOPWORDS
            }
            if not (title_tokens & subject_tokens):
                errors.append(
                    f"El título #{idx + 1} ({title!r}) no menciona el sujeto principal ni ninguna entidad/lugar "
                    "concreto del episodio."
                )

        if channel_cfg.channel_mode == "sleep_history" and not _SLEEP_HISTORY_SUFFIX_RE.search(title):
            errors.append(
                f"El título #{idx + 1} ({title!r}) debe terminar en `| Sleep History` de forma consistente "
                "para el canal `sleep_history`."
            )

    return errors


def _extract_word_tokens(text: str) -> list[str]:
    normalized = re.sub(r"_+", " ", text.strip().strip(_ENCLOSING_QUOTES))
    return _WORD_TOKEN_RE.findall(normalized)


def _normalize_match_text(text: str) -> str:
    cleaned = text.replace("’", "'").replace("_", " ").casefold()
    tokens = _WORD_TOKEN_RE.findall(cleaned)
    return " ".join(tokens)


def validate_thumbnail_eyebrow(
    eyebrow: str,
    channel_cfg: ChannelConfig,
    *,
    historical_card: HistoricalCard | None = None,
) -> list[str]:
    """Valida determinísticamente `thumbnail_eyebrow` contra largo, ficha histórica y eslóganes del canal."""
    errors: list[str] = []
    words = _extract_word_tokens(eyebrow)
    if len(words) < MIN_EYEBROW_WORDS or len(words) > MAX_EYEBROW_WORDS:
        errors.append(
            f"`thumbnail_eyebrow` debe tener entre {MIN_EYEBROW_WORDS} y {MAX_EYEBROW_WORDS} palabras "
            f"(recibido: {len(words)} en {eyebrow!r})."
        )

    if _has_broad_date_range(eyebrow):
        errors.append(
            f"`thumbnail_eyebrow` ({eyebrow!r}) contiene un rango temporal demasiado amplio; "
            "usá el año o siglo exacto de la ficha histórica."
        )

    bare_num = _has_bare_number_without_unit(eyebrow)
    if bare_num is not None:
        errors.append(
            f"`thumbnail_eyebrow` ({eyebrow!r}) contiene el número suelto sin unidad {bare_num!r}; "
            "usá un formato legible para humanos como 'JUNE 1947 · MALACCA STRAIT' o 'OAK ISLAND · 1795'."
        )

    if historical_card is not None:
        card_tokens = _historical_date_tokens(historical_card)
        eyebrow_tokens = {tok.casefold() for tok in _WORD_TOKEN_RE.findall(eyebrow)}
        if card_tokens and not (card_tokens & eyebrow_tokens):
            errors.append(
                f"`thumbnail_eyebrow` ({eyebrow!r}) no incluye la fecha verificada de la ficha histórica "
                f"({historical_card.thumbnail_date_label!r}); usá algo como "
                f"{build_historical_eyebrow(historical_card)!r}."
            )

    norm_eyebrow = _normalize_match_text(eyebrow)
    if not norm_eyebrow:
        errors.append("`thumbnail_eyebrow` no puede estar vacío.")
        return errors

    eyebrow_tokens = norm_eyebrow.split()
    eyebrow_bigrams = {
        (eyebrow_tokens[i], eyebrow_tokens[i + 1])
        for i in range(len(eyebrow_tokens) - 1)
    }

    forbidden_sources: list[tuple[str, str]] = [
        ("name", channel_cfg.name),
        ("niche", channel_cfg.niche.replace("_", " ")),
    ]
    if channel_cfg.tagline:
        forbidden_sources.append(("tagline", channel_cfg.tagline))
    if channel_cfg.description:
        forbidden_sources.append(("description", channel_cfg.description))

    for field_name, raw_source in forbidden_sources:
        norm_source = _normalize_match_text(raw_source)
        if not norm_source:
            continue
        source_tokens = norm_source.split()
        source_bigrams = {
            (source_tokens[i], source_tokens[i + 1])
            for i in range(len(source_tokens) - 1)
        }
        shared_bigrams = {
            bg
            for bg in (eyebrow_bigrams & source_bigrams)
            if not all(tok in _TRAILING_CONNECTORS for tok in bg)
        }
        if (
            norm_eyebrow == norm_source
            or (len(source_tokens) >= 2 and norm_source in norm_eyebrow)
            or (len(eyebrow_tokens) >= 2 and norm_eyebrow in norm_source)
            or bool(shared_bigrams)
        ):
            errors.append(
                f"`thumbnail_eyebrow` ({eyebrow!r}) coincide o contiene fragmentos del canal "
                f"({field_name}={raw_source!r}); usá un dato concreto del episodio."
            )
            break

    return errors


def _build_anchor_corpus(
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    title: str = "",
    script_title: str = "",
) -> str:
    parts: list[str] = [title, script_title]
    if historical_card is not None:
        parts.extend(
            [
                historical_card.exact_period,
                historical_card.thumbnail_date_label,
                historical_card.specific_location,
                *historical_card.verifiable_facts,
                *historical_card.period_material_vocabulary,
            ]
        )
    if blueprint is not None:
        parts.extend(
            [
                blueprint.working_topic,
                blueprint.era_and_setting,
                blueprint.core_angle,
                *blueprint.visual_anchors,
                *blueprint.fact_sheet.confirmed_facts,
                *blueprint.fact_sheet.disputed_or_unknown,
            ]
        )
        for entity in blueprint.fact_sheet.entities:
            parts.append(entity.name)
            parts.append(entity.verified_role_or_detail)
        for key_date in blueprint.fact_sheet.key_dates:
            parts.append(key_date.date)
            parts.append(key_date.event)
        for block in blueprint.blocks:
            parts.append(block.title)
            parts.extend(block.beats)
    return _normalize_match_text(" ".join(p for p in parts if p))


_HOOK_FACT_CONFLICT_RULES: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    (
        "hielo/nieve",
        frozenset({"frozen", "ice", "icy", "glacier", "blizzard", "avalanche", "snow", "frost", "iceberg"}),
        frozenset({"frozen", "ice", "icy", "glacier", "blizzard", "avalanche", "snow", "frost", "iceberg", "arctic", "polar", "winter", "freeze", "freezing", "tundra", "subzero", "ural", "dyatlov"}),
    ),
    (
        "fuego/incendio",
        frozenset({"burned", "burning", "flames", "fire", "inferno", "ashes", "scorched"}),
        frozenset({"burned", "burning", "flames", "fire", "inferno", "ash", "ashes", "volcano", "lava", "vesuvius", "blaze", "arson", "explosion"}),
    ),
    (
        "naufragio/mar",
        frozenset({"sank", "shipwreck", "drowned", "ocean", "sea", "waves", "wreck"}),
        frozenset({"sank", "sink", "sinking", "shipwreck", "drowned", "ocean", "sea", "waves", "wreck", "ship", "vessel", "boat", "freighter", "lake", "harbor", "water", "storm", "maritime", "carrier"}),
    ),
    (
        "tropos sobrenaturales",
        frozenset({"ghost", "haunted", "cursed", "demon", "monster", "alien", "ufo"}),
        frozenset({"ghost", "haunted", "cursed", "curse", "demon", "monster", "alien", "ufo", "paranormal"}),
    ),
)


def validate_thumbnail_hook(
    hook: str,
    *,
    anchor_entities: list[str] | None = None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    title: str = "",
    script_title: str = "",
) -> list[str]:
    """Valida determinísticamente `thumbnail_hook` (largo, lista negra, contradicciones y entidades ancla)."""
    errors: list[str] = []
    words = _extract_word_tokens(hook)
    if len(words) < MIN_HOOK_WORDS or len(words) > MAX_HOOK_WORDS:
        errors.append(
            f"`thumbnail_hook` debe tener entre {MIN_HOOK_WORDS} y {MAX_HOOK_WORDS} palabras "
            f"(recibido: {len(words)} en {hook!r})."
        )

    norm_hook = _normalize_match_text(hook)
    norm_hook_no_apos = norm_hook.replace("'", "")
    for banned in BLACKLISTED_THUMBNAIL_HOOKS:
        norm_banned = _normalize_match_text(banned)
        if norm_banned in norm_hook or norm_banned.replace("'", "") in norm_hook_no_apos:
            errors.append(
                f"`thumbnail_hook` ({hook!r}) contiene el cliché prohibido {banned!r}."
            )
            break

    corpus = _build_anchor_corpus(
        blueprint=blueprint,
        historical_card=historical_card,
        title=title,
        script_title=script_title,
    )
    corpus_tokens = set(corpus.split())

    # Verificar que el hook no introduzca causas/escenarios ausentes de los hechos reales del tema
    if corpus_tokens:
        hook_tokens = set(norm_hook.split())
        for label, trigger_tokens, required_corpus_tokens in _HOOK_FACT_CONFLICT_RULES:
            hit = hook_tokens & trigger_tokens
            if hit and not (corpus_tokens & required_corpus_tokens):
                errors.append(
                    f"`thumbnail_hook` ({hook!r}) menciona {label} ({', '.join(sorted(hit))}) "
                    "que no aparece en los hechos reales verificados del episodio; usá un hecho real del tema."
                )

    entities = [e.strip() for e in (anchor_entities or []) if e and e.strip()]
    if not entities:
        errors.append("`thumbnail_anchor_entities` debe incluir al menos 1 entidad real del episodio.")
    else:
        matched = False
        for entity in entities:
            norm_entity = _normalize_match_text(entity)
            if not norm_entity:
                continue
            if norm_entity in corpus:
                matched = True
                break
            sig_tokens = [
                tok for tok in norm_entity.split() if tok not in _TRAILING_CONNECTORS
            ]
            if sig_tokens and all(tok in corpus_tokens for tok in sig_tokens):
                matched = True
                break
        if not matched:
            errors.append(
                f"Ninguna entidad de `thumbnail_anchor_entities` ({entities!r}) aparece en el blueprint o título."
            )

    return errors


def _sanitize_package_output_after_retry(
    candidate: PackageMetadataLLMOutput,
    *,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    script_title: str = "",
) -> PackageMetadataLLMOutput:
    """Sanitiza automáticamente límites de longitud/formato en `PackageMetadataLLMOutput` tras agotar reintento.

    Corrige violaciones mecánicas frecuentes de LLMs locales (hooks de 1 palabra o >4 palabras,
    eyebrows fuera de rango o sin fecha verificada, subtítulos de ensayo en títulos documentales
    o entidades ancla vacías) preservando el rechazo estricto de clichés prohibidos y contradicciones factuales.
    """
    logger = get_logger(__name__)
    updates: dict[str, Any] = {}

    # 1. Títulos documentales con subtítulo tipo ensayo o guion largo con rango de años,
    #    y sufijo `| Sleep History` consistente en `sleep_history`.
    def _clean_title_for_mode(raw: str) -> str:
        text = " ".join(raw.strip().split())
        if channel_cfg.channel_mode == "archive_documentary":
            text = _ESSAY_DOCUMENTARY_TITLE_RE.sub("", text).strip(" :-—–")
            text = _strip_trailing_dash_year_range(text)
        elif channel_cfg.channel_mode == "sleep_history":
            text = _ensure_sleep_history_suffix(text)
        return text

    fixed_title = _clean_title_for_mode(candidate.title)
    if fixed_title and fixed_title != candidate.title:
        logger.warning("Sanitizando título principal tras reintento: %r -> %r", candidate.title, fixed_title)
        updates["title"] = fixed_title
    fixed_variants: list[str] = []
    variants_changed = False
    for variant in candidate.title_variants:
        cleaned_v = _clean_title_for_mode(variant)
        if cleaned_v and cleaned_v != variant:
            variants_changed = True
            fixed_variants.append(cleaned_v)
        else:
            fixed_variants.append(variant)
    if variants_changed:
        updates["title_variants"] = fixed_variants

    # 2. `thumbnail_eyebrow`: asegurar 2-5 palabras, sin números sueltos sin unidad y fecha verificada
    eyebrow_errors = validate_thumbnail_eyebrow(
        candidate.thumbnail_eyebrow,
        channel_cfg,
        historical_card=historical_card,
    )
    if eyebrow_errors:
        fallback_eyebrow = ""
        if historical_card is not None:
            fallback_eyebrow = build_historical_eyebrow(historical_card)
        else:
            cleaned_no_bare = _strip_bare_number_segments(candidate.thumbnail_eyebrow)
            words = _extract_word_tokens(cleaned_no_bare)
            if MIN_EYEBROW_WORDS <= len(words) <= MAX_EYEBROW_WORDS:
                fallback_eyebrow = cleaned_no_bare
            elif len(words) > MAX_EYEBROW_WORDS:
                fallback_eyebrow = " ".join(words[:MAX_EYEBROW_WORDS]).upper()
            elif blueprint is not None and blueprint.era_and_setting.strip():
                era_words = _extract_word_tokens(blueprint.era_and_setting)
                if len(era_words) >= MIN_EYEBROW_WORDS:
                    fallback_eyebrow = " ".join(era_words[:MAX_EYEBROW_WORDS]).upper()
            if not fallback_eyebrow:
                title_words = _extract_word_tokens(script_title or candidate.title)
                if len(title_words) >= MIN_EYEBROW_WORDS:
                    fallback_eyebrow = " ".join(title_words[:MAX_EYEBROW_WORDS]).upper()
        if fallback_eyebrow and not validate_thumbnail_eyebrow(
            fallback_eyebrow, channel_cfg, historical_card=historical_card
        ):
            logger.warning(
                "Sanitizando `thumbnail_eyebrow` tras reintento: %r -> %r",
                candidate.thumbnail_eyebrow,
                fallback_eyebrow,
            )
            updates["thumbnail_eyebrow"] = fallback_eyebrow

    # 3. `thumbnail_anchor_entities`: asegurar al menos 1 entidad presente en el corpus
    corpus = _build_anchor_corpus(
        blueprint=blueprint,
        historical_card=historical_card,
        title=updates.get("title", candidate.title),
        script_title=script_title,
    )
    corpus_tokens = set(corpus.split())
    entity_matched = False
    for entity in candidate.thumbnail_anchor_entities:
        norm_entity = _normalize_match_text(entity)
        if not norm_entity:
            continue
        sig_tokens = [tok for tok in norm_entity.split() if tok not in _TRAILING_CONNECTORS]
        if norm_entity in corpus or (sig_tokens and all(tok in corpus_tokens for tok in sig_tokens)):
            entity_matched = True
            break
    if not entity_matched:
        fallback_entities: list[str] = []
        if blueprint is not None and blueprint.fact_sheet.entities:
            fallback_entities = [e.name.strip() for e in blueprint.fact_sheet.entities[:3] if e.name.strip()]
        elif script_title.strip():
            fallback_entities = [script_title.strip()]
        elif candidate.title.strip():
            fallback_entities = [candidate.title.strip()]
        if fallback_entities:
            logger.warning(
                "Sanitizando `thumbnail_anchor_entities` tras reintento: %r -> %r",
                candidate.thumbnail_anchor_entities,
                fallback_entities,
            )
            updates["thumbnail_anchor_entities"] = fallback_entities

    # 4. `thumbnail_hook`: corregir solo longitud (<2 o >4 palabras), sin ocultar clichés prohibidos
    hook_words = _extract_word_tokens(candidate.thumbnail_hook)
    if len(hook_words) < MIN_HOOK_WORDS or len(hook_words) > MAX_HOOK_WORDS:
        sanitized = sanitize_thumbnail_hook(candidate.thumbnail_hook)
        if _is_valid_hook_length(sanitized):
            replacement_hook = sanitized
        else:
            derived_hooks = normalize_thumbnail_hooks(
                [],
                title_options=[updates.get("title", candidate.title), *updates.get("title_variants", candidate.title_variants)],
                story_title=script_title,
                language=channel_cfg.language,
                count=1,
            )
            replacement_hook = derived_hooks[0] if derived_hooks else candidate.thumbnail_hook
        if replacement_hook != candidate.thumbnail_hook:
            logger.warning(
                "Sanitizando `thumbnail_hook` fuera de límite tras reintento: %r -> %r",
                candidate.thumbnail_hook,
                replacement_hook,
            )
            updates["thumbnail_hook"] = replacement_hook

    return candidate.model_copy(update=updates) if updates else candidate


def validate_package_metadata(
    output: PackageMetadataLLMOutput,
    *,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    script_title: str = "",
) -> list[str]:
    """Ejecuta todas las validaciones deterministas sobre `PackageMetadataLLMOutput`."""
    errors: list[str] = []
    errors.extend(
        validate_title_options(
            [output.title, *output.title_variants],
            channel_cfg,
            thumbnail_eyebrow=output.thumbnail_eyebrow,
            anchor_entities=output.thumbnail_anchor_entities,
            blueprint=blueprint,
            historical_card=historical_card,
            script_title=script_title,
        )
    )
    errors.extend(
        validate_thumbnail_eyebrow(
            output.thumbnail_eyebrow,
            channel_cfg,
            historical_card=historical_card,
        )
    )
    errors.extend(
        validate_thumbnail_hook(
            output.thumbnail_hook,
            anchor_entities=output.thumbnail_anchor_entities,
            blueprint=blueprint,
            historical_card=historical_card,
            title=output.title,
            script_title=script_title,
        )
    )
    return errors


class MetadataLLMOutput(StrictModel):
    """Schema Pydantic esperado como respuesta estructurada del LLM."""

    title_options: list[NonBlankStr] = Field(min_length=5, max_length=5)
    description: NonBlankStr
    tags: list[NonBlankStr] = Field(min_length=1)
    thumbnail_hooks: list[str] = Field(default_factory=list)
    thumbnail_hook: str | None = None

    @model_validator(mode="after")
    def _validate_and_sync_hooks(self) -> MetadataLLMOutput:
        cleaned_hooks: list[str] = []
        seen: set[str] = set()
        for raw in self.thumbnail_hooks:
            cleaned = sanitize_thumbnail_hook(raw)
            if _is_valid_hook_length(cleaned):
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    cleaned_hooks.append(cleaned)
                    if len(cleaned_hooks) >= EXPECTED_THUMBNAIL_HOOKS:
                        break

        if self.thumbnail_hook is not None:
            try:
                validated_primary = _validate_thumbnail_hook(self.thumbnail_hook)
            except ValueError as exc:
                if cleaned_hooks:
                    get_logger(__name__).warning(
                        "`thumbnail_hook` inválido (%r); usando primer hook válido de `thumbnail_hooks`: %r",
                        self.thumbnail_hook,
                        cleaned_hooks[0],
                    )
                    self.thumbnail_hook = cleaned_hooks[0]
                else:
                    raise exc
            else:
                self.thumbnail_hook = validated_primary
                if not cleaned_hooks:
                    cleaned_hooks = [validated_primary]
        else:
            if not cleaned_hooks:
                raise ValueError(
                    "Se requiere al menos un hook válido (2–4 palabras) en `thumbnail_hooks` o `thumbnail_hook`."
                )
            self.thumbnail_hook = cleaned_hooks[0]

        self.thumbnail_hooks = cleaned_hooks
        return self


@dataclass(slots=True)
class MetadataGenerationResult:
    """Resultado de ejecutar la generación de metadatos para un job."""

    job_id: str
    metadata: MetadataDocument
    metadata_path: Path
    chapters_formatted: list[str]
    skipped: bool
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def format_timestamp(seconds: int | float) -> str:
    """Formatea segundos a `MM:SS` (< 1 h) o `H:MM:SS` (>= 1 h) según YouTube."""
    if seconds < 0:
        raise ValueError(f"El tiempo no puede ser negativo: {seconds}")
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _default_chapter_labels(language: str) -> tuple[str, str]:
    if language.strip().lower().startswith("en"):
        return "Introduction", "Part"
    return "Introducción", "Parte"


def compute_chapters(
    script: ScriptDocument,
    audio_manifest: AudioManifest,
    *,
    auto_interval_sec: int = DEFAULT_AUTO_CHAPTER_INTERVAL_SEC,
    intro_title: str | None = None,
    part_label: str | None = None,
) -> list[Chapter]:
    """Calcula capítulos reales desde `02_script.json` y `03_audio_manifest.json`.

    - Si existen escenas con `chapter_title` y timing asociado, las usa como
      inicio de capítulo.
    - Si no hay ningún `chapter_title`, genera capítulos automáticos cada
      `auto_interval_sec` segundos alineados al inicio de escena.
    - Siempre garantiza que el primer capítulo comience en `start_sec == 0` y
      que los `start_sec` sean estrictamente crecientes.
    """
    if auto_interval_sec <= 0:
        raise ValueError(f"`auto_interval_sec` debe ser positivo: {auto_interval_sec}")

    default_intro, default_part = _default_chapter_labels(script.language)
    resolved_intro = (intro_title or default_intro).strip()
    resolved_part = (part_label or default_part).strip()

    timing_by_scene = {timing.scene_id: timing for timing in audio_manifest.scene_timings}

    titled_chapters: list[Chapter] = []
    for scene in script.scenes:
        if not scene.chapter_title or not scene.chapter_title.strip():
            continue
        timing = timing_by_scene.get(scene.scene_id)
        if timing is None:
            continue
        start_sec = timing.start_ms // 1000
        title = scene.chapter_title.strip()
        if titled_chapters:
            if title.casefold() == titled_chapters[-1].title.casefold():
                continue
            if start_sec <= titled_chapters[-1].start_sec:
                continue
        titled_chapters.append(Chapter(start_sec=start_sec, title=title))

    if titled_chapters:
        if titled_chapters[0].start_sec != 0:
            titled_chapters.insert(0, Chapter(start_sec=0, title=resolved_intro))
        return titled_chapters

    auto_chapters = [Chapter(start_sec=0, title=resolved_intro)]
    last_start_sec = 0
    part_index = 2
    for timing in audio_manifest.scene_timings:
        start_sec = timing.start_ms // 1000
        if start_sec > last_start_sec and (start_sec - last_start_sec) >= auto_interval_sec:
            auto_chapters.append(Chapter(start_sec=start_sec, title=f"{resolved_part} {part_index}"))
            last_start_sec = start_sec
            part_index += 1
    return auto_chapters


def format_chapters_block(chapters: list[Chapter]) -> str:
    """Devuelve el bloque de capítulos con una línea por entrada (`00:00 Título`)."""
    return "\n".join(f"{format_timestamp(ch.start_sec)} {ch.title}" for ch in chapters)


def _strip_trailing_chapters(description: str) -> str:
    lines = description.strip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    removed_timestamp = False
    while lines and _TIMESTAMP_LINE_RE.match(lines[-1].strip()):
        lines.pop()
        removed_timestamp = True

    if removed_timestamp:
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and _CHAPTER_HEADER_RE.match(lines[-1].strip()):
            lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    return "\n".join(lines).strip()


def build_description_with_chapters(
    raw_description: str,
    chapters: list[Chapter],
    *,
    language: str = "es",
) -> str:
    """Construye la descripción final anexando siempre el bloque exacto de capítulos."""
    body = _strip_trailing_chapters(raw_description)
    if not chapters:
        return body or raw_description.strip()
    header = "Chapters:" if language.strip().lower().startswith("en") else "Capítulos:"
    block = format_chapters_block(chapters)
    if not body:
        return f"{header}\n{block}"
    return f"{body}\n\n{header}\n{block}"


def merge_tags(
    llm_tags: list[str],
    default_tags: list[str],
    *,
    max_tags: int = DEFAULT_MAX_TAGS,
) -> list[str]:
    """Combina `default_tags` y `llm_tags` deduplicando sin distinguir mayúsculas."""
    merged: list[str] = []
    seen: set[str] = set()
    for raw_tag in (*default_tags, *llm_tags):
        cleaned = raw_tag.strip().lstrip("#").strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(cleaned)
        if max_tags > 0 and len(merged) >= max_tags:
            break
    return merged


def _render_prompt(prompts_dir: Path, filename: str, **variables: object) -> str:
    path = prompts_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt no encontrado: {path}")
    text = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace(f"{{{{{key}}}}}", str(value))
    return text


def _format_script_for_prompt(
    script: ScriptDocument,
    *,
    max_chars: int = MAX_METADATA_SCRIPT_CHARS,
) -> str:
    parts: list[str] = []
    for scene in script.scenes:
        if scene.chapter_title and scene.chapter_title.strip():
            parts.append(f"### {scene.chapter_title.strip()}")
        parts.append(scene.narration_text.strip())
    full_text = "\n\n".join(parts)
    if max_chars <= 0 or len(full_text) <= max_chars:
        return full_text

    # Guiones largos (20-30 min) exceden el contexto útil de modelos locales si se envían completos.
    # Conservamos inicio (premisa), centro (giro) y final (clímax) respetando límites de palabra.
    sep = "\n\n[...]\n\n"
    usable = max(300, max_chars - 2 * len(sep))
    head_budget = int(usable * 0.45)
    mid_budget = int(usable * 0.20)
    tail_budget = usable - head_budget - mid_budget

    head = full_text[:head_budget].rsplit(" ", 1)[0].rstrip() or full_text[:head_budget]

    mid_center = len(full_text) // 2
    mid_start = max(head_budget, mid_center - mid_budget // 2)
    mid_end = min(len(full_text) - tail_budget, mid_start + mid_budget)
    mid_raw = full_text[mid_start:mid_end]
    if " " in mid_raw:
        mid_raw = mid_raw.split(" ", 1)[1]
    if " " in mid_raw:
        mid_raw = mid_raw.rsplit(" ", 1)[0]
    mid = mid_raw.strip()

    tail_raw = full_text[-tail_budget:]
    tail = (tail_raw.split(" ", 1)[1] if " " in tail_raw else tail_raw).lstrip()

    segments = [seg for seg in (head, mid, tail) if seg]
    truncated = sep.join(segments)
    get_logger(__name__).info(
        "Guion largo recortado para metadata LLM: %d -> %d caracteres (límite=%d).",
        len(full_text),
        len(truncated),
        max_chars,
    )
    return truncated


def _build_packaging_prompt_vars(
    channel_cfg: ChannelConfig,
    script: ScriptDocument,
    blueprint: ScriptBlueprint | None,
    chapters_block: str,
    historical_card: HistoricalCard | None = None,
) -> dict[str, str]:
    """Construye las variables de `prompts/04_package_metadata.md` priorizando `02a_historical_card.json` y `02a_blueprint.json`."""
    if historical_card is not None:
        card_date_label = historical_card.thumbnail_date_label
        card_period = historical_card.exact_period
        card_location = historical_card.specific_location
    elif blueprint is not None and blueprint.fact_sheet.key_dates:
        card_date_label = blueprint.fact_sheet.key_dates[0].date
        card_period = blueprint.fact_sheet.key_dates[0].date
        card_location = blueprint.era_and_setting
    else:
        card_date_label = "(usar fecha exacta del guion)"
        card_period = blueprint.era_and_setting if blueprint is not None else channel_cfg.niche.replace("_", " ")
        card_location = blueprint.era_and_setting if blueprint is not None else channel_cfg.niche.replace("_", " ")

    if blueprint is not None:
        entities_lines = [
            f"- {e.name} ({e.type}): {e.verified_role_or_detail}"
            for e in blueprint.fact_sheet.entities
        ]
        dates_lines = [
            f"- {d.date}: {d.event}"
            for d in blueprint.fact_sheet.key_dates
        ]
        block_lines = [
            f"- Bloque {b.block_index} ({b.purpose}): {b.title} — {'; '.join(b.beats[:3])}"
            for b in blueprint.blocks
        ]
        opening_excerpt = script.scenes[0].narration_text.strip()[:420] if script.scenes else ""
        summary_parts = [
            "\n".join(block_lines),
            f"Gancho inicial: {opening_excerpt}" if opening_excerpt else "",
            f"Capítulos verificados:\n{chapters_block}" if chapters_block else "",
        ]
        return {
            "channel_name": channel_cfg.name,
            "channel_mode": channel_cfg.channel_mode,
            "language": channel_cfg.language,
            "core_angle": blueprint.core_angle,
            "era_and_setting": blueprint.era_and_setting,
            "historical_card_date_label": card_date_label,
            "historical_card_period": card_period,
            "historical_card_location": card_location,
            "entities_list": "\n".join(entities_lines) if entities_lines else "(sin entidades registradas)",
            "key_dates_list": "\n".join(dates_lines) if dates_lines else "(sin fechas registradas)",
            "outline_and_hook_summary": "\n\n".join(p for p in summary_parts if p),
        }

    # Fallback retrocompatible cuando el job no tiene `02a_blueprint.json` (ej. fuentes legacy/Reddit)
    fallback_summary = _format_script_for_prompt(script)
    if chapters_block:
        fallback_summary = f"Capítulos verificados:\n{chapters_block}\n\n{fallback_summary}"
    return {
        "channel_name": channel_cfg.name,
        "channel_mode": channel_cfg.channel_mode,
        "language": channel_cfg.language,
        "core_angle": script.title,
        "era_and_setting": channel_cfg.niche.replace("_", " "),
        "historical_card_date_label": card_date_label,
        "historical_card_period": card_period,
        "historical_card_location": card_location,
        "entities_list": "(sin blueprint; usar únicamente entidades presentes en el guion)",
        "key_dates_list": "(sin blueprint; usar únicamente fechas presentes en el guion)",
        "outline_and_hook_summary": fallback_summary,
    }


def _build_five_title_options(
    title: str,
    title_variants: list[str],
    *,
    story_title: str = "",
    era_and_setting: str = "",
    channel_mode: str = "archive_documentary",
) -> list[str]:
    """Normaliza `title` + `title_variants` a una lista exacta de 5 opciones limpias para `MetadataDocument`.

    Nunca concatena metadata con guiones largos y rangos de años (`— 1845–1848`), y en
    `sleep_history` asegura el sufijo consistente `| Sleep History` en las 5 opciones.
    """
    del era_and_setting  # Nunca concatenar `era_and_setting` como sufijo de metadata en títulos.
    options: list[str] = []
    seen: set[str] = set()

    def _normalize_candidate(candidate: str) -> str:
        cleaned = " ".join(candidate.strip().split())
        if not cleaned:
            return ""
        if channel_mode == "archive_documentary":
            cleaned = _strip_trailing_dash_year_range(cleaned)
        elif channel_mode == "sleep_history":
            cleaned = _ensure_sleep_history_suffix(cleaned)
        return cleaned

    def _push(candidate: str) -> None:
        cleaned = _normalize_candidate(candidate)
        if not cleaned:
            return
        key = cleaned.casefold()
        if key in seen:
            return
        seen.add(key)
        options.append(cleaned)

    _push(title)
    for variant in title_variants:
        _push(variant)
    if story_title:
        _push(story_title)

    base_idx = 0
    while len(options) < 5:
        options.append(options[base_idx % len(options)])
        base_idx += 1
    return options[:5]


def generate_metadata(
    job_id: str,
    *,
    channel_cfg: ChannelConfig | None = None,
    force: bool = False,
    test_mode: bool = False,
    runs_dir: str | Path = "runs",
    channels_dir: str | Path = "channels",
    prompts_dir: str | Path = "prompts",
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    thumbnail_path: str | Path | None = None,
    auto_interval_sec: int = DEFAULT_AUTO_CHAPTER_INTERVAL_SEC,
    max_tags: int = DEFAULT_MAX_TAGS,
) -> MetadataGenerationResult:
    """Genera y guarda `06_metadata.json` para `job_id`, acumulando costo en SQLite."""
    logger = get_logger(__name__)
    init_db(db_path)

    run_dir = Path(runs_dir) / job_id
    script_path = run_dir / SCRIPT_FILENAME
    historical_card_path = run_dir / HISTORICAL_CARD_FILENAME
    blueprint_path = run_dir / BLUEPRINT_FILENAME
    audio_manifest_path = run_dir / AUDIO_MANIFEST_FILENAME
    metadata_path = run_dir / METADATA_FILENAME

    if not force and metadata_path.is_file():
        try:
            existing = load_json_model(MetadataDocument, metadata_path)
            logger.info(
                "Metadatos omitidos (idempotencia): %s ya existe y es válido.",
                metadata_path,
            )
            return MetadataGenerationResult(
                job_id=job_id,
                metadata=existing,
                metadata_path=metadata_path,
                chapters_formatted=[
                    f"{format_timestamp(ch.start_sec)} {ch.title}" for ch in existing.chapters
                ],
                skipped=True,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
            )
        except ValidationError as exc:
            logger.warning("`%s` existente es inválido; se regenerará: %s", metadata_path, exc)

    if not script_path.is_file():
        raise FileNotFoundError(f"Guion no encontrado: {script_path}. Ejecutá primero la etapa `script`.")
    if not audio_manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifiesto de audio no encontrado: {audio_manifest_path}. Ejecutá primero la etapa `audio`."
        )

    script = load_json_model(ScriptDocument, script_path)
    audio_manifest = load_json_model(AudioManifest, audio_manifest_path)
    resolved_channel = (
        channel_cfg
        or load_effective_channel_config(run_dir, script.channel_id, channels_dir=channels_dir)[0]
    )

    blueprint: ScriptBlueprint | None = None
    if blueprint_path.is_file():
        try:
            blueprint = load_json_model(ScriptBlueprint, blueprint_path)
        except ValidationError as exc:
            logger.warning("`%s` inválido; se continuará con fallback del guion: %s", blueprint_path, exc)

    historical_card: HistoricalCard | None = None
    if historical_card_path.is_file():
        try:
            historical_card = load_json_model(HistoricalCard, historical_card_path)
        except ValidationError as exc:
            logger.warning("`%s` inválido; se continuará sin ficha histórica: %s", historical_card_path, exc)

    chapters = compute_chapters(script, audio_manifest, auto_interval_sec=auto_interval_sec)
    chapters_block = format_chapters_block(chapters)
    chapters_formatted = chapters_block.splitlines() if chapters_block else []

    prompt_vars = _build_packaging_prompt_vars(
        resolved_channel,
        script,
        blueprint,
        chapters_block,
        historical_card=historical_card,
    )
    system_prompt = _render_prompt(
        Path(prompts_dir),
        PROMPT_PACKAGING_METADATA,
        **prompt_vars,
    )

    metadata_max_tokens = min(
        resolved_channel.llm.max_tokens or DEFAULT_METADATA_MAX_TOKENS,
        DEFAULT_METADATA_MAX_TOKENS,
    )
    provider = llm or OpenAICompatibleLLM(
        model=resolved_channel.llm.model,
        max_tokens=metadata_max_tokens,
        timeout=DEFAULT_METADATA_TIMEOUT_SEC,
    )

    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    user_prompt = "Devolvé únicamente el JSON válido con los metadatos del episodio."
    package_output: PackageMetadataLLMOutput | None = None
    legacy_output: MetadataLLMOutput | None = None

    for attempt in range(MAX_VALIDATION_RETRIES + 1):
        logger.info(
            "Job %s: generando metadatos de YouTube con LLM (intento %d/%d)...",
            job_id,
            attempt + 1,
            MAX_VALIDATION_RETRIES + 1,
        )
        response = provider.generate(
            system=system_prompt,
            prompt=user_prompt,
            json_schema=PackageMetadataLLMOutput,
            temperature=resolved_channel.llm.temperature,
            max_tokens=metadata_max_tokens,
        )
        total_input_tokens += int(response.input_tokens)
        total_output_tokens += int(response.output_tokens)
        total_cost_usd += float(response.estimated_cost_usd)

        raw_content: Any = response.content
        if isinstance(raw_content, MetadataLLMOutput):
            legacy_output = raw_content
            break
        if isinstance(raw_content, dict) and "title_options" in raw_content and "title" not in raw_content:
            legacy_output = MetadataLLMOutput.model_validate(raw_content)
            break

        candidate = (
            raw_content
            if isinstance(raw_content, PackageMetadataLLMOutput)
            else PackageMetadataLLMOutput.model_validate(raw_content)
        )
        violations = validate_package_metadata(
            candidate,
            channel_cfg=resolved_channel,
            blueprint=blueprint,
            historical_card=historical_card,
            script_title=script.title,
        )
        if not violations:
            package_output = candidate
            break

        logger.warning(
            "Job %s: validación determinista de metadatos falló (intento %d/%d): %s",
            job_id,
            attempt + 1,
            MAX_VALIDATION_RETRIES + 1,
            " | ".join(violations),
        )
        if attempt >= MAX_VALIDATION_RETRIES:
            sanitized_candidate = _sanitize_package_output_after_retry(
                candidate,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                historical_card=historical_card,
                script_title=script.title,
            )
            remaining_violations = validate_package_metadata(
                sanitized_candidate,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                historical_card=historical_card,
                script_title=script.title,
            )
            if not remaining_violations:
                package_output = sanitized_candidate
                break
            raise ValueError(
                "Validación determinista de metadatos falló tras reintento: "
                + "; ".join(remaining_violations)
            )
        user_prompt = (
            "Tu respuesta anterior violó estas reglas obligatorias:\n- "
            + "\n- ".join(violations)
            + "\nCorregí únicamente esos errores y devolvé el JSON válido completo."
        )

    resolved_thumb = (
        str(thumbnail_path) if thumbnail_path is not None else str(run_dir / DEFAULT_THUMBNAIL_FILENAME)
    )

    if package_output is not None:
        title_options = _build_five_title_options(
            package_output.title,
            package_output.title_variants,
            story_title=script.title,
            channel_mode=resolved_channel.channel_mode,
        )
        final_description = build_description_with_chapters(
            package_output.description,
            chapters,
            language=resolved_channel.language,
        )
        final_tags = merge_tags(
            package_output.tags,
            resolved_channel.packaging.default_tags,
            max_tags=max_tags,
        )
        final_hooks = normalize_thumbnail_hooks(
            [package_output.thumbnail_hook],
            primary_hook=package_output.thumbnail_hook,
            title_options=title_options,
            story_title=script.title,
            language=resolved_channel.language,
        )
        metadata = MetadataDocument(
            title_options=title_options,
            selected_title_index=0,
            description=final_description,
            chapters=chapters,
            tags=final_tags,
            thumbnail_eyebrow=resolve_verified_eyebrow(
                package_output.thumbnail_eyebrow,
                historical_card=historical_card,
            ),
            thumbnail_hook=final_hooks[0],
            thumbnail_hooks=final_hooks,
            thumbnail_anchor_entities=[e.strip() for e in package_output.thumbnail_anchor_entities],
            thumbnail_bg_prompt=package_output.thumbnail_bg_prompt.strip(),
            thumbnail_path=resolved_thumb,
            selected_thumbnail_index=0,
            youtube_video_id=None,
        )
    else:
        assert legacy_output is not None
        final_description = build_description_with_chapters(
            legacy_output.description,
            chapters,
            language=resolved_channel.language,
        )
        final_tags = merge_tags(
            legacy_output.tags,
            resolved_channel.packaging.default_tags,
            max_tags=max_tags,
        )
        final_hooks = normalize_thumbnail_hooks(
            legacy_output.thumbnail_hooks,
            primary_hook=legacy_output.thumbnail_hook,
            title_options=legacy_output.title_options,
            story_title=script.title,
            language=resolved_channel.language,
        )
        metadata = MetadataDocument(
            title_options=[title.strip() for title in legacy_output.title_options],
            selected_title_index=0,
            description=final_description,
            chapters=chapters,
            tags=final_tags,
            thumbnail_eyebrow=(
                build_historical_eyebrow(historical_card) if historical_card is not None else None
            ),
            thumbnail_hook=final_hooks[0],
            thumbnail_hooks=final_hooks,
            thumbnail_path=resolved_thumb,
            selected_thumbnail_index=0,
            youtube_video_id=None,
        )

    save_json_model(metadata, metadata_path)

    call_cost = round(total_cost_usd, 8)
    existing_job = get_job(job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            job_id,
            resolved_channel.channel_id,
            status="running",
            current_stage="04_package",
            test_mode=test_mode,
            estimated_cost_usd=call_cost,
            db_path=db_path,
        )
    else:
        previous_cost = float(existing_job.get("estimated_cost_usd") or 0.0)
        update_job_stage(
            job_id,
            estimated_cost_usd=round(previous_cost + call_cost, 8),
            db_path=db_path,
        )

    logger.info(
        "Metadatos generados: %s (job=%s, capitulos=%d, tags=%d, costo=$%.6f)",
        metadata_path,
        job_id,
        len(chapters),
        len(final_tags),
        call_cost,
    )

    return MetadataGenerationResult(
        job_id=job_id,
        metadata=metadata,
        metadata_path=metadata_path,
        chapters_formatted=chapters_formatted,
        skipped=False,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        estimated_cost_usd=call_cost,
    )
