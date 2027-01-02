"""Generador de metadatos y capítulos reales para `06_metadata.json`.

Calcula los capítulos cruzando `02_script.json` (`chapter_title`) con
`03_audio_manifest.json` (`start_ms`) sin inventar timestamps, invoca a
`LLMProvider` usando el prompt externo `prompts/packaging_metadata.md` con
validación Pydantic estricta, persiste `06_metadata.json` y acumula el costo
estimado en SQLite.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, Field, ValidationError, ValidationInfo, create_model, model_validator

from src.db import create_job, get_job, init_db, update_job_stage
from src.i18n import is_spanish_language, normalize_language_code, t
from src.models import (
    AudioManifest,
    CastBible,
    ChannelConfig,
    Chapter,
    HistoricalCard,
    MetadataDocument,
    NonBlankStr,
    ScriptBlueprint,
    ScriptDocument,
    StoryBible,
    StrictModel,
    load_json_model,
    save_json_model,
)
from src.confession_coherence import align_narrator_gender, confession_aita_phrase
from src.packaging_grounding import (
    ScriptFacts,
    chapter_errors,
    chapter_sentence_case,
    description_grounding_errors,
    detect_broken_infinitive,
    detect_incomplete_phrase,
    detect_placeholder_leak,
    extract_script_facts,
    find_ungrounded_themes,
    gender_errors,
    grounding_errors,
    has_conjugated_verb,
    hashtag_is_grounded,
    hook_fact_errors,
    hook_repeats_title,
    is_first_person,
    premise_clause,
    quote_errors,
    scene_chapter_candidates,
    script_facts_prompt_vars,
    script_hook_candidates,
    script_title_candidates,
    spoiler_errors,
    subject_errors,
)
from src.providers.llm import LLMProvider, OpenAICompatibleLLM, log_effective_models
from src.tts_text_normalizer import split_sentences_safe, strip_script_dialogue_voice_tags
from src.utils import get_logger, load_effective_channel_config

SCRIPT_FILENAME = "02_script.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
STORY_BIBLE_FILENAME = "02a_story_bible.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
CAST_BIBLE_FILENAME = "02a_cast_bible.json"
AUDIO_MANIFEST_FILENAME = "03_audio_manifest.json"
METADATA_FILENAME = "06_metadata.json"
DEFAULT_THUMBNAIL_FILENAME = "thumbnail.png"
PROMPT_PACKAGING_METADATA = "04_package_metadata.md"
PROMPT_PACKAGING_METADATA_RETRY = "04_package_metadata_retry.md"
PROMPT_PACKAGING_METADATA_SLEEP = "04_package_metadata_sleep.md"
PROMPT_PACKAGING_METADATA_RETRY_SLEEP = "04_package_metadata_retry_sleep.md"
PROMPT_PACKAGING_METADATA_CONFESIONES = "04_package_metadata_confesiones_venganza.md"
PROMPT_PACKAGING_METADATA_RETRY_CONFESIONES = "04_package_metadata_retry_confesiones_venganza.md"
PROMPT_DESCRIPTION_FALLBACK_CONFESIONES = "04_package_description_fallback_confesiones_venganza.md"
PROMPT_COPY_CONFESIONES = "04_package_copy_confesiones_venganza.md"
PROMPT_REVIEW_CONFESIONES = "04_package_review_confesiones_venganza.md"
PROMPT_TITLE_FALLBACK_CONFESIONES = "04_package_title_fallback_confesiones_venganza.md"
PROMPT_PACKAGING_METADATA_RELATOS = "04_package_metadata_relatos_nocturnos.md"

_RELATOS_FORBIDDEN_FANTASY_WORDS_RE = re.compile(
    r"\b(?:m[aá]gic[ao]s?|magia|aventura(?:s)?|fiesta(?:s)?\s+(?:alegre|m[aá]gica)|hechiz[oa]s?|encantad[oa]s?|cuentos?\s+m[aá]gicos?|llave\s+m[aá]gica)\b",
    re.IGNORECASE,
)
_RELATOS_FORBIDDEN_EMOJIS: tuple[str, ...] = ("✨", "🔑", "🎉", "🪄", "🌟", "🎊")
_RELATOS_BROKEN_EYEBROW_RE = re.compile(
    r"(?:\b(?:de|del|en|el|la|los|las|al|por|para|con)\s*$|\bverano\s+de\s+\d{4}\s+pueblo\b)",
    re.IGNORECASE,
)


def detect_relatos_fantasy_leak(text: str) -> list[str]:
    """Detecta palabras de fantasía infantil o emojis festivos prohibidos en `relatos_nocturnos`."""
    if not text:
        return []
    hits: list[str] = []
    for m in _RELATOS_FORBIDDEN_FANTASY_WORDS_RE.finditer(text):
        tok = m.group(0).strip()
        if tok.casefold() not in {h.casefold() for h in hits}:
            hits.append(tok)
    for emoji in _RELATOS_FORBIDDEN_EMOJIS:
        if emoji in text:
            hits.append(emoji)
    return hits


def sanitize_relatos_eyebrow(
    raw_eyebrow: str,
    *,
    location_hint: str | None = None,
    year_hint: str | None = None,
) -> str:
    """Normaliza el eyebrow de `relatos_nocturnos` al formato limpio `LUGAR • AÑO` sin concatenaciones rotas."""
    cleaned = " ".join((raw_eyebrow or "").strip().split())
    for emoji in _RELATOS_FORBIDDEN_EMOJIS:
        cleaned = cleaned.replace(emoji, "")
    cleaned = _RELATOS_FORBIDDEN_FANTASY_WORDS_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" •·|-—–")

    if not cleaned or _RELATOS_BROKEN_EYEBROW_RE.search(cleaned):
        yr = (year_hint or "").strip()
        if not yr:
            m_y = re.search(r"\b(19\d{2}|20\d{2})\b", raw_eyebrow or "")
            yr = m_y.group(1) if m_y else ""
        loc = (location_hint or "").strip()
        if loc:
            loc = loc.split(",")[0].strip()
            loc = re.sub(r"^(?:pueblo\s+de|ciudad\s+de|aldea\s+de)\s+", "", loc, flags=re.IGNORECASE).strip()
        if loc and yr:
            return f"{loc.upper()} • {yr}"
        if loc:
            return loc.upper()
        if yr:
            return f"ARCHIVO NOCTURNO • {yr}"
        return "RELATO NOCTURNO"

    # Convertir separador `·` a `•` si ya viene bien estructurado y sin preposición colgante
    return cleaned.replace(" · ", " • ").upper()

CONFESIONES_ALLOWED_EYEBROWS: tuple[str, ...] = (
    "HISTORIA DE REDDIT",
    "KARMA INSTANTÁNEO",
    "ACTUALIZACIÓN FINAL",
)
CONFESIONES_MIN_HOOK_WORDS = 2
CONFESIONES_MAX_HOOK_WORDS = 4
CONFESIONES_MAX_TITLE_CHARS = 75  # más largo, YouTube lo corta en el móvil
CONFESIONES_MIN_TITLE_CHARS = 35
CONFESIONES_MIN_HASHTAGS = 3
CONFESIONES_MAX_HASHTAGS = 5
CONFESIONES_MAX_DESCRIPTION_LINE_CHARS = 200
CONFESIONES_DEFAULT_HASHTAGS: tuple[str, ...] = ("#HistoriasDeReddit", "#ConfesionesDeVenganza", "#Karma")
CONFESIONES_BANNED_ABSTRACT_HOOKS: frozenset[str] = frozenset(
    {
        "traicion y colapso",
        "traicion y karma",
        "historia de karma",
        "historia de venganza",
        "venganza y karma",
        "confesion de venganza",
        "el precio de la traicion",
        "justicia poetica",
    }
)
CONFESIONES_RELATIONAL_ROLE_WORDS: frozenset[str] = frozenset(
    {
        "esposa", "esposo", "prometida", "prometido", "pareja", "novio", "novia", "ex",
        "padres", "padre", "madre", "papa", "mama", "padrastro", "madrastra",
        "hermana", "hermano", "hermana dorada", "hermano dorado",
        "suegra", "suegro", "cunada", "cunado", "hijastra", "hijastro", "hijo", "hija",
        "sobrino", "sobrina", "tio", "tia", "abuelo", "abuela", "primo", "prima",
        "jefe", "jefa", "socio", "socia", "amigo", "amiga", "vecino", "vecina",
        "abogado", "abogada", "escribano", "escribana", "juez", "banco", "familia",
        "reddit", "karma", "venganza", "actualizacion",
    }
)
_CONFESIONES_YEAR_OR_HIST_EYEBROW_RE = re.compile(
    r"(?:\b1[0-9]{3}\b|\b20[0-2]\d\b|\bciudad\b|\bsiglo\b|\ba\.\s*c\.|\bd\.\s*c\.)",
    re.IGNORECASE,
)

DEFAULT_AUTO_CHAPTER_INTERVAL_SEC = 300
MIN_EYEBROW_WORDS = 2
IDEAL_MAX_EYEBROW_WORDS = 4
MAX_EYEBROW_WORDS = 5
SLEEP_MAX_EYEBROW_WORDS = 3
MIN_HOOK_WORDS = 2
MAX_HOOK_WORDS = 4
SLEEP_MIN_HOOK_WORDS = 2
SLEEP_MAX_HOOK_WORDS = 3
FALLBACK_HOOK_MIN_WORDS = 2
FALLBACK_HOOK_MAX_WORDS = 3
FALLBACK_HOOK_MAX_CHARS = 20
SLEEP_TITLE_MIN_CHARS = 48
SLEEP_TITLE_MAX_CHARS = 68
SLEEP_DESC_MIN_SENTENCES = 2
SLEEP_DESC_MAX_SENTENCES = 3
MAX_YOUTUBE_TITLE_CHARS = 100
EXPECTED_THUMBNAIL_HOOKS = 3
DEFAULT_MAX_TAGS = 15
MAX_METADATA_SCRIPT_CHARS = 6400
DEFAULT_METADATA_MAX_TOKENS = 2048
DEFAULT_METADATA_TIMEOUT_SEC = 180.0
MAX_VALIDATION_RETRIES = 1
# El gate contra `02_script.json` rechaza más candidatos: se regenera más veces antes de usar los textos de reserva.
CONFESIONES_MAX_VALIDATION_RETRIES = 1

BLACKLISTED_THUMBNAIL_HOOKS: tuple[str, ...] = (
    "the hidden room",
    "don't look",
    "dont look",
    "who is there",
    "secret door",
    "the dark truth",
)

_FALLBACK_HOOKS_EN: tuple[str, ...] = (
    "UNSOLVED MYSTERY",
    "NO EXPLANATION",
    "STILL UNSOLVED",
    "LOST IN TIME",
    "THE UNTOLD STORY",
    "WHAT REALLY HAPPENED",
)
_FALLBACK_HOOKS_ES: tuple[str, ...] = (
    "SIN EXPLICACIÓN",
    "CASO SIN RESOLVER",
    "QUÉ PASÓ REALMENTE",
    "LA HISTORIA REAL",
    "MISTERIO SIN FIN",
)
_SLEEP_FALLBACK_HOOKS_EN: tuple[str, ...] = (
    "BY LANTERN LIGHT",
    "THE QUIET ROAD",
    "MIDNIGHT CALM",
    "SOFT NIGHT RAIN",
    "WARM HEARTH GLOW",
    "STILL NIGHT AIR",
)
_SLEEP_FALLBACK_HOOKS_ES: tuple[str, ...] = (
    "LUZ DE FAROL",
    "CAMINO SERENO",
    "NOCHE EN CALMA",
    "BAJO LA LLUVIA",
    "SILENCIO NOCTURNO",
)

# Último recurso de `confesiones_venganza`, solo si el guion no ofrece ninguna frase utilizable (4–7 palabras, sin
# género del narrador ni hechos propios de un episodio)
_CONFESIONES_FALLBACK_HOOKS_ES: tuple[str, ...] = (
    "NO LO VIO VENIR",
    "ESTA VEZ NO PERDONÉ",
    "ME CANSÉ DE CALLAR",
    "SE LE ACABÓ",
    "YA NO HAY VUELTA",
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


# Palabras que abren una cláusula nueva: cortar justo antes deja una frase completa.
_CONFESIONES_CLAUSE_OPENERS = frozenset(
    {"y", "e", "pero", "mientras", "cuando", "porque", "aunque", "hasta", "después", "antes", "sin", "para"}
)
# Si la frase empieza con una de estas, su primera cláusula no se entiende sola.
_CONFESIONES_SUBORDINATE_STARTERS = frozenset(
    {"mientras", "cuando", "porque", "aunque", "después", "antes", "si", "como", "para", "hasta"}
)
_CLAUSE_END_RE = re.compile(r"[,.;:!?…]$")
_CONFESIONES_AITA_OPENING_RE = re.compile(r"\s*soy\s+(?:yo\s+)?(?:el|la)\s+mal[oa]\b", re.IGNORECASE)


def resolve_hook_word_limits(channel_mode: str | None) -> tuple[int, int]:
    """Única fuente del rango `(mín, máx)` de palabras de `thumbnail_hook` según el modo del canal."""
    if channel_mode == "confesiones_venganza":
        return CONFESIONES_MIN_HOOK_WORDS, CONFESIONES_MAX_HOOK_WORDS
    if channel_mode == "sleep_history":
        return SLEEP_MIN_HOOK_WORDS, SLEEP_MAX_HOOK_WORDS
    return MIN_HOOK_WORDS, MAX_HOOK_WORDS


def _sanitize_confesiones_hook(cleaned: str) -> str:
    """Limpia el hook y, si supera el máximo, lo acorta solo donde termina una frase completa.

    Sin un punto de corte natural lo devuelve entero, para que la validación lo rechace en vez de mutilarlo.
    """
    cleaned = re.sub(r"\s+[—–-]+\s+", ", ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?…]+)", r"\1", cleaned)
    words = [tok for tok in cleaned.split() if any(ch.isalnum() for ch in tok)]
    if not words:
        return ""
    min_words, max_words = CONFESIONES_MIN_HOOK_WORDS, CONFESIONES_MAX_HOOK_WORDS

    def _bare(tok: str) -> str:
        return tok.strip("¿¡\"'“”‘’" + _TRAILING_HOOK_PUNCT).casefold()

    if len(words) > max_words and _bare(words[0]) not in _CONFESIONES_SUBORDINATE_STARTERS:
        cuts = [n for n in range(max_words, max(3, min_words) - 1, -1) if _bare(words[n - 1]) not in _TRAILING_CONNECTORS]
        cut = next((n for n in cuts if _CLAUSE_END_RE.search(words[n - 1])), None) or next(
            (n for n in cuts if _bare(words[n]) in _CONFESIONES_CLAUSE_OPENERS), None
        )
        if cut is not None:
            words = words[:cut]
    result = " ".join(words).rstrip(".,;:…—–-").strip()
    if ("¿" in result) != ("?" in result) or ("¡" in result) != ("!" in result):
        result = re.sub(r"[¿?¡!]", "", result)
    return result


def sanitize_thumbnail_hook(value: str, *, channel_mode: str | None = None) -> str:
    """Limpia puntuación final y recorta `thumbnail_hook` al máximo de palabras del canal (4 por defecto)."""
    cleaned = value.strip().strip(_ENCLOSING_QUOTES).strip()
    if not cleaned:
        return ""

    # Los modelos locales a veces devuelven slugs en snake_case (ej. "franklin_expedition").
    cleaned = re.sub(r"_+", " ", cleaned).strip()
    if channel_mode == "confesiones_venganza":
        return _sanitize_confesiones_hook(cleaned)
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


def _validate_thumbnail_hook(value: str, *, channel_mode: str | None = None) -> str:
    normalized_raw = re.sub(r"_+", " ", value.strip().strip(_ENCLOSING_QUOTES))
    raw_words = [
        tok
        for tok in normalized_raw.split()
        if any(ch.isalnum() for ch in tok)
    ]
    cleaned = sanitize_thumbnail_hook(value, channel_mode=channel_mode)
    if not cleaned:
        raise ValueError("`thumbnail_hook` no puede estar vacío.")
    min_words, max_words = _sanitized_hook_limits(channel_mode)
    word_count = len(cleaned.split(" "))
    if not min_words <= word_count <= max_words:
        raise ValueError(
            f"`thumbnail_hook` debe tener entre {min_words} y {max_words} palabras "
            f"(recibido: {word_count})."
        )
    if len(raw_words) > max_words:
        get_logger(__name__).warning(
            "`thumbnail_hook` excedió %d palabras (%d); recortado a: %r",
            max_words,
            len(raw_words),
            cleaned,
        )
    return cleaned


def _sanitized_hook_limits(channel_mode: str | None) -> tuple[int, int]:
    """Rango tras sanitizar: propio en `confesiones_venganza`, el genérico 2–4 en los demás canales."""
    return resolve_hook_word_limits(channel_mode if channel_mode == "confesiones_venganza" else None)


ThumbnailHookStr = Annotated[str, AfterValidator(_validate_thumbnail_hook)]


def _is_valid_hook_length(cleaned: str, *, channel_mode: str | None = None) -> bool:
    if not cleaned:
        return False
    words = [tok for tok in cleaned.split(" ") if tok]
    min_words, max_words = _sanitized_hook_limits(channel_mode)
    return min_words <= len(words) <= max_words


def _confesiones_hook_candidates_from_title(title: str) -> list[str]:
    """Cláusulas completas del título dentro del rango del canal, empezando por el giro final (el golpe de karma)."""
    candidates: list[str] = []
    for clause in reversed([c for c in re.split(r"[,.;:…¿?¡!]+", title) if c.strip()]):
        cleaned = sanitize_thumbnail_hook(clause, channel_mode="confesiones_venganza").upper()
        first_word = cleaned.split(" ")[0].casefold() if cleaned else ""
        if (
            _is_valid_hook_length(cleaned, channel_mode="confesiones_venganza")
            and first_word not in _CONFESIONES_SUBORDINATE_STARTERS
            and not _CONFESIONES_AITA_OPENING_RE.match(cleaned)
        ):
            candidates.append(cleaned)
    return candidates


_EYEBROW_DANGLING_TOKENS = _TRAILING_CONNECTORS | frozenset(
    {
        "do",
        "da",
        "dos",
        "das",
        "du",
        "des",
        "di",
        "della",
        "delle",
        "von",
        "van",
        "san",
        "santa",
        "sao",
        "são",
        "st",
        "saint",
        "new",
        "mount",
        "mt",
        "fort",
        "port",
        "cape",
        "isle",
        "lake",
        "rio",
    }
)
_YEAR_OR_ERA_TOKEN_RE = re.compile(r"^(?:\d{3,4}|bc|bce|ad|ce|c)$", re.IGNORECASE)
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(\d{4})\b")


def _extract_eyebrow_excluded_tokens(
    *,
    eyebrow: str | None = None,
    historical_card: HistoricalCard | None = None,
) -> set[str]:
    """Extrae tokens de años/lugares ya presentes en el eyebrow para no arrastrarlos al fallback del hook."""
    parts: list[str] = []
    if eyebrow:
        parts.append(eyebrow)
    if historical_card is not None:
        parts.extend(
            [
                historical_card.thumbnail_date_label,
                historical_card.exact_period,
                historical_card.specific_location,
            ]
        )
    excluded: set[str] = set()
    for part in parts:
        for tok in _WORD_TOKEN_RE.findall(part):
            low = tok.casefold()
            if low in _TRAILING_CONNECTORS:
                continue
            if len(low) >= 2:
                excluded.add(low)
    return excluded


def _is_valid_fallback_hook(
    cleaned: str,
    *,
    excluded_tokens: set[str] | None = None,
    channel_mode: str | None = None,
    primary_title: str = "",
) -> bool:
    """Valida que un hook de fallback tenga 2–3 palabras, <= 20 caracteres, sin años/eyebrow ni clichés."""
    if not cleaned or len(cleaned) > FALLBACK_HOOK_MAX_CHARS:
        return False
    words = [tok for tok in cleaned.split(" ") if tok]
    if not (FALLBACK_HOOK_MIN_WORDS <= len(words) <= FALLBACK_HOOK_MAX_WORDS):
        return False
    if channel_mode == "sleep_history":
        if _has_hyphenated_compound(cleaned):
            return False
        if _SLEEP_FORBIDDEN_CLICKBAIT_RE.search(cleaned):
            return False
        if primary_title and _hook_repeats_title_opening(cleaned, primary_title):
            return False
    norm_hook = _normalize_match_text(cleaned)
    norm_no_apos = norm_hook.replace("'", "")
    for banned in BLACKLISTED_THUMBNAIL_HOOKS:
        norm_banned = _normalize_match_text(banned)
        if norm_banned in norm_hook or norm_banned.replace("'", "") in norm_no_apos:
            return False
    excluded = excluded_tokens or set()
    for tok in _WORD_TOKEN_RE.findall(cleaned):
        low = tok.casefold()
        if _YEAR_OR_ERA_TOKEN_RE.match(low) or any(ch.isdigit() for ch in low):
            return False
        if low in excluded:
            return False
    return True


def _hook_candidates_from_text(
    text: str,
    *,
    excluded_tokens: set[str] | None = None,
    channel_mode: str | None = None,
    primary_title: str = "",
) -> list[str]:
    """Extrae candidatos cortos de alto impacto (2–3 palabras, <= 20 chars) sin años ni ciudades del eyebrow."""
    excluded = excluded_tokens or set()
    raw_segments = [seg.strip() for seg in re.split(r"[:—–\-|?!·•,]+", text) if seg.strip()]
    candidates: list[str] = []
    seen: set[str] = set()

    for seg in raw_segments:
        raw_words = _WORD_TOKEN_RE.findall(re.sub(r"_+", " ", seg))
        # Descartar segmentos que contengan años o ciudades/palabras ya presentes en el eyebrow
        filtered: list[str] = []
        for tok in raw_words:
            low = tok.casefold()
            if _YEAR_OR_ERA_TOKEN_RE.match(low) or any(ch.isdigit() for ch in low):
                continue
            if low in excluded:
                continue
            filtered.append(tok)

        while filtered and filtered[0].casefold() in _TRAILING_CONNECTORS:
            filtered.pop(0)
        while filtered and filtered[-1].casefold() in _TRAILING_CONNECTORS:
            filtered.pop()

        if len(filtered) < FALLBACK_HOOK_MIN_WORDS:
            continue

        for max_w in range(min(FALLBACK_HOOK_MAX_WORDS, len(filtered)), FALLBACK_HOOK_MIN_WORDS - 1, -1):
            slice_words = list(filtered[:max_w])
            while len(slice_words) > FALLBACK_HOOK_MIN_WORDS and slice_words[-1].casefold() in _TRAILING_CONNECTORS:
                slice_words.pop()
            if slice_words and slice_words[-1].casefold() in _TRAILING_CONNECTORS:
                continue
            candidate = " ".join(slice_words).upper()
            if _is_valid_fallback_hook(
                candidate,
                excluded_tokens=excluded,
                channel_mode=channel_mode,
                primary_title=primary_title,
            ):
                key = candidate.casefold()
                if key not in seen:
                    seen.add(key)
                    candidates.append(candidate)
                break

    return candidates


def normalize_thumbnail_hooks(
    raw_hooks: list[str] | tuple[str, ...],
    *,
    primary_hook: str | None = None,
    title_options: list[str] | None = None,
    story_title: str = "",
    language: str = "en",
    count: int = EXPECTED_THUMBNAIL_HOOKS,
    eyebrow: str | None = None,
    historical_card: HistoricalCard | None = None,
    channel_mode: str | None = None,
    script_facts: ScriptFacts | None = None,
) -> list[str]:
    """Sanitiza hooks con `sanitize_thumbnail_hook()` y garantiza exactamente `count` hooks.

    En `confesiones_venganza` los faltantes salen del guion (`script_facts` o `story_title`), nunca de `title_options`:
    esos títulos los escribió el LLM. Si el guion no alcanza, completa con reacciones neutras que no afirman hechos.
    """
    logger = get_logger(__name__)
    result: list[str] = []
    seen: set[str] = set()
    is_confesiones = channel_mode == "confesiones_venganza"
    primary_title = (title_options[0] if title_options else "") or story_title
    excluded_tokens = _extract_eyebrow_excluded_tokens(
        eyebrow=eyebrow,
        historical_card=historical_card,
    )

    def _add(raw_value: str | None, *, fallback_mode: bool = False) -> bool:
        if not raw_value:
            return False
        cleaned = sanitize_thumbnail_hook(raw_value, channel_mode=channel_mode)
        if fallback_mode and is_confesiones:
            if not _is_valid_hook_length(cleaned, channel_mode=channel_mode) or _hook_repeats_title_opening(
                cleaned, primary_title
            ):
                return False
        elif fallback_mode:
            if not _is_valid_fallback_hook(
                cleaned,
                excluded_tokens=excluded_tokens,
                channel_mode=channel_mode,
                primary_title=primary_title,
            ):
                return False
        elif not _is_valid_hook_length(cleaned, channel_mode=channel_mode):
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
        if is_confesiones and script_facts is not None:
            script_hooks = script_hook_candidates(
                script_facts, min_words=CONFESIONES_MIN_HOOK_WORDS, max_words=CONFESIONES_MAX_HOOK_WORDS
            )
            for derived in script_hooks:
                if any(hook_repeats_title(derived, title) for title in (primary_title, script_facts.premise)):
                    continue
                if _add(derived, fallback_mode=True):
                    return result
            for neutral in _CONFESIONES_FALLBACK_HOOKS_ES:  # no afirman ningún hecho: mejor que tres hooks iguales
                if _add(neutral, fallback_mode=True):
                    return result

        for title in (story_title,) if is_confesiones else (*(title_options or ()), story_title):
            title_candidates = (
                _confesiones_hook_candidates_from_title(title)
                if is_confesiones
                else _hook_candidates_from_text(
                    title,
                    excluded_tokens=excluded_tokens,
                    channel_mode=channel_mode,
                    primary_title=primary_title,
                )
            )
            for derived in title_candidates:
                if _add(derived, fallback_mode=True):
                    return result

        if is_confesiones:
            defaults = _CONFESIONES_FALLBACK_HOOKS_ES
        elif channel_mode == "sleep_history":
            defaults = _SLEEP_FALLBACK_HOOKS_EN if language.strip().lower().startswith("en") else _SLEEP_FALLBACK_HOOKS_ES
        else:
            defaults = _FALLBACK_HOOKS_EN if language.strip().lower().startswith("en") else _FALLBACK_HOOKS_ES
        for fallback in defaults:
            if _add(fallback, fallback_mode=True):
                return result

    return result[:count]


class PackageMetadataLLMOutput(StrictModel):
    """Schema Pydantic esperado de `prompts/04_package_metadata.md`."""

    title: NonBlankStr
    title_variants: list[NonBlankStr] = Field(min_length=2, max_length=4)
    thumbnail_eyebrow: NonBlankStr
    thumbnail_hook: NonBlankStr
    thumbnail_highlight_span: NonBlankStr | None = None
    thumbnail_hooks: list[NonBlankStr] = Field(default_factory=list)
    thumbnail_anchor_entities: list[NonBlankStr] = Field(min_length=1)
    thumbnail_bg_prompt: NonBlankStr
    description: NonBlankStr
    tags: list[NonBlankStr] = Field(min_length=1)
    chapter_titles: list[NonBlankStr] = Field(default_factory=list)


def _confesiones_output_schema(scene_count: int) -> type[PackageMetadataLLMOutput]:
    """Mismo contrato, con obligatorios los campos que un modelo local omite si son opcionales."""
    return create_model(
        "ConfesionesPackageLLMOutput",
        __base__=PackageMetadataLLMOutput,
        title_variants=(list[NonBlankStr], Field(min_length=4, max_length=4)),
        thumbnail_highlight_span=(NonBlankStr, ...),
        thumbnail_hooks=(list[NonBlankStr], Field(min_length=3, max_length=3)),
        chapter_titles=(list[NonBlankStr], Field(min_length=scene_count, max_length=scene_count)),
    )


class ConfesionesCopyLLMOutput(StrictModel):
    """Textos públicos que escribe el modelo de prosa con `prompts/04_package_copy_confesiones_venganza.md`."""

    title_harms: list[NonBlankStr] = Field(min_length=6, max_length=6)
    title_endings: list[NonBlankStr] = Field(min_length=6, max_length=6)
    dilemmas: list[NonBlankStr] = Field(min_length=3, max_length=3)
    hooks_consequence: list[NonBlankStr] = Field(min_length=3, max_length=3)
    hooks_stakes: list[NonBlankStr] = Field(min_length=3, max_length=3)
    hooks_reaction: list[NonBlankStr] = Field(min_length=3, max_length=3)
    description_line_1: NonBlankStr
    description_line_2: NonBlankStr
    chapter_titles: list[NonBlankStr] = Field(min_length=1)


class ConfesionesReviewLLMOutput(StrictModel):
    """Números de los títulos y hooks gramaticalmente correctos, del mejor al peor, y veredicto sobre la descripción."""

    best_titles: list[int]
    best_hooks: list[int]
    description_ok: bool = True


_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9À-ÿ]+(?:['’][A-Za-z0-9À-ÿ]+)?")
_TYPOGRAPHIC_SEPARATOR_RE = re.compile(r"[·•|/\-–—]+")
_EYEBROW_REDUNDANT_TEMPORAL_FILLERS = frozenset(
    {
        "late", "early", "mid", "century", "the",
        "tardía", "tardia", "tardío", "tardio", "temprana", "temprano",
        "media", "medio", "siglo", "finales", "principios", "mediados",
    }
)

_ES_METADATA_RESIDUAL_ENGLISH_WORDS = frozenset(
    {
        "the", "and", "of", "with", "from", "into", "about", "what", "why", "how",
        "who", "where", "when", "they", "their", "this", "that", "never", "nobody",
        "nothing", "everything", "collapsed", "vanished", "disappeared", "lost",
        "mystery", "mysteries", "secret", "secrets", "history", "story", "stories",
        "sleep", "bedtime", "bronze", "age", "ancient", "empire", "island", "greece",
        "cyprus", "egypt", "aftermath", "legacy", "unsolved", "unexplained",
        "evidence", "scene", "chapter", "timeline", "dossier", "archive", "record",
        "report", "files", "truth", "behind", "really", "happened", "without", "trace",
    }
)


def detect_residual_english_in_spanish_metadata(
    text: str,
    *,
    allowed_proper_nouns: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Detecta palabras o marcadores residuales en inglés dentro de títulos, eyebrow o hook cuando `language == 'es'`."""
    from src.script_guards import detect_english_token_leakage_in_spanish

    if not text or not text.strip():
        return []
    allowed_tokens: set[str] = set()
    for noun in allowed_proper_nouns:
        if noun and noun.strip():
            for part in _WORD_TOKEN_RE.findall(noun.casefold()):
                allowed_tokens.add(part)

    hits: list[str] = []
    seen: set[str] = set()

    def _push(tok: str) -> None:
        key = tok.casefold()
        if not tok or key in allowed_tokens or key in seen:
            return
        seen.add(key)
        hits.append(tok)

    for leak in detect_english_token_leakage_in_spanish(text, allowed_proper_nouns=allowed_proper_nouns):
        _push(leak)

    for tok in _WORD_TOKEN_RE.findall(text):
        if tok.casefold() in _ES_METADATA_RESIDUAL_ENGLISH_WORDS:
            _push(tok)

    return hits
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
_TITLE_META_MIDDOT_RE = re.compile(r"[·•]")
_TRAILING_DASH_YEAR_RANGE_RE = re.compile(
    r"\s*[—–-]\s*(?:[^—–-]{0,36},\s*)?(?:c\.\s*)?\d{3,4}\s*(?:BC|BCE|AD|CE)?\s*[-–—]\s*\d{2,4}(?:\s*(?:BC|BCE|AD|CE))?\s*$",
    re.IGNORECASE,
)
_SLEEP_HISTORY_SUFFIX = "| Sleep History"
_SLEEP_BEDTIME_HISTORY_SUFFIX = "| Bedtime History"
_SLEEP_HISTORY_SUFFIX_RE = re.compile(r"\s*\|\s*sleep\s+history\s*$", re.IGNORECASE)
_SLEEP_BEDTIME_HISTORY_SUFFIX_RE = re.compile(r"\s*\|\s*bedtime\s+history\s*$", re.IGNORECASE)
_SLEEP_ALT_SUFFIX_RE = re.compile(r"\s*(?:\||[-–—])\s*(?:history\s+for\s+sleep|sleep\s+story)\s*$", re.IGNORECASE)

_SLEEP_DANGLING_ADJECTIVE_FIXES: dict[str, tuple[str, str]] = {
    "appalachian": ("Appalachians", "Appalachians / Appalachia"),
    "alpine": ("Alps", "Alps"),
    "himalayan": ("Himalayas", "Himalayas"),
    "carpathian": ("Carpathians", "Carpathians"),
    "pyrenean": ("Pyrenees", "Pyrenees"),
    "andean": ("Andes", "Andes"),
    "highland": ("Highlands", "Highlands"),
    "rocky": ("Rockies", "Rockies"),
    "victorian": ("Victorian England", "Victorian England / Victorian London"),
    "edwardian": ("Edwardian England", "Edwardian England"),
    "medieval": ("Medieval Europe", "Medieval Europe"),
    "colonial": ("Colonial America", "Colonial America"),
    "georgian": ("Georgian London", "Georgian London"),
    "tudor": ("Tudor England", "Tudor England"),
    "elizabethan": ("Elizabethan England", "Elizabethan England"),
}
_SLEEP_DANGLING_ADJ_RE = re.compile(
    r"\b(?P<prep>in|through|across|to|into|of)\s+(?P<art>the\s+)?(?P<decade>\d{4}s\s+)?"
    r"(?P<adj>" + "|".join(_SLEEP_DANGLING_ADJECTIVE_FIXES) + r")\s*(?=$|[:,;?.—–-])",
    re.IGNORECASE,
)
_SLEEP_FORBIDDEN_CLICKBAIT_RE = re.compile(
    r"\b(?:mystery|mysteries|mysterious|secret|secrets|shocking|dark\s+truth|"
    r"terrifying|creepy|haunted|haunting|unsolved|horrifying|nightmare|"
    r"eerie|sinister|deadly|disturbing|chilling|gone\s+wrong|you\s+won['’]t\s+believe)\b",
    re.IGNORECASE,
)
_SLEEP_PRE_AUTO_DRIVE_RE = re.compile(
    r"\b(?:drive|driving|road\s+trip|highway|freeway|motorway|automobile|car\s+ride)\b",
    re.IGNORECASE,
)
_PRE_AUTO_ERA_KEYWORDS_RE = re.compile(
    r"\b(?:ancient|medieval|renaissance|victorian|colonial|frontier|antebellum|"
    r"georgian|tudor|elizabethan|roman|greek|bronze\s+age|middle\s+ages|"
    r"carriage|stagecoach|horse-drawn|wagon|"
    r"(?:1st|2nd|3rd|[4-9]th|1[0-9]th)\s+century)\b",
    re.IGNORECASE,
)
_HYPHENATED_COMPOUND_RE = re.compile(r"[A-Za-z0-9À-ÿ][-–—][A-Za-z0-9À-ÿ]")
_VEHICLE_LOCOMOTION_RE = re.compile(
    r"\b(?:carriage|stagecoach|coach|wagon|cart|sleigh|train|locomotive|"
    r"boat|ship|ferry|canoe|barge|vessel|horseback|saddle|wheels|hooves)\b",
    re.IGNORECASE,
)
_FOOT_LOCOMOTION_RE = re.compile(
    r"\b(?:underfoot|beneath\s+(?:your|the)\s+feet|under\s+(?:your|the)\s+feet|"
    r"on\s+foot|footsteps|footfalls|boots\s+(?:crunch|sink|splash|press))\b",
    re.IGNORECASE,
)
_DRIVE_CARRIAGE_RE = re.compile(
    r"\b(?:drive|driving)\s+(?:a|the|your|this)?\s*(?:carriage|stagecoach|coach|wagon)\b",
    re.IGNORECASE,
)
_STANDALONE_HASHTAG_LINE_RE = re.compile(r"^(?:#\S+\s*)+$")


def _is_pre_automobile_era(
    *texts: str,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
) -> bool:
    """Determina si el episodio corresponde a una época pre-automóvil (antes de 1900)."""
    era_parts: list[str] = []
    if historical_card is not None:
        era_parts.extend([historical_card.exact_period, historical_card.thumbnail_date_label])
    if blueprint is not None:
        era_parts.extend([blueprint.era_and_setting, blueprint.working_topic])
        if blueprint.sleep_scene_bible is not None:
            era_parts.append(blueprint.sleep_scene_bible.historical_setting)
    era_parts.extend(t for t in texts if t)
    joined = " ".join(p for p in era_parts if p)
    if not joined.strip():
        return False

    if re.search(r"\b\d{1,4}\s*(?:BC|BCE)\b", joined, re.IGNORECASE):
        return True
    years = [int(y) for y in re.findall(r"\b(\d{4})s?\b", joined) if 1000 <= int(y) <= 2099]
    if years:
        if any(y < 1900 for y in years) and not any(y >= 1900 for y in years):
            return True
    if _PRE_AUTO_ERA_KEYWORDS_RE.search(joined):
        return True
    return False


def _detect_sleep_unidiomatic_english_title(title: str) -> tuple[str, str] | None:
    """Detecta adjetivos regionales/topográficos sueltos en inglés (ej. `in the 1850s Appalachian`)."""
    body = _strip_sleep_history_suffix(title)
    match = _SLEEP_DANGLING_ADJ_RE.search(body)
    if not match:
        return None
    adj_key = match.group("adj").casefold()
    _, suggestion = _SLEEP_DANGLING_ADJECTIVE_FIXES[adj_key]
    return match.group(0).strip(), suggestion


def _fix_sleep_unidiomatic_english_title(title: str) -> str:
    """Corrige adjetivos topográficos/regionales sueltos en títulos EN de `sleep_history`."""
    suffix = ""
    if _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(title):
        suffix = f" {_SLEEP_BEDTIME_HISTORY_SUFFIX}"
    elif _SLEEP_HISTORY_SUFFIX_RE.search(title):
        suffix = f" {_SLEEP_HISTORY_SUFFIX}"
    body = _strip_sleep_history_suffix(title)

    def _repl(match: re.Match[str]) -> str:
        adj_key = match.group("adj").casefold()
        replacement_noun, _ = _SLEEP_DANGLING_ADJECTIVE_FIXES[adj_key]
        prep = match.group("prep")
        art = match.group("art") or ""
        decade = match.group("decade") or ""
        return f"{prep} {art}{decade}{replacement_noun}"

    fixed_body = _SLEEP_DANGLING_ADJ_RE.sub(_repl, body)
    return f"{fixed_body.strip()}{suffix}".strip()


def _has_hyphenated_compound(text: str) -> bool:
    """Detecta palabras compuestas con guion (ej. `Rain-Slicked`, `Candle-Lit`)."""
    return bool(_HYPHENATED_COMPOUND_RE.search(text or ""))


def _hook_repeats_title_opening(hook: str, title: str) -> bool:
    """Detecta si `thumbnail_hook` repite literalmente las primeras 2–3 palabras del título #1."""
    if not hook or not title:
        return False
    clean_title = _strip_sleep_history_suffix(title)
    hook_words = normalize_entity_text(hook).split()
    title_words = normalize_entity_text(clean_title).split()
    if len(hook_words) < 2 or len(title_words) < 2:
        return False

    opening_prefixes: list[list[str]] = [title_words[:2]]
    if len(title_words) >= 3:
        opening_prefixes.append(title_words[:3])
    if title_words[0] in {"a", "an", "the"} and len(title_words) >= 3:
        opening_prefixes.append(title_words[1:3])
        if len(title_words) >= 4:
            opening_prefixes.append(title_words[1:4])

    for prefix in opening_prefixes:
        if len(prefix) < 2:
            continue
        if hook_words == prefix or hook_words[: len(prefix)] == prefix:
            return True
    return False


def _extract_description_intro_sentences(description: str) -> list[str]:
    """Extrae las oraciones introductorias de `description` (antes de capítulos y hashtags finales)."""
    body = _strip_trailing_chapters(description)
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    while lines and _STANDALONE_HASHTAG_LINE_RE.match(lines[-1]):
        lines.pop()
    prose = " ".join(lines).strip()
    if not prose:
        return []
    # Eliminar hashtags sueltos al final de la última línea si los hubiera
    prose = re.sub(r"(?:\s+#\S+)+\s*$", "", prose).strip()
    if not prose:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prose) if s.strip()]
    return sentences


def validate_sleep_description(
    description: str,
    channel_cfg: ChannelConfig,
    *,
    is_pre_automobile: bool = False,
) -> list[str]:
    """Valida la descripción en `sleep_history`: 2–3 oraciones calmas y sin locomoción contradictoria."""
    if channel_cfg.channel_mode != "sleep_history":
        return []
    errors: list[str] = []
    sentences = _extract_description_intro_sentences(description)
    if len(sentences) < SLEEP_DESC_MIN_SENTENCES or len(sentences) > SLEEP_DESC_MAX_SENTENCES:
        errors.append(
            f"`description` en `sleep_history` debe tener entre {SLEEP_DESC_MIN_SENTENCES} y "
            f"{SLEEP_DESC_MAX_SENTENCES} oraciones sensoriales calmas antes de los capítulos "
            f"(recibido: {len(sentences)})."
        )

    for sentence in sentences:
        has_vehicle = bool(_VEHICLE_LOCOMOTION_RE.search(sentence))
        has_foot = bool(_FOOT_LOCOMOTION_RE.search(sentence))
        if has_vehicle and has_foot:
            errors.append(
                f"`description` mezcla locomoción contradictoria en la misma oración ({sentence!r}): "
                "no combines vehículo/carruaje con sensaciones a pie (`underfoot`, `footsteps`, `on foot`)."
            )
        elif is_pre_automobile and _DRIVE_CARRIAGE_RE.search(sentence):
            errors.append(
                f"`description` usa `{_DRIVE_CARRIAGE_RE.search(sentence).group(0)}` en época pre-automóvil "  # type: ignore[union-attr]
                f"({sentence!r}); preferí `ride in a carriage` o `travel by carriage`."
            )

        clickbait_match = _SLEEP_FORBIDDEN_CLICKBAIT_RE.search(sentence)
        if clickbait_match:
            errors.append(
                f"`description` en `sleep_history` contiene la palabra de suspenso/clickbait "
                f"{clickbait_match.group(0)!r}; mantené un tono sereno y sensorial."
            )

    return errors


def _sanitize_sleep_description(
    description: str,
    *,
    language: str = "en",
    is_pre_automobile: bool = False,
) -> str:
    """Repara determinísticamente contradicciones de locomoción y conteo de oraciones tras reintento."""
    body = _strip_trailing_chapters(description)
    raw_lines = [line.strip() for line in body.splitlines() if line.strip()]
    hashtag_lines: list[str] = []
    while raw_lines and _STANDALONE_HASHTAG_LINE_RE.match(raw_lines[-1]):
        hashtag_lines.insert(0, raw_lines.pop())

    sentences = _extract_description_intro_sentences("\n".join(raw_lines))
    cleaned_sentences: list[str] = []
    for sentence in sentences:
        fixed = sentence
        if is_pre_automobile:
            fixed = _DRIVE_CARRIAGE_RE.sub("ride in a carriage", fixed)
        if _VEHICLE_LOCOMOTION_RE.search(fixed) and _FOOT_LOCOMOTION_RE.search(fixed):
            fixed = re.sub(
                r"\b(?:underfoot|beneath\s+(?:your|the)\s+feet|under\s+(?:your|the)\s+feet)\b",
                "beneath the wheels",
                fixed,
                flags=re.IGNORECASE,
            )
            fixed = re.sub(r"\b(?:on\s+foot|footsteps|footfalls)\b", "along the road", fixed, flags=re.IGNORECASE)
        if _SLEEP_FORBIDDEN_CLICKBAIT_RE.search(fixed):
            fixed = _SLEEP_FORBIDDEN_CLICKBAIT_RE.sub("quiet story", fixed)
        cleaned_sentences.append(fixed)

    if len(cleaned_sentences) > SLEEP_DESC_MAX_SENTENCES:
        cleaned_sentences = cleaned_sentences[:SLEEP_DESC_MAX_SENTENCES]
    elif len(cleaned_sentences) == 1:
        if is_spanish_language(language):
            cleaned_sentences.append("Acomodate y dejate llevar por los sonidos serenos de la noche.")
        else:
            cleaned_sentences.append("Settle in and drift slowly through the quiet details of the night.")

    rebuilt = " ".join(cleaned_sentences).strip()
    if hashtag_lines:
        rebuilt = f"{rebuilt}\n\n" + "\n".join(hashtag_lines)
    return rebuilt or description.strip()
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


def _truncate_eyebrow_words(text: str, max_words: int = MAX_EYEBROW_WORDS) -> str:
    """Recorta palabras del eyebrow sin cortar palabras ni dejar preposiciones/prefijos de ciudad colgando."""
    words = _extract_word_tokens(text)
    if not words:
        return ""
    kept = list(words[:max_words])
    while len(kept) > MIN_EYEBROW_WORDS and kept[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
        kept.pop()
    if len(kept) == MIN_EYEBROW_WORDS and kept[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
        kept.pop()
    return " ".join(kept)


def _truncate_eyebrow_safely(eyebrow: str, max_words: int = MAX_EYEBROW_WORDS) -> str:
    """Recorta `thumbnail_eyebrow` preservando segmentos/ciudades completas (nunca `'1966 · RIO DE'`)."""
    cleaned = " ".join(eyebrow.strip().split())
    if not cleaned:
        return ""
    if len(_extract_word_tokens(cleaned)) <= max_words:
        return cleaned

    if "·" in cleaned or "•" in cleaned:
        segments = [seg.strip() for seg in re.split(r"\s*[·•]\s*", cleaned) if seg.strip()]
        kept_segments: list[str] = []
        used_words = 0
        for seg in segments:
            seg_words = _extract_word_tokens(seg)
            if not seg_words:
                continue
            if used_words + len(seg_words) <= max_words:
                kept_segments.append(seg)
                used_words += len(seg_words)
            elif not kept_segments:
                trimmed = _truncate_eyebrow_words(seg, max_words)
                if trimmed:
                    kept_segments.append(trimmed)
                    used_words += len(_extract_word_tokens(trimmed))
                break
            else:
                # Si el segmento es una ubicación con coma, probar alguna parte completa que quepa
                if "," in seg:
                    for sub in (p.strip() for p in seg.split(",") if p.strip()):
                        sub_words = _extract_word_tokens(sub)
                        if sub_words and used_words + len(sub_words) <= max_words:
                            kept_segments.append(sub)
                            used_words += len(sub_words)
                            break
                break
        if kept_segments:
            return " · ".join(kept_segments)

    return _truncate_eyebrow_words(cleaned, max_words).upper()


def _strip_eyebrow_redundant_fillers(segment: str) -> str:
    """Elimina relleno temporal redundante (`Late`, `Early`, `Mid`, `Century`, `The`) de un segmento."""
    tokens = _extract_word_tokens(segment)
    kept = [tok for tok in tokens if tok.casefold() not in _EYEBROW_REDUNDANT_TEMPORAL_FILLERS]
    while len(kept) > 1 and kept[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
        kept.pop()
    return " ".join(kept)


def _eyebrow_segment_specificity_score(segment: str) -> tuple[int, int, int]:
    """Puntúa la especificidad de una mitad de eyebrow (prioriza año/era + ubicación concreta)."""
    tokens = _extract_word_tokens(segment)
    has_year_or_ordinal = int(any(any(ch.isdigit() for ch in tok) for tok in tokens))
    has_era_marker = int(
        any(tok.casefold() in {"bc", "bce", "ad", "ce"} for tok in tokens)
        or bool(re.search(r"\b[ad]\.\s*c\.?", segment, re.IGNORECASE))
    )
    ideal_len_bonus = int(MIN_EYEBROW_WORDS <= len(tokens) <= IDEAL_MAX_EYEBROW_WORDS)
    return (has_year_or_ordinal, has_era_marker, ideal_len_bonus)


def _extract_short_period_from_timeframe(timeframe: str, *, language: str = "en") -> str:
    """Extrae un año o período ultracorto (1–3 palabras) desde `StoryBible.canonical_timeframe`."""
    cleaned = " ".join(timeframe.strip().split())
    if not cleaned:
        return ""
    is_es = is_spanish_language(language)

    # Español: "1250–1150 a. C." / "1250 a. C." / "79 d. C."
    m_es_range = re.search(
        r"\b(\d{1,4})\s*[-–—]\s*\d{1,4}\s*([ad]\.\s*c\.)",
        cleaned,
        re.IGNORECASE,
    )
    if m_es_range:
        era = "A. C." if m_es_range.group(2).lower().startswith("a") else "D. C."
        return f"{m_es_range.group(1)} {era}" if is_es else f"{m_es_range.group(1)} {'BC' if era == 'A. C.' else 'AD'}"
    m_es_single = re.search(r"\b(\d{1,4})\s*([ad]\.\s*c\.)", cleaned, re.IGNORECASE)
    if m_es_single:
        era = "A. C." if m_es_single.group(2).lower().startswith("a") else "D. C."
        return f"{m_es_single.group(1)} {era}" if is_es else f"{m_es_single.group(1)} {'BC' if era == 'A. C.' else 'AD'}"

    # Ej.: "1250-1150 BC" / "1250–1150 BC" -> "1250 BC" (o "1250 A. C." en español)
    m_bc_range = re.search(
        r"\b(\d{1,4})\s*[-–—]\s*\d{1,4}\s*(BC|BCE|AD|CE)\b",
        cleaned,
        re.IGNORECASE,
    )
    if m_bc_range:
        era_raw = m_bc_range.group(2).upper()
        if is_es:
            era_es = "A. C." if era_raw in {"BC", "BCE"} else "D. C."
            return f"{m_bc_range.group(1)} {era_es}"
        return f"{m_bc_range.group(1)} {era_raw}"
    # Ej.: "1250 BC" / "48 BCE"
    m_single_era = re.search(r"\b(\d{1,4})\s*(BC|BCE|AD|CE)\b", cleaned, re.IGNORECASE)
    if m_single_era:
        era_raw = m_single_era.group(2).upper()
        if is_es:
            era_es = "A. C." if era_raw in {"BC", "BCE"} else "D. C."
            return f"{m_single_era.group(1)} {era_es}"
        return f"{m_single_era.group(1)} {era_raw}"
    # Ej.: "13th Century BC" -> "13TH BC"
    m_century = re.search(
        r"\b(\d{1,2}(?:st|nd|rd|th)?)\s*(?:century\s*)?(BC|BCE|AD|CE)\b",
        cleaned,
        re.IGNORECASE,
    )
    if m_century:
        era_raw = m_century.group(2).upper()
        if is_es:
            era_es = "A. C." if era_raw in {"BC", "BCE"} else "D. C."
            return f"SIGLO {re.sub(r'[A-Za-z]+$', '', m_century.group(1))} {era_es}"
        return f"{m_century.group(1).upper()} {era_raw}"
    # Ej.: "1828-1833" -> "1828"
    m_year = _FOUR_DIGIT_YEAR_RE.search(cleaned)
    if m_year:
        return m_year.group(1)
    # Fallback: nombre de período sin relleno temporal, máx. 2 palabras
    stripped = _strip_eyebrow_redundant_fillers(cleaned) or cleaned
    words = _extract_word_tokens(stripped)[:2]
    while len(words) > 1 and words[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
        words.pop()
    return " ".join(words).upper()


def _extract_short_location_from_story_bible(location: str) -> str:
    """Extrae el lugar principal corto (1–2 palabras) desde `StoryBible.canonical_location`."""
    cleaned = " ".join(location.strip().split())
    if not cleaned:
        return ""
    first_part = re.split(r"[,/|·•]+", cleaned)[0].strip()
    stripped = _strip_eyebrow_redundant_fillers(first_part) or first_part
    words = _extract_word_tokens(stripped)
    if not words:
        return ""
    kept = words[:2]
    while len(kept) > 1 and kept[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
        kept.pop()
    return " ".join(kept).upper()


def build_story_bible_eyebrow(story_bible: StoryBible, *, language: str = "en") -> str:
    """Construye un eyebrow ultracorto (2–5 palabras, ideal 2–4) `<año_o_periodo_corto> · <lugar_principal_corto>` desde `StoryBible`."""
    period = _extract_short_period_from_timeframe(story_bible.canonical_timeframe, language=language)
    location = _extract_short_location_from_story_bible(story_bible.canonical_location)
    max_budget = MAX_EYEBROW_WORDS if is_spanish_language(language) else IDEAL_MAX_EYEBROW_WORDS

    if period and location:
        period_words = _extract_word_tokens(period)
        loc_words = _extract_word_tokens(location)
        if len(period_words) + len(loc_words) > max_budget:
            budget_loc = max(1, max_budget - len(period_words))
            loc_words = loc_words[:budget_loc]
            while len(loc_words) > 1 and loc_words[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
                loc_words.pop()
            location = " ".join(loc_words).upper()
        if location and location.casefold() != period.casefold():
            combined = f"{period} · {location}"
            if MIN_EYEBROW_WORDS <= count_eyebrow_words(combined) <= max_budget:
                return combined

    for single in (period, location):
        if single and MIN_EYEBROW_WORDS <= count_eyebrow_words(single) <= max_budget:
            return single

    subj_words = _extract_word_tokens(
        _strip_eyebrow_redundant_fillers(story_bible.canonical_subject) or story_bible.canonical_subject
    )
    if period and subj_words:
        budget = max(1, max_budget - count_eyebrow_words(period))
        short_subj = " ".join(subj_words[:budget]).upper()
        candidate = f"{period} · {short_subj}"
        if MIN_EYEBROW_WORDS <= count_eyebrow_words(candidate) <= max_budget:
            return candidate
    if len(subj_words) >= MIN_EYEBROW_WORDS:
        return " ".join(subj_words[:IDEAL_MAX_EYEBROW_WORDS]).upper()
    return period or location


def compact_thumbnail_eyebrow(
    eyebrow: str,
    *,
    story_bible: StoryBible | None = None,
    historical_card: HistoricalCard | None = None,
    blueprint: ScriptBlueprint | None = None,
    script_title: str = "",
    language: str = "en",
    max_words: int = MAX_EYEBROW_WORDS,
) -> str:
    """Compacta determinísticamente `thumbnail_eyebrow` a 2–5 palabras (o 2–3 en `sleep_history`) antes de fallar el job.

    Estrategia en cascada:
    1. Elimina relleno temporal redundante (`Late`, `Early`, `Mid`, `Century`, `The`) si supera `max_words`.
    2. Si tiene separador `·` (o `•`), recorta cada lado a un máximo de 2 palabras (o conserva la mitad más específica).
    3. Como último recurso, construye `<año_o_periodo_corto> · <lugar_principal_corto>` desde `StoryBible`
       (o `HistoricalCard` / `ScriptBlueprint` / título) truncado limpiamente a `max_words`.
    """
    cleaned = " ".join((eyebrow or "").strip().strip(_ENCLOSING_QUOTES).split())
    if cleaned and _has_bare_number_without_unit(cleaned) is not None:
        cleaned = _strip_bare_number_segments(cleaned)

    effective_story_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    word_count = count_eyebrow_words(cleaned)
    ideal_budget = min(IDEAL_MAX_EYEBROW_WORDS, max_words)

    if (
        MIN_EYEBROW_WORDS <= word_count <= max_words
        and not _has_dangling_eyebrow_ending(cleaned)
        and not _has_broad_date_range(cleaned)
    ):
        return cleaned

    if word_count > max_words:
        has_middot = "·" in cleaned or "•" in cleaned
        if has_middot:
            raw_segments = [seg.strip() for seg in re.split(r"\s*[·•]\s*", cleaned) if seg.strip()]
            # Paso 1: eliminar relleno temporal redundante por segmento
            stripped_segments = [
                seg_clean for seg in raw_segments if (seg_clean := _strip_eyebrow_redundant_fillers(seg))
            ]
            candidate_step1 = " · ".join(stripped_segments)
            if (
                MIN_EYEBROW_WORDS <= count_eyebrow_words(candidate_step1) <= max_words
                and not _has_dangling_eyebrow_ending(candidate_step1)
                and not _has_broad_date_range(candidate_step1)
            ):
                return candidate_step1

            # Paso 2: recortar cada lado a un máximo de 2 palabras (o 1 si `max_words <= 3`)
            base_segments = stripped_segments or raw_segments
            side_limit = 1 if max_words <= 3 and len(base_segments) >= 2 else 2
            trimmed_sides: list[str] = []
            for seg in base_segments:
                seg_tokens = _extract_word_tokens(seg)
                if not seg_tokens:
                    continue
                kept = list(seg_tokens[:side_limit])
                while len(kept) > 1 and kept[-1].casefold() in _EYEBROW_DANGLING_TOKENS:
                    kept.pop()
                if kept:
                    trimmed_sides.append(" ".join(kept))

            if len(trimmed_sides) > 2:
                ranked = sorted(
                    enumerate(trimmed_sides),
                    key=lambda item: _eyebrow_segment_specificity_score(item[1]),
                    reverse=True,
                )
                top_two = [seg for _, seg in sorted(ranked[:2], key=lambda item: item[0])]
                trimmed_sides = top_two

            candidate_step2 = " · ".join(trimmed_sides)
            if (
                MIN_EYEBROW_WORDS <= count_eyebrow_words(candidate_step2) <= max_words
                and not _has_dangling_eyebrow_ending(candidate_step2)
                and not _has_broad_date_range(candidate_step2)
            ):
                return candidate_step2

            # Si sigue excediendo o quedó inválido, quedarse con la mitad más específica
            best_half = max(
                base_segments,
                key=_eyebrow_segment_specificity_score,
                default="",
            )
            if best_half:
                best_trimmed = _truncate_eyebrow_words(best_half, ideal_budget)
                if (
                    MIN_EYEBROW_WORDS <= count_eyebrow_words(best_trimmed) <= max_words
                    and not _has_dangling_eyebrow_ending(best_trimmed)
                    and not _has_broad_date_range(best_trimmed)
                ):
                    return best_trimmed
        else:
            step1_plain = _strip_eyebrow_redundant_fillers(cleaned)
            if (
                MIN_EYEBROW_WORDS <= count_eyebrow_words(step1_plain) <= max_words
                and not _has_dangling_eyebrow_ending(step1_plain)
                and not _has_broad_date_range(step1_plain)
            ):
                return step1_plain
            trimmed_plain = _truncate_eyebrow_words(step1_plain or cleaned, ideal_budget)
            if (
                MIN_EYEBROW_WORDS <= count_eyebrow_words(trimmed_plain) <= max_words
                and not _has_dangling_eyebrow_ending(trimmed_plain)
                and not _has_broad_date_range(trimmed_plain)
            ):
                return trimmed_plain

    # Último recurso: construir desde StoryBible -> HistoricalCard -> ScriptBlueprint -> script_title
    if effective_story_bible is not None:
        sb_eyebrow = build_story_bible_eyebrow(effective_story_bible, language=language)
        if MIN_EYEBROW_WORDS <= count_eyebrow_words(sb_eyebrow) <= max_words:
            return sb_eyebrow

    if historical_card is not None:
        hc_eyebrow = build_historical_eyebrow(historical_card, max_words=max_words)
        if MIN_EYEBROW_WORDS <= count_eyebrow_words(hc_eyebrow) <= max_words:
            return hc_eyebrow

    if blueprint is not None and blueprint.era_and_setting.strip():
        era_eyebrow = _truncate_eyebrow_safely(
            _strip_eyebrow_redundant_fillers(blueprint.era_and_setting) or blueprint.era_and_setting,
            ideal_budget,
        )
        if MIN_EYEBROW_WORDS <= count_eyebrow_words(era_eyebrow) <= max_words:
            return era_eyebrow

    if script_title.strip():
        title_eyebrow = _truncate_eyebrow_safely(
            _strip_eyebrow_redundant_fillers(script_title) or script_title,
            ideal_budget,
        )
        if MIN_EYEBROW_WORDS <= count_eyebrow_words(title_eyebrow) <= max_words:
            return title_eyebrow

    return cleaned


def build_historical_eyebrow(historical_card: HistoricalCard, *, max_words: int = MAX_EYEBROW_WORDS) -> str:
    """Construye un badge superior verificado (2–5 palabras, o 2–3 en `sleep_history`) desde `02a_historical_card.json`.

    Preserva nombres de ciudades/lugares completos sin cortarlos por la mitad
    (ej. `"1966 · RIO DE JANEIRO"`, `"c. 250 BCE · ALEXANDRIA"`, `"JUNE 1947 · MALACCA STRAIT"`).
    """
    date_label = " ".join(historical_card.thumbnail_date_label.strip().split())
    if not date_label or _has_broad_date_range(date_label):
        date_label = " ".join(historical_card.exact_period.strip().split())
    if count_eyebrow_words(date_label) > max_words:
        date_label = _strip_eyebrow_redundant_fillers(date_label) or _truncate_eyebrow_words(
            date_label, min(IDEAL_MAX_EYEBROW_WORDS, max_words)
        )

    loc_parts = [part.strip() for part in historical_card.specific_location.split(",") if part.strip()]
    date_words = _extract_word_tokens(date_label)

    # 1. Intentar combinar `date_label` con la primera parte completa de `specific_location` que quepa entera
    for part in loc_parts:
        part_words = _extract_word_tokens(part)
        if not part_words:
            continue
        candidate_loc = " ".join(part_words).upper()
        if candidate_loc.casefold() in date_label.casefold():
            continue
        if len(date_words) + len(part_words) <= max_words:
            return f"{date_label} · {candidate_loc}"

    # 2. Si `date_label` era largo (ej. "AUGUST 17 1966") y no cupo la ciudad completa,
    #    usar el año calendario de 4 dígitos para mantener la ciudad entera sin truncarla.
    year_match = _FOUR_DIGIT_YEAR_RE.search(f"{date_label} {historical_card.exact_period}")
    if year_match and loc_parts:
        short_year = year_match.group(1)
        for part in loc_parts:
            part_words = _extract_word_tokens(part)
            if part_words and 1 + len(part_words) <= max_words:
                return f"{short_year} · {' '.join(part_words).upper()}"

    if len(date_words) >= MIN_EYEBROW_WORDS:
        return _truncate_eyebrow_words(date_label, max_words) or date_label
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


def _has_dangling_eyebrow_ending(eyebrow: str) -> bool:
    """Detecta si el eyebrow termina en una preposición o prefijo truncado (ej. `'1966 · RIO DE'`)."""
    words = _extract_word_tokens(eyebrow)
    if not words:
        return False
    return words[-1].casefold() in _EYEBROW_DANGLING_TOKENS


def _strip_accents_meta(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    ).casefold()


def extract_confession_person_names(
    *,
    blueprint: ScriptBlueprint | None = None,
    script: ScriptDocument | None = None,
) -> list[str]:
    """Extrae nombres propios de personas (`type=='person'` y `CastBible`) prohibidos en títulos de `confesiones_venganza`."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw_name: str) -> None:
        cleaned = re.sub(r"\([^)]*\)", "", raw_name or "").strip(" ,.-—–:")
        cleaned = re.sub(r"^(?:dr\.|dra\.|sr\.|sra\.|don|do[ñn]a|lic\.|ing\.)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        if not cleaned:
            return
        for part in [cleaned, cleaned.split()[0]]:
            norm = _strip_accents_meta(part)
            if len(norm) < 3 or norm in CONFESIONES_RELATIONAL_ROLE_WORDS or norm in seen:
                continue
            if norm in {"yo", "mi", "mis", "ella", "el", "ellos", "narrador", "narradora", "protagonista"}:
                continue
            seen.add(norm)
            candidates.append(part)

    if blueprint is not None:
        for ent in blueprint.fact_sheet.entities:
            if (ent.type or "").strip().lower() == "person":
                _add(ent.name)
        if blueprint.cast_bible is not None:
            _add(blueprint.cast_bible.antagonist_name)
            for sc in blueprint.cast_bible.supporting_characters:
                _add(sc)

    return candidates


def detect_proper_person_names_in_confession_title(
    title: str,
    person_names: list[str] | tuple[str, ...],
) -> list[str]:
    """Detecta si un título candidato de `confesiones_venganza` contiene el nombre propio de un personaje del guion."""
    if not title or not person_names:
        return []
    norm_title = _strip_accents_meta(title)
    hits: list[str] = []
    seen: set[str] = set()
    for name in person_names:
        norm_name = _strip_accents_meta(name)
        if not norm_name or norm_name in CONFESIONES_RELATIONAL_ROLE_WORDS or norm_name in seen:
            continue
        if re.search(rf"(?<!\w){re.escape(norm_name)}(?!\w)", norm_title):
            seen.add(norm_name)
            hits.append(name)
    return hits


_CONFESIONES_BAD_SPANISH_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\bme\s)(?<!\bse\s)(?<!\bte\s)(?<!\bnos\s)\bdivorci[eé]\b", re.IGNORECASE),
    re.compile(r"\bdivorci[eéó]\s+silenciosamente\b", re.IGNORECASE),
    re.compile(r"(?<!\bme\s)(?<!\bse\s)(?<!\bte\s)(?<!\bnos\s)\bcas[eé]\s+con\b", re.IGNORECASE),
    re.compile(r"(?<!\bme\s)(?<!\bse\s)(?<!\bte\s)(?<!\bnos\s)\bmud[eé]\s+(?:fuera|lejos|silenciosamente)\b", re.IGNORECASE),
    re.compile(
        r"\bsilenciosamente\s+(?:divorci[eé]|vend[ií]|cancel[eé]|vaci[eé]|retir[eé]|cambi[eé])\b|"
        r"\b(?:divorci[eé]|vend[ií]|cancel[eé]|vaci[eé]|retir[eé]|cambi[eé])\s+silenciosamente\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:shock\w*|\w*righto|cringe|drama\s+queen)\b|\bme\s+costé\b|\bte\s+\w+(?:aron|ieron)\b|\b(?:haciendo\s+su\s+camino|tomas\s+un\s+paso|en\s+lo\s+que\s+ahora\s+llamamos|evidencia\s+convincente)\b",
        re.IGNORECASE,
    ),
)

_CONFESIONES_EMPTY_CLICKBAIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[¡!]?\s*su\s+reacci[oó]n\s+fue\s+(?:brutal|[eé]pica|incre[ií]ble|impactante)\s*!?", re.IGNORECASE),
    re.compile(
        r"[¡!]?\s*no\s+(?:creer[aá]s|te\s+creer[aá]s|vas\s+a\s+creer|lo\s+vas\s+a\s+creer)\s+lo\s+que\s+pas[oó]\s*!?",
        re.IGNORECASE,
    ),
    re.compile(r"[¡!]?\s*(?:todo\s+)?termin[oó]\s+(?:muy\s+)?mal\s*!?", re.IGNORECASE),
    re.compile(r"[¡!]?\s*sali[oó]\s+(?:muy\s+)?mal\s*!?", re.IGNORECASE),
    re.compile(r"[¡!]?\s*el\s+final\s+te\s+(?:sorprender[aá]|impactar[aá]|dejar[aá]\s+sin\s+palabras)\s*!?", re.IGNORECASE),
    re.compile(r"[¡!]?\s*lo\s+que\s+pas[oó]\s+despu[eé]s\s+te\s+(?:sorprender[aá]|impactar[aá]|dejar[aá])\s*!?", re.IGNORECASE),
    re.compile(r"[¡!]?\s*fue\s+(?:brutal|[eé]pico|incre[ií]ble)\s*!?", re.IGNORECASE),
)

_CONFESIONES_FICTION_DISCLAIMER_RE = re.compile(
    r"\b(?:ficci[oó]n|inspirad[ao]|fictici[ao]|recreaci[oó]n|entretenimiento)\b",
    re.IGNORECASE,
)


_MIXED_CASE_WORD_RE = re.compile(r"\b(?:[A-ZÁÉÍÓÚÑ]{2,}[a-záéíóúñ]+|[a-záéíóúñ]+[A-ZÁÉÍÓÚÑ]+|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+[A-ZÁÉÍÓÚÑ]+)\w*")


def detect_confession_title_bad_spanish(title: str) -> list[str]:
    """Detecta calcos del inglés, verbos sin su pronombre reflexivo y palabras con mayúsculas mezcladas ("DESCUBrí")."""
    if not title:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in (*_CONFESIONES_BAD_SPANISH_TITLE_PATTERNS, _MIXED_CASE_WORD_RE):
        for m in pat.finditer(title):
            val = m.group(0).strip()
            key = val.casefold()
            if key and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


def detect_confession_title_empty_clickbait(title: str) -> list[str]:
    """Detecta remates clickbait genéricos y vacíos prohibidos en títulos de `confesiones_venganza`."""
    if not title:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for pat in _CONFESIONES_EMPTY_CLICKBAIT_PATTERNS:
        for m in pat.finditer(title):
            val = m.group(0).strip()
            key = val.casefold()
            if key and key not in seen:
                seen.add(key)
                hits.append(val)
    return hits


_HASHTAG_RE = re.compile(r"#[A-Za-z0-9À-ÿ_]+")


def split_confesiones_description(description: str) -> tuple[list[str], list[str]]:
    """Separa el gancho (líneas de texto) y los hashtags; descarta capítulos, créditos y avisos, que arma el sistema."""
    hashtags = list(dict.fromkeys(_HASHTAG_RE.findall(description or "")))
    lines = []
    for raw in (description or "").splitlines():
        line = " ".join(_HASHTAG_RE.sub(" ", raw).split())
        if (
            not re.search(r"\w", line)
            or _TIMESTAMP_LINE_RE.match(line)
            or _CHAPTER_HEADER_RE.match(line)
            or _CONFESIONES_FICTION_DISCLAIMER_RE.search(line)
        ):
            continue
        lines.append(line)
    if len(lines) == 1:  # el modelo escribió las dos frases en la misma línea
        sentences = split_sentences_safe(lines[0])
        if len(sentences) >= 2:
            lines = [" ".join(sentences[:-1]), sentences[-1]]
    return lines, hashtags


def validate_confesiones_description(
    description: str,
    *,
    scene1_text: str = "",
    script_facts: ScriptFacts | None = None,
) -> list[str]:
    """Valida lo que escribe el LLM: gancho de 2 líneas sin spoilers y de 3 a 5 hashtags.

    Los capítulos, los créditos y el aviso de ficción los agrega `build_confesiones_description` en el orden fijo.
    """
    text = (description or "").strip()
    if not text:
        return ["`description` no puede estar vacía."]
    errors: list[str] = []
    lines, hashtags = split_confesiones_description(text)
    hook = " ".join(lines)

    if script_facts is not None:
        errors.extend(description_grounding_errors(text, script_facts))
        errors.extend(spoiler_errors(hook, script_facts, field="`description`"))
        errors.extend(gender_errors(hook, script_facts, field="`description`"))
        if lines:
            errors.extend(subject_errors(lines[0], script_facts, field="La línea 1 de `description`"))
            if not is_first_person(lines[0]):
                errors.append("La línea 1 de `description` debe estar en primera persona: quien narra recibió el daño.")
        names = detect_proper_person_names_in_confession_title(hook, script_facts.person_names)
        if names:
            errors.append(f"`description` usa nombres propios ({', '.join(names)}); nombra a las personas por su vínculo.")

    # Prohibido copiar el primer párrafo del guion (>= 8 palabras consecutivas idénticas)
    if scene1_text:
        s1_words = _WORD_TOKEN_RE.findall(_strip_accents_meta(scene1_text))
        desc_words = _WORD_TOKEN_RE.findall(_strip_accents_meta(hook))
        s1_ngrams = {tuple(s1_words[i : i + 8]) for i in range(len(s1_words) - 7)}
        if any(tuple(desc_words[j : j + 8]) in s1_ngrams for j in range(len(desc_words) - 7)):
            errors.append(
                "`description` copia textualmente fragmentos del primer párrafo del guion; "
                "escribe el gancho con tus palabras."
            )

    if len(lines) != 2:
        errors.append(f"`description` debe tener un gancho de exactamente 2 líneas (recibido: {len(lines)}).")
    if any(len(line) > CONFESIONES_MAX_DESCRIPTION_LINE_CHARS for line in lines):
        errors.append(
            f"Cada línea del gancho de `description` admite hasta {CONFESIONES_MAX_DESCRIPTION_LINE_CHARS} caracteres."
        )
    if "?" not in hook:
        errors.append("El gancho de `description` debe incluir una pregunta que abra la curiosidad.")
    if not CONFESIONES_MIN_HASHTAGS <= len(hashtags) <= CONFESIONES_MAX_HASHTAGS:
        errors.append(
            f"`description` debe incluir entre {CONFESIONES_MIN_HASHTAGS} y {CONFESIONES_MAX_HASHTAGS} hashtags "
            f"relevantes (detectados: {len(hashtags)})."
        )
    return errors


def sanitize_confesiones_eyebrow(eyebrow: str | None) -> str:
    """Elimina cualquier fecha histórica/año/ciudad (ej. `1975 · CIUDAD`) y limita a etiquetas válidas de nicho."""
    cleaned = " ".join((eyebrow or "").strip().split()).upper()
    if not cleaned or _CONFESIONES_YEAR_OR_HIST_EYEBROW_RE.search(cleaned):
        return CONFESIONES_ALLOWED_EYEBROWS[0]
    norm = _strip_accents_meta(cleaned)
    for allowed in CONFESIONES_ALLOWED_EYEBROWS:
        if _strip_accents_meta(allowed) == norm:
            return allowed
    if "actualizacion" in norm:
        return "ACTUALIZACIÓN FINAL"
    if "karma" in norm:
        return "KARMA INSTANTÁNEO"
    return "HISTORIA DE REDDIT"


def finalize_confesiones_chapter_titles(
    script: ScriptDocument,
    suggested: dict[int, str],
    script_facts: ScriptFacts,
) -> list[str]:
    """Un título por escena: el del LLM si pasa el control, si no el del guion y, en último caso, una frase de la escena."""
    result: list[str] = []
    used_stems: list[set[str]] = []
    for idx, scene in enumerate(script.scenes):
        candidates = [
            suggested.get(idx, ""),
            scene.chapter_title or "",
            *scene_chapter_candidates(scene.narration_text, script_facts),
        ]
        chosen = ""
        for raw in candidates:
            title = align_narrator_gender(
                chapter_sentence_case(raw, script_facts.proper_names), script_facts.protagonist_gender
            )
            stems = {t[:5] for t in _WORD_TOKEN_RE.findall(_strip_accents_meta(title)) if len(t) >= 4}
            if not title or any(stems <= seen or seen <= stems for seen in used_stems):
                continue
            if not chapter_errors(title, script_facts, field="capítulo"):
                chosen = title
                used_stems.append(stems)
                break
        result.append(chosen or f"{t('labels.chapter_part', script.language)} {idx + 1}")
    return result


def resolve_verified_eyebrow(
    eyebrow: str | None,
    *,
    historical_card: HistoricalCard | None = None,
    channel_mode: str | None = None,
) -> str:
    """Garantiza que el badge superior sea legible, sin números sueltos ni ciudades cortadas y con fecha verificada."""
    if (channel_mode or "").strip().lower() == "confesiones_venganza":
        return sanitize_confesiones_eyebrow(eyebrow)
    cleaned = " ".join((eyebrow or "").strip().split())
    if cleaned and _has_bare_number_without_unit(cleaned) is not None:
        if historical_card is not None:
            return build_historical_eyebrow(historical_card)
        cleaned = _strip_bare_number_segments(cleaned)
    if cleaned and _has_dangling_eyebrow_ending(cleaned):
        if historical_card is not None:
            return build_historical_eyebrow(historical_card)
        cleaned = _truncate_eyebrow_safely(cleaned, MAX_EYEBROW_WORDS)
    if historical_card is None:
        return cleaned
    if not cleaned or _has_broad_date_range(cleaned):
        return build_historical_eyebrow(historical_card)
    card_tokens = _historical_date_tokens(historical_card)
    eyebrow_tokens = {tok.casefold() for tok in _WORD_TOKEN_RE.findall(cleaned)}
    if card_tokens and not (card_tokens & eyebrow_tokens):
        return build_historical_eyebrow(historical_card)
    return cleaned


def _sleep_history_suffix_for_language(language: str | None = "en") -> str:
    return t("labels.sleep_history_suffix", language)


def _has_sleep_history_suffix(title: str, language: str | None = "en") -> bool:
    if _SLEEP_HISTORY_SUFFIX_RE.search(title) or _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(title):
        return True
    if is_spanish_language(language):
        return bool(re.search(r"\|\s*(?:historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$", title, re.IGNORECASE))
    return False


def _strip_sleep_history_suffix(title: str) -> str:
    cleaned = _SLEEP_HISTORY_SUFFIX_RE.sub("", title)
    cleaned = _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"\|\s*(?:historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _ensure_sleep_history_suffix(title: str, *, language: str | None = "en") -> str:
    """Garantiza que un título de `sleep_history` termine en `| Sleep History` o `| Bedtime History`."""
    cleaned = " ".join(title.strip().split())
    if not cleaned:
        return cleaned
    if not is_spanish_language(language) and _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(cleaned):
        base = _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.sub("", cleaned).strip(" |-—–:")
        return f"{base} {_SLEEP_BEDTIME_HISTORY_SUFFIX}" if base else cleaned
    suffix = _sleep_history_suffix_for_language(language)
    base = _strip_sleep_history_suffix(cleaned)
    base = _SLEEP_ALT_SUFFIX_RE.sub("", base).strip(" |-—–:")
    return f"{base} {suffix}" if base else cleaned


def _strip_trailing_dash_year_range(title: str) -> str:
    """Elimina guiones largos con rangos de años innecesarios al final (ej. `— 1845–1848`)."""
    cleaned = _TRAILING_DASH_YEAR_RANGE_RE.sub("", title.strip()).strip(" -–—:")
    return cleaned or title.strip()


_POSSESSIVE_APOS_S_RE = re.compile(r"['’]s\b", re.IGNORECASE)
_POSSESSIVE_TRAILING_S_RE = re.compile(r"s['’](?![a-z0-9])", re.IGNORECASE)
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9]+")

_ENTITY_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "rio de janeiro": ("Rio", "Niteroi", "Morro do Vintem", "Vintem", "Brazil", "Brazilian"),
    "lead masks": ("Lead Masks", "Brazil", "Rio", "Rio de Janeiro", "Niteroi", "Morro do Vintem", "Vintem"),
    "niteroi": ("Rio", "Rio de Janeiro", "Brazil", "Morro do Vintem", "Vintem"),
    "morro do vintem": ("Vintem", "Niteroi", "Rio", "Rio de Janeiro", "Brazil"),
    "vintem hill": ("Vintem", "Morro do Vintem", "Niteroi", "Rio", "Rio de Janeiro", "Brazil"),
    "new york city": ("New York", "NYC", "Manhattan"),
    "los angeles": ("Angeles", "California"),
    "san francisco": ("Francisco", "California"),
    "washington dc": ("Washington",),
    "united states": ("America", "American", "USA"),
    "united kingdom": ("Britain", "British", "England", "English"),
    "great britain": ("Britain", "British", "England", "English"),
    "soviet union": ("USSR", "Russia", "Russian"),
    "ancient egypt": ("Egypt", "Egyptian"),
    "ancient rome": ("Rome", "Roman"),
    "ancient greece": ("Greece", "Greek"),
    "king william island": ("King William", "Arctic", "Franklin"),
    "canadian arctic": ("Arctic", "Canada", "Canadian"),
}


def normalize_entity_text(text: str) -> str:
    """Normaliza texto/entidad: quita tildes, pasa a minúsculas, elimina posesivos ingleses (`'s`/`’s`) y puntuación."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_folded.casefold()
    no_poss = _POSSESSIVE_APOS_S_RE.sub("", lowered)
    no_poss = _POSSESSIVE_TRAILING_S_RE.sub("s", no_poss)
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", no_poss)
    return " ".join(cleaned.split())


def _significant_entity_tokens(text: str) -> set[str]:
    """Devuelve tokens significativos normalizados (>= 3 chars, no dígitos ni stopwords genéricas)."""
    norm = normalize_entity_text(text)
    tokens: set[str] = set()
    for tok in norm.split():
        if len(tok) < 3 or tok.isdigit() or tok in _GENERIC_SUBJECT_STOPWORDS or tok in _TRAILING_CONNECTORS:
            continue
        tokens.add(tok)
    return tokens


def _collect_raw_entity_strings(
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    anchor_entities: list[str] | None = None,
    script_title: str = "",
) -> list[str]:
    """Recolecta strings crudas de sujeto, lugares y entidades verificadas del episodio."""
    raw_parts: list[str] = []
    if script_title and script_title.strip():
        raw_parts.append(script_title.strip())
    if anchor_entities:
        raw_parts.extend(e.strip() for e in anchor_entities if e and e.strip())
    if historical_card is not None:
        if historical_card.specific_location.strip():
            raw_parts.append(historical_card.specific_location.strip())
        for ent in historical_card.real_entities:
            if ent.name.strip():
                raw_parts.append(ent.name.strip())
    if blueprint is not None:
        for item in (blueprint.working_topic, blueprint.era_and_setting, blueprint.core_angle):
            if item and item.strip():
                raw_parts.append(item.strip())
        if blueprint.fact_sheet.exact_location and blueprint.fact_sheet.exact_location.strip():
            raw_parts.append(blueprint.fact_sheet.exact_location.strip())
        for ent in blueprint.fact_sheet.entities:
            if ent.name.strip():
                raw_parts.append(ent.name.strip())
    return raw_parts


def extract_allowed_entities(
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    anchor_entities: list[str] | None = None,
    script_title: str = "",
) -> list[str]:
    """Devuelve una lista legible y deduplicada de entidades/alias permitidos para los títulos."""
    raw_parts = _collect_raw_entity_strings(
        blueprint=blueprint,
        historical_card=historical_card,
        anchor_entities=anchor_entities,
        script_title=script_title,
    )
    allowed: list[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        cleaned = " ".join(label.strip().split())
        if not cleaned or len(cleaned) > 80:
            return
        key = normalize_entity_text(cleaned)
        if not key or key in seen:
            return
        seen.add(key)
        allowed.append(cleaned)

    for part in raw_parts:
        # Evitar meter oraciones largas como `core_angle` en la lista corta de entidades mostradas al LLM
        if len(part.split()) <= 10:
            _add(part)
        norm_part = normalize_entity_text(part)
        for key_phrase, aliases in _ENTITY_ALIAS_MAP.items():
            if key_phrase in norm_part:
                for alias in aliases:
                    _add(alias)

    return allowed[:20]


def _extract_subject_tokens(
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    anchor_entities: list[str] | None = None,
    script_title: str = "",
) -> set[str]:
    """Extrae tokens normalizados del sujeto principal y alias de lugares/sujetos compuestos."""
    raw_parts = _collect_raw_entity_strings(
        blueprint=blueprint,
        historical_card=historical_card,
        anchor_entities=anchor_entities,
        script_title=script_title,
    )

    tokens: set[str] = set()
    for part in raw_parts:
        tokens.update(_significant_entity_tokens(part))
        norm_part = normalize_entity_text(part)
        for key_phrase, aliases in _ENTITY_ALIAS_MAP.items():
            if key_phrase in norm_part:
                tokens.update(_significant_entity_tokens(key_phrase))
                for alias in aliases:
                    tokens.update(_significant_entity_tokens(alias))
    return tokens


_DOCUMENTARY_TITLE_SUFFIXES_EN: tuple[str, ...] = (
    "| Dark History",
    "| Unexplained Mystery",
    "| Historical Archive",
)
_DOCUMENTARY_TITLE_SUFFIXES_ES: tuple[str, ...] = (
    "| Historia Oscura",
    "| Misterio Sin Resolver",
    "| Archivo Histórico",
)


def sanitize_documentary_title_suffix(
    title: str,
    *,
    language: str | None = "en",
    index: int = 0,
) -> str:
    """Reemplaza sufijos `| Sleep History` / `| Bedtime History` filtrados en `archive_documentary`
    por sufijos coherentes con formato documental (`| Dark History`, `| Unexplained Mystery`, `| Historical Archive`).
    """
    cleaned = " ".join((title or "").strip().split())
    if not cleaned:
        return cleaned
    if _SLEEP_HISTORY_SUFFIX_RE.search(cleaned) or _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(cleaned) or re.search(
        r"\|\s*(?:historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$", cleaned, re.IGNORECASE
    ):
        base = _strip_sleep_history_suffix(cleaned).strip(" |-—–:")
        suffixes = _DOCUMENTARY_TITLE_SUFFIXES_ES if is_spanish_language(language) else _DOCUMENTARY_TITLE_SUFFIXES_EN
        chosen_suffix = suffixes[index % len(suffixes)]
        return f"{base} {chosen_suffix}" if base else cleaned
    return cleaned


def validate_documentary_titles(titles: list[str], channel_cfg: ChannelConfig) -> list[str]:
    """Rechaza títulos tipo ensayo académico, sufijos `| Sleep History` y guiones largos con rangos de años en `archive_documentary`."""
    if channel_cfg.channel_mode != "archive_documentary":
        return []
    errors: list[str] = []
    for title in titles:
        if _SLEEP_HISTORY_SUFFIX_RE.search(title) or _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(title) or re.search(
            r"\|\s*(?:historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$", title, re.IGNORECASE
        ):
            errors.append(
                f"El título {title!r} incluye un sufijo de `Sleep History` prohibido en `archive_documentary`; "
                "reemplazalo por `| Dark History`, `| Unexplained Mystery` o `| Historical Archive`."
            )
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


def validate_titles_individually(
    titles: list[str],
    channel_cfg: ChannelConfig,
    *,
    thumbnail_eyebrow: str = "",
    anchor_entities: list[str] | None = None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    script_title: str = "",
    script_facts: ScriptFacts | None = None,
) -> dict[int, list[str]]:
    """Valida cada título por índice y devuelve `{idx: [errores]}` solo para los títulos inválidos."""
    errors_by_idx: dict[int, list[str]] = {}
    norm_eyebrow = normalize_entity_text(thumbnail_eyebrow) if thumbnail_eyebrow else ""
    # `script_facts` ya exige que el título se sostenga en el guion; las entidades ancla las escribe el propio LLM.
    check_subject = script_facts is None and (blueprint is not None or historical_card is not None)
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

    person_names_confesiones = (
        extract_confession_person_names(blueprint=blueprint)
        if channel_cfg.channel_mode == "confesiones_venganza"
        else []
    )
    if script_facts is not None:
        person_names_confesiones = [*person_names_confesiones, *script_facts.person_names]

    for idx, raw_title in enumerate(titles):
        title = " ".join(raw_title.strip().split())
        if not title:
            continue

        item_errors: list[str] = []
        if channel_cfg.channel_mode == "relatos_nocturnos":
            fantasy_hits = detect_relatos_fantasy_leak(title)
            if fantasy_hits:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) contiene términos/emojis de fantasía o tono festivo "
                    f"prohibidos en `relatos_nocturnos` ({', '.join(fantasy_hits)}); usá la premisa inquietante real del relato."
                )
        if channel_cfg.channel_mode == "confesiones_venganza":
            cut_reason = detect_incomplete_phrase(title)
            if cut_reason:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) está incompleto: {cut_reason}; cerrá la idea completa."
                )
            if script_facts is not None:
                item_errors.extend(grounding_errors(title, script_facts, field=f"El título #{idx + 1} ({title!r})"))
                item_errors.extend(gender_errors(title, script_facts, field=f"El título #{idx + 1} ({title!r})"))
                item_errors.extend(subject_errors(title, script_facts, field=f"El título #{idx + 1} ({title!r})"))
                item_errors.extend(spoiler_errors(title, script_facts, field=f"El título #{idx + 1} ({title!r})"))
                item_errors.extend(quote_errors(title, script_facts, field=f"El título #{idx + 1} ({title!r})"))
                if not is_first_person(title):
                    item_errors.append(
                        f"El título #{idx + 1} ({title!r}) no está narrado en primera persona por el protagonista."
                    )
            elif detect_placeholder_leak(title):
                item_errors.append(f"El título #{idx + 1} ({title!r}) dejó sin completar un marcador de la plantilla.")
            broken_infinitive = detect_broken_infinitive(title)
            if broken_infinitive:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) deja un infinitivo suelto ('{broken_infinitive}'); conjuga el verbo."
                )
            leaked_names = detect_proper_person_names_in_confession_title(title, person_names_confesiones)
            if leaked_names:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) incluye nombre(s) propio(s) de personaje(s) del guion "
                    f"({', '.join(leaked_names)}); reemplázalos por el vínculo relacional "
                    "que tiene con el narrador en el guion."
                )
            bad_es = detect_confession_title_bad_spanish(title)
            if bad_es:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) contiene español mal traducido del inglés "
                    f"({', '.join(bad_es)}); usa verbos y pronombres naturales en español."
                )
            empty_cb = detect_confession_title_empty_clickbait(title)
            if empty_cb:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) usa un remate clickbait vacío ({', '.join(empty_cb)}); "
                    "el final debe insinuar un hecho concreto o consecuencia verificable."
                )
            if len(title) > CONFESIONES_MAX_TITLE_CHARS:
                item_errors.append(
                    f"El título #{idx + 1} ({len(title)} chars) excede el máximo de "
                    f"{CONFESIONES_MAX_TITLE_CHARS} caracteres; reescribilo más corto con la idea completa."
                )
            elif len(title) < CONFESIONES_MIN_TITLE_CHARS:
                item_errors.append(
                    f"El título #{idx + 1} ({len(title)} chars) es demasiado corto; nombra a la persona, lo que hizo y "
                    "deja abierta la respuesta (45 a 70 caracteres)."
                )
            if idx == 0:
                upper_words = [w for w in _WORD_TOKEN_RE.findall(title) if len(w) >= 3 and w.isupper()]
                if ("…" not in title and "..." not in title) or len(upper_words) < 2:
                    item_errors.append(
                        f"El título #1 ({title!r}) debe seguir el Estilo Dastories: MAYÚSCULAS estratégicas en "
                        "verbos/sustantivos clave y puntos suspensivos (`…`)."
                    )
            elif idx == 1:
                alpha_chars = [ch for ch in title if ch.isalpha()]
                lower_ratio = (
                    sum(1 for ch in alpha_chars if ch.islower()) / len(alpha_chars) if alpha_chars else 0.0
                )
                if lower_ratio < 0.50:
                    item_errors.append(
                        f"El título #2 ({title!r}) debe seguir el Estilo TK - Stories: oración narrativa fluida "
                        "en minúsculas normales con giro concreto en la segunda frase (no todo en mayúsculas)."
                    )
        if channel_cfg.channel_mode == "archive_documentary":
            if _SLEEP_HISTORY_SUFFIX_RE.search(title) or _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(title) or re.search(
                r"\|\s*(?:historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$", title, re.IGNORECASE
            ):
                item_errors.append(
                    f"El título {title!r} incluye un sufijo de `Sleep History` prohibido en `archive_documentary`; "
                    "reemplazalo por `| Dark History`, `| Unexplained Mystery` o `| Historical Archive`."
                )
            if _ESSAY_DOCUMENTARY_TITLE_RE.search(title):
                item_errors.append(
                    f"El título {title!r} usa un subtítulo tipo ensayo prohibido en `archive_documentary`; "
                    "reescribilo con tensión narrativa o una pregunta concreta alineada al `thumbnail_hook`."
                )
            if _TRAILING_DASH_YEAR_RANGE_RE.search(title):
                item_errors.append(
                    f"El título {title!r} termina con un guion largo y rango de años innecesario; "
                    "eliminalo para mantener un título limpio de YouTube."
                )

        if _TITLE_LEADING_META_MIDDOT_RE.search(title) or _TITLE_META_MIDDOT_RE.search(title):
            item_errors.append(
                f"El título #{idx + 1} ({title!r}) parece metadata concatenada con puntos medios (`·`); "
                "escribí un título real de YouTube orientado a CTR y búsqueda."
            )

        title_without_sleep = _strip_sleep_history_suffix(title)
        norm_title = normalize_entity_text(title_without_sleep)
        if norm_eyebrow and norm_title == norm_eyebrow:
            item_errors.append(
                f"El título #{idx + 1} ({title!r}) duplica exactamente `thumbnail_eyebrow` ({thumbnail_eyebrow!r}); "
                "el título debe complementar la miniatura sin repetir el badge."
            )

        if any(pat.search(title_without_sleep) for pat in _GENERIC_TITLE_PATTERNS):
            item_errors.append(
                f"El título #{idx + 1} ({title!r}) es demasiado genérico y omite el sujeto principal del episodio."
            )
        elif subject_tokens:
            title_tokens = _significant_entity_tokens(title_without_sleep)
            if not (title_tokens & subject_tokens):
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) no menciona el sujeto principal ni ninguna entidad/lugar "
                    "concreto del episodio."
                )

        if channel_cfg.channel_mode == "sleep_history":
            if not _has_sleep_history_suffix(title, channel_cfg.language):
                expected_suffix = _sleep_history_suffix_for_language(channel_cfg.language)
                if is_spanish_language(channel_cfg.language):
                    item_errors.append(
                        f"El título #{idx + 1} ({title!r}) debe terminar en `{expected_suffix}` de forma consistente "
                        "para el canal `sleep_history`."
                    )
                else:
                    item_errors.append(
                        f"El título #{idx + 1} ({title!r}) debe terminar en `| Sleep History` o `| Bedtime History` "
                        "de forma consistente para el canal `sleep_history`."
                    )

            if not is_spanish_language(channel_cfg.language):
                unidiomatic = _detect_sleep_unidiomatic_english_title(title)
                if unidiomatic is not None:
                    bad_phrase, suggestion = unidiomatic
                    item_errors.append(
                        f"El título #{idx + 1} ({title!r}) usa un adjetivo suelto no idiomático ({bad_phrase!r}); "
                        f"usá un topónimo/sustantivo natural en inglés (ej. {suggestion})."
                    )

                is_pre_auto = _is_pre_automobile_era(
                    title,
                    script_title,
                    blueprint=blueprint,
                    historical_card=historical_card,
                )
                if is_pre_auto:
                    drive_match = _SLEEP_PRE_AUTO_DRIVE_RE.search(title_without_sleep)
                    if drive_match:
                        item_errors.append(
                            f"El título #{idx + 1} ({title!r}) usa el término anacrónico {drive_match.group(0)!r} "
                            "para una época pre-automóvil; usá `Carriage Ride`, `Journey` o `Walk`."
                        )

            clickbait_match = _SLEEP_FORBIDDEN_CLICKBAIT_RE.search(title_without_sleep)
            if clickbait_match:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) contiene la palabra de suspenso/clickbait "
                    f"{clickbait_match.group(0)!r}, prohibida en el canal `sleep_history`."
                )

            if len(title) < SLEEP_TITLE_MIN_CHARS or len(title) > SLEEP_TITLE_MAX_CHARS:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) tiene {len(title)} caracteres; el objetivo en `sleep_history` "
                    f"es entre {SLEEP_TITLE_MIN_CHARS} y {SLEEP_TITLE_MAX_CHARS} caracteres totales."
                )

        if is_spanish_language(channel_cfg.language):
            en_title_leaks = detect_residual_english_in_spanish_metadata(
                title,
                allowed_proper_nouns=anchor_entities or (),
            )
            if en_title_leaks:
                item_errors.append(
                    f"El título #{idx + 1} ({title!r}) contiene palabras residuales en inglés "
                    f"({', '.join(en_title_leaks[:5])}); reescribilo 100% en español natural."
                )

        if item_errors:
            errors_by_idx[idx] = item_errors

    return errors_by_idx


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
    errors_by_idx = validate_titles_individually(
        titles,
        channel_cfg,
        thumbnail_eyebrow=thumbnail_eyebrow,
        anchor_entities=anchor_entities,
        blueprint=blueprint,
        historical_card=historical_card,
        script_title=script_title,
    )
    errors: list[str] = []
    for idx in sorted(errors_by_idx):
        errors.extend(errors_by_idx[idx])
    return errors


def _extract_word_tokens(text: str) -> list[str]:
    """Extrae palabras reales ignorando separadores tipográficos (`·`, `|`, `-`, `—`, `/`)."""
    cleaned = _TYPOGRAPHIC_SEPARATOR_RE.sub(" ", text.strip().strip(_ENCLOSING_QUOTES))
    normalized = re.sub(r"_+", " ", cleaned)
    return _WORD_TOKEN_RE.findall(normalized)


def count_eyebrow_words(text: str) -> int:
    """Cuenta palabras en un eyebrow ignorando separadores tipográficos (`·`, `|`, `-`, `—`, `/`)."""
    return len(_extract_word_tokens(text))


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
    if channel_cfg.channel_mode == "confesiones_venganza":
        if _CONFESIONES_YEAR_OR_HIST_EYEBROW_RE.search(eyebrow or ""):
            errors.append(
                f"`thumbnail_eyebrow` ({eyebrow!r}) contiene fechas/años o ciudades históricas prohibidas en "
                "`confesiones_venganza`; usá únicamente 'HISTORIA DE REDDIT', 'KARMA INSTANTÁNEO' o 'ACTUALIZACIÓN FINAL'."
            )
        norm_eb = _strip_accents_meta(eyebrow)
        if not any(_strip_accents_meta(a) == norm_eb for a in CONFESIONES_ALLOWED_EYEBROWS):
            errors.append(
                f"`thumbnail_eyebrow` ({eyebrow!r}) debe ser una etiqueta válida del canal: "
                + ", ".join(repr(a) for a in CONFESIONES_ALLOWED_EYEBROWS)
                + "."
            )
        return errors

    max_eyebrow_words = (
        SLEEP_MAX_EYEBROW_WORDS
        if channel_cfg.channel_mode == "sleep_history"
        else MAX_EYEBROW_WORDS
    )
    word_count = count_eyebrow_words(eyebrow)
    if word_count < MIN_EYEBROW_WORDS:
        missing = MIN_EYEBROW_WORDS - word_count
        errors.append(
            f"`thumbnail_eyebrow` debe tener entre {MIN_EYEBROW_WORDS} y {max_eyebrow_words} palabras "
            f"(recibido: {word_count} en {eyebrow!r}; faltan {missing} palabra(s))."
        )
    elif word_count > max_eyebrow_words:
        excess = word_count - max_eyebrow_words
        errors.append(
            f"`thumbnail_eyebrow` debe tener entre {MIN_EYEBROW_WORDS} y {max_eyebrow_words} palabras "
            f"(recibido: {word_count} en {eyebrow!r}; sobran {excess} palabra(s))."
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

    if _has_dangling_eyebrow_ending(eyebrow):
        errors.append(
            f"`thumbnail_eyebrow` ({eyebrow!r}) parece truncado a mitad de una ciudad o frase; "
            "escribí el nombre completo del lugar sin cortarlo."
        )

    if is_spanish_language(channel_cfg.language):
        en_eyebrow_leaks = detect_residual_english_in_spanish_metadata(eyebrow)
        if en_eyebrow_leaks:
            errors.append(
                f"`thumbnail_eyebrow` ({eyebrow!r}) contiene palabras o marcadores en inglés "
                f"({', '.join(en_eyebrow_leaks[:5])}); usá español (ej. '1250 A. C. · GRECIA', 'EDAD DE BRONCE · CHIPRE')."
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
    language: str | None = None,
    channel_mode: str | None = None,
    script_facts: ScriptFacts | None = None,
) -> list[str]:
    """Valida determinísticamente `thumbnail_hook` (largo, lista negra, contradicciones y entidades ancla).

    Con `script_facts`, el hook se contrasta con el guion y no con las entidades ancla ni con el título del propio LLM.
    """
    errors: list[str] = []
    is_sleep = channel_mode == "sleep_history"
    is_confesiones = channel_mode == "confesiones_venganza"
    min_hook_words, max_hook_words = resolve_hook_word_limits(channel_mode)
    words = _extract_word_tokens(hook)
    if len(words) < min_hook_words:
        missing = min_hook_words - len(words)
        errors.append(
            f"`thumbnail_hook` debe tener entre {min_hook_words} y {max_hook_words} palabras "
            f"(recibido: {len(words)} en {hook!r}; faltan {missing} palabra(s))."
        )
    elif len(words) > max_hook_words:
        excess = len(words) - max_hook_words
        errors.append(
            f"`thumbnail_hook` debe tener entre {min_hook_words} y {max_hook_words} palabras "
            f"(recibido: {len(words)} en {hook!r}; sobran {excess} palabra(s))."
        )

    if is_confesiones:
        cut_reason = detect_incomplete_phrase(hook)
        if cut_reason:
            errors.append(f"`thumbnail_hook` ({hook!r}) está incompleto: {cut_reason}; cerrá la idea completa.")
        if script_facts is not None:
            errors.extend(hook_fact_errors(hook, script_facts, field=f"`thumbnail_hook` ({hook!r})"))
            if title and hook_repeats_title(hook, title):
                errors.append(
                    f"`thumbnail_hook` ({hook!r}) solo repite palabras del título ({title!r}); "
                    "aporta una consecuencia, una cifra o una reacción."
                )
        bad_spanish = detect_confession_title_bad_spanish(hook)
        if bad_spanish:
            errors.append(f"`thumbnail_hook` ({hook!r}) contiene palabras mal escritas ({', '.join(bad_spanish)}).")
        norm_conf_hook = _strip_accents_meta(hook)
        if norm_conf_hook in CONFESIONES_BANNED_ABSTRACT_HOOKS:
            errors.append(
                f"`thumbnail_hook` ({hook!r}) es demasiado genérico/abstracto; "
                f"usá un punchline concreto y emocional de {min_hook_words} a {max_hook_words} palabras con un hecho del guion."
            )
        if title and _strip_accents_meta(title) == norm_conf_hook:
            errors.append(
                f"`thumbnail_hook` ({hook!r}) repite literalmente el título del video; debe complementarlo con {min_hook_words} a {max_hook_words} palabras de impacto."
            )
        if title and _hook_repeats_title_opening(hook, title):
            errors.append(
                f"`thumbnail_hook` ({hook!r}) repite el inicio literal del título ({title!r}); usá un punchline visual complementario."
            )

    if is_sleep:
        if _has_hyphenated_compound(hook):
            errors.append(
                f"`thumbnail_hook` ({hook!r}) contiene guiones compuestos (ej. `Rain-Slicked`), "
                "prohibidos en `sleep_history`; usá 2–3 palabras cortas simples."
            )
        if title and _hook_repeats_title_opening(hook, title):
            errors.append(
                f"`thumbnail_hook` ({hook!r}) repite las primeras 2–3 palabras literales del título #1 "
                f"({title!r}); debe aportar un ángulo visual/sensorial complementario."
            )
        sleep_clickbait = _SLEEP_FORBIDDEN_CLICKBAIT_RE.search(hook)
        if sleep_clickbait:
            errors.append(
                f"`thumbnail_hook` ({hook!r}) contiene la palabra de suspenso/clickbait "
                f"{sleep_clickbait.group(0)!r}, prohibida en `sleep_history`."
            )

    if language and is_spanish_language(language):
        en_hook_leaks = detect_residual_english_in_spanish_metadata(
            hook,
            allowed_proper_nouns=anchor_entities or (),
        )
        if en_hook_leaks:
            errors.append(
                f"`thumbnail_hook` ({hook!r}) contiene palabras residuales en inglés "
                f"({', '.join(en_hook_leaks[:5])}); escribí {min_hook_words} a {max_hook_words} palabras en español"
                + ("." if is_confesiones else " (ej. 'TODO COLAPSÓ', 'SIN EXPLICACIÓN').")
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

    if script_facts is not None:
        return errors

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


def _sanitize_title_middots(title: str) -> str:
    """Reemplaza patrones con punto medio (`·`/`•`) en un título por separadores válidos (`:` o `—`)."""
    cleaned = " ".join(title.strip().split())
    if not cleaned or not _TITLE_META_MIDDOT_RE.search(cleaned):
        return cleaned

    parts = [part.strip(" :—–-·•") for part in re.split(r"\s*[·•]\s*", cleaned) if part.strip(" :—–-·•")]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]

    # Si algún fragmento ya usa `:`, evitar dobles `:` y unir con ` — `.
    if any(":" in part for part in parts):
        rebuilt = " — ".join(parts)
    elif len(parts) == 2:
        rebuilt = f"{parts[0]}: {parts[1]}"
    else:
        rebuilt = f"{parts[0]}: {parts[1]} — " + " — ".join(parts[2:])

    return " ".join(rebuilt.strip(" :—–-·•").split())


def _truncate_title_cleanly(title: str, max_chars: int = MAX_YOUTUBE_TITLE_CHARS) -> str:
    """Recorta un título por límite de palabra sin cortar palabras a la mitad ni perder `| Sleep History`."""
    cleaned = " ".join(title.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned

    suffix = ""
    base = cleaned
    m_es_sleep = re.search(r"\|\s*(?:historia(?:s)?\s+para\s+dormir|relatos?\s+para\s+dormir)\s*$", cleaned, re.IGNORECASE)
    if _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(cleaned):
        suffix = f" {_SLEEP_BEDTIME_HISTORY_SUFFIX}"
        base = _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.sub("", cleaned).strip(" |-—–:")
    elif _SLEEP_HISTORY_SUFFIX_RE.search(cleaned):
        suffix = f" {_SLEEP_HISTORY_SUFFIX}"
        base = _SLEEP_HISTORY_SUFFIX_RE.sub("", cleaned).strip(" |-—–:")
    elif m_es_sleep:
        suffix = f" {m_es_sleep.group(0).strip()}"
        base = cleaned[: m_es_sleep.start()].strip(" |-—–:")

    budget = max(12, max_chars - len(suffix))
    words = base.split()
    kept: list[str] = []
    for word in words:
        candidate = " ".join([*kept, word])
        if len(candidate) > budget:
            break
        kept.append(word)

    while len(kept) > 2 and kept[-1].rstrip(_TRAILING_HOOK_PUNCT).casefold() in _TRAILING_CONNECTORS:
        kept.pop()

    trimmed = " ".join(kept).rstrip(" :—–-·•,;") if kept else base[:budget].rstrip()
    return f"{trimmed}{suffix}".strip()


def _sanitize_package_output_after_retry(
    candidate: PackageMetadataLLMOutput,
    *,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    story_bible: StoryBible | None = None,
    script_title: str = "",
) -> PackageMetadataLLMOutput:
    """Sanitiza automáticamente límites de longitud/formato en `PackageMetadataLLMOutput` tras agotar reintento.

    Corrige violaciones mecánicas frecuentes de LLMs locales (títulos con `·`, hooks de 1 palabra o >4 palabras,
    eyebrows fuera de rango o sin fecha verificada, subtítulos de ensayo en títulos documentales
    o entidades ancla vacías) preservando el rechazo estricto de clichés prohibidos y contradicciones factuales.
    """
    logger = get_logger(__name__)
    updates: dict[str, Any] = {}
    effective_story_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)

    # 1. `thumbnail_eyebrow`: compactar determinísticamente (2–5 palabras, o 2–3 en `sleep_history`) antes de fallar el job
    is_sleep = channel_cfg.channel_mode == "sleep_history"
    eyebrow_max_words = SLEEP_MAX_EYEBROW_WORDS if is_sleep else MAX_EYEBROW_WORDS
    eyebrow_errors = validate_thumbnail_eyebrow(
        candidate.thumbnail_eyebrow,
        channel_cfg,
        historical_card=historical_card,
    )
    if eyebrow_errors:
        eyebrow_candidates: list[str] = []
        compacted = compact_thumbnail_eyebrow(
            candidate.thumbnail_eyebrow,
            story_bible=effective_story_bible,
            historical_card=historical_card,
            blueprint=blueprint,
            script_title=script_title or candidate.title,
            language=channel_cfg.language,
            max_words=eyebrow_max_words,
        )
        if compacted:
            eyebrow_candidates.append(compacted)
        if historical_card is not None:
            hc_eyebrow = build_historical_eyebrow(historical_card, max_words=eyebrow_max_words)
            if hc_eyebrow:
                eyebrow_candidates.append(hc_eyebrow)
        if effective_story_bible is not None:
            sb_eyebrow = build_story_bible_eyebrow(effective_story_bible, language=channel_cfg.language)
            if sb_eyebrow:
                eyebrow_candidates.append(sb_eyebrow)
        if blueprint is not None and blueprint.era_and_setting.strip():
            era_trimmed = _truncate_eyebrow_safely(blueprint.era_and_setting, min(IDEAL_MAX_EYEBROW_WORDS, eyebrow_max_words))
            if era_trimmed:
                eyebrow_candidates.append(era_trimmed)
        title_trimmed = _truncate_eyebrow_safely(script_title or candidate.title, min(IDEAL_MAX_EYEBROW_WORDS, eyebrow_max_words))
        if title_trimmed:
            eyebrow_candidates.append(title_trimmed)

        fallback_eyebrow = ""
        for cand in eyebrow_candidates:
            if not validate_thumbnail_eyebrow(cand, channel_cfg, historical_card=historical_card):
                fallback_eyebrow = cand
                break
        if not fallback_eyebrow:
            # Si la única discrepancia fue con `historical_card` pero el eyebrow compactado/Story Bible es válido en largo/formato:
            for cand in eyebrow_candidates:
                if not validate_thumbnail_eyebrow(cand, channel_cfg, historical_card=None):
                    fallback_eyebrow = cand
                    break

        if fallback_eyebrow:
            logger.warning(
                "Compactando/sanitizando `thumbnail_eyebrow` tras reintento (sin abortar `package`): %r -> %r",
                candidate.thumbnail_eyebrow,
                fallback_eyebrow,
            )
            updates["thumbnail_eyebrow"] = fallback_eyebrow

    effective_eyebrow = str(updates.get("thumbnail_eyebrow", candidate.thumbnail_eyebrow))
    norm_effective_eyebrow = _normalize_match_text(effective_eyebrow)

    # 2. Títulos: reemplazar `·` por separador válido (`:` o `—`), limpiar modo y validar longitud y unicidad.
    is_pre_auto = _is_pre_automobile_era(
        candidate.title,
        script_title,
        blueprint=blueprint,
        historical_card=historical_card,
    )

    def _clean_title_for_mode(raw: str, *, slot_idx: int = 0) -> str:
        text = _sanitize_title_middots(raw)
        if channel_cfg.channel_mode == "archive_documentary":
            text = sanitize_documentary_title_suffix(text, language=channel_cfg.language, index=slot_idx)
            text = _ESSAY_DOCUMENTARY_TITLE_RE.sub("", text).strip(" :-—–")
            text = _strip_trailing_dash_year_range(text)
            return _truncate_title_cleanly(text, MAX_YOUTUBE_TITLE_CHARS)
        if channel_cfg.channel_mode == "sleep_history":
            if not is_spanish_language(channel_cfg.language):
                text = _fix_sleep_unidiomatic_english_title(text)
                if is_pre_auto:
                    text = _SLEEP_PRE_AUTO_DRIVE_RE.sub("Carriage Ride", text)
            text = _ensure_sleep_history_suffix(text, language=channel_cfg.language)
            return _truncate_title_cleanly(text, SLEEP_TITLE_MAX_CHARS)
        return _truncate_title_cleanly(text, MAX_YOUTUBE_TITLE_CHARS)

    def _rebuild_unique_title(base_seed: str, seen_keys: set[str], slot_idx: int) -> str:
        subject = _sanitize_title_middots(script_title or (blueprint.working_topic if blueprint is not None else "") or base_seed)
        subject = _strip_sleep_history_suffix(subject).strip(" :-—–") or "The Quiet Night"
        if channel_cfg.channel_mode == "sleep_history":
            if channel_cfg.language.strip().lower().startswith("es"):
                templates = (
                    f"Una Noche Tranquila en {subject} | Historia para Dormir",
                    f"Viaje Nocturno por {subject} | Historia para Dormir",
                    f"Lluvia Suave en {subject} | Historia para Dormir",
                    f"Luz de Farol en {subject} | Historia para Dormir",
                    f"Horas Serenas en {subject} | Historia para Dormir",
                )
            else:
                templates = (
                    f"A Quiet Rainy Night in {subject} | Sleep History",
                    f"A Slow Evening Journey in {subject} | Bedtime History",
                    f"Soft Lantern Light Across {subject} | Sleep History",
                    f"Calm Midnight Hours in {subject} | Bedtime History",
                    f"Drifting Through Evening in {subject} | Sleep History",
                )
        elif channel_cfg.language.strip().lower().startswith("es"):
            templates = (
                f"El Misterio de {subject}",
                f"Qué Pasó Realmente en {subject}",
                f"El Caso Sin Resolver: {subject}",
                f"La Historia Real de {subject}",
                f"Secretos de {subject}",
            )
        else:
            templates = (
                f"The Unsolved Mystery of {subject} | Unexplained Mystery",
                f"What Really Happened in {subject}? | Dark History",
                f"The Untold Case of {subject} | Historical Archive",
                f"Inside the {subject} Mystery | Dark History",
                f"The Real Story Behind {subject} | Unexplained Mystery",
            )
        for offset in range(len(templates)):
            rebuilt = _clean_title_for_mode(templates[(slot_idx + offset) % len(templates)], slot_idx=slot_idx)
            key = rebuilt.casefold()
            if rebuilt and key not in seen_keys and _normalize_match_text(_strip_sleep_history_suffix(rebuilt)) != norm_effective_eyebrow:
                return rebuilt
        return _clean_title_for_mode(f"{subject} ({slot_idx + 1})")

    seen_titles: set[str] = set()
    fixed_title = _clean_title_for_mode(candidate.title, slot_idx=0)
    if (
        not fixed_title
        or _normalize_match_text(_SLEEP_HISTORY_SUFFIX_RE.sub("", fixed_title)) == norm_effective_eyebrow
    ):
        fixed_title = _rebuild_unique_title(candidate.title, seen_titles, 0)
    seen_titles.add(fixed_title.casefold())
    if fixed_title != candidate.title:
        logger.warning("Sanitizando título principal tras reintento: %r -> %r", candidate.title, fixed_title)
        updates["title"] = fixed_title

    fixed_variants: list[str] = []
    variants_changed = False
    for idx, variant in enumerate(candidate.title_variants, start=1):
        cleaned_v = _clean_title_for_mode(variant, slot_idx=idx)
        if (
            not cleaned_v
            or cleaned_v.casefold() in seen_titles
            or _normalize_match_text(_SLEEP_HISTORY_SUFFIX_RE.sub("", cleaned_v)) == norm_effective_eyebrow
        ):
            cleaned_v = _rebuild_unique_title(variant, seen_titles, idx)
        seen_titles.add(cleaned_v.casefold())
        if cleaned_v != variant:
            variants_changed = True
            logger.warning("Sanitizando variante de título #%d tras reintento: %r -> %r", idx, variant, cleaned_v)
        fixed_variants.append(cleaned_v)
    if variants_changed:
        updates["title_variants"] = fixed_variants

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

    # 4. `thumbnail_hook`: corregir longitud y reglas mecánicas de `sleep_history`, sin ocultar clichés prohibidos
    hook_words = _extract_word_tokens(candidate.thumbnail_hook)
    is_confesiones = channel_cfg.channel_mode == "confesiones_venganza"
    min_hook_w, max_hook_w = resolve_hook_word_limits(channel_cfg.channel_mode)
    effective_title = str(updates.get("title", candidate.title))
    norm_hook_check = _normalize_match_text(candidate.thumbnail_hook)
    norm_hook_check_no_apos = norm_hook_check.replace("'", "")
    is_blacklisted_hook = any(
        _normalize_match_text(b) in norm_hook_check
        or _normalize_match_text(b).replace("'", "") in norm_hook_check_no_apos
        for b in BLACKLISTED_THUMBNAIL_HOOKS
    )
    needs_hook_fix = (
        len(hook_words) < min_hook_w
        or len(hook_words) > max_hook_w
        or (is_confesiones and _hook_repeats_title_opening(candidate.thumbnail_hook, effective_title))
        or (
            is_sleep
            and not is_blacklisted_hook
            and (
                _has_hyphenated_compound(candidate.thumbnail_hook)
                or _hook_repeats_title_opening(candidate.thumbnail_hook, effective_title)
                or bool(_SLEEP_FORBIDDEN_CLICKBAIT_RE.search(candidate.thumbnail_hook))
            )
        )
    )
    if needs_hook_fix and not is_blacklisted_hook:
        sanitized = sanitize_thumbnail_hook(candidate.thumbnail_hook, channel_mode=channel_cfg.channel_mode)
        if is_sleep:
            sanitized_ok = (
                MIN_HOOK_WORDS <= len(_extract_word_tokens(sanitized)) <= SLEEP_MAX_HOOK_WORDS
                and not _has_hyphenated_compound(sanitized)
                and not _hook_repeats_title_opening(sanitized, effective_title)
                and not _SLEEP_FORBIDDEN_CLICKBAIT_RE.search(sanitized)
            )
        else:
            sanitized_ok = _is_valid_hook_length(sanitized, channel_mode=channel_cfg.channel_mode) and not (
                is_confesiones and _hook_repeats_title_opening(sanitized, effective_title)
            )
        if sanitized_ok:
            replacement_hook = sanitized
        else:
            derived_hooks = normalize_thumbnail_hooks(
                [],
                title_options=[effective_title, *updates.get("title_variants", candidate.title_variants)],
                story_title=script_title,
                language=channel_cfg.language,
                count=1,
                eyebrow=effective_eyebrow,
                historical_card=historical_card,
                channel_mode=channel_cfg.channel_mode,
            )
            replacement_hook = derived_hooks[0] if derived_hooks else candidate.thumbnail_hook
        if replacement_hook != candidate.thumbnail_hook:
            logger.warning(
                "Sanitizando `thumbnail_hook` fuera de límite tras reintento: %r -> %r",
                candidate.thumbnail_hook,
                replacement_hook,
            )
            updates["thumbnail_hook"] = replacement_hook

    # 5. `description` en `sleep_history`: reparar locomoción contradictoria o conteo de oraciones tras reintento
    if is_sleep and validate_sleep_description(
        candidate.description,
        channel_cfg,
        is_pre_automobile=is_pre_auto,
    ):
        repaired_desc = _sanitize_sleep_description(
            candidate.description,
            language=channel_cfg.language,
            is_pre_automobile=is_pre_auto,
        )
        if repaired_desc != candidate.description:
            logger.warning(
                "Sanitizando `description` en `sleep_history` tras reintento."
            )
            updates["description"] = repaired_desc

    return candidate.model_copy(update=updates) if updates else candidate


def _extract_base_subject_parts(
    *,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    script_title: str = "",
) -> tuple[str, str, str]:
    """Extrae `(subject, location, year)` limpios del episodio para plantillas deterministas de título."""
    subject = ""
    for raw_subj in (
        blueprint.working_topic if blueprint is not None else "",
        script_title,
        historical_card.real_entities[0].name if (historical_card is not None and historical_card.real_entities) else "",
        blueprint.fact_sheet.entities[0].name if (blueprint is not None and blueprint.fact_sheet.entities) else "",
        historical_card.specific_location if historical_card is not None else "",
    ):
        cleaned = _sanitize_title_middots(raw_subj or "")
        cleaned = _SLEEP_HISTORY_SUFFIX_RE.sub("", cleaned).strip(" :-—–|")
        if cleaned and _significant_entity_tokens(cleaned):
            subject = cleaned
            break

    location = ""
    raw_loc = ""
    if historical_card is not None and historical_card.specific_location.strip():
        raw_loc = historical_card.specific_location.strip()
    elif blueprint is not None and blueprint.fact_sheet.exact_location and blueprint.fact_sheet.exact_location.strip():
        raw_loc = blueprint.fact_sheet.exact_location.strip()
    elif blueprint is not None and blueprint.era_and_setting.strip():
        raw_loc = blueprint.era_and_setting.strip()
    if raw_loc:
        loc_part = raw_loc.split(",")[0].strip(" :-—–·•")
        loc_part = _FOUR_DIGIT_YEAR_RE.sub("", loc_part).strip(" ,:-—–·•")
        if loc_part and _significant_entity_tokens(loc_part):
            location = loc_part

    year = ""
    for raw_date in (
        historical_card.thumbnail_date_label if historical_card is not None else "",
        historical_card.exact_period if historical_card is not None else "",
        blueprint.era_and_setting if blueprint is not None else "",
        blueprint.fact_sheet.key_dates[0].date if (blueprint is not None and blueprint.fact_sheet.key_dates) else "",
        script_title,
    ):
        match = _FOUR_DIGIT_YEAR_RE.search(raw_date or "")
        if match:
            year = match.group(1)
            break

    return subject, location, year


def _generate_deterministic_fallback_titles(
    *,
    subject: str,
    location: str,
    year: str,
    channel_cfg: ChannelConfig,
    existing_titles: list[str],
    target_count: int = 5,
    thumbnail_eyebrow: str = "",
) -> list[str]:
    """Completa títulos faltantes con plantillas limpias usando sujeto, lugar y año (sin `·`)."""
    if not subject:
        return list(existing_titles)

    clean_subject = _sanitize_title_middots(subject)
    clean_subject = _SLEEP_HISTORY_SUFFIX_RE.sub("", clean_subject).strip(" :-—–|")
    subject_no_article = re.sub(r"^(?:the|a|an|el|la|los|las)\s+", "", clean_subject, flags=re.IGNORECASE).strip() or clean_subject
    norm_subject = normalize_entity_text(clean_subject)
    norm_eyebrow = normalize_entity_text(thumbnail_eyebrow) if thumbnail_eyebrow else ""

    has_year_in_subject = bool(year and year in clean_subject)
    has_loc_in_subject = bool(location and normalize_entity_text(location) in norm_subject)

    if channel_cfg.channel_mode == "sleep_history":
        clean_loc = _fix_sleep_unidiomatic_english_title(location) if location else ""
        if channel_cfg.language.strip().lower().startswith("es"):
            raw_templates = [
                f"Una Noche Tranquila en {subject_no_article} | Historia para Dormir",
                f"Viaje Nocturno por {subject_no_article} | Historia para Dormir",
                f"Lluvia Suave Sobre {subject_no_article} | Historia para Dormir",
                f"Luz de Farol en {subject_no_article} | Historia para Dormir",
                f"Horas de Calma en {subject_no_article} | Historia para Dormir",
            ]
        else:
            place_label = clean_loc or subject_no_article
            era_prefix = f"{year} " if (year and year not in place_label) else ""
            raw_templates = [
                f"A Rainy Night in {era_prefix}{place_label} | Sleep History",
                f"A Quiet Evening Journey Through {era_prefix}{place_label} | Bedtime History",
                f"Soft Lantern Light Across {era_prefix}{place_label} | Sleep History",
                f"Slow Midnight Hours in {era_prefix}{place_label} | Bedtime History",
                f"A Peaceful Night Walk in {era_prefix}{place_label} | Sleep History",
                f"Gentle Rain and Quiet Roads in {place_label} | Sleep History",
                f"Drifting to Sleep in {era_prefix}{subject_no_article} | Bedtime History",
            ]
    elif channel_cfg.language.strip().lower().startswith("es"):
        raw_templates: list[str] = []
        if year and location and not has_year_in_subject and not has_loc_in_subject:
            raw_templates.append(f"El Misterio de {subject_no_article} en {location} ({year})")
        if location and not has_loc_in_subject:
            raw_templates.append(f"Qué Pasó Realmente con {subject_no_article} en {location}")
        if year and not has_year_in_subject:
            raw_templates.append(f"{year}: El Caso Sin Resolver de {subject_no_article}")
        raw_templates.extend(
            [
                f"El Misterio Sin Resolver de {subject_no_article}",
                f"Qué Pasó Realmente en {subject_no_article}",
                f"La Historia Real Detrás de {subject_no_article}",
                f"El Caso Olvidado de {subject_no_article}",
                f"Secretos de {subject_no_article}",
            ]
        )
    else:
        raw_templates = []
        if year and location and not has_year_in_subject and not has_loc_in_subject:
            raw_templates.append(f"The {year} {subject_no_article} Mystery in {location}")
        if location and not has_loc_in_subject:
            raw_templates.append(f"What Really Happened in {location}: {clean_subject}")
        if year and not has_year_in_subject:
            raw_templates.append(f"{year}: The Unsolved Case of {subject_no_article}")
        raw_templates.extend(
            [
                f"What Really Happened During the {subject_no_article}?",
                f"Inside the Unsolved {subject_no_article}",
                f"The Real Story Behind {clean_subject}",
                f"Why the {subject_no_article} Remains Unsolved",
                f"The Untold Case of {subject_no_article}",
            ]
        )

    result: list[str] = list(existing_titles)
    seen: set[str] = {normalize_entity_text(_SLEEP_HISTORY_SUFFIX_RE.sub("", t)) for t in result}

    for tmpl in raw_templates:
        if len(result) >= target_count:
            break
        candidate = _sanitize_title_middots(tmpl)
        if channel_cfg.channel_mode == "archive_documentary":
            candidate = _ESSAY_DOCUMENTARY_TITLE_RE.sub("", candidate).strip(" :-—–")
            candidate = _strip_trailing_dash_year_range(candidate)
        elif channel_cfg.channel_mode == "sleep_history":
            candidate = _fix_sleep_unidiomatic_english_title(candidate)
            candidate = _ensure_sleep_history_suffix(candidate, language=channel_cfg.language)
            candidate = _truncate_title_cleanly(candidate, SLEEP_TITLE_MAX_CHARS)
            if len(candidate) < SLEEP_TITLE_MIN_CHARS:
                base_part = _strip_sleep_history_suffix(candidate)
                suf = _SLEEP_BEDTIME_HISTORY_SUFFIX if _SLEEP_BEDTIME_HISTORY_SUFFIX_RE.search(candidate) else _sleep_history_suffix_for_language(channel_cfg.language)
                padded = f"A Calm Evening in {base_part} {suf}"
                if SLEEP_TITLE_MIN_CHARS <= len(padded) <= SLEEP_TITLE_MAX_CHARS:
                    candidate = padded
        else:
            candidate = _truncate_title_cleanly(candidate, MAX_YOUTUBE_TITLE_CHARS)
        if not candidate or "·" in candidate or "•" in candidate:
            continue
        norm_cand = normalize_entity_text(_SLEEP_HISTORY_SUFFIX_RE.sub("", candidate))
        if not norm_cand or norm_cand in seen or (norm_eyebrow and norm_cand == norm_eyebrow):
            continue
        seen.add(norm_cand)
        result.append(candidate)

    return result[:target_count]


def _build_retry_user_prompt(
    *,
    prompts_dir: Path,
    all_titles: list[str],
    title_errors_by_idx: dict[int, list[str]],
    other_errors: list[str],
    allowed_entities: list[str],
    rejected_eyebrow: str | None = None,
    eyebrow_errors: list[str] | None = None,
    rejected_hook: str | None = None,
    hook_errors: list[str] | None = None,
    language: str = "en",
    channel_mode: str = "archive_documentary",
    script_facts: ScriptFacts | None = None,
) -> str:
    """Construye el prompt de reintento desde `prompts/04_package_metadata_retry*.md`, guiando solo campos inválidos."""
    all_violations: list[str] = []
    for idx in sorted(title_errors_by_idx):
        all_violations.extend(title_errors_by_idx[idx])
    all_violations.extend(other_errors)
    violations_block = "\n".join(f"- {v}" for v in all_violations)

    is_sleep = channel_mode == "sleep_history"
    max_eyebrow_w = SLEEP_MAX_EYEBROW_WORDS if is_sleep else MAX_EYEBROW_WORDS
    min_hook_w, max_hook_w = resolve_hook_word_limits(channel_mode)

    guided_lines: list[str] = []
    if eyebrow_errors and rejected_eyebrow is not None:
        ew_count = count_eyebrow_words(rejected_eyebrow)
        delta_note = ""
        if ew_count > max_eyebrow_w:
            delta_note = f" (sobran {ew_count - max_eyebrow_w} palabra(s); objetivo: {MIN_EYEBROW_WORDS} a {max_eyebrow_w} palabras)"
        elif ew_count < MIN_EYEBROW_WORDS:
            delta_note = f" (faltan {MIN_EYEBROW_WORDS - ew_count} palabra(s); objetivo: {MIN_EYEBROW_WORDS} a {max_eyebrow_w} palabras)"
        guided_lines.append(
            f"- Campo inválido `thumbnail_eyebrow`: valor rechazado={rejected_eyebrow!r} "
            f"({ew_count} palabras{delta_note}). Motivo: {'; '.join(eyebrow_errors)}"
        )
    if hook_errors and rejected_hook is not None:
        hw_count = len(_extract_word_tokens(rejected_hook))
        delta_note = ""
        if hw_count > max_hook_w:
            delta_note = f" (sobran {hw_count - max_hook_w} palabra(s); objetivo: {min_hook_w} a {max_hook_w} palabras)"
        elif hw_count < min_hook_w:
            delta_note = f" (faltan {min_hook_w - hw_count} palabra(s); objetivo: {min_hook_w} a {max_hook_w} palabras)"
        guided_lines.append(
            f"- Campo inválido `thumbnail_hook`: valor rechazado={rejected_hook!r} "
            f"({hw_count} palabras{delta_note}). Motivo: {'; '.join(hook_errors)}"
        )

    invalid_fields_guidance = ""
    if guided_lines:
        invalid_fields_guidance = (
            "DETALLE DE CAMPOS INVÁLIDOS A REESCRIBIR (reescribí SOLO estos campos y conservá intactos los demás):\n"
            + "\n".join(guided_lines)
            + "\n"
        )

    valid_indices = [i for i in range(len(all_titles)) if i not in title_errors_by_idx]
    invalid_indices = sorted(title_errors_by_idx)

    partial_lines: list[str] = []
    if invalid_indices and valid_indices:
        partial_lines.append("REPARACIÓN PARCIAL DE TÍTULOS (regenerá SOLO los títulos inválidos):")
        partial_lines.append("Títulos VÁLIDOS que debés CONSERVAR intactos en su misma posición:")
        for i in valid_indices:
            slot_name = "title" if i == 0 else f"title_variants[{i - 1}]"
            partial_lines.append(f"  - #{i + 1} ({slot_name}): {all_titles[i]!r}")
        partial_lines.append("Títulos INVÁLIDOS que debés REGENERAR (solo estos):")
        for i in invalid_indices:
            slot_name = "title" if i == 0 else f"title_variants[{i - 1}]"
            reasons = "; ".join(title_errors_by_idx[i])
            partial_lines.append(f"  - #{i + 1} ({slot_name}): {all_titles[i]!r} -> Motivo: {reasons}")
    partial_title_instructions = "\n".join(partial_lines)

    allowed_entities_block = ""
    if invalid_indices and allowed_entities:
        allowed_entities_block = (
            "Entidades/lugares permitidos que podés mencionar en los títulos:\n- "
            + ", ".join(allowed_entities)
            + "\n"
        )

    if channel_mode == "confesiones_venganza" and (
        prompts_dir / _resolve_localized_prompt_file(prompts_dir, PROMPT_PACKAGING_METADATA_RETRY_CONFESIONES, language)
    ).is_file():
        retry_prompt_filename = PROMPT_PACKAGING_METADATA_RETRY_CONFESIONES
    elif is_sleep and (
        prompts_dir / _resolve_localized_prompt_file(prompts_dir, PROMPT_PACKAGING_METADATA_RETRY_SLEEP, language)
    ).is_file():
        retry_prompt_filename = PROMPT_PACKAGING_METADATA_RETRY_SLEEP
    else:
        retry_prompt_filename = PROMPT_PACKAGING_METADATA_RETRY
    retry_template_path = prompts_dir / _resolve_localized_prompt_file(
        prompts_dir, retry_prompt_filename, language
    )
    if retry_template_path.is_file():
        return _render_prompt(
            prompts_dir,
            retry_prompt_filename,
            language=language,
            violations_block=violations_block,
            invalid_fields_guidance=invalid_fields_guidance,
            partial_title_instructions=partial_title_instructions,
            allowed_entities_block=allowed_entities_block,
            **(script_facts_prompt_vars(script_facts) if script_facts is not None else {}),
        )

    return (
        f"Tu respuesta anterior violó estas reglas obligatorias:\n{violations_block}\n"
        f"{invalid_fields_guidance}{partial_title_instructions}\n{allowed_entities_block}"
        "Reescribí únicamente los campos inválidos y devolvé el JSON válido completo."
    )


def _merge_partial_repaired_titles(
    candidate: PackageMetadataLLMOutput,
    *,
    first_attempt_valid_titles: dict[int, str],
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None,
    historical_card: HistoricalCard | None,
    script_title: str,
    script_facts: ScriptFacts | None = None,
) -> PackageMetadataLLMOutput:
    """Preserva los títulos que ya pasaron en el intento 1 si el reintento los dañó accidentalmente."""
    if not first_attempt_valid_titles:
        return candidate
    current_titles = [candidate.title, *candidate.title_variants]
    current_errors = validate_titles_individually(
        current_titles,
        channel_cfg,
        thumbnail_eyebrow=candidate.thumbnail_eyebrow,
        anchor_entities=candidate.thumbnail_anchor_entities,
        blueprint=blueprint,
        historical_card=historical_card,
        script_title=script_title,
        script_facts=script_facts,
    )
    merged = list(current_titles)
    changed = False
    for idx, prev_valid in first_attempt_valid_titles.items():
        if idx < len(merged) and idx in current_errors:
            merged[idx] = prev_valid
            changed = True
    if not changed:
        return candidate
    return candidate.model_copy(update={"title": merged[0], "title_variants": merged[1:]})


def _recover_titles_with_deterministic_fallback(
    candidate: PackageMetadataLLMOutput,
    *,
    job_id: str,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None,
    historical_card: HistoricalCard | None,
    script_title: str,
) -> PackageMetadataLLMOutput:
    """Descarta títulos inválidos tras el reintento y completa los faltantes con plantillas limpias.

    - Si hay >= 3 títulos válidos, descarta los inválidos y completa los faltantes con plantillas limpias
      usando sujeto, lugar y año (sin `·`), logueando WARNING.
    - Si hay < 3 títulos válidos pero existe al menos 1 título recuperable o un sujeto/tema base,
      también recupera completando con plantillas limpias y loguea WARNING.
    - Solo deja los errores sin recuperar (para abortar con código 1) si hay 0 títulos recuperables
      y ni siquiera existe sujeto/tema base.
    """
    logger = get_logger(__name__)
    all_titles = [candidate.title, *candidate.title_variants]
    title_errors = validate_titles_individually(
        all_titles,
        channel_cfg,
        thumbnail_eyebrow=candidate.thumbnail_eyebrow,
        anchor_entities=candidate.thumbnail_anchor_entities,
        blueprint=blueprint,
        historical_card=historical_card,
        script_title=script_title,
    )
    if not title_errors:
        return candidate

    valid_titles = [t for i, t in enumerate(all_titles) if i not in title_errors]
    subject, location, year = _extract_base_subject_parts(
        blueprint=blueprint,
        historical_card=historical_card,
        script_title=script_title,
    )

    if not valid_titles and not subject:
        return candidate

    invalid_count = len(all_titles) - len(valid_titles)
    logger.warning(
        "Job %s: %d/%d título(s) inválido(s) descartado(s) tras reintento (%d válidos conservados); "
        "completando faltantes con generador determinista (subject=%r, location=%r, year=%r).",
        job_id,
        invalid_count,
        len(all_titles),
        len(valid_titles),
        subject,
        location,
        year,
    )

    target_total = max(5, len(all_titles))
    if subject:
        repaired_titles = _generate_deterministic_fallback_titles(
            subject=subject,
            location=location,
            year=year,
            channel_cfg=channel_cfg,
            existing_titles=valid_titles,
            target_count=target_total,
            thumbnail_eyebrow=candidate.thumbnail_eyebrow,
        )
    else:
        repaired_titles = list(valid_titles)

    # Asegurar mínimo 3 títulos (1 `title` + 2..4 `title_variants`) para `PackageMetadataLLMOutput`
    base_idx = 0
    while len(repaired_titles) < 3 and valid_titles:
        repaired_titles.append(valid_titles[base_idx % len(valid_titles)])
        base_idx += 1

    if len(repaired_titles) < 3:
        return candidate

    return candidate.model_copy(
        update={
            "title": repaired_titles[0],
            "title_variants": repaired_titles[1:5],
        }
    )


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
            language=channel_cfg.language,
            channel_mode=channel_cfg.channel_mode,
        )
    )
    if channel_cfg.channel_mode == "sleep_history":
        is_pre_auto = _is_pre_automobile_era(
            output.title,
            script_title,
            blueprint=blueprint,
            historical_card=historical_card,
        )
        errors.extend(
            validate_sleep_description(
                output.description,
                channel_cfg,
                is_pre_automobile=is_pre_auto,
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
    def _validate_and_sync_hooks(self, info: ValidationInfo) -> MetadataLLMOutput:
        channel_mode = (info.context or {}).get("channel_mode")
        cleaned_hooks: list[str] = []
        seen: set[str] = set()
        for raw in self.thumbnail_hooks:
            cleaned = sanitize_thumbnail_hook(raw, channel_mode=channel_mode)
            if _is_valid_hook_length(cleaned, channel_mode=channel_mode):
                key = cleaned.casefold()
                if key not in seen:
                    seen.add(key)
                    cleaned_hooks.append(cleaned)
                    if len(cleaned_hooks) >= EXPECTED_THUMBNAIL_HOOKS:
                        break

        if self.thumbnail_hook is not None:
            try:
                validated_primary = _validate_thumbnail_hook(self.thumbnail_hook, channel_mode=channel_mode)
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
                min_words, max_words = _sanitized_hook_limits(channel_mode)
                raise ValueError(
                    f"Se requiere al menos un hook válido ({min_words}–{max_words} palabras) en `thumbnail_hooks` o `thumbnail_hook`."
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
    return t("labels.chapter_intro", language), t("labels.chapter_part", language)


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
    # El título leído sobre la tarjeta pertenece al primer capítulo: no abre uno propio de pocos segundos.
    spoken_intro_sec = (
        audio_manifest.scene_timings[0].start_ms // 1000
        if audio_manifest.title_intro_end_ms and audio_manifest.scene_timings
        else 0
    )

    from src.script_guards import is_unnatural_or_ungrammatical_chapter_title

    # Extraer años del título principal del script para filtrar capítulos con años absurdos/inconsistentes
    script_years = [int(y) for y in re.findall(r"\b(1\d{3}|20\d{2})\b", script.title or "")]

    titled_chapters: list[Chapter] = []
    for scene in script.scenes:
        if not scene.chapter_title or not scene.chapter_title.strip():
            continue
        timing = timing_by_scene.get(scene.scene_id)
        if timing is None:
            continue
        start_sec = timing.start_ms // 1000
        if start_sec <= spoken_intro_sec:
            start_sec = 0
        title = scene.chapter_title.strip()
        bad_ch_reason = is_unnatural_or_ungrammatical_chapter_title(
            title,
            event_years=script_years or None,
        )
        if bad_ch_reason and (
            "internal/generic record" in bad_ch_reason
            or "inconsistent year" in bad_ch_reason
            or "future year" in bad_ch_reason
        ):
            continue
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


CONFESIONES_GAMEPLAY_CREDIT_LINE = "Gameplay de fondo: Orbital - No Copyright Gameplay"


def load_music_credits(music_dir: str | Path | None) -> dict[str, str]:
    """Lee `credits.json` dentro de la carpeta de música del canal (ej. `assets/music/confesiones/credits.json`)."""
    if not music_dir:
        return {}
    credits_path = Path(music_dir) / "credits.json"
    if not credits_path.is_file():
        return {}
    try:
        raw = json.loads(credits_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if str(k).strip() and str(v).strip()
    }


def append_confesiones_credits_to_description(
    description: str,
    *,
    selected_music_file: str | None = None,
    music_dir: str | Path | None = None,
) -> str:
    """Agrega al final de la descripción de `confesiones_venganza` el crédito de la pista y el crédito de gameplay."""
    base = (description or "").strip()
    credit_lines: list[str] = []

    if selected_music_file:
        credits_map = load_music_credits(music_dir)
        track_key = Path(selected_music_file).name
        track_credit = credits_map.get(track_key)
        if track_credit and track_credit not in base:
            credit_lines.append(track_credit)

    if CONFESIONES_GAMEPLAY_CREDIT_LINE not in base:
        credit_lines.append(CONFESIONES_GAMEPLAY_CREDIT_LINE)

    if not credit_lines:
        return base
    credits_block = "Créditos:\n" + "\n".join(credit_lines)
    head, separator, notice = base.rpartition("\n\n")
    if separator and "\n" not in notice and _CONFESIONES_FICTION_DISCLAIMER_RE.search(notice):
        return f"{head}\n\n{credits_block}\n\n{notice}"  # el aviso de ficción cierra siempre la descripción
    return f"{base}\n\n{credits_block}" if base else credits_block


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
    header = t("labels.chapters_header", language)
    block = format_chapters_block(chapters)
    if not body:
        return f"{header}\n{block}"
    return f"{body}\n\n{header}\n{block}"


def build_confesiones_description(
    raw_description: str,
    chapters: list[Chapter],
    *,
    script_facts: ScriptFacts,
    language: str = "es",
    selected_music_file: str | None = None,
    music_dir: str | Path | None = None,
) -> str:
    """Arma la descripción en el orden fijo: gancho, capítulos, hashtags, créditos y aviso de ficción al final."""
    lines, hashtags = split_confesiones_description(raw_description)
    defaults = {tag.casefold() for tag in CONFESIONES_DEFAULT_HASHTAGS}
    hashtags = [tag for tag in hashtags if tag.casefold() in defaults or hashtag_is_grounded(tag, script_facts)]
    for default in CONFESIONES_DEFAULT_HASHTAGS:
        if len(hashtags) < CONFESIONES_MIN_HASHTAGS and default.casefold() not in {h.casefold() for h in hashtags}:
            hashtags.append(default)
    hook = "\n".join(align_narrator_gender(line, script_facts.protagonist_gender) for line in lines)
    blocks = [
        hook,
        f"{t('labels.chapters_header', language)}\n{format_chapters_block(chapters)}" if chapters else "",
        " ".join(hashtags[:CONFESIONES_MAX_HASHTAGS]),
        t("labels.fiction_notice", language),
    ]
    return append_confesiones_credits_to_description(
        "\n\n".join(block for block in blocks if block),
        selected_music_file=selected_music_file,
        music_dir=music_dir,
    )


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


def _resolve_localized_prompt_file(prompts_dir: Path, filename: str, language: str | None) -> str:
    lang_code = normalize_language_code(language) if language else "en"
    if lang_code != "en":
        localized = f"{lang_code}/{filename}"
        if (prompts_dir / localized).is_file():
            return localized
    return filename


def _render_prompt(prompts_dir: Path, filename: str, **variables: object) -> str:
    lang_val = variables.get("language")
    resolved_file = _resolve_localized_prompt_file(
        prompts_dir,
        filename,
        lang_val if isinstance(lang_val, str) else None,
    )
    path = prompts_dir / resolved_file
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
    language: str = "en",
) -> list[str]:
    """Normaliza `title` + `title_variants` a una lista exacta de 5 opciones limpias para `MetadataDocument`.

    Nunca concatena metadata con guiones largos y rangos de años (`— 1845–1848`), y en
    `sleep_history` asegura el sufijo consistente del idioma en las 5 opciones.
    """
    del era_and_setting  # Nunca concatenar `era_and_setting` como sufijo de metadata en títulos.
    options: list[str] = []
    seen: set[str] = set()

    def _normalize_candidate(candidate: str) -> str:
        cleaned = _sanitize_title_middots(candidate)
        if not cleaned:
            return ""
        if channel_mode == "archive_documentary":
            cleaned = _strip_trailing_dash_year_range(cleaned)
        elif channel_mode == "sleep_history":
            cleaned = _ensure_sleep_history_suffix(cleaned, language=language)
        return _truncate_title_cleanly(cleaned, MAX_YOUTUBE_TITLE_CHARS)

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


def load_script_facts(script: ScriptDocument, run_dir: Path) -> ScriptFacts:
    """Hechos de `02_script.json`, con el reparto de `02a_cast_bible.json` como apoyo si existe."""
    cast_bible: CastBible | None = None
    cast_bible_path = run_dir / CAST_BIBLE_FILENAME
    if cast_bible_path.is_file():
        try:
            cast_bible = load_json_model(CastBible, cast_bible_path)
        except ValidationError as exc:
            get_logger(__name__).warning("`%s` inválido; se usará solo el guion: %s", cast_bible_path, exc)
    return extract_script_facts(script, cast_bible=cast_bible)


def _confesiones_reserve_titles(script_facts: ScriptFacts, *, prompts_dir: Path, language: str) -> list[str]:
    """Títulos de reserva de `prompts/`, completados con la premisa real; se omiten los que no se pueden completar."""
    clause = premise_clause(script_facts)
    rendered = _render_prompt(
        prompts_dir,
        PROMPT_TITLE_FALLBACK_CONFESIONES,
        **{
            **script_facts_prompt_vars(script_facts),
            "language": language,
            "premise_clause": clause or "[SIN PREMISA]",  # el control de marcadores descarta la línea
            "premise_clause_upper": clause.upper() or "[SIN PREMISA]",
        },
    )
    return [line.strip() for line in rendered.splitlines() if line.strip()]


@dataclass(slots=True)
class _ConfesionesCopy:
    """Textos del modelo de prosa que ya pasaron los controles, ordenados por la revisión de gramática."""

    titles: list[str]
    hooks: list[str]
    description: str | None
    chapters: dict[int, str]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def _generate_confesiones_copy(
    provider: LLMProvider,
    *,
    prompts_dir: Path,
    language: str,
    script: ScriptDocument,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None,
    script_facts: ScriptFacts,
) -> _ConfesionesCopy | None:
    """Pide los textos públicos al modelo de prosa y le hace revisar la gramática de los que pasan los controles.

    Es una mejora sobre la respuesta principal: si falla, devuelve `None` y el paquete sigue con lo que ya había.
    """
    logger = get_logger(__name__)
    # El modelo `structured` arma bien el JSON, pero los locales chicos no escriben español confiable.
    options: dict[str, Any] = {"task_type": "prose"} if isinstance(provider, OpenAICompatibleLLM) else {}
    fact_vars = {**script_facts_prompt_vars(script_facts), "language": language}
    user_prompt = "Devolvé únicamente el JSON."
    responses = []
    try:
        response = provider.generate(
            system=_render_prompt(prompts_dir, PROMPT_COPY_CONFESIONES, **fact_vars),
            prompt=user_prompt,
            json_schema=ConfesionesCopyLLMOutput,
            temperature=channel_cfg.llm.temperature,
            max_tokens=1300,
            **options,
        )
        responses.append(response)
        copy = response.content
        if not isinstance(copy, ConfesionesCopyLLMOutput):
            copy = ConfesionesCopyLLMOutput.model_validate(copy)
    except Exception as exc:  # noqa: BLE001 - la red, el JSON o el modelo pueden fallar y el paquete debe salir igual
        logger.warning("No se pudieron generar los textos con el modelo de prosa; sigo con los del paquete: %s", exc)
        return None

    gender = script_facts.protagonist_gender
    titles = [
        align_narrator_gender(title, gender)
        for title in compose_confesiones_titles(copy, script_facts)
    ]
    title_errors = validate_titles_individually(
        ["", "", *titles], channel_cfg, blueprint=blueprint, script_facts=script_facts
    )
    for idx in sorted(title_errors):
        logger.info("Título descartado: %s", title_errors[idx][0])
    titles = [title for idx, title in enumerate(titles, start=2) if idx not in title_errors]
    hooks: list[str] = []
    hook_kind: dict[str, int] = {}
    raw_hooks = [*copy.hooks_consequence, *copy.hooks_stakes, *copy.hooks_reaction]
    for pos, raw in enumerate(raw_hooks):
        hook = align_narrator_gender(sanitize_thumbnail_hook(raw, channel_mode="confesiones_venganza"), gender).upper()
        if hook not in hooks and not validate_thumbnail_hook(
            hook, language=language, channel_mode="confesiones_venganza", script_facts=script_facts
        ):
            hooks.append(hook)
            hook_kind[hook] = pos // 3  # consecuencia, cifra o reacción

    description_ok = True
    if titles or hooks:
        try:
            response = provider.generate(
                system=_render_prompt(
                    prompts_dir,
                    PROMPT_REVIEW_CONFESIONES,
                    **fact_vars,
                    numbered_titles="\n".join(f"{n}. {title}" for n, title in enumerate(titles, 1)),
                    numbered_hooks="\n".join(f"{n}. {hook}" for n, hook in enumerate(hooks, 1)),
                    description_hook=f"{copy.description_line_1}\n{copy.description_line_2}",
                ),
                prompt=user_prompt,
                json_schema=ConfesionesReviewLLMOutput,
                temperature=0.1,
                max_tokens=200,
                **options,
            )
            responses.append(response)
            review = response.content
            if not isinstance(review, ConfesionesReviewLLMOutput):
                review = ConfesionesReviewLLMOutput.model_validate(review)
        except Exception as exc:  # noqa: BLE001
            logger.warning("No se pudo revisar la gramática de los textos con el LLM; queda el control por reglas: %s", exc)
        else:
            best_titles = [titles[n - 1] for n in dict.fromkeys(review.best_titles) if 1 <= n <= len(titles)]
            best_hooks = [hooks[n - 1] for n in dict.fromkeys(review.best_hooks) if 1 <= n <= len(hooks)]
            description_ok = review.description_ok
            titles = best_titles or titles
            hooks = [*best_hooks, *(hook for hook in hooks if hook not in best_hooks)]  # las reglas ya los filtraron
            logger.info("Revisión de gramática: %d títulos y %d hooks aprobados.", len(best_titles), len(best_hooks))

    # Una miniatura de cada tipo antes de repetir tipo.
    kinds = [hook_kind[hook] for hook in hooks]
    hooks = [hook for _, _, hook in sorted((kinds[:n].count(kinds[n]), kinds[n], hook) for n, hook in enumerate(hooks))]

    hashtags = " ".join(CONFESIONES_DEFAULT_HASHTAGS)
    closing = re.sub(r"(?<=\?)\s*descúbrelo\W*$", "", copy.description_line_2, flags=re.IGNORECASE)
    description: str | None = f"{copy.description_line_1}\n{closing}\n\n{hashtags}"
    issues = validate_confesiones_description(
        description or "",
        scene1_text=script.scenes[0].narration_text if script.scenes else "",
        script_facts=script_facts,
    )
    if not description_ok:
        issues.append("la revisión de gramática lo rechazó")
    if issues:
        logger.warning("Gancho de la descripción descartado: %s", " | ".join(issues))
        description = None
    chapters = {}
    for pos, raw in enumerate(copy.chapter_titles[: len(script.scenes)]):
        chapter = chapter_sentence_case(raw, script_facts.proper_names)
        if not chapter_errors(chapter, script_facts, field="capítulo"):
            chapters[pos] = chapter
    return _ConfesionesCopy(
        titles=titles,
        hooks=hooks,
        description=description,
        chapters=chapters,
        input_tokens=sum(int(r.input_tokens) for r in responses),
        output_tokens=sum(int(r.output_tokens) for r in responses),
        cost_usd=sum(float(r.estimated_cost_usd) for r in responses),
    )


def _title_pieces(title: str) -> set[str]:
    """El daño y el final de un título: dos opciones que comparten alguno son el mismo ángulo."""
    norm = _strip_accents_meta(title).strip(" .?")
    return {re.split(r"…|\.|,|\s(?:y|pero)\s", norm)[0].strip(), " ".join(norm.split()[-3:])}


def _order_titles_by_style(titles: list[str]) -> list[str]:
    """Reparte los títulos aprobados: Dastories, narrativo, dos ángulos más y el dilema; sin repetir el mismo daño."""
    dilemmas = [t for t in titles if t.startswith("¿Soy ")]
    stories = [t for t in titles if not t.startswith("¿")]
    used: set[str] = set()

    def _pick(dramatic: bool | None) -> str:
        for title in stories:
            pieces = _title_pieces(title)
            if not pieces & used and (dramatic is None or ("…" in title) is dramatic):
                used.update(pieces)
                return title
        return ""

    return [_pick(True), _pick(False), _pick(True) or _pick(None), _pick(None), *dilemmas[:1]]


def _with_hashtags_of(hook: str, description: str) -> str:
    """Une el gancho del modelo de prosa con los hashtags temáticos de la respuesta principal."""
    lines, defaults = split_confesiones_description(hook)
    hashtags = [*split_confesiones_description(description)[1], *defaults]
    unique = list({tag.casefold(): tag for tag in reversed(hashtags)}.values())[::-1]
    return "\n".join(lines) + "\n\n" + " ".join(unique[:CONFESIONES_MAX_HASHTAGS])


def compose_confesiones_titles(copy: ConfesionesCopyLLMOutput, script_facts: ScriptFacts) -> list[str]:
    """Arma títulos "sujeto + daño + final abierto" que entran en el móvil, sin repetir daño hasta usarlos todos.

    Alterna el estilo Dastories (`…` + MAYÚSCULAS en el final) y el narrativo (minúsculas).
    """
    relation = script_facts.relationship
    subject = f"{relation[:1].upper()}{relation[1:]}"

    def _clean(text: str) -> str:
        cleaned = " ".join(text.replace("...", "…").split()).strip(" .,;:…¿?¡!")
        cleaned = re.sub(rf"^{re.escape(relation)}\s+", "", cleaned, flags=re.IGNORECASE)
        return f"{cleaned[:1].lower()}{cleaned[1:]}"

    # "me" al comienzo garantiza que el sujeto siga siendo la otra persona.
    harms = [h for h in dict.fromkeys(map(_clean, copy.title_harms)) if re.match(r"(?:me|nos)\s", h)]
    endings = [
        e
        for e in dict.fromkeys(map(_clean, copy.title_endings))
        if re.match(r"(?:y|pero)\s", e) and "," not in e and has_conjugated_verb(e)
    ]
    titles: list[str] = []
    for turn in range(len(endings)):
        for pos, harm in enumerate(harms):
            ending = endings[(pos + turn) % len(endings)]
            dramatic = (pos + turn) % 2 == 0
            title = f"{subject} {harm}… {ending.upper()}" if dramatic else f"{subject} {harm} {ending}"
            if len(title) <= CONFESIONES_MAX_TITLE_CHARS:
                titles.append(title)
    aita = confession_aita_phrase(script_facts.protagonist_gender)
    dilemmas = [re.sub(r"^(?:soy (?:el|la) mal[oa] )?por\s+", "", _clean(raw)) for raw in copy.dilemmas]
    return [*dict.fromkeys(titles)][:12] + [f"{aita} por {dilemma}?" for dilemma in dict.fromkeys(dilemmas)]


def _finalize_confesiones_titles(
    titles: list[str],
    *,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint | None,
    script_facts: ScriptFacts,
    prompts_dir: Path = Path("prompts"),
    alternatives: list[str] | None = None,
) -> list[str]:
    """Cinco títulos validados: los del LLM que pasan el gate y, en los demás lugares, otros suyos o texto del guion.

    Nunca recorta: un título que no entra completo se reemplaza. `alternatives` son títulos de intentos anteriores.
    """
    gender = script_facts.protagonist_gender
    llm_titles = [align_narrator_gender(_sanitize_title_middots(title), gender) for title in titles][:5]
    llm_pool = [*llm_titles, *(align_narrator_gender(_sanitize_title_middots(a), gender) for a in alternatives or [])]
    reserve = [
        *script_title_candidates(script_facts, max_chars=CONFESIONES_MAX_TITLE_CHARS),
        *_confesiones_reserve_titles(script_facts, prompts_dir=prompts_dir, language=channel_cfg.language),
    ]

    def _passes(title: str, slot: int) -> bool:
        # Los lugares previos van vacíos: `validate_titles_individually` los omite y aplica las reglas del lugar `slot`.
        return bool(title) and not validate_titles_individually(
            [*([""] * slot), title], channel_cfg, blueprint=blueprint, script_facts=script_facts
        )

    result: list[str | None] = [None] * 5

    def _take(slot: int, title: str, *, similarity: float = 0.85) -> bool:
        taken = [_strip_accents_meta(other) for other in result if other]
        if any(SequenceMatcher(None, _strip_accents_meta(title), other).ratio() >= similarity for other in taken):
            return False
        pieces = _title_pieces(title)
        if similarity < 1.0 and any(pieces & _title_pieces(other) for other in result if other):
            return False
        result[slot] = title
        return True

    for slot, title in enumerate(llm_titles):
        if _passes(title, slot):
            _take(slot, title)
    no_style_slot = 4  # solo los dos primeros lugares exigen un estilo
    for similarity in (0.85, 1.0):  # primero ángulos distintos; si no alcanzan, variantes del mismo
        for slot in range(5):
            if result[slot] is not None:
                continue
            in_style = [title for title in (*llm_pool, *reserve) if _passes(title, slot)]
            any_style = [title for title in (*llm_pool, *reserve) if _passes(title, no_style_slot)]
            if slot == 4:  # el último lugar es el dilema "¿Soy la mala por…?"
                in_style.sort(key=lambda title: not title.startswith("¿Soy "))
            for candidate in (*in_style, *any_style):
                if _take(slot, candidate, similarity=similarity):
                    get_logger(__name__).warning("Título #%d reemplazado: %r", slot + 1, candidate)
                    break

    final = [title for title in result if title is not None]
    if not final:
        raise ValueError(
            "Ningún título pasó la validación contra `02_script.json` y el guion no ofrece una frase utilizable "
            f"de hasta {CONFESIONES_MAX_TITLE_CHARS} caracteres; revisá `title` en el guion y volvé a ejecutar `package`."
        )
    return [final[i % len(final)] for i in range(5)] if len(final) < 5 else final


def _finalize_confesiones_hooks(
    hooks: list[str],
    *,
    titles: list[str],
    script_facts: ScriptFacts,
    script_title: str,
    language: str,
) -> list[str]:
    """Tres hooks: los del LLM que pasan el gate y el resto derivado del guion."""
    valid = [
        hook
        for hook in (
            align_narrator_gender(
                sanitize_thumbnail_hook(raw, channel_mode="confesiones_venganza"), script_facts.protagonist_gender
            )
            for raw in hooks
        )
        if hook
        and not validate_thumbnail_hook(
            hook,
            title=titles[0],
            language=language,
            channel_mode="confesiones_venganza",
            script_facts=script_facts,
        )
    ]
    return normalize_thumbnail_hooks(
        valid,
        title_options=titles,
        story_title=script_title,
        language=language,
        channel_mode="confesiones_venganza",
        script_facts=script_facts,
    )


def _confesiones_chapters(
    script: ScriptDocument,
    audio_manifest: AudioManifest,
    suggested: dict[int, str],
    script_facts: ScriptFacts,
    *,
    auto_interval_sec: int,
) -> list[Chapter]:
    """Capítulos con el tiempo real de cada escena y su título ya controlado."""
    titles = finalize_confesiones_chapter_titles(script, suggested, script_facts)
    scenes = [scene.model_copy(update={"chapter_title": title}) for scene, title in zip(script.scenes, titles)]
    return compute_chapters(
        script.model_copy(update={"scenes": scenes}), audio_manifest, auto_interval_sec=auto_interval_sec
    )


def _finalize_confesiones_description(
    description: str,
    *,
    script_facts: ScriptFacts,
    prompts_dir: Path,
    language: str,
) -> str:
    """Conserva el gancho del LLM si pasa el control; si no, usa la plantilla de reserva con la premisa real."""
    errors = [e for e in validate_confesiones_description(description, script_facts=script_facts) if "hashtags" not in e]
    if not errors:
        return description
    get_logger(__name__).warning("`description` reemplazada por la reserva del guion: %s", " | ".join(errors))
    return _render_prompt(
        prompts_dir,
        PROMPT_DESCRIPTION_FALLBACK_CONFESIONES,
        language=language,
        **script_facts_prompt_vars(script_facts),
    ).strip()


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
    story_bible_path = run_dir / STORY_BIBLE_FILENAME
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

    script = strip_script_dialogue_voice_tags(load_json_model(ScriptDocument, script_path))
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

    story_bible: StoryBible | None = None
    if story_bible_path.is_file():
        try:
            story_bible = load_json_model(StoryBible, story_bible_path)
        except ValidationError as exc:
            logger.warning("`%s` inválido; se continuará sin Story Bible: %s", story_bible_path, exc)
    if story_bible is None and blueprint is not None and blueprint.story_bible is not None:
        story_bible = blueprint.story_bible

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
    script_facts = (
        load_script_facts(script, run_dir) if resolved_channel.channel_mode == "confesiones_venganza" else None
    )
    if script_facts is not None:
        prompt_vars.update(script_facts_prompt_vars(script_facts))
    if resolved_channel.channel_mode == "confesiones_venganza" and (
        Path(prompts_dir)
        / _resolve_localized_prompt_file(Path(prompts_dir), PROMPT_PACKAGING_METADATA_CONFESIONES, resolved_channel.language)
    ).is_file():
        packaging_prompt_file = PROMPT_PACKAGING_METADATA_CONFESIONES
    elif resolved_channel.channel_mode == "relatos_nocturnos" and (
        Path(prompts_dir)
        / _resolve_localized_prompt_file(Path(prompts_dir), PROMPT_PACKAGING_METADATA_RELATOS, resolved_channel.language)
    ).is_file():
        packaging_prompt_file = PROMPT_PACKAGING_METADATA_RELATOS
    elif resolved_channel.channel_mode == "sleep_history" and (
        Path(prompts_dir)
        / _resolve_localized_prompt_file(Path(prompts_dir), PROMPT_PACKAGING_METADATA_SLEEP, resolved_channel.language)
    ).is_file():
        packaging_prompt_file = PROMPT_PACKAGING_METADATA_SLEEP
    else:
        packaging_prompt_file = PROMPT_PACKAGING_METADATA
    system_prompt = _render_prompt(
        Path(prompts_dir),
        packaging_prompt_file,
        **prompt_vars,
    )

    metadata_max_tokens = min(
        resolved_channel.llm.max_tokens or DEFAULT_METADATA_MAX_TOKENS,
        DEFAULT_METADATA_MAX_TOKENS,
    )
    provider = llm or OpenAICompatibleLLM(
        model=resolved_channel.llm.model,
        structured_model=resolved_channel.llm.structured_model,
        prose_model=resolved_channel.llm.prose_model,
        default_task_type="structured",
        max_tokens=metadata_max_tokens,
        timeout=DEFAULT_METADATA_TIMEOUT_SEC,
        debug_dir=run_dir / "debug",
        debug_stage="package",
    )
    if isinstance(provider, OpenAICompatibleLLM) and provider.debug_dir is None:
        provider.set_debug_context(debug_dir=run_dir / "debug", stage="package")
    if isinstance(provider, OpenAICompatibleLLM):
        log_effective_models(
            provider,
            job_id=job_id,
            steps=(("metadata", "structured"),),
            config_label="la config efectiva",
            declared_provider=resolved_channel.llm.provider,
        )

    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    user_prompt = "Devolvé únicamente el JSON válido con los metadatos del episodio."
    package_output: PackageMetadataLLMOutput | None = None
    legacy_output: MetadataLLMOutput | None = None
    first_attempt_valid_titles: dict[int, str] = {}
    last_valid_description: str | None = None
    grounded_hooks: list[str] = []
    seen_titles: list[str] = []
    valid_chapters: dict[int, str] = {}
    output_schema = _confesiones_output_schema(len(script.scenes)) if script_facts is not None else PackageMetadataLLMOutput
    max_retries = CONFESIONES_MAX_VALIDATION_RETRIES if script_facts is not None else MAX_VALIDATION_RETRIES

    for attempt in range(max_retries + 1):
        logger.info(
            "Job %s: generando metadatos de YouTube con LLM (intento %d/%d)...",
            job_id,
            attempt + 1,
            max_retries + 1,
        )
        response = provider.generate(
            system=system_prompt,
            prompt=user_prompt,
            json_schema=output_schema,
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
            legacy_output = MetadataLLMOutput.model_validate(
                raw_content, context={"channel_mode": resolved_channel.channel_mode}
            )
            break

        candidate = (
            raw_content
            if isinstance(raw_content, PackageMetadataLLMOutput)
            else PackageMetadataLLMOutput.model_validate(raw_content)
        )
        if attempt > 0 and first_attempt_valid_titles:
            candidate = _merge_partial_repaired_titles(
                candidate,
                first_attempt_valid_titles=first_attempt_valid_titles,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                historical_card=historical_card,
                script_title=script.title,
                script_facts=script_facts,
            )

        all_candidate_titles = [candidate.title, *candidate.title_variants]
        seen_titles.extend(all_candidate_titles)
        title_errors_by_idx = validate_titles_individually(
            all_candidate_titles,
            resolved_channel,
            thumbnail_eyebrow=candidate.thumbnail_eyebrow,
            anchor_entities=candidate.thumbnail_anchor_entities,
            blueprint=blueprint,
            historical_card=historical_card,
            script_title=script.title,
            script_facts=script_facts,
        )
        eyebrow_errors = validate_thumbnail_eyebrow(
            candidate.thumbnail_eyebrow,
            resolved_channel,
            historical_card=historical_card,
        )
        hook_errors = validate_thumbnail_hook(
            candidate.thumbnail_hook,
            anchor_entities=candidate.thumbnail_anchor_entities,
            blueprint=blueprint,
            historical_card=historical_card,
            title=candidate.title,
            script_title=script.title,
            language=resolved_channel.language,
            channel_mode=resolved_channel.channel_mode,
            script_facts=script_facts,
        )
        background_errors: list[str] = []
        if resolved_channel.channel_mode == "sleep_history":
            description_errors = validate_sleep_description(
                candidate.description,
                resolved_channel,
                is_pre_automobile=_is_pre_automobile_era(
                    candidate.title,
                    script.title,
                    blueprint=blueprint,
                    historical_card=historical_card,
                ),
            )
        elif resolved_channel.channel_mode == "confesiones_venganza":
            scene1_txt = script.scenes[0].narration_text if script.scenes else ""
            description_errors = validate_confesiones_description(
                candidate.description,
                scene1_text=scene1_txt,
                script_facts=script_facts,
            )
            if description_errors and last_valid_description is not None:
                candidate = candidate.model_copy(update={"description": last_valid_description})
                description_errors = []
            elif not description_errors:
                last_valid_description = candidate.description
            if script_facts is not None:
                for extra_hook in candidate.thumbnail_hooks:
                    extra_errors = validate_thumbnail_hook(
                        extra_hook,
                        title=candidate.title,
                        language=resolved_channel.language,
                        channel_mode=resolved_channel.channel_mode,
                        script_facts=script_facts,
                    )
                    hook_errors.extend(extra_errors)
                    if not extra_errors:
                        grounded_hooks.append(extra_hook)
                for pos, raw_chapter in enumerate(candidate.chapter_titles[: len(script.scenes)]):
                    chapter = chapter_sentence_case(raw_chapter, script_facts.proper_names)
                    chapter_issues = chapter_errors(
                        chapter, script_facts, field=f"`chapter_titles` #{pos + 1} ({raw_chapter!r})"
                    )
                    if not chapter_issues:
                        valid_chapters.setdefault(pos, chapter)
                    elif pos not in valid_chapters:
                        background_errors.extend(chapter_issues)
                bg_themes = find_ungrounded_themes(candidate.thumbnail_bg_prompt, script_facts, english=True)
                if bg_themes:
                    background_errors.append(
                        f"`thumbnail_bg_prompt` muestra elementos que no existen en el guion: {', '.join(bg_themes)}."
                    )
        else:
            description_errors = []
        other_errors: list[str] = [*eyebrow_errors, *hook_errors, *description_errors, *background_errors]
        violations: list[str] = []
        for idx in sorted(title_errors_by_idx):
            violations.extend(title_errors_by_idx[idx])
        violations.extend(other_errors)

        if not violations:
            package_output = candidate
            break

        logger.warning(
            "Job %s: validación determinista de metadatos falló (intento %d/%d): %s",
            job_id,
            attempt + 1,
            max_retries + 1,
            " | ".join(violations),
        )
        if attempt >= max_retries and script_facts is not None:
            # Cada campo inválido se reemplaza más abajo con texto del guion; los válidos se conservan.
            package_output = candidate
            break
        if attempt >= max_retries:
            sanitized_candidate = _sanitize_package_output_after_retry(
                candidate,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                historical_card=historical_card,
                story_bible=story_bible,
                script_title=script.title,
            )
            sanitized_candidate = _recover_titles_with_deterministic_fallback(
                sanitized_candidate,
                job_id=job_id,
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
            # Si tras compactar/reconstruir el eyebrow la única diferencia restante es el token de fecha de `historical_card`
            # pero el eyebrow cumple 2–5 palabras y formato limpio, loguear WARNING sin abortar `package`.
            if remaining_violations and all(
                v.startswith("`thumbnail_eyebrow`") and "no incluye la fecha verificada" in v
                for v in remaining_violations
            ) and not validate_thumbnail_eyebrow(
                sanitized_candidate.thumbnail_eyebrow,
                resolved_channel,
                historical_card=None,
            ):
                logger.warning(
                    "Job %s: usando `thumbnail_eyebrow` compactado/fallback %r pese a diferencia de formato con `historical_card`: %s",
                    job_id,
                    sanitized_candidate.thumbnail_eyebrow,
                    "; ".join(remaining_violations),
                )
                remaining_violations = []
            if not remaining_violations:
                package_output = sanitized_candidate
                break
            raise ValueError(
                "Validación determinista de metadatos falló tras reintento: "
                + "; ".join(remaining_violations)
            )

        first_attempt_valid_titles = {
            i: all_candidate_titles[i]
            for i in range(len(all_candidate_titles))
            if i not in title_errors_by_idx
        }
        allowed_entities = extract_allowed_entities(
            blueprint=blueprint,
            historical_card=historical_card,
            anchor_entities=candidate.thumbnail_anchor_entities,
            script_title=script.title,
        )
        user_prompt = _build_retry_user_prompt(
            prompts_dir=Path(prompts_dir),
            all_titles=all_candidate_titles,
            title_errors_by_idx=title_errors_by_idx,
            other_errors=other_errors,
            allowed_entities=allowed_entities,
            rejected_eyebrow=candidate.thumbnail_eyebrow,
            eyebrow_errors=eyebrow_errors,
            rejected_hook=candidate.thumbnail_hook,
            hook_errors=hook_errors,
            language=resolved_channel.language,
            channel_mode=resolved_channel.channel_mode,
            script_facts=script_facts,
        )

    resolved_thumb = (
        str(thumbnail_path) if thumbnail_path is not None else str(run_dir / DEFAULT_THUMBNAIL_FILENAME)
    )

    selected_music_file = audio_manifest.selected_music_file
    if (
        selected_music_file is None
        and resolved_channel.channel_mode == "confesiones_venganza"
        and resolved_channel.audio.music_dir
    ):
        from src.audio_master import resolve_channel_ambient_track

        resolved_track, from_dir = resolve_channel_ambient_track(
            resolved_channel.audio.ambient_track,
            music_dir=resolved_channel.audio.music_dir,
            seed=job_id,
        )
        if from_dir and resolved_track:
            selected_music_file = Path(resolved_track).name

    if package_output is not None:
        if script_facts is not None:
            main_titles = [package_output.title, *package_output.title_variants]
            copy = _generate_confesiones_copy(
                provider,
                prompts_dir=Path(prompts_dir),
                language=resolved_channel.language,
                script=script,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                script_facts=script_facts,
            )
            if copy is not None:
                total_input_tokens += copy.input_tokens
                total_output_tokens += copy.output_tokens
                total_cost_usd += copy.cost_usd
                # Los del modelo `structured` solo quedan si el de prosa no aportó nada.
                seen_titles = copy.titles or seen_titles
                main_titles = _order_titles_by_style(copy.titles) if copy.titles else main_titles
                grounded_hooks = copy.hooks or grounded_hooks
                valid_chapters = {**valid_chapters, **copy.chapters}
                package_output = package_output.model_copy(
                    update={
                        "description": _with_hashtags_of(copy.description, package_output.description)
                        if copy.description
                        else package_output.description,
                        **({"thumbnail_hook": copy.hooks[0], "thumbnail_hooks": copy.hooks} if copy.hooks else {}),
                    }
                )
            title_options = _finalize_confesiones_titles(
                main_titles,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                script_facts=script_facts,
                prompts_dir=Path(prompts_dir),
                alternatives=seen_titles,
            )
            package_output = package_output.model_copy(
                update={
                    "description": _finalize_confesiones_description(
                        package_output.description,
                        script_facts=script_facts,
                        prompts_dir=Path(prompts_dir),
                        language=resolved_channel.language,
                    ),
                    "tags": [tag for tag in package_output.tags if not find_ungrounded_themes(tag, script_facts)],
                    "thumbnail_anchor_entities": [
                        entity
                        for entity in package_output.thumbnail_anchor_entities
                        if not grounding_errors(entity, script_facts, field="entidad")
                    ],
                }
            )
        else:
            title_options = _build_five_title_options(
                package_output.title,
                package_output.title_variants,
                story_title=script.title,
                channel_mode=resolved_channel.channel_mode,
                language=resolved_channel.language,
            )
        if script_facts is not None:
            final_chapters = _confesiones_chapters(
                script, audio_manifest, valid_chapters, script_facts, auto_interval_sec=auto_interval_sec
            )
            final_description = build_confesiones_description(
                package_output.description,
                final_chapters,
                script_facts=script_facts,
                language=resolved_channel.language,
                selected_music_file=selected_music_file,
                music_dir=resolved_channel.audio.music_dir,
            )
        else:
            final_chapters = chapters
            final_description = build_description_with_chapters(
                package_output.description,
                final_chapters,
                language=resolved_channel.language,
            )
        final_tags = merge_tags(
            package_output.tags,
            resolved_channel.packaging.default_tags,
            max_tags=max_tags,
        )
        resolved_eyebrow = resolve_verified_eyebrow(
            package_output.thumbnail_eyebrow,
            historical_card=None if resolved_channel.channel_mode == "confesiones_venganza" else historical_card,
            channel_mode=resolved_channel.channel_mode,
        )
        raw_hooks_list = (
            [package_output.thumbnail_hook, *list(package_output.thumbnail_hooks or [])]
            if package_output.thumbnail_hooks
            else [package_output.thumbnail_hook]
        )
        bg_prompt: str | None = package_output.thumbnail_bg_prompt.strip()
        highlight_span = (
            package_output.thumbnail_highlight_span.strip() if package_output.thumbnail_highlight_span else None
        )
        if script_facts is not None:
            final_hooks = _finalize_confesiones_hooks(
                [*raw_hooks_list, *grounded_hooks],
                titles=title_options,
                script_facts=script_facts,
                script_title=script.title,
                language=resolved_channel.language,
            )
            if find_ungrounded_themes(package_output.thumbnail_bg_prompt, script_facts, english=True):
                bg_prompt = None  # la miniatura usa entonces el `visual_prompt` de una escena del guion
            if highlight_span and highlight_span.casefold() not in final_hooks[0].casefold():
                highlight_span = None
        else:
            final_hooks = normalize_thumbnail_hooks(
                raw_hooks_list,
                primary_hook=package_output.thumbnail_hook,
                title_options=title_options,
                story_title=script.title,
                language=resolved_channel.language,
                eyebrow=resolved_eyebrow,
                historical_card=historical_card,
                channel_mode=resolved_channel.channel_mode,
            )
        metadata = MetadataDocument(
            title_options=title_options,
            selected_title_index=0,
            description=final_description,
            chapters=final_chapters,
            tags=final_tags,
            thumbnail_eyebrow=resolved_eyebrow,
            thumbnail_hook=final_hooks[0],
            thumbnail_highlight_span=highlight_span,
            thumbnail_hooks=final_hooks,
            thumbnail_anchor_entities=[e.strip() for e in package_output.thumbnail_anchor_entities],
            thumbnail_bg_prompt=bg_prompt,
            thumbnail_path=resolved_thumb,
            selected_thumbnail_index=0,
            selected_music_file=selected_music_file,
            youtube_video_id=None,
        )
    else:
        assert legacy_output is not None
        if script_facts is not None:
            legacy_titles = _finalize_confesiones_titles(
                legacy_output.title_options,
                channel_cfg=resolved_channel,
                blueprint=blueprint,
                script_facts=script_facts,
                prompts_dir=Path(prompts_dir),
            )
            legacy_output = legacy_output.model_copy(
                update={
                    "title_options": legacy_titles,
                    "description": _finalize_confesiones_description(
                        legacy_output.description,
                        script_facts=script_facts,
                        prompts_dir=Path(prompts_dir),
                        language=resolved_channel.language,
                    ),
                    "tags": [tag for tag in legacy_output.tags if not find_ungrounded_themes(tag, script_facts)],
                    "thumbnail_hook": None,
                    "thumbnail_hooks": _finalize_confesiones_hooks(
                        [h for h in (legacy_output.thumbnail_hook, *legacy_output.thumbnail_hooks) if h],
                        titles=legacy_titles,
                        script_facts=script_facts,
                        script_title=script.title,
                        language=resolved_channel.language,
                    ),
                }
            )
        if script_facts is not None:
            chapters = _confesiones_chapters(script, audio_manifest, {}, script_facts, auto_interval_sec=auto_interval_sec)
            final_description = build_confesiones_description(
                legacy_output.description,
                chapters,
                script_facts=script_facts,
                language=resolved_channel.language,
                selected_music_file=selected_music_file,
                music_dir=resolved_channel.audio.music_dir,
            )
        else:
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
        legacy_eyebrow = build_historical_eyebrow(historical_card) if historical_card is not None else None
        final_hooks = normalize_thumbnail_hooks(
            legacy_output.thumbnail_hooks,
            primary_hook=legacy_output.thumbnail_hook,
            title_options=legacy_output.title_options,
            story_title=script.title,
            language=resolved_channel.language,
            eyebrow=legacy_eyebrow,
            historical_card=historical_card,
            channel_mode=(
                resolved_channel.channel_mode if resolved_channel.channel_mode == "confesiones_venganza" else None
            ),
            script_facts=script_facts,
        )
        metadata = MetadataDocument(
            title_options=[_sanitize_title_middots(title) for title in legacy_output.title_options],
            selected_title_index=0,
            description=final_description,
            chapters=chapters,
            tags=final_tags,
            thumbnail_eyebrow=legacy_eyebrow,
            thumbnail_hook=final_hooks[0],
            thumbnail_hooks=final_hooks,
            thumbnail_path=resolved_thumb,
            selected_thumbnail_index=0,
            selected_music_file=selected_music_file,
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
