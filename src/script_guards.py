"""Guardias deterministas de separación de modos, perspectiva y tono narrativo.

Compartidas entre la Etapa 01 (QA determinista del guion) y la Etapa 02 (compuerta
previa a la síntesis TTS para impedir que filtraciones de estilo o cambios de
perspectiva prohibidos lleguen al pipeline de audio).
"""

from __future__ import annotations

import re
from collections.abc import Sequence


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
    opening_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(opening_unit) if s.strip()]
    opening_sample = " ".join(opening_sentences[:2]) if opening_sentences else opening_unit
    opening_is_second_person = bool(detect_second_person_perspective(opening_sample))

    violations: list[tuple[int, str]] = []
    if not opening_is_second_person:
        # Si arranca en 3.ª persona (intro enciclopédica), NO puede saltar luego a 2.ª persona
        if len(first_paragraphs) > 1:
            for para in first_paragraphs[1:]:
                found = detect_second_person_perspective(para)
                if found:
                    violations.append((first_idx, para[:160]))
                    break
        elif len(opening_sentences) > 2:
            rest = " ".join(opening_sentences[2:])
            if detect_second_person_perspective(rest):
                violations.append((first_idx, rest[:160]))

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
