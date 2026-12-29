"""Blindaje de tema para el generador de guiones.

Utilidades puras (sin LLM) compartidas por la Etapa 01 (`src/stages/01_script.py`) y la
Etapa 02 (`src/stages/02_audio.py`):

- Validación de que el tema solicitado y al menos 2 entidades clave aparecen en el guion
  y en los textos de zócalos (`ARCHIVE LOG`) antes de pasar al TTS.
- Candado de tema por job (`02a_topic_lock.json`) para invalidar cachés (`02a_*.json`)
  generadas con otro tema.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOPIC_LOCK_FILENAME = "02a_topic_lock.json"
MIN_KEY_ENTITIES = 2
SCRIPT_TOPIC_MIN_RATIO = 0.5
BLUEPRINT_TOPIC_MIN_RATIO = 0.34
CARD_TOPIC_MIN_RATIO = 0.0
ZOCALO_TOPIC_MIN_RATIO = 0.25
MAX_REQUIRED_TOPIC_KEYWORDS = 4
ZOCALO_MAX_REQUIRED_TOPIC_KEYWORDS = 2
MIN_KEYWORD_LEN = 3
MIN_ENTITY_KEY_LEN = 4
STEM_LEN = 5

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

_STOPWORDS = frozenset(
    {
        # en
        "the", "and", "for", "that", "this", "with", "from", "into", "onto", "over", "under",
        "about", "after", "before", "what", "when", "where", "which", "while", "who", "whom",
        "why", "how", "are", "was", "were", "been", "being", "has", "have", "had", "its",
        "his", "her", "their", "our", "your", "not", "but", "than", "then", "there", "here",
        "story", "tale", "true", "real", "case", "history", "historical", "mystery", "incident",
        "leading", "theories", "today", "really", "happened", "explained", "untold", "behind",
        # es
        "los", "las", "una", "unos", "unas", "del", "por", "para", "con", "sin", "sobre",
        "entre", "desde", "hasta", "que", "como", "cuando", "donde", "quien", "porque",
        "era", "fue", "son", "ser", "sus", "mas", "pero", "esta", "este", "esto", "esos",
        "historia", "caso", "verdadera", "misterio", "incidente",
        "principales", "teorias", "realmente", "ocurrio", "explicado", "detras",
    }
)


class TopicMismatchError(RuntimeError):
    """El guion o los zócalos no corresponden al tema solicitado (job fallado a propósito)."""


@dataclass(frozen=True, slots=True)
class TopicCoverage:
    """Cobertura de las palabras clave del tema dentro de un texto."""

    required: int
    matched: list[str]
    missing: list[str]

    @property
    def ok(self) -> bool:
        return len(self.matched) >= self.required


@dataclass(slots=True)
class TopicValidationResult:
    """Resultado de validar tema + entidades clave en guion y zócalos."""

    ok: bool
    problems: list[str] = field(default_factory=list)
    matched_entities: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    missing_topic_keywords: list[str] = field(default_factory=list)
    candidate_entities: list[str] = field(default_factory=list)


def _strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def _normalized_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(_strip_accents(text.lower()))


def _stem(token: str) -> str:
    return token[:STEM_LEN] if len(token) > STEM_LEN else token


def _stem_set(text: str) -> set[str]:
    return {_stem(tok) for tok in _normalized_tokens(text)}


def extract_topic_keywords(topic: str) -> list[str]:
    """Devuelve las palabras significativas (sin stopwords) del tema, sin duplicados."""
    keywords: list[str] = []
    seen: set[str] = set()
    for token in _normalized_tokens(topic):
        if token in _STOPWORDS:
            continue
        if len(token) < MIN_KEYWORD_LEN and not token.isdigit():
            continue
        stem = _stem(token)
        if stem in seen:
            continue
        seen.add(stem)
        keywords.append(token)
    return keywords


def topic_coverage(
    topic: str,
    text: str,
    *,
    min_ratio: float = SCRIPT_TOPIC_MIN_RATIO,
    max_required: int = MAX_REQUIRED_TOPIC_KEYWORDS,
) -> TopicCoverage:
    """Mide cuántas palabras clave del tema aparecen en `text` (match por raíz de 5 letras)."""
    keywords = extract_topic_keywords(topic)
    if not keywords:
        return TopicCoverage(required=0, matched=[], missing=[])
    required = max(1, min(max_required, math.ceil(min_ratio * len(keywords))))
    stems = _stem_set(text)
    matched = [kw for kw in keywords if _stem(kw) in stems]
    missing = [kw for kw in keywords if _stem(kw) not in stems]
    return TopicCoverage(required=required, matched=matched, missing=missing)


def _entity_key(name: str) -> str | None:
    """Token más distintivo de una entidad (el más largo) usado para detectarla en texto."""
    tokens = [tok for tok in _normalized_tokens(name) if tok not in _STOPWORDS]
    if not tokens:
        return None
    return max(tokens, key=lambda tok: (len(tok), tok))


def find_present_entities(entities: Iterable[str], text: str) -> list[str]:
    """Devuelve las entidades distintas cuyo token distintivo aparece en `text`."""
    stems = _stem_set(text)
    found: list[str] = []
    seen_keys: set[str] = set()
    for name in entities:
        cleaned = name.strip()
        key = _entity_key(cleaned) if cleaned else None
        if key is None:
            continue
        stem = _stem(key)
        if stem in seen_keys:
            continue
        if stem in stems:
            seen_keys.add(stem)
            found.append(cleaned)
    return found


def _distinct_entities(entities: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for name in entities:
        cleaned = name.strip()
        key = _entity_key(cleaned) if cleaned else None
        if key is None:
            continue
        stem = _stem(key)
        if stem in seen:
            continue
        seen.add(stem)
        result.append(cleaned)
    return result


def anchor_hits(topic: str | None, entities: Iterable[str], text: str) -> int:
    """Cantidad de anclas (palabras clave del tema + entidades) presentes en `text`."""
    hits = len(find_present_entities(entities, text))
    if topic:
        hits += len(topic_coverage(topic, text, min_ratio=0.0).matched)
    return hits


def _check_corpus(
    *,
    label: str,
    topic: str | None,
    corpus: str,
    candidates: list[str],
    min_entities: int,
    min_ratio: float,
    max_required: int = MAX_REQUIRED_TOPIC_KEYWORDS,
    result: TopicValidationResult,
) -> None:
    if topic:
        coverage = topic_coverage(topic, corpus, min_ratio=min_ratio, max_required=max_required)
        if not coverage.ok:
            result.problems.append(
                f"{label} no menciona el tema solicitado '{topic}': "
                f"{len(coverage.matched)}/{coverage.required} palabras clave requeridas "
                f"(faltan: {', '.join(coverage.missing) or 'n/d'})."
            )
            for word in coverage.missing:
                if word not in result.missing_topic_keywords:
                    result.missing_topic_keywords.append(word)
    needed = min(min_entities, len(candidates))
    if needed:
        found = find_present_entities(candidates, corpus)
        found_keys = {_stem(_entity_key(name) or "") for name in found}
        if len(found) < needed:
            missing_ents = [
                cand for cand in candidates if _stem(_entity_key(cand) or "") not in found_keys
            ]
            for name in missing_ents:
                if name not in result.missing_entities:
                    result.missing_entities.append(name)
            result.problems.append(
                f"{label} contiene {len(found)}/{needed} entidades clave del tema "
                f"(esperadas entre: {', '.join(candidates[:8])})."
            )
        else:
            for name in found:
                if name not in result.matched_entities:
                    result.matched_entities.append(name)


def extract_primary_subject(topic: str) -> str:
    """Extrae el sujeto principal de un tema con subtítulo (ej. antes de `:`, `—`, `–` o ` - `)."""
    cleaned = topic.strip()
    if not cleaned:
        return ""
    for sep in (":", "—", "–", " - "):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip()
            if extract_topic_keywords(head):
                return head
    return cleaned


def title_matches_requested_topic(title: str, requested_topic: str | None) -> bool:
    """Devuelve True si `title` refleja el tema solicitado y contiene su sujeto principal."""
    if not requested_topic or not requested_topic.strip():
        return True
    if not title or not title.strip():
        return False
    overall = topic_coverage(requested_topic, title, min_ratio=0.0)
    if not overall.ok:
        return False
    primary_subject = extract_primary_subject(requested_topic)
    if primary_subject:
        subj_cov = topic_coverage(primary_subject, title, min_ratio=0.5)
        if not subj_cov.ok:
            return False
    return True


def anchor_script_title_to_topic(
    title: str,
    requested_topic: str | None,
) -> tuple[str, bool]:
    """Ancla el título del guion al tema solicitado si el LLM alucinó otro sujeto/título.

    Devuelve `(titulo_resuelto, fue_corregido)`.
    """
    if not requested_topic or not requested_topic.strip():
        return title, False
    if title_matches_requested_topic(title, requested_topic):
        return title, False
    return requested_topic.strip(), True


def validate_topic_alignment(
    *,
    topic: str | None,
    title: str,
    narrations: Iterable[str],
    entities: Iterable[str],
    zocalo_texts: Iterable[str] | None = None,
    min_entities: int = MIN_KEY_ENTITIES,
) -> TopicValidationResult:
    """Valida que tema y >= `min_entities` entidades clave aparezcan en guion y zócalos.

    - `topic`: tema solicitado (o `None` si no hay referencia; solo se validan entidades).
    - `zocalo_texts`: textos de zócalos (`ARCHIVE LOG`) y su fuente; `None`/vacío omite esa verificación.
    """
    entity_names = _distinct_entities(entities)
    candidates = list(entity_names)
    if len(candidates) < min_entities and topic:
        # Sin suficientes entidades verificadas, las palabras clave del tema actúan como entidades.
        candidates = _distinct_entities([*candidates, *extract_topic_keywords(topic)])

    result = TopicValidationResult(ok=True, candidate_entities=candidates)
    if topic:
        title_coverage = topic_coverage(topic, title, min_ratio=0.0)
        if not title_coverage.ok:
            result.problems.append(
                f"El título '{title}' no refleja el tema solicitado '{topic}' "
                f"(faltan: {', '.join(title_coverage.missing)})."
            )
    script_corpus = "\n".join(narrations)
    _check_corpus(
        label="El guion",
        topic=topic,
        corpus=script_corpus,
        candidates=candidates,
        min_entities=min_entities,
        min_ratio=SCRIPT_TOPIC_MIN_RATIO,
        result=result,
    )

    zocalo_list = [t for t in (zocalo_texts or []) if t and t.strip()]
    if zocalo_list:
        _check_corpus(
            label="Los zócalos (ARCHIVE LOG)",
            topic=topic,
            corpus="\n".join(zocalo_list),
            candidates=candidates,
            min_entities=min(1, min_entities),
            min_ratio=ZOCALO_TOPIC_MIN_RATIO,
            max_required=ZOCALO_MAX_REQUIRED_TOPIC_KEYWORDS,
            result=result,
        )

    result.ok = not result.problems
    return result


def collect_zocalo_texts(
    narrations: Iterable[str],
    *,
    historical_card: Any | None = None,
    blueprint: Any | None = None,
    language: str = "en",
) -> list[str]:
    """Reproduce los zócalos (`ARCHIVE LOG` / `REGISTRO DE ARCHIVO`) que renderizará la Etapa 03 y devuelve sus textos + su fuente.

    Si ningún párrafo dispara un overlay dinámico pero existe `historical_card`, incluye igualmente
    el zócalo base derivado de la ficha histórica para impedir que una ficha contaminada pase al TTS.
    """
    from src.i18n import t
    from src.visual_scenes import extract_documentary_overlay

    used: set[str] = set()
    rendered_overlays: list[str] = []
    for narration in narrations:
        overlay = extract_documentary_overlay(
            narration,
            historical_card=historical_card,
            blueprint=blueprint,
            used_overlays=used,
            language=language,
        )
        if overlay is not None:
            rendered_overlays.append(f"{overlay.primary_text} {overlay.secondary_text}".strip())

    texts = list(rendered_overlays)
    if historical_card is not None:
        if not texts:
            texts.append(
                f"{historical_card.exact_period} · {historical_card.specific_location} {t('labels.archive_log', language)}".strip()
            )
        texts.extend(
            [
                str(historical_card.specific_location),
                str(historical_card.exact_period),
                str(historical_card.thumbnail_date_label),
                *[str(fact) for fact in historical_card.verifiable_facts],
                *[str(item) for item in historical_card.period_material_vocabulary],
            ]
        )
    return texts


def format_topic_mismatch_message(job_id: str, result: TopicValidationResult, topic: str | None) -> str:
    """Mensaje claro y accionable para el job fallado."""
    details = " | ".join(result.problems) or "sin detalles"
    return (
        f"TOPIC_MISMATCH (job {job_id}): el contenido generado no corresponde al tema solicitado "
        f"'{topic or 'n/d'}'. Se aborta antes del TTS/video para no renderizar otro tema. "
        f"Detalle: {details} Acción: reintentá con --force o corregí el tema/guion."
    )


# ---------------------------------------------------------------------------
# Candado de tema por job (invalida cachés generadas con otro tema)
# ---------------------------------------------------------------------------


def topic_fingerprint(topic: str, *, language: str = "", channel_mode: str = "") -> str:
    """Huella estable del tema efectivo (normalizado) + idioma + modo de canal."""
    normalized = " ".join(_normalized_tokens(topic))
    payload = json.dumps([normalized, language.strip().lower(), channel_mode.strip().lower()], ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_topic_lock(path: str | Path) -> dict[str, str] | None:
    lock_path = Path(path)
    if not lock_path.is_file():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("fingerprint"), str):
        return None
    return {"fingerprint": data["fingerprint"], "topic": str(data.get("topic", ""))}


def write_topic_lock(path: str | Path, *, topic: str, fingerprint: str) -> Path:
    """Escritura atómica (tmp + fsync + os.replace) del candado de tema."""
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"topic": topic, "fingerprint": fingerprint}, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(lock_path.parent), prefix=f".{lock_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, lock_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return lock_path
