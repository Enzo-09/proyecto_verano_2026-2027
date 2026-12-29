"""Grounding externo verificado (`FactPack`) previo al outline en `archive_documentary`.

Consulta la MediaWiki API de Wikipedia en inglés para el tema del job y extrae un
`FactPack` estructurado (`verified_summary`, `verified_timeline`, `verified_entities`,
`key_facts`, `verified_quotes`) que se persiste en `02a_fact_pack.json` y se inyecta
como fuente cerrada en los pasos de ficha histórica, outline, redacción y QA.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

import httpx

from src.models import FactPack, FactSheetDate
from src.script_guards import extract_chronological_years
from src.utils import get_logger

FACT_PACK_FILENAME = "02a_fact_pack.json"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_API_URL_ES = "https://es.wikipedia.org/w/api.php"
WIKIPEDIA_USER_AGENT = "yt-story-lab/1.0 (https://github.com/yt-story-lab; documentary-grounding)"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1, "enero": 1,
    "february": 2, "febrero": 2,
    "march": 3, "marzo": 3,
    "april": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "june": 6, "junio": 6,
    "july": 7, "julio": 7,
    "august": 8, "agosto": 8,
    "september": 9, "septiembre": 9,
    "october": 10, "octubre": 10,
    "november": 11, "noviembre": 11,
    "december": 12, "diciembre": 12,
}
_EN_MONTH_PATTERN = "january|february|march|april|may|june|july|august|september|october|november|december"
_ES_MONTH_PATTERN = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre"
_ISO_FULL_DATE_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\b")
_DMY_FULL_DATE_RE = re.compile(
    rf"\b([0-3]?[0-9])\s+({_EN_MONTH_PATTERN}),?\s+(1[0-9]{{3}}|20[0-2][0-9])\b",
    re.IGNORECASE,
)
_ES_DMY_FULL_DATE_RE = re.compile(
    rf"\b([0-3]?[0-9])(?:°|º)?\s+de\s+({_ES_MONTH_PATTERN})\s+de\s+(1[0-9]{{3}}|20[0-2][0-9])\b",
    re.IGNORECASE,
)
_MDY_FULL_DATE_RE = re.compile(
    rf"\b({_EN_MONTH_PATTERN})\s+([0-3]?[0-9]),?\s+(1[0-9]{{3}}|20[0-2][0-9])\b",
    re.IGNORECASE,
)
_ERA_DATE_RE = re.compile(
    r"\b("
    r"(?:c\.?\s*)?\d{1,4}\s*(?:–|-|to|a|y)\s*\d{1,4}\s*(?:BC|BCE|AD|CE|a\.?\s*C\.?|d\.?\s*C\.?)|"
    r"(?:c\.?\s*)?\d{1,4}\s*(?:BC|BCE|AD|CE|a\.?\s*C\.?|d\.?\s*C\.?)"
    r")\b",
    re.IGNORECASE,
)
_MONTH_YEAR_DATE_RE = re.compile(
    rf"\b({_EN_MONTH_PATTERN}),?\s+(1[0-9]{{3}}|20[0-2][0-9])\b",
    re.IGNORECASE,
)
_ES_MONTH_YEAR_DATE_RE = re.compile(
    rf"\b({_ES_MONTH_PATTERN})\s+de\s+(1[0-9]{{3}}|20[0-2][0-9])\b",
    re.IGNORECASE,
)
_BARE_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_NUMERIC_OR_FINDING_RE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?\s+(?:[a-zà-ÿ\-]+\s+){0,2}(?:%|percent|por\s+ciento|gears?|engranajes?|teeth|fragments?|fragmentos?|pieces?|piezas?|meters?|metres?|metros?|cm|mm|km|kil[oó]metros?|feet|ft|miles?|millas?|tons?|toneladas?|kg|years?|a[ñn]os?|centuries|siglos?|dials?|inscriptions?|inscripciones?|pages?|p[aá]ginas?|men|hombres|people|personas|crew|tripulaci[oó]n|ships?|barcos?|days?|d[ií]as?|hours?|horas?)|"
    r"(?:first|earliest|oldest|largest|smallest|known|discovered|found|dated|examined|published|revealed|reconstructed|theorized|hypothesized|constructed|built|housed|"
    r"primer[oa]?|hallad[oa]|descubiert[oa]|encontrad[oa]|examinad[oa]|publicad[oa]|revelad[oa]|fechad[oa]|construid[oa]|investigad[oa]))\b",
    re.IGNORECASE,
)
_QUOTED_EXCERPT_RE = re.compile(r'["“«]([^"”»\n]{15,240})["”»]')

# Entidades multipalabra capitalizadas (soporta partículas como de/da/di/van/von/of/the y acentos)
_MULTIWORD_ENTITY_RE = re.compile(
    r"\b([A-ZÀ-Ý][a-zà-ÿA-ZÀ-Ý'’\-]{1,}"
    r"(?:\s+(?:(?:de|da|di|del|della|van|von|der|den|la|le|el|al|of|the|for)\s+)?"
    r"[A-ZÀ-Ý][a-zà-ÿA-ZÀ-Ý'’\-]{1,}){1,5})\b"
)
# Entidades de una sola palabra capitalizada que aparecen en medio de oración (no al inicio)
_MID_SENTENCE_SINGLE_ENTITY_RE = re.compile(
    r"(?<=[a-z,;]\s)([A-ZÀ-Ý][a-zà-ÿ]{2,24})\b"
)

_NON_ENTITY_STOPWORDS = frozenset(
    {
        "the", "a", "an", "in", "on", "at", "by", "for", "from", "with", "into", "about",
        "after", "before", "during", "between", "through", "under", "over", "however",
        "although", "though", "because", "while", "when", "where", "which", "that", "this",
        "these", "those", "there", "their", "they", "them", "its", "his", "her", "other",
        "some", "many", "most", "several", "various", "such", "also", "later", "early",
        "since", "until", "within", "without", "according", "including", "following",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "spring", "summer", "autumn", "fall", "winter",
        "century", "bc", "bce", "ad", "ce", "circa",
        "english", "french", "german", "spanish", "italian", "latin", "greek", "ancient",
        "modern", "roman", "hellenistic", "medieval", "european", "american", "british",
        "history", "discovery", "origins", "description", "mechanism", "operation",
        "accuracy", "similar", "devices", "popular", "culture", "references", "external",
        "links", "further", "reading", "notes", "bibliography", "see", "also", "legacy",
        "research", "reconstruction", "investigation", "theories", "background", "overview",
        "gears", "dials", "inscriptions", "fragments", "wreck", "shipwreck",
        # Español
        "el", "la", "los", "las", "un", "una", "unos", "unas", "en", "de", "del", "al",
        "por", "para", "con", "sin", "sobre", "entre", "desde", "hasta", "hacia", "durante",
        "tras", "ante", "bajo", "según", "aunque", "porque", "mientras", "cuando", "donde",
        "como", "pero", "sino", "además", "también", "tampoco", "sin", "embargo", "luego",
        "después", "antes", "entonces", "así", "esto", "esta", "este", "esos", "esas", "aquel",
        "aquella", "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
        "septiembre", "octubre", "noviembre", "diciembre", "lunes", "martes", "miércoles",
        "jueves", "viernes", "sábado", "domingo", "primavera", "verano", "otoño", "invierno",
        "siglo", "historia", "descubrimiento", "investigación", "teorías", "referencias",
        "enlaces", "bibliografía", "notas", "legado", "origen", "orígenes", "contexto",
    }
)


def _clean_search_queries(topic: str) -> list[str]:
    """Genera consultas candidatas limpias para buscar el artículo correcto en Wikipedia."""
    raw = re.sub(r"\s+", " ", topic).strip()
    if not raw:
        return []
    candidates: list[str] = []

    def _add(q: str) -> None:
        cleaned = q.strip(" :-–—\"'")
        if cleaned and cleaned.casefold() not in {c.casefold() for c in candidates}:
            candidates.append(cleaned)

    # Si el tema tiene subtítulo ("The Antikythera Mechanism: The Ancient Greek Computer..."),
    # probar primero el sujeto principal antes de ':' o '—'
    for sep in (":", "—", " - "):
        if sep in raw:
            head = raw.split(sep, 1)[0].strip()
            if len(head) >= 4:
                _add(head)
                break
    _add(raw)
    return candidates


def _is_valid_entity_candidate(candidate: str) -> bool:
    cleaned = candidate.strip(" ,.;:()[]\"'’")
    if len(cleaned) < 3 or len(cleaned) > 70:
        return False
    words = cleaned.split()
    if not words:
        return False
    # Descartar si todas las palabras son stopwords/meses/encabezados genéricos
    meaningful = [w for w in words if w.casefold() not in _NON_ENTITY_STOPWORDS]
    if not meaningful:
        return False
    # Descartar si empieza con artículo + palabra genérica única ("The mechanism")
    if len(words) == 2 and words[0].casefold() in {"the", "a", "an", "in", "on", "at"}:
        if words[1].casefold() in _NON_ENTITY_STOPWORDS:
            return False
    # Descartar números puros o fechas
    if all(re.fullmatch(r"[\d\-–]+", w) for w in meaningful):
        return False
    return True


def _extract_entities_from_text(
    text: str,
    *,
    topic: str,
    title: str | None = None,
    max_entities: int = 80,
) -> list[str]:
    entities: list[str] = []
    seen: set[str] = set()

    def _push(raw_ent: str) -> None:
        ent = re.sub(r"\s+", " ", raw_ent).strip(" ,.;:()[]\"'’")
        # Quitar prefijo de artículo inicial si duplica una entidad ("The Antikythera Mechanism" -> mantener ambos o el núcleo)
        if not _is_valid_entity_candidate(ent):
            return
        key = ent.casefold()
        if key not in seen:
            seen.add(key)
            entities.append(ent)

    if title:
        _push(title)
    for query in _clean_search_queries(topic):
        if len(query) <= 65:
            _push(query)

    # 1) Entidades multipalabra capitalizadas (personas, museos, lugares, instituciones)
    for match in _MULTIWORD_ENTITY_RE.finditer(text):
        cand = match.group(1).strip()
        # Si comienza con conector o artículo seguido de nombre propio ("In Athens" -> "Athens")
        parts = cand.split()
        while parts and parts[0].casefold() in {
            "in", "on", "at", "by", "for", "from", "with", "into", "after", "before",
            "during", "however", "although", "while", "when", "where", "since", "until",
            "according", "including", "near", "off", "under", "over", "about", "around",
        }:
            parts.pop(0)
        if not parts:
            continue
        cleaned_cand = " ".join(parts)
        _push(cleaned_cand)
        if len(entities) >= max_entities:
            return entities

    # 2) Entidades de una sola palabra en medio de oración (Archimedes, Athens, Greece, Stais, etc.)
    for match in _MID_SENTENCE_SINGLE_ENTITY_RE.finditer(text):
        cand = match.group(1).strip()
        if cand.casefold() in _NON_ENTITY_STOPWORDS:
            continue
        _push(cand)
        if len(entities) >= max_entities:
            return entities

    return entities


def _extract_date_from_sentence(sentence: str) -> str | None:
    """Extrae de manera determinista la fecha explícita más completa presente en UNA sola oración.

    Prioriza fechas completas (`YYYY-MM-DD`, `DD Month YYYY`, `Month DD, YYYY` normalizadas a ISO
    `YYYY-MM-DD`), luego eras (`BC`/`BCE`/`AD`/`CE`), `Month YYYY` y finalmente `YYYY`.
    Nunca hereda el año de una oración anterior para combinarlo con un día/mes sin año.
    """
    m_iso = _ISO_FULL_DATE_RE.search(sentence)
    if m_iso:
        return f"{int(m_iso.group(1)):04d}-{int(m_iso.group(2)):02d}-{int(m_iso.group(3)):02d}"

    m_es_dmy = _ES_DMY_FULL_DATE_RE.search(sentence)
    if m_es_dmy:
        day = int(m_es_dmy.group(1))
        month = _MONTH_NAME_TO_NUM.get(m_es_dmy.group(2).lower())
        year = int(m_es_dmy.group(3))
        if month and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    m_dmy = _DMY_FULL_DATE_RE.search(sentence)
    if m_dmy:
        day = int(m_dmy.group(1))
        month = _MONTH_NAME_TO_NUM.get(m_dmy.group(2).lower())
        year = int(m_dmy.group(3))
        if month and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    m_mdy = _MDY_FULL_DATE_RE.search(sentence)
    if m_mdy:
        month = _MONTH_NAME_TO_NUM.get(m_mdy.group(1).lower())
        day = int(m_mdy.group(2))
        year = int(m_mdy.group(3))
        if month and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    m_era = _ERA_DATE_RE.search(sentence)
    if m_era:
        return re.sub(r"\s+", " ", m_era.group(1)).strip(" ,.")

    m_es_my = _ES_MONTH_YEAR_DATE_RE.search(sentence)
    if m_es_my:
        month = _MONTH_NAME_TO_NUM.get(m_es_my.group(1).lower())
        year = int(m_es_my.group(2))
        if month:
            return f"{year:04d}-{month:02d}"

    m_my = _MONTH_YEAR_DATE_RE.search(sentence)
    if m_my:
        return f"{m_my.group(1).capitalize()} {m_my.group(2)}"

    chrono_years = extract_chronological_years(sentence, exclude_contextual_mentions=True)
    if chrono_years:
        return str(chrono_years[0])

    return None


def _extract_timeline_from_text(text: str, *, max_items: int = 16) -> list[FactSheetDate]:
    timeline: list[FactSheetDate] = []
    seen_keys: set[tuple[str, str]] = set()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    for para in paragraphs:
        # Omitir líneas que parecen encabezados de sección sin puntuación final
        if len(para.split()) <= 6 and not para.endswith((".", "!", "?")):
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent_clean = re.sub(r"\s+", " ", sent).strip()
            if len(sent_clean) < 25 or len(sent_clean) > 280:
                continue
            date_label = _extract_date_from_sentence(sent_clean)
            if not date_label:
                continue
            event_snippet = sent_clean[:180].rstrip(" ,;:")
            key = (date_label.casefold(), event_snippet[:60].casefold())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            timeline.append(FactSheetDate(date=date_label, event=event_snippet))
            if len(timeline) >= max_items:
                return timeline
    return timeline


def _extract_key_facts_from_text(text: str, *, max_facts: int = 20) -> list[str]:
    facts: list[str] = []
    seen: set[str] = set()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    for para in paragraphs:
        if len(para.split()) <= 6 and not para.endswith((".", "!", "?")):
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent_clean = re.sub(r"\s+", " ", sent).strip()
            if len(sent_clean) < 35 or len(sent_clean) > 320:
                continue
            if not _NUMERIC_OR_FINDING_RE.search(sent_clean):
                continue
            key = sent_clean.casefold()
            if key in seen:
                continue
            seen.add(key)
            facts.append(sent_clean)
            if len(facts) >= max_facts:
                return facts
    return facts


def _extract_quotes_from_text(text: str, *, max_quotes: int = 10) -> list[str]:
    quotes: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_EXCERPT_RE.finditer(text):
        quote = re.sub(r"\s+", " ", match.group(1)).strip()
        if len(quote.split()) < 4:
            continue
        key = quote.casefold()
        if key not in seen:
            seen.add(key)
            quotes.append(quote)
            if len(quotes) >= max_quotes:
                break
    return quotes


def build_fact_pack_from_wikipedia_extract(
    topic: str,
    *,
    title: str,
    extract: str,
    source_url: str | None = None,
    fetched_at: datetime | None = None,
) -> FactPack:
    """Construye un `FactPack` estructurado y determinista desde el texto plano de Wikipedia."""
    cleaned_extract = re.sub(r"\r\n?", "\n", extract or "").strip()
    # Limitar análisis a los primeros ~18.000 caracteres para mantener el paquete compacto y relevante
    bounded_text = cleaned_extract[:18000]

    # Resumen limpio: primeros 2-3 párrafos sustanciosos (introducción del artículo)
    raw_paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n+", bounded_text)
        if p.strip()
    ]
    lead_paragraphs = [
        p for p in raw_paragraphs if len(p) >= 60 and p.endswith((".", "!", "?"))
    ][:3]
    summary = " ".join(lead_paragraphs).strip()
    if len(summary) > 1400:
        summary = summary[:1397].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
    if not summary:
        summary = (bounded_text[:800].strip() or f"Verified summary for {title or topic}.")

    timeline = _extract_timeline_from_text(bounded_text, max_items=16)
    entities = _extract_entities_from_text(bounded_text, topic=topic, title=title, max_entities=80)
    key_facts = _extract_key_facts_from_text(bounded_text, max_facts=20)
    if not key_facts and lead_paragraphs:
        key_facts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(lead_paragraphs[0]) if len(s.strip()) >= 30][:5]
    quotes = _extract_quotes_from_text(bounded_text, max_quotes=10)

    return FactPack(
        topic=topic.strip(),
        source_title=title.strip() or None,
        source_url=source_url.strip() if source_url and source_url.strip() else None,
        verified_summary=summary,
        verified_timeline=timeline,
        verified_entities=entities,
        key_facts=key_facts,
        verified_quotes=quotes,
        fetched_at=fetched_at or datetime.now(timezone.utc),
    )


def fetch_wikipedia_fact_pack(
    topic: str,
    *,
    language: str = "en",
    timeout_sec: float = 12.0,
    http_client: httpx.Client | None = None,
) -> FactPack | None:
    """Consulta Wikipedia MediaWiki API (según `language`, con fallback a inglés) y devuelve un `FactPack` verificado.

    Ante errores de red, timeout o ausencia de resultados, registra un WARNING y devuelve `None`
    sin interrumpir el pipeline.
    """
    logger = get_logger(__name__)
    queries = _clean_search_queries(topic)
    if not queries:
        return None

    api_urls = (
        [WIKIPEDIA_API_URL_ES, WIKIPEDIA_API_URL]
        if (language or "").strip().lower().startswith("es")
        else [WIKIPEDIA_API_URL]
    )

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=timeout_sec,
        headers={"User-Agent": WIKIPEDIA_USER_AGENT},
        follow_redirects=True,
    )
    try:
        selected_title: str | None = None
        selected_api_url = api_urls[0]
        for api_url in api_urls:
            for query in queries:
                search_resp = client.get(
                    api_url,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": 3,
                        "format": "json",
                        "utf8": 1,
                    },
                )
                search_resp.raise_for_status()
                payload: dict[str, Any] = search_resp.json()
                hits = payload.get("query", {}).get("search", [])
                if hits:
                    selected_title = str(hits[0].get("title", "")).strip() or None
                    if selected_title:
                        selected_api_url = api_url
                        break
            if selected_title:
                break

        if not selected_title:
            logger.warning("FactPack: Wikipedia no devolvió resultados para el tema %r.", topic)
            return None

        extract_resp = client.get(
            selected_api_url,
            params={
                "action": "query",
                "prop": "extracts|info",
                "explaintext": 1,
                "exsectionformat": "plain",
                "inprop": "url",
                "redirects": 1,
                "titles": selected_title,
                "format": "json",
                "utf8": 1,
            },
        )
        extract_resp.raise_for_status()
        extract_payload: dict[str, Any] = extract_resp.json()
        pages = extract_payload.get("query", {}).get("pages", {})
        if not isinstance(pages, dict) or not pages:
            logger.warning("FactPack: Wikipedia no devolvió páginas para %r.", selected_title)
            return None

        page_data = next(iter(pages.values()))
        if not isinstance(page_data, dict) or page_data.get("missing") is not None:
            logger.warning("FactPack: artículo faltante en Wikipedia para %r.", selected_title)
            return None

        resolved_title = str(page_data.get("title", selected_title)).strip() or selected_title
        extract_text = str(page_data.get("extract", "")).strip()
        full_url = str(page_data.get("fullurl", "")).strip() or None
        if not extract_text:
            logger.warning("FactPack: extracto vacío en Wikipedia para %r.", resolved_title)
            return None

        fact_pack = build_fact_pack_from_wikipedia_extract(
            topic,
            title=resolved_title,
            extract=extract_text,
            source_url=full_url,
        )
        logger.info(
            "FactPack obtenido desde Wikipedia (%r): %d entidades, %d hitos, %d hechos clave.",
            resolved_title,
            len(fact_pack.verified_entities),
            len(fact_pack.verified_timeline),
            len(fact_pack.key_facts),
        )
        return fact_pack
    except Exception as exc:
        logger.warning("FactPack: no se pudo consultar Wikipedia para %r (%s); continuando sin FactPack externo.", topic, exc)
        return None
    finally:
        if owns_client:
            client.close()
