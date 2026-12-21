"""Etapa 01 — Generación de guion (`01_source.json` -> `02_script.json`).

Pipeline de 3 pasos para historias originales:
  - Paso 1 (`01a_outline.md`): genera y guarda `runs/<job_id>/02a_blueprint.json`.
  - Paso 2 (`01b_block_writer.md`): genera bloque por bloque con continuidad estricta
    (`fact_sheet`, `rolling_summary`, `active_props_and_setting`, últimas 120 palabras)
    y guarda progreso incremental en `runs/<job_id>/02a_blocks_progress.json`.
  - Paso 3 (`01c_script_qa.md` + validación determinista): audita clichés prohibidos
    y solapamiento de n-gramas entre bloques, regenera selectivamente solo los bloques
    con `severity == "blocker"` (máximo 1 reintento por bloque), guarda el reporte
    final en `runs/<job_id>/02b_script_qa.json` y ensambla `02_script.json`.

Implementa ejecución estrictamente idempotente, carga dinámica de prompts desde
`prompts/`, soporte para `--test-mode` (30–45 s) y `--force`, registro de
orígenes procesados en SQLite y acumulación de tokens/costo en el job.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from src.db import create_job, get_job, init_db, mark_source_processed, update_job_stage
from src.models import (
    BlockWriterOutput,
    BlocksProgressDocument,
    BlueprintBlock,
    ChannelConfig,
    FactSheet,
    GeneratedBlockRecord,
    HistoricalCard,
    JobRunConfig,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAIssue,
    ScriptQAReport,
    SourceDocument,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse, OpenAICompatibleLLM
from src.script_guards import (
    detect_character_name_collision,
    detect_invented_dialogue,
    detect_second_person_perspective,
    detect_sleep_alert_words,
    detect_sleep_archetype_leakage,
    detect_sleep_fast_dialogue,
    detect_sleep_perspective_shift,
    detect_structural_markers,
    normalize_channel_mode,
)
from src.sources.reddit import (
    build_source_from_pinned_post,
    fetch_next_reddit_story,
    fetch_reddit_story_by_id,
)
from src.topic_guard import (
    BLUEPRINT_TOPIC_MIN_RATIO,
    CARD_TOPIC_MIN_RATIO,
    SCRIPT_TOPIC_MIN_RATIO,
    TOPIC_LOCK_FILENAME,
    TopicMismatchError,
    TopicValidationResult,
    anchor_hits,
    collect_zocalo_texts,
    format_topic_mismatch_message,
    read_topic_lock,
    topic_coverage,
    topic_fingerprint,
    validate_topic_alignment,
    write_topic_lock,
)
from src.tts_text_normalizer import sanitize_text_for_tts
from src.utils import generate_job_id, get_logger, load_effective_channel_config

SOURCE_FILENAME = "01_source.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
FACT_SHEET_FILENAME = "02a_fact_sheet.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
BLOCKS_PROGRESS_FILENAME = "02a_blocks_progress.json"
SCRIPT_QA_FILENAME = "02b_script_qa.json"
SCRIPT_FILENAME = "02_script.json"

PROMPT_FACT_CHECK = "01_fact_check.md"
PROMPT_FACT_SHEET_ARCHIVE = "01_fact_sheet_archive.md"
PROMPT_FACT_CHECK_SLEEP = "01_fact_check_sleep.md"
PROMPT_OUTLINE = "01a_outline.md"
PROMPT_OUTLINE_ARCHIVE = "01a_outline_archive.md"
PROMPT_OUTLINE_SLEEP = "01a_outline_sleep.md"
PROMPT_BLOCK_WRITER = "01b_block_writer.md"
PROMPT_BLOCK_WRITER_ARCHIVE = "01b_block_writer_archive.md"
PROMPT_BLOCK_WRITER_SLEEP = "01b_block_writer_sleep.md"
PROMPT_SCRIPT_QA = "01c_script_qa.md"
PROMPT_SCRIPT_QA_ARCHIVE = "01c_script_qa_archive.md"
PROMPT_SCRIPT_QA_SLEEP = "01c_script_qa_sleep.md"
PROMPT_POLISH = "oral_polish.md"
PROMPT_SEGMENT = "scene_segmentation.md"
PROMPT_REWRITE_SECTION = "01d_rewrite_section.md"
PROMPT_TOPIC_LOCK_RETRY = "01e_topic_lock_retry.md"

_MODE_PROMPT_MAP: dict[tuple[str, str], str] = {
    (PROMPT_FACT_CHECK, "archive_documentary"): PROMPT_FACT_SHEET_ARCHIVE,
    (PROMPT_FACT_CHECK, "sleep_history"): PROMPT_FACT_CHECK_SLEEP,
    (PROMPT_OUTLINE, "archive_documentary"): PROMPT_OUTLINE_ARCHIVE,
    (PROMPT_OUTLINE, "sleep_history"): PROMPT_OUTLINE_SLEEP,
    (PROMPT_BLOCK_WRITER, "archive_documentary"): PROMPT_BLOCK_WRITER_ARCHIVE,
    (PROMPT_BLOCK_WRITER, "sleep_history"): PROMPT_BLOCK_WRITER_SLEEP,
    (PROMPT_SCRIPT_QA, "archive_documentary"): PROMPT_SCRIPT_QA_ARCHIVE,
    (PROMPT_SCRIPT_QA, "sleep_history"): PROMPT_SCRIPT_QA_SLEEP,
}

WORDS_PER_SECOND = 2.5
TEST_MODE_TARGET_WORDS = 105
TEST_MODE_TARGET_DURATION_SEC = 40
NORMAL_ORIGINAL_MIN_WORDS = 3000
TARGET_WORDS_PER_BLOCK = 300
MAX_WORD_LOSS_RATIO = 0.20
LAST_BLOCK_TAIL_WORDS = 120
OVERLAP_PREV_TAIL_WORDS = 150
OVERLAP_CURR_HEAD_WORDS = 100
OVERLAP_NGRAM_SIZE = 5
SENTENCE_SIMILARITY_THRESHOLD = 0.78
MIN_SENTENCE_WORDS_FOR_DEDUP = 5
DEFAULT_SCRIPT_OLLAMA_NUM_CTX = 16384
PARAGRAPH_NGRAM_SIZE = 3
PARAGRAPH_SIMILARITY_THRESHOLD = 0.5
MIN_PARAGRAPH_WORDS_FOR_DEDUP = 15
MONOLITHIC_PARAGRAPH_WORDS = 55
MONOLITHIC_WINDOW_SENTENCES = 2
CONTINUITY_TAIL_SENTENCES = 2
MIN_SHARED_CONTENT_BIGRAMS = 5

_DEDUP_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "onto", "over", "under",
        "about", "after", "before", "what", "when", "where", "which", "while", "who", "whom",
        "are", "was", "were", "been", "being", "has", "have", "had", "its", "his", "her",
        "their", "our", "your", "not", "but", "than", "then", "there", "here", "they", "them",
        "los", "las", "una", "unos", "unas", "del", "por", "para", "con", "sin", "sobre",
        "entre", "desde", "hasta", "que", "como", "cuando", "donde", "era", "fue", "son",
        "sus", "pero", "esta", "este", "esto",
    }
)
_APPOSITIVE_INTRO_RE = re.compile(
    r"\b([A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+){0,2}),\s+"
    r"((?:a|an|the|un|una|el|la)\s+(?:[a-zà-ÿ-]+\s+){0,3}[a-zà-ÿ-]+)\s*,",
)
_BOGUS_META_BLOCK_TITLE_RE = re.compile(r"^\s*visual[_\s-]*anchors?\b", re.IGNORECASE)

BANNED_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bdrawing us closer to the truth\b",
        r"\bcloser to the truth of what happened\b",
        r"\bthat fateful day\b",
        r"\baquel fat[ií]dico d[ií]a\b",
        r"\bleaving historians and scholars to wonder\b",
        r"\bhistorians and scholars\b",
        r"\bdejando a historiadores y acad[eé]micos\b",
        r"\bremains a mystery to this day\b",
        r"\bsigue siendo un misterio hasta hoy\b",
        r"\bonly time will tell\b",
        r"\bshrouded in mystery\b",
        r"\benvuelto en misterio\b",
        r"\betched in history\b",
        r"\bscent of decay\b",
        r"\bancient decay\b",
        r"\bthick with the scent of\b",
        r"\bolor a podredumbre\b",
        r"\beerie elongated shadows\b",
        r"\blabyrinth of shadows\b",
        r"\bshadows danced\b",
        r"\bdancing shadows\b",
        r"\bsombras danzantes\b",
        r"\bchill(?:s)?\s+(?:run|ran|running)\s+down\s+(?:his|her|their|my)\s+spine\b",
        r"\bsent shivers\b",
        r"\bescalofr[ií]o\s+recorri[oó]\s+su\s+espalda\b",
        r"\bthe silence was deafening\b",
        r"\bel silencio era ensordecedor\b",
        r"\bechoed through the halls\b",
        r"\bunbeknownst to\b",
        r"\btapestry of\b",
        r"\btestament to\b",
        r"\bdelve(?:s|d|ing)?\b",
        r"\bwhispering shadows\b",
    )
)

SLEEP_BANNED_META_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bhistorians\s+(?:debate|suggest|suggesting|believe|argue|note|agree|disagree|speculate)\b",
        r"\bsome\s+sources\s+(?:suggest|suggesting|claim|claiming|state|stating|indicate|indicating)\b",
        r"\bremains?\s+unclear\b",
        r"\bscholars\s+(?:debate|suggest|believe|argue|wonder|speculate)\b",
        r"\bit\s+is\s+(?:widely\s+)?believed\s+that\b",
        r"\baccording\s+to\s+(?:historians|scholars|some\s+sources|modern\s+historians)\b",
        r"\barchaeological\s+evidence\s+suggests?\b",
        r"\bmodern\s+historians\b",
        r"\blos\s+historiadores\s+(?:debaten|sugieren|creen|especulan)\b",
        r"\balgunas\s+fuentes\s+(?:sugieren|indican|afirman)\b",
        r"\bsigue\s+sin\s+estar\s+claro\b",
        r"\bpermanece\s+incierto\b",
    )
)

_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_DIRECT_QUOTE_RE = re.compile(r'["“«]([^"”»]{8,240})["”»]')

_PURPOSE_MOOD_MAP: dict[tuple[str, str], str] = {
    ("calm_sleep", "hook_paradox"): "calm",
    ("calm_sleep", "setting_scene"): "serene",
    ("calm_sleep", "rising_detail"): "peaceful",
    ("calm_sleep", "turning_point"): "gentle",
    ("calm_sleep", "aftermath"): "soothing",
    ("calm_sleep", "reflection_outro"): "sleepy",
    ("investigative_documentary", "hook_paradox"): "mysterious",
    ("investigative_documentary", "setting_scene"): "atmospheric",
    ("investigative_documentary", "rising_detail"): "intriguing",
    ("investigative_documentary", "turning_point"): "tense",
    ("investigative_documentary", "aftermath"): "somber",
    ("investigative_documentary", "reflection_outro"): "reflective",
}


@dataclass(slots=True)
class ScriptStageResult:
    """Resultado de ejecutar la etapa 01."""

    job_id: str
    script: ScriptDocument
    script_path: Path
    source_path: Path
    skipped: bool
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    blueprint_path: Path | None = None
    qa_report_path: Path | None = None
    historical_card_path: Path | None = None


def _resolve_mode_prompt(prompts_dir: Path, base_filename: str, channel_mode: str) -> str:
    """Devuelve la plantilla aislada por modo si existe en `prompts_dir`, o la genérica como fallback."""
    mode = normalize_channel_mode(channel_mode)
    candidate = _MODE_PROMPT_MAP.get((base_filename, mode))
    if candidate and (prompts_dir / candidate).is_file():
        return candidate
    return base_filename


def _build_fact_sheet_from_card(card: HistoricalCard) -> FactSheet:
    """Construye un `FactSheet` estructurado a partir de la ficha histórica del Paso 0."""
    return FactSheet(
        exact_location=card.specific_location,
        entities=list(card.real_entities),
        key_dates=list(card.key_dates),
        confirmed_facts=list(card.verifiable_facts),
        verified_quotes=list(card.verified_quotes),
        disputed_or_unknown=list(card.legend_or_unconfirmed),
    )


def _merge_card_into_fact_sheet(fact_sheet: FactSheet, card: HistoricalCard | None) -> FactSheet:
    """Enriquece el `FactSheet` del blueprint con campos verificados del Paso 0 sin duplicar."""
    if card is None:
        return fact_sheet

    exact_location = fact_sheet.exact_location or card.specific_location
    entities = list(fact_sheet.entities)
    existing_entity_names = {e.name.strip().lower() for e in entities}
    for ent in card.real_entities:
        if ent.name.strip().lower() not in existing_entity_names:
            entities.append(ent)
            existing_entity_names.add(ent.name.strip().lower())

    key_dates = list(fact_sheet.key_dates)
    existing_dates = {(kd.date.strip().lower(), kd.event.strip().lower()) for kd in key_dates}
    for kd in card.key_dates:
        pair = (kd.date.strip().lower(), kd.event.strip().lower())
        if pair not in existing_dates:
            key_dates.append(kd)
            existing_dates.add(pair)

    confirmed = list(fact_sheet.confirmed_facts)
    existing_confirmed = {f.strip().lower() for f in confirmed}
    for fact in card.verifiable_facts:
        if fact.strip().lower() not in existing_confirmed:
            confirmed.append(fact)
            existing_confirmed.add(fact.strip().lower())

    verified_quotes = list(fact_sheet.verified_quotes)
    existing_quotes = {q.strip().lower() for q in verified_quotes}
    for quote in card.verified_quotes:
        if quote.strip().lower() not in existing_quotes:
            verified_quotes.append(quote)
            existing_quotes.add(quote.strip().lower())

    disputed = list(fact_sheet.disputed_or_unknown)
    existing_disputed = {d.strip().lower() for d in disputed}
    for item in card.legend_or_unconfirmed:
        if item.strip().lower() not in existing_disputed:
            disputed.append(item)
            existing_disputed.add(item.strip().lower())

    return FactSheet(
        exact_location=exact_location,
        entities=entities,
        key_dates=key_dates,
        confirmed_facts=confirmed,
        verified_quotes=verified_quotes,
        disputed_or_unknown=disputed,
    )


def _render_prompt(prompts_dir: Path, filename: str, **variables: object) -> str:
    path = prompts_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt no encontrado: {path}")
    text = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace(f"{{{{{key}}}}}", str(value))
    return text


def _word_count(text: str) -> int:
    return len(text.split())


def _tail_words(text: str, count: int) -> str:
    words = text.split()
    if len(words) <= count:
        return text.strip()
    return " ".join(words[-count:])


def _try_load_valid_source(source_path: Path) -> SourceDocument | None:
    if not source_path.is_file():
        return None
    try:
        return load_json_model(SourceDocument, source_path)
    except ValidationError:
        return None


def _try_load_valid_historical_card(card_path: Path) -> HistoricalCard | None:
    if not card_path.is_file():
        return None
    try:
        return load_json_model(HistoricalCard, card_path)
    except ValidationError:
        return None


def _try_load_valid_blueprint(blueprint_path: Path) -> ScriptBlueprint | None:
    if not blueprint_path.is_file():
        return None
    try:
        return load_json_model(ScriptBlueprint, blueprint_path)
    except ValidationError:
        return None


def _try_load_blocks_progress(progress_path: Path) -> BlocksProgressDocument | None:
    if not progress_path.is_file():
        return None
    try:
        return load_json_model(BlocksProgressDocument, progress_path)
    except ValidationError:
        return None


def _resolve_script_num_ctx(channel_cfg: ChannelConfig) -> int:
    """Calcula un `num_ctx` explícito adecuado para Ollama (ej. `qwen3.5:9b`)."""
    if channel_cfg.llm.num_ctx is not None:
        return channel_cfg.llm.num_ctx
    raw_env = (os.getenv("LLM_NUM_CTX") or "").strip()
    if raw_env:
        try:
            return max(DEFAULT_SCRIPT_OLLAMA_NUM_CTX, int(raw_env))
        except ValueError:
            pass
    return DEFAULT_SCRIPT_OLLAMA_NUM_CTX


def _compute_original_targets(
    channel_cfg: ChannelConfig,
    test_mode: bool,
    *,
    job_run_cfg: JobRunConfig | None = None,
) -> tuple[int, int, int]:
    """Devuelve `(target_words, num_blocks, target_duration_sec)`."""
    if test_mode:
        return TEST_MODE_TARGET_WORDS, 1, TEST_MODE_TARGET_DURATION_SEC

    script_cfg = channel_cfg.script
    if job_run_cfg is not None and job_run_cfg.target_words is not None:
        target_words = job_run_cfg.target_words
    elif job_run_cfg is not None and job_run_cfg.target_duration_minutes is not None:
        target_words = max(1, round(job_run_cfg.target_duration_minutes * 60.0 * WORDS_PER_SECOND))
    elif script_cfg.min_words is not None and script_cfg.max_words is not None:
        target_words = round((script_cfg.min_words + script_cfg.max_words) / 2)
    elif script_cfg.min_words is not None:
        target_words = script_cfg.min_words
    elif script_cfg.max_words is not None:
        target_words = script_cfg.max_words
    elif script_cfg.target_duration_sec is not None:
        target_words = max(1, round(script_cfg.target_duration_sec * WORDS_PER_SECOND))
    else:
        target_words = max(channel_cfg.source.min_words, NORMAL_ORIGINAL_MIN_WORDS)

    if job_run_cfg is not None and job_run_cfg.target_duration_minutes is not None:
        target_duration_sec = max(30, round(job_run_cfg.target_duration_minutes * 60.0))
    elif job_run_cfg is not None and job_run_cfg.target_words is not None:
        target_duration_sec = max(60, round(target_words / WORDS_PER_SECOND))
    elif script_cfg.target_duration_sec is not None:
        target_duration_sec = script_cfg.target_duration_sec
    else:
        target_duration_sec = max(60, round(target_words / WORDS_PER_SECOND))

    min_blocks = 1 if target_words < TARGET_WORDS_PER_BLOCK * 3 else 3
    num_blocks = max(min_blocks, min(10, round(target_words / TARGET_WORDS_PER_BLOCK)))
    return target_words, num_blocks, target_duration_sec


def _compute_scene_range(channel_cfg: ChannelConfig, target_words: int, test_mode: bool) -> tuple[int, int]:
    """Devuelve `(min_scenes, max_scenes)` objetivo para la segmentación (flujo Reddit)."""
    if test_mode:
        return 1, 4
    script_cfg = channel_cfg.script
    default_min = max(1, round(target_words / 95))
    default_max = max(default_min, round(target_words / 60))
    if script_cfg.min_scenes is not None and script_cfg.max_scenes is not None:
        return script_cfg.min_scenes, script_cfg.max_scenes
    if script_cfg.min_scenes is not None:
        return script_cfg.min_scenes, max(script_cfg.min_scenes, default_max)
    if script_cfg.max_scenes is not None:
        return min(default_min, script_cfg.max_scenes), script_cfg.max_scenes
    return default_min, default_max


def _split_range_evenly(min_total: int, max_total: int, num_chunks: int) -> list[tuple[int, int]]:
    """Distribuye un rango `[min_total, max_total]` entre `num_chunks` bloques."""
    count = max(1, num_chunks)
    min_base, min_rem = divmod(max(count, min_total), count)
    max_base, max_rem = divmod(max(count, max_total), count)
    ranges: list[tuple[int, int]] = []
    for idx in range(count):
        low = min_base + (1 if idx < min_rem else 0)
        high = max(low, max_base + (1 if idx < max_rem else 0))
        ranges.append((low, high))
    return ranges


def _split_text_into_chunks(text: str, max_words: int) -> list[str]:
    """Divide texto largo por párrafos en bloques de hasta `~max_words` palabras."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned.split()) <= round(max_words * 1.4):
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())
        if current and current_words + para_words > max_words:
            chunks.append("\n\n".join(current))
            current = [para]
            current_words = para_words
        else:
            current.append(para)
            current_words += para_words
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [cleaned]


def _estimate_max_tokens(target_words: int, *, is_json: bool = False, configured: int | None = None) -> int:
    """Calcula un `max_tokens` seguro para evitar truncado según extensión y formato."""
    multiplier = 3.0 if is_json else 1.8
    estimated = max(1024 if is_json else 768, round(target_words * multiplier))
    if configured is not None:
        return max(configured, estimated)
    return estimated


def _format_target_minutes(target_duration_sec: int) -> str:
    minutes = target_duration_sec / 60.0
    if abs(minutes - round(minutes)) < 0.05 and minutes >= 1.0:
        return str(round(minutes))
    return f"{minutes:.1f}"


def detect_banned_cliches(text: str) -> list[str]:
    """Detecta clichés prohibidos (case-insensitive) en un bloque de narración."""
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in BANNED_CLICHE_PATTERNS:
        for match in pattern.finditer(text):
            matched_str = match.group(0).strip()
            key = matched_str.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(matched_str)
    return matches


def detect_ngram_overlaps(
    prev_text: str,
    curr_text: str,
    *,
    prev_tail_words: int = OVERLAP_PREV_TAIL_WORDS,
    curr_head_words: int = OVERLAP_CURR_HEAD_WORDS,
    ngram_size: int = OVERLAP_NGRAM_SIZE,
) -> list[str]:
    """Detecta solapamiento de n-gramas entre las últimas palabras de un bloque y las primeras del siguiente."""
    prev_tokens = _WORD_TOKEN_RE.findall(prev_text.lower())[-prev_tail_words:]
    curr_tokens = _WORD_TOKEN_RE.findall(curr_text.lower())[:curr_head_words]
    if len(prev_tokens) < ngram_size or len(curr_tokens) < ngram_size:
        return []

    prev_ngrams = {
        tuple(prev_tokens[i : i + ngram_size])
        for i in range(len(prev_tokens) - ngram_size + 1)
    }
    overlaps: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for i in range(len(curr_tokens) - ngram_size + 1):
        gram = tuple(curr_tokens[i : i + ngram_size])
        if gram in prev_ngrams and gram not in seen:
            seen.add(gram)
            overlaps.append(" ".join(gram))
    return overlaps


def detect_sleep_meta_phrases(text: str) -> list[str]:
    """Detecta frases meta-históricas o de ensayo académico prohibidas en modo `sleep_history`."""
    matches: list[str] = []
    seen: set[str] = set()
    for pattern in SLEEP_BANNED_META_PATTERNS:
        for match in pattern.finditer(text):
            matched_str = match.group(0).strip()
            key = matched_str.lower()
            if key and key not in seen:
                seen.add(key)
                matches.append(matched_str)
    return matches


def detect_anachronisms(text: str, anachronisms_to_avoid: list[str]) -> list[str]:
    """Detecta menciones literales (case-insensitive) de anacronismos prohibidos."""
    matches: list[str] = []
    seen: set[str] = set()
    for item in anachronisms_to_avoid:
        cleaned = item.strip()
        if len(cleaned) < 3:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(cleaned) + r"(?!\w)", re.IGNORECASE)
        if pattern.search(text):
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                matches.append(cleaned)
    return matches


def _split_sentences(text: str) -> list[str]:
    """Divide texto en oraciones preservando signos de puntuación finales."""
    sentences: list[str] = []
    for paragraph in text.splitlines():
        para = paragraph.strip()
        if not para:
            continue
        for part in _SENTENCE_SPLIT_RE.split(para):
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _normalize_sentence(sentence: str) -> str:
    """Normaliza una oración a tokens alfanuméricos en minúscula para comparar similitud."""
    return " ".join(_WORD_TOKEN_RE.findall(sentence.lower()))


def sentence_similarity(sentence_a: str, sentence_b: str) -> float:
    """Calcula el ratio de similitud (0.0–1.0) entre dos oraciones normalizadas."""
    norm_a = _normalize_sentence(sentence_a)
    norm_b = _normalize_sentence(sentence_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio()


def build_used_facts_and_quotes_memory(previous_blocks: list[GeneratedBlockRecord]) -> str:
    """Construye un resumen compacto de hechos, citas y cierres ya usados en bloques previos."""
    if not previous_blocks:
        return "(ninguno todavía — este es el primer bloque)"

    facts: list[str] = []
    seen_facts: set[str] = set()
    quotes: list[str] = []
    seen_quotes: set[str] = set()
    anchor_lines: list[str] = []
    seen_lines: set[str] = set()

    for rec in previous_blocks:
        for item in rec.new_facts_or_names_introduced:
            cleaned = item.strip()
            key = cleaned.casefold()
            if cleaned and key not in seen_facts:
                seen_facts.add(key)
                facts.append(cleaned)

        for match in _DIRECT_QUOTE_RE.finditer(rec.narration_text):
            quote_text = " ".join(match.group(1).split()).strip()
            if len(_WORD_TOKEN_RE.findall(quote_text)) < 3:
                continue
            q_key = _normalize_sentence(quote_text)
            if q_key and q_key not in seen_quotes:
                seen_quotes.add(q_key)
                quotes.append(f'"{quote_text}"')

        sentences = _split_sentences(rec.narration_text)
        candidates: list[str] = []
        if sentences:
            if rec.block_index == 1:
                candidates.append(sentences[0])
            candidates.append(sentences[-1])
        for line in candidates:
            line_words = _WORD_TOKEN_RE.findall(line)
            if len(line_words) < MIN_SENTENCE_WORDS_FOR_DEDUP or len(line_words) > 45:
                continue
            l_key = _normalize_sentence(line)
            if l_key not in seen_lines:
                seen_lines.add(l_key)
                anchor_lines.append(f"[Bloque {rec.block_index}] {line}")

    sections: list[str] = []
    if facts:
        sections.append("- Hechos/nombres ya introducidos: " + "; ".join(facts[-30:]))
    if quotes:
        sections.append("- Citas textuales ya usadas (NO volver a citar): " + " | ".join(quotes[-12:]))
    if anchor_lines:
        sections.append(
            "- Frases de apertura/cierre ya usadas (NO repetir ni parafrasear):\n  "
            + "\n  ".join(anchor_lines[-10:])
        )
    return "\n".join(sections) if sections else "(ninguno registrado todavía)"


def detect_duplicate_sentences(
    blocks: list[GeneratedBlockRecord],
    *,
    threshold: float = SENTENCE_SIMILARITY_THRESHOLD,
    min_words: int = MIN_SENTENCE_WORDS_FOR_DEDUP,
) -> list[tuple[int, str, int, float]]:
    """Detecta oraciones repetidas o casi idénticas (ratio > threshold) dentro o entre bloques."""
    seen_sentences: list[tuple[int, str]] = []
    duplicates: list[tuple[int, str, int, float]] = []

    for block in blocks:
        for sentence in _split_sentences(block.narration_text):
            norm = _normalize_sentence(sentence)
            if len(norm.split()) < min_words:
                continue
            matched_origin: tuple[int, float] | None = None
            for prev_block_idx, prev_norm in seen_sentences:
                ratio = (
                    1.0
                    if norm == prev_norm
                    else difflib.SequenceMatcher(None, norm, prev_norm).ratio()
                )
                if ratio > threshold:
                    matched_origin = (prev_block_idx, ratio)
                    break
            if matched_origin is not None:
                duplicates.append((block.block_index, sentence, matched_origin[0], matched_origin[1]))
            else:
                seen_sentences.append((block.block_index, norm))
    return duplicates


def deduplicate_blocks(
    blocks: list[GeneratedBlockRecord],
    *,
    threshold: float = SENTENCE_SIMILARITY_THRESHOLD,
    min_words: int = MIN_SENTENCE_WORDS_FOR_DEDUP,
) -> tuple[list[GeneratedBlockRecord], int]:
    """Elimina automáticamente oraciones repetidas o casi idénticas (> threshold) preservando la primera aparición."""
    seen_norms: list[str] = []
    cleaned_blocks: list[GeneratedBlockRecord] = []
    removed_count = 0

    for block in blocks:
        paragraphs = block.narration_text.split("\n\n")
        kept_paragraphs: list[str] = []
        block_removed = 0

        for para in paragraphs:
            para_stripped = para.strip()
            if not para_stripped:
                continue
            sentences = _split_sentences(para_stripped)
            kept_sentences: list[str] = []
            for sentence in sentences:
                norm = _normalize_sentence(sentence)
                if len(norm.split()) < min_words:
                    kept_sentences.append(sentence)
                    continue
                is_dup = any(
                    (norm == prev_norm) or (difflib.SequenceMatcher(None, norm, prev_norm).ratio() > threshold)
                    for prev_norm in seen_norms
                )
                if is_dup:
                    block_removed += 1
                    continue
                seen_norms.append(norm)
                kept_sentences.append(sentence)
            if kept_sentences:
                kept_paragraphs.append(" ".join(kept_sentences))

        new_text = "\n\n".join(kept_paragraphs).strip()
        if block_removed > 0 and new_text:
            removed_count += block_removed
            cleaned_blocks.append(block.model_copy(update={"narration_text": new_text}))
        else:
            cleaned_blocks.append(block)

    return cleaned_blocks, removed_count


def build_numbered_outline(plan_blocks: Sequence[BlueprintBlock], current_index: int) -> str:
    """Outline numerado con el objetivo único de cada bloque (marca el bloque actual)."""
    lines: list[str] = []
    for plan in plan_blocks:
        beats = "; ".join(beat.strip() for beat in plan.beats if beat.strip())
        marker = " <== BLOQUE ACTUAL" if plan.block_index == current_index else ""
        lines.append(f"{plan.block_index}. {plan.title} [{plan.purpose}] — objetivo único: {beats}{marker}")
    return "\n".join(lines)


def build_already_covered(
    previous_blocks: list[GeneratedBlockRecord],
    plan_blocks: Sequence[BlueprintBlock],
) -> str:
    """Resumen corto de lo ya narrado (resumen acumulado + objetivo cubierto por cada bloque previo)."""
    if not previous_blocks:
        return "(nada todavía — este es el primer bloque)"
    plan_by_index = {plan.block_index: plan for plan in plan_blocks}
    lines = [f"- Resumen acumulado: {previous_blocks[-1].updated_rolling_summary}"]
    for rec in previous_blocks:
        plan = plan_by_index.get(rec.block_index)
        covered = "; ".join(plan.beats) if plan is not None else rec.title
        lines.append(f"- Bloque {rec.block_index} «{rec.title}» ya cubrió: {covered}")
    return "\n".join(lines)


def last_sentences(text: str, count: int = CONTINUITY_TAIL_SENTENCES) -> str:
    """Devuelve las últimas `count` oraciones de `text` (punto de enlace entre bloques)."""
    sentences = _split_sentences(text)
    if not sentences:
        return _tail_words(text, LAST_BLOCK_TAIL_WORDS)
    return _tail_words(" ".join(sentences[-count:]), LAST_BLOCK_TAIL_WORDS)


@dataclass(frozen=True, slots=True)
class DuplicateParagraph:
    """Párrafo casi duplicado respecto de otro párrafo anterior."""

    block_index: int
    text: str
    origin_block_index: int
    origin_text: str
    score: float


def split_paragraphs_for_dedup(text: str) -> list[str]:
    """Divide en párrafos; los párrafos monolíticos se parten en ventanas de 3 oraciones."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        cleaned = para.strip()
        if not cleaned:
            continue
        if _word_count(cleaned) > MONOLITHIC_PARAGRAPH_WORDS:
            sentences = _split_sentences(cleaned)
            for start in range(0, len(sentences), MONOLITHIC_WINDOW_SENTENCES):
                window = " ".join(sentences[start : start + MONOLITHIC_WINDOW_SENTENCES]).strip()
                if window:
                    units.append(window)
        else:
            units.append(cleaned)
    return units


def _word_ngram_set(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < size:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _content_stem_bigrams(text: str) -> set[tuple[str, str]]:
    tokens = [
        (tok[:5] if len(tok) > 5 else tok)
        for tok in _WORD_TOKEN_RE.findall(text.lower())
        if (len(tok) >= 3 or tok.isdigit()) and tok not in _DEDUP_STOPWORDS
    ]
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def paragraph_ngram_similarity(text_a: str, text_b: str, *, ngram_size: int = PARAGRAPH_NGRAM_SIZE) -> float:
    """Similitud entre párrafos combinando contención de n-gramas exactos y bigramas de contenido (0.0–1.0)."""
    grams_a = _word_ngram_set(text_a, ngram_size)
    grams_b = _word_ngram_set(text_b, ngram_size)
    if not grams_a or not grams_b:
        return 0.0
    exact_score = len(grams_a & grams_b) / min(len(grams_a), len(grams_b))

    cgrams_a = _content_stem_bigrams(text_a)
    cgrams_b = _content_stem_bigrams(text_b)
    content_score = 0.0
    if cgrams_a and cgrams_b:
        shared = len(cgrams_a & cgrams_b)
        if shared >= MIN_SHARED_CONTENT_BIGRAMS:
            content_score = shared / min(len(cgrams_a), len(cgrams_b))
    return max(exact_score, min(1.0, content_score))


def detect_character_reintroductions(blocks: list[GeneratedBlockRecord]) -> list[tuple[int, str, int]]:
    """Detecta fórmulas apositivas ('<Nombre>, a skilled <oficio>,') repetidas en bloques posteriores."""
    introduced: dict[str, int] = {}
    repeated: list[tuple[int, str, int]] = []
    for block in blocks:
        for match in _APPOSITIVE_INTRO_RE.finditer(block.narration_text):
            phrase = " ".join(match.group(0).split())
            key = _normalize_sentence(f"{match.group(1)} {match.group(2)}")
            if len(key.split()) < 3:
                continue
            origin = introduced.get(key)
            if origin is None:
                introduced[key] = block.block_index
            elif origin != block.block_index:
                repeated.append((block.block_index, phrase, origin))
    return repeated


def sanitize_blueprint_blocks(blueprint: ScriptBlueprint) -> ScriptBlueprint:
    """Elimina bloques duplicados o bloques meta ('Visual Anchors') generados por error en el blueprint."""
    if len(blueprint.blocks) <= 1:
        return blueprint

    original_total_words = sum(blk.target_words for blk in blueprint.blocks)
    non_meta = [
        blk for blk in blueprint.blocks if not _BOGUS_META_BLOCK_TITLE_RE.search(blk.title)
    ]
    candidates = non_meta if non_meta else list(blueprint.blocks)

    unique_blocks: list[BlueprintBlock] = []
    seen_titles: set[str] = set()
    seen_beats_texts: list[str] = []

    for blk in candidates:
        norm_title = _normalize_sentence(blk.title)
        beats_joined = " ".join(blk.beats)
        is_dup_title = bool(norm_title) and norm_title in seen_titles
        is_dup_beats = _word_count(beats_joined) >= MIN_PARAGRAPH_WORDS_FOR_DEDUP and any(
            paragraph_ngram_similarity(beats_joined, prev_beats) >= 0.65
            for prev_beats in seen_beats_texts
        )
        if unique_blocks and (is_dup_title or is_dup_beats):
            continue
        if norm_title:
            seen_titles.add(norm_title)
        seen_beats_texts.append(beats_joined)
        unique_blocks.append(blk)

    if len(unique_blocks) == len(blueprint.blocks):
        return blueprint

    per_block_words = max(50, round(original_total_words / max(1, len(unique_blocks))))
    reindexed = [
        blk.model_copy(update={"block_index": idx, "target_words": max(blk.target_words, per_block_words)})
        for idx, blk in enumerate(unique_blocks, start=1)
    ]
    return blueprint.model_copy(update={"blocks": reindexed})


def detect_duplicate_paragraphs(
    blocks: list[GeneratedBlockRecord],
    *,
    threshold: float = PARAGRAPH_SIMILARITY_THRESHOLD,
    min_words: int = MIN_PARAGRAPH_WORDS_FOR_DEDUP,
) -> list[DuplicateParagraph]:
    """Detecta párrafos casi duplicados (similitud de trigramas >= threshold) entre secciones."""
    seen: list[tuple[int, str]] = []
    duplicates: list[DuplicateParagraph] = []
    for block in blocks:
        for paragraph in split_paragraphs_for_dedup(block.narration_text):
            if _word_count(paragraph) < min_words:
                continue
            match: tuple[int, str, float] | None = None
            for origin_block_idx, origin_text in seen:
                score = paragraph_ngram_similarity(paragraph, origin_text)
                if score >= threshold:
                    match = (origin_block_idx, origin_text, score)
                    break
            if match is None:
                seen.append((block.block_index, paragraph))
            else:
                duplicates.append(
                    DuplicateParagraph(
                        block_index=block.block_index,
                        text=paragraph,
                        origin_block_index=match[0],
                        origin_text=match[1],
                        score=match[2],
                    )
                )
    return duplicates


def _replace_paragraph(text: str, old: str, new: str) -> tuple[str, bool]:
    """Reemplaza `old` por `new` tolerando diferencias de espacios/saltos de línea."""
    tokens = old.split()
    if not tokens:
        return text, False
    pattern = r"\s+".join(re.escape(tok) for tok in tokens)
    updated, count = re.subn(pattern, lambda _m: new, text, count=1)
    return updated, count > 0


def _clean_rewritten_paragraph(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] in "\"“«" and cleaned[-1] in "\"”»":
        cleaned = cleaned[1:-1].strip()
    return cleaned


def rewrite_duplicate_paragraphs(
    blocks: list[GeneratedBlockRecord],
    *,
    plan_blocks: Sequence[BlueprintBlock],
    topic: str,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
    threshold: float = PARAGRAPH_SIMILARITY_THRESHOLD,
) -> tuple[list[GeneratedBlockRecord], int]:
    """Pide al LLM reescribir SOLO cada párrafo casi duplicado (1 intento por párrafo)."""
    logger = get_logger(__name__)
    duplicates = detect_duplicate_paragraphs(blocks, threshold=threshold)
    if not duplicates:
        return blocks, 0

    plan_by_index = {plan.block_index: plan for plan in plan_blocks}
    current = list(blocks)
    rewritten = 0
    for dup in duplicates:
        pos = next((i for i, rec in enumerate(current) if rec.block_index == dup.block_index), None)
        if pos is None:
            continue
        block = current[pos]
        paragraphs = split_paragraphs_for_dedup(block.narration_text)
        if dup.text not in paragraphs:
            continue
        idx = paragraphs.index(dup.text)
        if idx > 0:
            before = last_sentences(paragraphs[idx - 1])
        elif pos > 0:
            before = last_sentences(current[pos - 1].narration_text)
        else:
            before = "(inicio del episodio)"
        after = (
            " ".join(_split_sentences(paragraphs[idx + 1])[:1])
            if idx + 1 < len(paragraphs)
            else "(fin del bloque)"
        )
        plan = plan_by_index.get(dup.block_index)
        objective = "; ".join(plan.beats) if plan is not None else block.title
        approx_words = _word_count(dup.text)
        system_prompt = _render_prompt(
            prompts_root,
            PROMPT_REWRITE_SECTION,
            language=channel_cfg.language,
            channel_mode=channel_cfg.channel_mode,
            topic=topic,
            numbered_outline=build_numbered_outline(plan_blocks, dup.block_index),
            block_index=dup.block_index,
            total_blocks=len(plan_blocks),
            block_objective=objective,
            repeated_paragraph=dup.text,
            original_block_index=dup.origin_block_index,
            original_paragraph=dup.origin_text,
            before_context=before,
            after_context=after,
            approx_words=approx_words,
        )
        logger.warning(
            "Bloque %d: párrafo casi duplicado (similitud %.2f con bloque %d); reescribiendo solo esa sección...",
            dup.block_index,
            dup.score,
            dup.origin_block_index,
        )
        try:
            resp = track(
                provider.generate(
                    system=system_prompt,
                    prompt="Rewrite the repeated paragraph and return only the new paragraph text.",
                    temperature=temperature,
                    max_tokens=_estimate_max_tokens(approx_words * 2, configured=configured_max_tokens),
                )
            )
        except Exception as exc:
            logger.warning(
                "Bloque %d: error al reescribir párrafo duplicado (%s); se conserva texto original.",
                dup.block_index,
                exc,
            )
            continue
        if not isinstance(resp.content, str):
            continue
        new_text = _clean_rewritten_paragraph(resp.content)
        new_words = _word_count(new_text)
        if new_words < max(5, round(approx_words * 0.4)) or new_words > approx_words * 2.5 + 20:
            logger.warning("Bloque %d: reescritura descartada (longitud %d vs %d palabras).", dup.block_index, new_words, approx_words)
            continue
        if paragraph_ngram_similarity(new_text, dup.origin_text) >= threshold:
            logger.warning("Bloque %d: la reescritura seguía siendo casi duplicada; se descarta.", dup.block_index)
            continue
        updated_text, replaced = _replace_paragraph(block.narration_text, dup.text, new_text)
        if not replaced:
            continue
        current[pos] = block.model_copy(update={"narration_text": updated_text})
        rewritten += 1
    return current, rewritten


def _render_topic_lock_note(
    prompts_root: Path,
    *,
    topic: str,
    problems: list[str],
    entities: list[str],
) -> str:
    return _render_prompt(
        prompts_root,
        PROMPT_TOPIC_LOCK_RETRY,
        topic=topic,
        problems=" ".join(problems) or "n/d",
        entities=", ".join(entities[:8]) or "n/d",
    ).strip()


def _card_topic_problems(topic: str, card: HistoricalCard) -> list[str]:
    corpus = "\n".join(
        [
            card.exact_period,
            card.thumbnail_date_label,
            card.specific_location,
            *card.verifiable_facts,
            *card.period_material_vocabulary,
        ]
    )
    coverage = topic_coverage(topic, corpus, min_ratio=CARD_TOPIC_MIN_RATIO)
    if coverage.ok:
        return []
    return [
        f"La ficha histórica no menciona el tema '{topic}' (faltan: {', '.join(coverage.missing)})."
    ]


def _blueprint_topic_problems(topic: str, blueprint: ScriptBlueprint) -> list[str]:
    corpus = "\n".join(
        [
            blueprint.working_topic,
            blueprint.core_angle,
            blueprint.era_and_setting,
            *[f"{entity.name} {entity.verified_role_or_detail}" for entity in blueprint.fact_sheet.entities],
            *[f"{kd.date} {kd.event}" for kd in blueprint.fact_sheet.key_dates],
            *blueprint.fact_sheet.confirmed_facts,
            *blueprint.fact_sheet.disputed_or_unknown,
            *blueprint.visual_anchors,
            *[f"{blk.title} {' '.join(blk.beats)}" for blk in blueprint.blocks],
        ]
    )
    coverage = topic_coverage(topic, corpus, min_ratio=BLUEPRINT_TOPIC_MIN_RATIO)
    if coverage.ok:
        return []
    return [
        f"El blueprint no menciona el tema '{topic}' (faltan: {', '.join(coverage.missing)})."
    ]


def _enforce_topic_lock(
    run_dir: Path,
    *,
    topic: str,
    language: str,
    channel_mode: str,
    force: bool,
) -> bool:
    """Invalida cachés `02a_*` / guion previos si fueron generados con otro tema. Devuelve True si invalidó."""
    logger = get_logger(__name__)
    lock_path = run_dir / TOPIC_LOCK_FILENAME
    fingerprint = topic_fingerprint(topic, language=language, channel_mode=channel_mode)
    existing = read_topic_lock(lock_path)
    invalidated = False
    if existing is not None and existing["fingerprint"] != fingerprint and not force:
        logger.warning(
            "Job %s: el tema cambió ('%s' -> '%s'); se descartan ficha, blueprint, bloques, QA y guion cacheados.",
            run_dir.name,
            existing.get("topic", "?"),
            topic,
        )
        for name in (
            HISTORICAL_CARD_FILENAME,
            FACT_SHEET_FILENAME,
            BLUEPRINT_FILENAME,
            BLOCKS_PROGRESS_FILENAME,
            SCRIPT_QA_FILENAME,
            SOURCE_FILENAME,
            SCRIPT_FILENAME,
        ):
            (run_dir / name).unlink(missing_ok=True)
        invalidated = True
    if existing is None and not force:
        # Cachés legadas sin candado: no se pueden atribuir al tema actual hasta completar con éxito.
        legacy_cache = any(
            (run_dir / name).is_file()
            for name in (HISTORICAL_CARD_FILENAME, BLUEPRINT_FILENAME, BLOCKS_PROGRESS_FILENAME, SCRIPT_FILENAME)
        )
        if legacy_cache:
            return invalidated
    if existing is None or existing["fingerprint"] != fingerprint or force:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_topic_lock(lock_path, topic=topic, fingerprint=fingerprint)
    return invalidated


def run_deterministic_qa(
    blocks: list[GeneratedBlockRecord],
    *,
    channel_mode: str = "archive_documentary",
    historical_card: HistoricalCard | None = None,
    verified_quotes: Sequence[str] = (),
) -> list[ScriptQAIssue]:
    """Ejecuta validaciones deterministas de clichés, repetición, anacronismos, perspectiva y tono por modo."""
    mode = normalize_channel_mode(channel_mode)
    effective_quotes = list(verified_quotes)
    if historical_card is not None and historical_card.verified_quotes:
        effective_quotes.extend(historical_card.verified_quotes)

    issues: list[ScriptQAIssue] = []
    for block in blocks:
        for cliche in detect_banned_cliches(block.narration_text):
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="ai_cliche",
                    quote=cliche,
                    fix_instruction=(
                        f"Remove the banned cliche '{cliche}' and rewrite the sentence with concrete, "
                        "period-accurate prose."
                    ),
                )
            )
        for marker in detect_structural_markers(block.narration_text):
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="tone_mismatch",
                    quote=marker,
                    fix_instruction=(
                        f"Remove structural marker '{marker}' (Markdown headings, chapter/scene numbering, "
                        "or bracketed stage directions) and return clean spoken prose only."
                    ),
                )
            )
        if mode == "archive_documentary":
            second_person = detect_second_person_perspective(block.narration_text)
            if second_person:
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=", ".join(second_person[:4]),
                        fix_instruction=(
                            "Rewrite strictly in objective chronological 3rd-person documentary style. "
                            "Remove all 2nd-person pronouns ('you', 'your', 'yourself')."
                        ),
                    )
                )
            for leak in detect_sleep_archetype_leakage(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=leak,
                        fix_instruction=(
                            f"Remove Sleep History archetype/phrasing '{leak}' and stick strictly to "
                            "documented historical facts in objective 3rd-person prose."
                        ),
                    )
                )
            for dialogue in detect_invented_dialogue(block.narration_text, verified_quotes=effective_quotes):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="fact_hallucination",
                        quote=dialogue,
                        fix_instruction=(
                            f"Remove invented fictional dialogue '{dialogue}'. Use only verified quotes "
                            "from the fact_sheet or paraphrase objectively in 3rd person."
                        ),
                    )
                )
        elif mode == "sleep_history":
            for meta_phrase in detect_sleep_meta_phrases(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=meta_phrase,
                        fix_instruction=(
                            f"Remove academic/meta-historical phrase '{meta_phrase}' and rewrite in "
                            "calm, immersive sensory narration consistent from sentence 1."
                        ),
                    )
                )
            for alert_word in detect_sleep_alert_words(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=alert_word,
                        fix_instruction=(
                            f"Remove suspense/alert word '{alert_word}' and replace it with 100% calm, "
                            "soothing, descriptive sensory language."
                        ),
                    )
                )
            for fast_dlg in detect_sleep_fast_dialogue(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=fast_dlg,
                        fix_instruction=(
                            f"Remove rapid/suspenseful dialogue '{fast_dlg}' and rewrite as calm, "
                            "unhurried descriptive narration."
                        ),
                    )
                )
        if historical_card is not None and historical_card.anachronisms_to_avoid:
            for anachronism in detect_anachronisms(block.narration_text, historical_card.anachronisms_to_avoid):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="prop_contradiction",
                        quote=anachronism,
                        fix_instruction=(
                            f"Remove anachronism '{anachronism}' and replace it with period-accurate "
                            f"material vocabulary ({', '.join(historical_card.period_material_vocabulary[:4])})."
                        ),
                    )
                )

    if mode == "sleep_history":
        for shift_pos, snippet in detect_sleep_perspective_shift([b.narration_text for b in blocks]):
            target_block = blocks[shift_pos - 1].block_index if 1 <= shift_pos <= len(blocks) else blocks[0].block_index
            issues.append(
                ScriptQAIssue(
                    block_index=target_block,
                    type="tone_mismatch",
                    quote=snippet[:160],
                    fix_instruction=(
                        "Maintain one consistent narrative perspective from sentence 1 to the end. "
                        "Do not open with a 3rd-person encyclopedic intro and jump to 2nd person later."
                    ),
                )
            )
        combined_sleep = "\n\n".join(b.narration_text for b in blocks)
        for collision in detect_character_name_collision(combined_sleep):
            target_block = next(
                (b.block_index for b in blocks if collision.lower() in b.narration_text.lower()),
                blocks[0].block_index,
            )
            issues.append(
                ScriptQAIssue(
                    block_index=target_block,
                    type="prop_contradiction",
                    quote=collision,
                    fix_instruction=(
                        f"Fix character name collision '{collision}': never assign the same name to "
                        "the narrator and another character in the scene."
                    ),
                )
            )

    for prev_block, curr_block in zip(blocks, blocks[1:]):
        overlaps = detect_ngram_overlaps(prev_block.narration_text, curr_block.narration_text)
        if overlaps:
            sample = overlaps[0]
            issues.append(
                ScriptQAIssue(
                    block_index=curr_block.block_index,
                    type="continuity_reset",
                    quote=sample,
                    fix_instruction=(
                        f"Remove repeated opening phrasing overlapping with block {prev_block.block_index} "
                        f"('{sample}') and continue directly from the previous ending."
                    ),
                )
            )

    for dup_block_idx, dup_sentence, origin_block_idx, ratio in detect_duplicate_sentences(blocks):
        issues.append(
            ScriptQAIssue(
                block_index=dup_block_idx,
                type="continuity_reset",
                quote=dup_sentence[:220],
                fix_instruction=(
                    f"Remove or completely rewrite this repeated sentence (similarity {ratio:.2f} with "
                    f"block {origin_block_idx}) without reusing the same quote or phrasing."
                ),
            )
        )

    for reintro_block_idx, phrase, origin_block_idx in detect_character_reintroductions(blocks):
        issues.append(
            ScriptQAIssue(
                block_index=reintro_block_idx,
                type="continuity_reset",
                quote=phrase,
                fix_instruction=(
                    f"Do not re-introduce '{phrase}' (already introduced in block {origin_block_idx}); "
                    "refer to the character or place by name or pronoun only."
                ),
            )
        )
    return issues


def merge_qa_reports(
    llm_report: ScriptQAReport,
    deterministic_issues: list[ScriptQAIssue],
    valid_block_indices: set[int],
) -> ScriptQAReport:
    """Combina el reporte del LLM con las validaciones deterministas en Python."""
    combined_issues = list(llm_report.issues) + list(deterministic_issues)
    regen_set = {idx for idx in llm_report.blocks_to_regenerate if idx in valid_block_indices}

    if deterministic_issues:
        severity = "blocker"
        passed = False
        for issue in deterministic_issues:
            if issue.block_index in valid_block_indices:
                regen_set.add(issue.block_index)
    else:
        severity = llm_report.severity
        passed = llm_report.passed

    if severity == "blocker" and not regen_set:
        for issue in combined_issues:
            if issue.block_index in valid_block_indices:
                regen_set.add(issue.block_index)

    return ScriptQAReport(
        passed=passed,
        severity=severity,
        issues=combined_issues,
        blocks_to_regenerate=sorted(regen_set),
    )


def _assemble_script_document(
    *,
    job_id: str,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint,
    blocks: list[GeneratedBlockRecord],
    target_duration_sec: int,
    test_mode: bool,
) -> ScriptDocument:
    """Ensambla `02_script.json` desde los bloques verificados y `visual_anchors` sin reescribir prosa."""
    anchors = blueprint.visual_anchors
    pause_ms = 800 if blueprint.tone_profile == "calm_sleep" else 600
    scenes: list[Scene] = []
    scene_id = 1
    anchor_idx = 0

    for block in blocks:
        if test_mode:
            segments = [block.narration_text.strip()]
        else:
            segments = _split_text_into_chunks(block.narration_text, max_words=130)
            if not segments:
                segments = [block.narration_text.strip()]

        mood = _PURPOSE_MOOD_MAP.get((blueprint.tone_profile, block.purpose), "calm" if blueprint.tone_profile == "calm_sleep" else "mysterious")

        for seg_idx, segment_text in enumerate(segments):
            cleaned = sanitize_text_for_tts(segment_text).strip() or segment_text.strip()
            if not cleaned:
                continue
            scenes.append(
                Scene(
                    scene_id=scene_id,
                    chapter_title=block.title if seg_idx == 0 else None,
                    narration_text=cleaned,
                    visual_prompt=anchors[anchor_idx % len(anchors)],
                    mood=mood,
                    environment=blueprint.environment,
                    pause_after_ms=pause_ms,
                )
            )
            scene_id += 1
            anchor_idx += 1

    return ScriptDocument(
        job_id=job_id,
        channel_id=channel_cfg.channel_id,
        title=blueprint.working_topic,
        language=channel_cfg.language,
        target_duration_sec=target_duration_sec,
        scenes=scenes,
    )


def run_script_stage(
    channel_cfg: ChannelConfig,
    *,
    job_id: str | None = None,
    test_mode: bool = False,
    force: bool = False,
    runs_dir: str | Path = "runs",
    prompts_dir: str | Path = "prompts",
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    reddit_fetcher: Callable[..., SourceDocument] | None = None,
) -> ScriptStageResult:
    """Ejecuta la etapa 01 para el canal indicado y guarda `02_script.json`."""
    logger = get_logger(__name__)
    init_db(db_path)

    resolved_job_id = job_id or generate_job_id(runs_dir)
    run_dir = Path(runs_dir) / resolved_job_id
    source_path = run_dir / SOURCE_FILENAME
    historical_card_path = run_dir / HISTORICAL_CARD_FILENAME
    blueprint_path = run_dir / BLUEPRINT_FILENAME
    blocks_progress_path = run_dir / BLOCKS_PROGRESS_FILENAME
    qa_report_path = run_dir / SCRIPT_QA_FILENAME
    script_path = run_dir / SCRIPT_FILENAME
    prompts_root = Path(prompts_dir)

    effective_channel, job_run_cfg = load_effective_channel_config(run_dir, channel_cfg)
    channel_cfg = effective_channel
    effective_test_mode = bool(test_mode or (job_run_cfg.test_mode if job_run_cfg is not None else False))
    test_mode = effective_test_mode

    if job_run_cfg is not None and job_run_cfg.source_mode in {"original", "reddit"}:
        effective_source_type = job_run_cfg.source_mode
    elif job_run_cfg is not None and (
        job_run_cfg.pinned_reddit_post is not None or job_run_cfg.pinned_reddit_post_id is not None
    ):
        effective_source_type = "reddit"
    else:
        effective_source_type = channel_cfg.source.type

    lock_topic = (
        job_run_cfg.custom_topic
        if job_run_cfg is not None and job_run_cfg.custom_topic
        else channel_cfg.niche.replace("_", " ")
    )
    lock_fingerprint = topic_fingerprint(
        lock_topic, language=channel_cfg.language, channel_mode=channel_cfg.channel_mode
    )
    if effective_source_type != "reddit":
        _enforce_topic_lock(
            run_dir,
            topic=lock_topic,
            language=channel_cfg.language,
            channel_mode=channel_cfg.channel_mode,
            force=force,
        )

    if not force and script_path.is_file():
        try:
            existing_script = load_json_model(ScriptDocument, script_path)
            stale_script_topic = False
            if (
                effective_source_type != "reddit"
                and job_run_cfg is not None
                and job_run_cfg.custom_topic
            ):
                existing_corpus = "\n".join(
                    [existing_script.title, *(sc.narration_text for sc in existing_script.scenes)]
                )
                if not topic_coverage(
                    job_run_cfg.custom_topic,
                    existing_corpus,
                    min_ratio=SCRIPT_TOPIC_MIN_RATIO,
                ).ok:
                    stale_script_topic = True
                    logger.warning(
                        "Job %s: `%s` cacheado no corresponde al tema solicitado '%s'; se invalidará y regenerará.",
                        resolved_job_id,
                        script_path,
                        job_run_cfg.custom_topic,
                    )
                    for name in (
                        HISTORICAL_CARD_FILENAME,
                        BLUEPRINT_FILENAME,
                        BLOCKS_PROGRESS_FILENAME,
                        SCRIPT_QA_FILENAME,
                        SOURCE_FILENAME,
                        SCRIPT_FILENAME,
                    ):
                        (run_dir / name).unlink(missing_ok=True)
            if not stale_script_topic:
                logger.info(
                    "Etapa 01 omitida (idempotencia): %s ya existe y es válido.",
                    script_path,
                )
                return ScriptStageResult(
                    job_id=resolved_job_id,
                    script=existing_script,
                    script_path=script_path,
                    source_path=source_path,
                    skipped=True,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost_usd=0.0,
                    blueprint_path=blueprint_path if blueprint_path.is_file() else None,
                    qa_report_path=qa_report_path if qa_report_path.is_file() else None,
                    historical_card_path=historical_card_path if historical_card_path.is_file() else None,
                )
        except ValidationError as exc:
            logger.warning("`%s` existente es inválido; se regenerará: %s", script_path, exc)

    run_dir.mkdir(parents=True, exist_ok=True)
    existing_job = get_job(resolved_job_id, db_path=db_path)
    if existing_job is None:
        create_job(
            resolved_job_id,
            channel_cfg.channel_id,
            status="running",
            current_stage="01_script",
            test_mode=test_mode,
            db_path=db_path,
        )
        previous_cost = 0.0
    else:
        update_job_stage(
            resolved_job_id,
            status="running",
            current_stage="01_script",
            clear_error=True,
            db_path=db_path,
        )
        previous_cost = float(existing_job.get("estimated_cost_usd") or 0.0)

    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    temperature = channel_cfg.llm.temperature
    configured_max_tokens = channel_cfg.llm.max_tokens
    resolved_num_ctx = _resolve_script_num_ctx(channel_cfg)

    provider = llm or OpenAICompatibleLLM(
        model=channel_cfg.llm.model,
        max_tokens=configured_max_tokens,
        num_ctx=resolved_num_ctx,
    )

    def _track(response: LLMResponse) -> LLMResponse:
        nonlocal total_input_tokens, total_output_tokens, total_cost_usd
        total_input_tokens += response.input_tokens
        total_output_tokens += response.output_tokens
        total_cost_usd += response.estimated_cost_usd
        return response

    try:
        if effective_source_type == "reddit":
            script, source = _run_reddit_pipeline(
                resolved_job_id=resolved_job_id,
                channel_cfg=channel_cfg,
                job_run_cfg=job_run_cfg,
                test_mode=test_mode,
                force=force,
                source_path=source_path,
                prompts_root=prompts_root,
                db_path=db_path,
                provider=provider,
                track=_track,
                reddit_fetcher=reddit_fetcher,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
            )
            final_blueprint_path: Path | None = None
            final_qa_path: Path | None = None
            final_historical_card_path: Path | None = None
        else:
            script, source = _run_original_three_step_pipeline(
                resolved_job_id=resolved_job_id,
                channel_cfg=channel_cfg,
                job_run_cfg=job_run_cfg,
                test_mode=test_mode,
                force=force,
                source_path=source_path,
                historical_card_path=historical_card_path,
                blueprint_path=blueprint_path,
                blocks_progress_path=blocks_progress_path,
                qa_report_path=qa_report_path,
                prompts_root=prompts_root,
                db_path=db_path,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
            )
            final_blueprint_path = blueprint_path
            final_qa_path = qa_report_path
            final_historical_card_path = historical_card_path if historical_card_path.is_file() else None

        save_json_model(script, script_path)
        if effective_source_type != "reddit":
            write_topic_lock(run_dir / TOPIC_LOCK_FILENAME, topic=lock_topic, fingerprint=lock_fingerprint)

        mark_source_processed(
            source.source_type,
            source.source_id,
            channel_cfg.channel_id,
            db_path=db_path,
        )

        accumulated_cost = round(previous_cost + total_cost_usd, 8)
        update_job_stage(
            resolved_job_id,
            status="completed",
            current_stage="01_script",
            estimated_cost_usd=accumulated_cost,
            db_path=db_path,
        )

        total_words = sum(len(scene.narration_text.split()) for scene in script.scenes)
        if (
            not test_mode
            and channel_cfg.script.min_words is not None
            and total_words < round(channel_cfg.script.min_words * 0.85)
        ):
            logger.warning(
                "Job %s: el guion final tiene %d palabras (por debajo del objetivo mínimo de %d).",
                resolved_job_id,
                total_words,
                channel_cfg.script.min_words,
            )

        logger.info(
            "Etapa 01 completada: job=%s, escenas=%d, palabras=%d, objetivo_seg=%d, tokens_in=%d, tokens_out=%d, costo=$%.6f",
            resolved_job_id,
            len(script.scenes),
            total_words,
            script.target_duration_sec,
            total_input_tokens,
            total_output_tokens,
            total_cost_usd,
        )

        return ScriptStageResult(
            job_id=resolved_job_id,
            script=script,
            script_path=script_path,
            source_path=source_path,
            skipped=False,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=round(total_cost_usd, 8),
            blueprint_path=final_blueprint_path,
            qa_report_path=final_qa_path,
            historical_card_path=final_historical_card_path,
        )
    except Exception as exc:
        update_job_stage(
            resolved_job_id,
            status="failed",
            current_stage="01_script",
            estimated_cost_usd=round(previous_cost + total_cost_usd, 8),
            error_message=str(exc),
            db_path=db_path,
        )
        raise


def _run_original_three_step_pipeline(
    *,
    resolved_job_id: str,
    channel_cfg: ChannelConfig,
    job_run_cfg: JobRunConfig | None,
    test_mode: bool,
    force: bool,
    source_path: Path,
    historical_card_path: Path,
    blueprint_path: Path,
    blocks_progress_path: Path,
    qa_report_path: Path,
    prompts_root: Path,
    db_path: str | Path | None,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
) -> tuple[ScriptDocument, SourceDocument]:
    """Ejecuta el pipeline original: Ficha histórica -> Blueprint -> Bloques con memoria -> QA + dedup."""
    logger = get_logger(__name__)
    target_words, num_blocks, target_duration_sec = _compute_original_targets(
        channel_cfg,
        test_mode,
        job_run_cfg=job_run_cfg,
    )
    target_minutes_str = _format_target_minutes(target_duration_sec)

    base_topic = (
        job_run_cfg.custom_topic
        if job_run_cfg is not None and job_run_cfg.custom_topic
        else channel_cfg.niche.replace("_", " ")
    )
    custom_tone = job_run_cfg.custom_tone if job_run_cfg is not None else None
    topic_for_prompt = f"{base_topic} (tone: {custom_tone})" if custom_tone else base_topic
    requested_topic = job_run_cfg.custom_topic if job_run_cfg is not None and job_run_cfg.custom_topic else None

    fact_sheet_path = blueprint_path.parent / FACT_SHEET_FILENAME

    def _discard_topic_caches() -> None:
        for cache_path in (
            historical_card_path,
            fact_sheet_path,
            blueprint_path,
            blocks_progress_path,
            qa_report_path,
            source_path,
            blueprint_path.parent / SCRIPT_FILENAME,
        ):
            cache_path.unlink(missing_ok=True)

    def _fail_topic_mismatch(problems: list[str]) -> None:
        _discard_topic_caches()
        raise TopicMismatchError(
            format_topic_mismatch_message(
                resolved_job_id,
                TopicValidationResult(ok=False, problems=problems),
                requested_topic,
            )
        )

    # ------------------------------------------------------------------
    # Paso 0: Mini fact-check y ficha histórica (`02a_historical_card.json`)
    # ------------------------------------------------------------------
    blueprint = None if force else _try_load_valid_blueprint(blueprint_path)
    historical_card = None if force else _try_load_valid_historical_card(historical_card_path)
    cache_reset = False
    if requested_topic and not force:
        stale_problems: list[str] = []
        if historical_card is not None:
            stale_problems += _card_topic_problems(requested_topic, historical_card)
        if blueprint is not None:
            stale_problems += _blueprint_topic_problems(requested_topic, blueprint)
        if stale_problems:
            logger.warning(
                "Job %s: caché de otro tema detectada (%s); se descarta y se regenera.",
                resolved_job_id,
                " ".join(stale_problems),
            )
            _discard_topic_caches()
            historical_card = None
            blueprint = None
            cache_reset = True

    def _generate_card(extra_note: str | None) -> HistoricalCard:
        fact_check_file = _resolve_mode_prompt(prompts_root, PROMPT_FACT_CHECK, channel_cfg.channel_mode)
        fact_check_prompt = _render_prompt(
            prompts_root,
            fact_check_file,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            topic=topic_for_prompt,
            language=channel_cfg.language,
        )
        user_msg = f"Generate the JSON HistoricalCard for topic: {topic_for_prompt}"
        if extra_note:
            user_msg = f"{user_msg}\n\n{extra_note}"
        card_resp = track(
            provider.generate(
                system=fact_check_prompt,
                prompt=user_msg,
                json_schema=HistoricalCard,
                temperature=min(temperature, 0.3),
                max_tokens=_estimate_max_tokens(400, is_json=True, configured=configured_max_tokens),
            )
        )
        card = card_resp.content
        assert isinstance(card, HistoricalCard)
        return card

    if historical_card is not None:
        logger.info("Job %s: reutilizando ficha histórica existente en %s.", resolved_job_id, historical_card_path)
    elif blueprint is None:
        logger.info(
            "Job %s: Paso 0 — generando ficha histórica y cultura material (modo=%s)...",
            resolved_job_id,
            channel_cfg.channel_mode,
        )
        try:
            historical_card = _generate_card(None)
            if requested_topic:
                card_problems = _card_topic_problems(requested_topic, historical_card)
                if card_problems:
                    logger.warning(
                        "Job %s: ficha fuera de tema; reintentando 1 vez. %s", resolved_job_id, card_problems
                    )
                    historical_card = _generate_card(
                        _render_topic_lock_note(
                            prompts_root, topic=requested_topic, problems=card_problems, entities=[]
                        )
                    )
                    card_problems = _card_topic_problems(requested_topic, historical_card)
                    if card_problems:
                        _fail_topic_mismatch(card_problems)
            save_json_model(historical_card, historical_card_path)
            if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
                save_json_model(_build_fact_sheet_from_card(historical_card), fact_sheet_path)
        except TopicMismatchError:
            raise
        except Exception as exc:
            logger.warning(
                "Job %s: fallo generando ficha histórica opcional (%s); continuando con fallback sin ficha previa.",
                resolved_job_id,
                exc,
            )
            historical_card = None

    historical_card_json = (
        json.dumps(historical_card.model_dump(), ensure_ascii=False, indent=2)
        if historical_card is not None
        else "(sin ficha histórica previa; usar fact_sheet y evitar anacronismos)"
    )

    # ------------------------------------------------------------------
    # Paso 1: Blueprint (`02a_blueprint.json`)
    # ------------------------------------------------------------------
    blueprint_reused = blueprint is not None
    if blueprint is not None:
        sanitized_cached = sanitize_blueprint_blocks(blueprint)
        if len(sanitized_cached.blocks) != len(blueprint.blocks):
            logger.warning(
                "Job %s: se eliminaron %d bloque(s) duplicados/meta del blueprint cacheado.",
                resolved_job_id,
                len(blueprint.blocks) - len(sanitized_cached.blocks),
            )
            blueprint = sanitized_cached
            save_json_model(blueprint, blueprint_path)
        logger.info("Job %s: reutilizando blueprint existente en %s.", resolved_job_id, blueprint_path)
    else:
        # Un blueprint nuevo invalida cualquier progreso parcial previo de bloques.
        blocks_progress_path.unlink(missing_ok=True)
        outline_file = _resolve_mode_prompt(prompts_root, PROMPT_OUTLINE, channel_cfg.channel_mode)
        outline_prompt = _render_prompt(
            prompts_root,
            outline_file,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            target_minutes=target_minutes_str,
            topic=topic_for_prompt,
            language=channel_cfg.language,
            historical_card_json=historical_card_json,
        )
        logger.info(
            "Job %s: Paso 1 — generando blueprint (%d bloque(s) sugeridos, ~%d palabras, modo=%s)...",
            resolved_job_id,
            num_blocks,
            target_words,
            channel_cfg.channel_mode,
        )
        outline_user_msg = (
            f"Generate the JSON blueprint with {num_blocks} block(s) totaling ~{target_words} words."
        )

        def _generate_blueprint(extra_note: str | None) -> ScriptBlueprint:
            user_msg = outline_user_msg if not extra_note else f"{outline_user_msg}\n\n{extra_note}"
            outline_resp = track(
                provider.generate(
                    system=outline_prompt,
                    prompt=user_msg,
                    json_schema=ScriptBlueprint,
                    temperature=temperature,
                    max_tokens=_estimate_max_tokens(
                        max(num_blocks * 250, 600), is_json=True, configured=configured_max_tokens
                    ),
                )
            )
            generated = outline_resp.content
            assert isinstance(generated, ScriptBlueprint)
            return generated

        blueprint = _generate_blueprint(None)
        if requested_topic:
            bp_problems = _blueprint_topic_problems(requested_topic, blueprint)
            if bp_problems:
                logger.warning("Job %s: blueprint fuera de tema; reintentando 1 vez. %s", resolved_job_id, bp_problems)
                blueprint = _generate_blueprint(
                    _render_topic_lock_note(
                        prompts_root,
                        topic=requested_topic,
                        problems=bp_problems,
                        entities=[],
                    )
                )
                bp_problems = _blueprint_topic_problems(requested_topic, blueprint)
                if bp_problems:
                    _fail_topic_mismatch(bp_problems)

        if test_mode and len(blueprint.blocks) > 1:
            first_block = blueprint.blocks[0].model_copy(
                update={"block_index": 1, "target_words": min(blueprint.blocks[0].target_words, TEST_MODE_TARGET_WORDS)}
            )
            blueprint = blueprint.model_copy(update={"blocks": [first_block]})
        else:
            sanitized_bp = sanitize_blueprint_blocks(blueprint)
            if len(sanitized_bp.blocks) != len(blueprint.blocks):
                logger.warning(
                    "Job %s: blueprint contenía %d bloque(s) repetidos o meta ('Visual Anchors'); depurado a %d bloques únicos.",
                    resolved_job_id,
                    len(blueprint.blocks) - len(sanitized_bp.blocks),
                    len(sanitized_bp.blocks),
                )
                blueprint = sanitized_bp
        if historical_card is not None:
            merged_fs = _merge_card_into_fact_sheet(blueprint.fact_sheet, historical_card)
            blueprint = blueprint.model_copy(update={"fact_sheet": merged_fs})
            if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
                save_json_model(merged_fs, fact_sheet_path)
        save_json_model(blueprint, blueprint_path)

    blocks = blueprint.blocks[:1] if test_mode else blueprint.blocks
    total_blocks = len(blocks)
    fact_sheet_json = json.dumps(blueprint.fact_sheet.model_dump(), ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Paso 2: Escritura bloque por bloque con progreso incremental
    # ------------------------------------------------------------------
    existing_progress = (
        None if (force or cache_reset or not blueprint_reused) else _try_load_blocks_progress(blocks_progress_path)
    )
    writer_topic = requested_topic or blueprint.working_topic
    completed_by_index: dict[int, GeneratedBlockRecord] = {}
    if existing_progress is not None:
        if requested_topic and existing_progress.blocks:
            progress_corpus = "\n".join(rec.narration_text for rec in existing_progress.blocks)
            bp_entities = [e.name for e in blueprint.fact_sheet.entities]
            if anchor_hits(requested_topic, bp_entities, progress_corpus) == 0:
                logger.warning(
                    "Job %s: `02a_blocks_progress.json` no coincide con el tema '%s'; se descarta.",
                    resolved_job_id,
                    requested_topic,
                )
                blocks_progress_path.unlink(missing_ok=True)
                existing_progress = None
    if existing_progress is not None:
        for rec in existing_progress.blocks:
            completed_by_index[rec.block_index] = rec

    def _generate_single_block(
        block_plan,
        *,
        prev_records: list[GeneratedBlockRecord],
        qa_fix_instructions: list[str] | None = None,
    ) -> GeneratedBlockRecord:
        prev_record = prev_records[-1] if prev_records else None
        rolling_summary = (
            prev_record.updated_rolling_summary
            if prev_record is not None
            else "(inicio del episodio — todavía no hay bloques previos)"
        )
        active_props_and_setting = (
            prev_record.updated_active_props_and_setting
            if prev_record is not None
            else blueprint.era_and_setting
        )
        last_120_words = (
            _tail_words(prev_record.narration_text, LAST_BLOCK_TAIL_WORDS)
            if prev_record is not None
            else "(ninguno — este es el primer bloque)"
        )
        used_facts_and_quotes = build_used_facts_and_quotes_memory(prev_records)
        numbered_outline = build_numbered_outline(blocks, block_plan.block_index)
        already_covered = build_already_covered(prev_records, blocks)
        last_two_sentences = (
            last_sentences(prev_record.narration_text)
            if prev_record is not None
            else "(ninguna — este es el primer bloque)"
        )
        block_target_words = TEST_MODE_TARGET_WORDS if test_mode else block_plan.target_words
        covered_beats_norm = {
            _normalize_sentence(beat)
            for plan in blocks
            if plan.block_index <= block_plan.block_index
            for beat in plan.beats
        }
        filtered_reserved = [
            item
            for item in block_plan.do_not_reveal_yet
            if _normalize_sentence(item) not in covered_beats_norm
            and not any(
                sentence_similarity(item, beat) >= 0.75
                for beat in block_plan.beats
            )
        ]
        block_payload: dict[str, object] = {
            "block_index": block_plan.block_index,
            "title": block_plan.title,
            "target_words": block_target_words,
            "purpose": block_plan.purpose,
            "beats": block_plan.beats,
        }
        if filtered_reserved:
            block_payload["reserved_for_future_blocks_FORBIDDEN_HERE"] = filtered_reserved
        current_block_json = json.dumps(block_payload, ensure_ascii=False, indent=2)

        writer_file = _resolve_mode_prompt(prompts_root, PROMPT_BLOCK_WRITER, channel_cfg.channel_mode)
        writer_prompt = _render_prompt(
            prompts_root,
            writer_file,
            block_index=block_plan.block_index,
            total_blocks=total_blocks,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            language=channel_cfg.language,
            rolling_summary=rolling_summary,
            active_props_and_setting=active_props_and_setting,
            last_120_words=last_120_words,
            used_facts_and_quotes=used_facts_and_quotes,
            current_block_json=current_block_json,
            historical_card_json=historical_card_json,
            fact_sheet_json=fact_sheet_json,
            target_words=block_target_words,
            topic=writer_topic,
            numbered_outline=numbered_outline,
            already_covered=already_covered,
            last_two_sentences=last_two_sentences,
        )
        user_parts = [f"Write block {block_plan.block_index} of {total_blocks} and return valid JSON."]
        if custom_tone:
            user_parts.append(f"Tone override: {custom_tone}")
        if qa_fix_instructions:
            fixes_joined = "\n".join(f"- {instr}" for instr in qa_fix_instructions)
            user_parts.append(f"QA_FIX_INSTRUCTIONS:\n{fixes_joined}")

        resp = track(
            provider.generate(
                system=writer_prompt,
                prompt="\n\n".join(user_parts),
                json_schema=BlockWriterOutput,
                temperature=temperature,
                max_tokens=_estimate_max_tokens(block_target_words, is_json=True, configured=configured_max_tokens),
            )
        )
        output = resp.content
        assert isinstance(output, BlockWriterOutput)
        return GeneratedBlockRecord(
            block_index=block_plan.block_index,
            title=block_plan.title,
            purpose=block_plan.purpose,
            narration_text=output.narration_text.strip(),
            updated_rolling_summary=output.updated_rolling_summary.strip(),
            updated_active_props_and_setting=output.updated_active_props_and_setting.strip(),
            new_facts_or_names_introduced=[item.strip() for item in output.new_facts_or_names_introduced if item.strip()],
        )

    generated_blocks: list[GeneratedBlockRecord] = []
    for block_plan in blocks:
        if block_plan.block_index in completed_by_index:
            logger.info(
                "Job %s: Paso 2 — reanudando bloque %d/%d desde progreso guardado.",
                resolved_job_id,
                block_plan.block_index,
                total_blocks,
            )
            generated_blocks.append(completed_by_index[block_plan.block_index])
            continue

        logger.info(
            "Job %s: Paso 2 — escribiendo bloque %d/%d (%s, ~%d palabras)...",
            resolved_job_id,
            block_plan.block_index,
            total_blocks,
            block_plan.title,
            TEST_MODE_TARGET_WORDS if test_mode else block_plan.target_words,
        )
        record = _generate_single_block(block_plan, prev_records=list(generated_blocks))
        generated_blocks.append(record)
        save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)

    total_written_words = sum(_word_count(rec.narration_text) for rec in generated_blocks)
    logger.info(
        "Job %s: Paso 2 completado: %d bloque(s), %d palabras.",
        resolved_job_id,
        len(generated_blocks),
        total_written_words,
    )

    # ------------------------------------------------------------------
    # Paso 3: QA (LLM + determinista) + regeneración selectiva (max 1/bloque)
    # ------------------------------------------------------------------
    valid_indices = {b.block_index for b in blocks}
    plan_by_index = {b.block_index: b for b in blocks}

    def _run_qa_pass(current_blocks: list[GeneratedBlockRecord]) -> ScriptQAReport:
        assembled_payload = [
            {
                "block_index": rec.block_index,
                "title": rec.title,
                "narration_text": rec.narration_text,
                "active_props_and_setting": rec.updated_active_props_and_setting,
                "new_facts_or_names_introduced": rec.new_facts_or_names_introduced,
            }
            for rec in current_blocks
        ]
        assembled_blocks_json = json.dumps(assembled_payload, ensure_ascii=False, indent=2)
        qa_file = _resolve_mode_prompt(prompts_root, PROMPT_SCRIPT_QA, channel_cfg.channel_mode)
        qa_prompt = _render_prompt(
            prompts_root,
            qa_file,
            channel_mode=channel_cfg.channel_mode,
            language=channel_cfg.language,
            historical_card_json=historical_card_json,
            fact_sheet_json=fact_sheet_json,
            assembled_blocks_json=assembled_blocks_json,
            topic=writer_topic,
        )
        qa_resp = track(
            provider.generate(
                system=qa_prompt,
                prompt="Audit the assembled blocks and return the JSON QA report.",
                json_schema=ScriptQAReport,
                temperature=min(temperature, 0.2),
                max_tokens=_estimate_max_tokens(400, is_json=True, configured=configured_max_tokens),
            )
        )
        llm_qa = qa_resp.content
        assert isinstance(llm_qa, ScriptQAReport)
        det_issues = run_deterministic_qa(
            current_blocks,
            channel_mode=channel_cfg.channel_mode,
            historical_card=historical_card,
            verified_quotes=blueprint.fact_sheet.verified_quotes,
        )
        return merge_qa_reports(llm_qa, det_issues, valid_indices)

    logger.info("Job %s: Paso 3 — ejecutando auditoría QA (LLM + determinista)...", resolved_job_id)
    qa_report = _run_qa_pass(generated_blocks)

    if qa_report.severity == "blocker" and qa_report.blocks_to_regenerate:
        regenerated_once: set[int] = set()
        logger.warning(
            "Job %s: QA detectó blocker en bloque(s) %s; regenerando selectivamente (máx. 1 reintento por bloque)...",
            resolved_job_id,
            qa_report.blocks_to_regenerate,
        )
        pos_by_index = {rec.block_index: pos for pos, rec in enumerate(generated_blocks)}
        for target_idx in qa_report.blocks_to_regenerate:
            if target_idx in regenerated_once or target_idx not in pos_by_index:
                continue
            pos = pos_by_index[target_idx]
            prev_records = generated_blocks[:pos]
            fix_instructions = [
                issue.fix_instruction
                for issue in qa_report.issues
                if issue.block_index == target_idx
            ]
            logger.info("Job %s: regenerando bloque %d/%d por QA blocker...", resolved_job_id, target_idx, total_blocks)
            new_record = _generate_single_block(
                plan_by_index[target_idx],
                prev_records=prev_records,
                qa_fix_instructions=fix_instructions,
            )
            generated_blocks[pos] = new_record
            regenerated_once.add(target_idx)
            save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)

        logger.info("Job %s: Paso 3 — ejecutando auditoría QA final tras regeneración...", resolved_job_id)
        qa_report = _run_qa_pass(generated_blocks)

    # Blindaje de tema: tema solicitado + >= 2 entidades clave en guion y zócalos (antes del TTS)
    entity_names = [entity.name for entity in blueprint.fact_sheet.entities]
    validation_topic = requested_topic  # sin tema solicitado explícito solo se validan entidades clave
    topic_label = requested_topic or blueprint.working_topic
    check_zocalos = (
        channel_cfg.channel_mode == "archive_documentary" and channel_cfg.visual.enable_doc_overlays
    )

    def _assemble_and_validate(
        current_blocks: list[GeneratedBlockRecord],
    ) -> tuple[ScriptDocument, TopicValidationResult]:
        doc = _assemble_script_document(
            job_id=resolved_job_id,
            channel_cfg=channel_cfg,
            blueprint=blueprint,
            blocks=current_blocks,
            target_duration_sec=target_duration_sec,
            test_mode=test_mode,
        )
        narrations = [scene.narration_text for scene in doc.scenes]
        zocalos = (
            collect_zocalo_texts(narrations, historical_card=historical_card, blueprint=blueprint)
            if check_zocalos
            else None
        )
        topic_result = validate_topic_alignment(
            topic=validation_topic,
            title=doc.title,
            narrations=narrations,
            entities=entity_names,
            zocalo_texts=zocalos,
        )
        return doc, topic_result

    _, topic_result = _assemble_and_validate(generated_blocks)
    if not topic_result.ok:
        logger.warning(
            "Job %s: validación de tema falló (%s); regenerando bloques fuera de tema (1 reintento).",
            resolved_job_id,
            " ".join(topic_result.problems),
        )
        offenders = [
            rec.block_index
            for rec in generated_blocks
            if anchor_hits(validation_topic, entity_names, rec.narration_text) == 0
        ] or [generated_blocks[0].block_index]
        lock_note = _render_topic_lock_note(
            prompts_root,
            topic=topic_label,
            problems=topic_result.problems,
            entities=topic_result.candidate_entities,
        )
        pos_by_index = {rec.block_index: pos for pos, rec in enumerate(generated_blocks)}
        for target_idx in offenders:
            pos = pos_by_index[target_idx]
            logger.info("Job %s: regenerando bloque %d/%d por desvío de tema...", resolved_job_id, target_idx, total_blocks)
            generated_blocks[pos] = _generate_single_block(
                plan_by_index[target_idx],
                prev_records=generated_blocks[:pos],
                qa_fix_instructions=[lock_note],
            )
        save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)

    # Anti-repetición entre secciones: reescribir SOLO los párrafos casi duplicados (trigramas)
    generated_blocks, rewritten_paragraphs = rewrite_duplicate_paragraphs(
        generated_blocks,
        plan_blocks=blocks,
        topic=topic_label,
        channel_cfg=channel_cfg,
        prompts_root=prompts_root,
        provider=provider,
        track=track,
        temperature=temperature,
        configured_max_tokens=configured_max_tokens,
    )
    if rewritten_paragraphs > 0:
        logger.warning(
            "Job %s: se reescribieron %d párrafo(s) casi duplicado(s) entre secciones.",
            resolved_job_id,
            rewritten_paragraphs,
        )
        save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)

    # Deduplicación automática post-generación (red de seguridad para oraciones con similitud > 0.78)
    generated_blocks, removed_dups = deduplicate_blocks(
        generated_blocks,
        threshold=SENTENCE_SIMILARITY_THRESHOLD,
    )
    if removed_dups > 0:
        logger.warning(
            "Job %s: deduplicación post-generación eliminó %d oración(es) repetida(s) (> %.2f similitud).",
            resolved_job_id,
            removed_dups,
            SENTENCE_SIMILARITY_THRESHOLD,
        )
        save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)

    script, topic_result = _assemble_and_validate(generated_blocks)
    if not topic_result.ok:
        logger.error("Job %s: validación de tema final falló: %s", resolved_job_id, topic_result.problems)
        _discard_topic_caches()
        raise TopicMismatchError(
            format_topic_mismatch_message(resolved_job_id, topic_result, topic_label)
        )
    logger.info(
        "Job %s: validación de tema OK (entidades clave presentes: %s).",
        resolved_job_id,
        ", ".join(topic_result.matched_entities) or "n/d",
    )

    save_json_model(qa_report, qa_report_path)

    raw_draft = "\n\n".join(rec.narration_text for rec in generated_blocks if rec.narration_text)
    source = SourceDocument(
        source_type="original",
        source_id=f"orig_{resolved_job_id}",
        url=None,
        title=blueprint.working_topic,
        raw_text=raw_draft,
        subreddit=None,
        score=None,
        fetched_at=datetime.now(timezone.utc),
    )
    save_json_model(source, source_path)
    update_job_stage(
        resolved_job_id,
        source_type=source.source_type,
        source_id=source.source_id,
        db_path=db_path,
    )

    return script, source


def _run_reddit_pipeline(
    *,
    resolved_job_id: str,
    channel_cfg: ChannelConfig,
    job_run_cfg: JobRunConfig | None,
    test_mode: bool,
    force: bool,
    source_path: Path,
    prompts_root: Path,
    db_path: str | Path | None,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    reddit_fetcher: Callable[..., SourceDocument] | None,
    temperature: float,
    configured_max_tokens: int | None,
) -> tuple[ScriptDocument, SourceDocument]:
    """Flujo heredado para historias provenientes de Reddit."""
    logger = get_logger(__name__)
    source = None if force else _try_load_valid_source(source_path)
    if source is None:
        if job_run_cfg is not None and job_run_cfg.pinned_reddit_post is not None:
            logger.info(
                "Job %s: usando post fijado de Reddit desde `00_job_config.json`...",
                resolved_job_id,
            )
            fallback_sub = channel_cfg.source.subreddits[0] if channel_cfg.source.subreddits else None
            source = build_source_from_pinned_post(
                job_run_cfg.pinned_reddit_post,
                fallback_post_id=job_run_cfg.pinned_reddit_post_id,
                fallback_subreddit=fallback_sub,
            )
        elif job_run_cfg is not None and job_run_cfg.pinned_reddit_post_id is not None:
            logger.info(
                "Job %s: obteniendo post fijado de Reddit id=%s...",
                resolved_job_id,
                job_run_cfg.pinned_reddit_post_id,
            )
            source = fetch_reddit_story_by_id(job_run_cfg.pinned_reddit_post_id, channel_cfg)
        else:
            logger.info("Job %s: obteniendo historia desde Reddit...", resolved_job_id)
            fetcher = reddit_fetcher or fetch_next_reddit_story
            source = fetcher(channel_cfg, test_mode=test_mode, db_path=db_path)
        save_json_model(source, source_path)

    update_job_stage(
        resolved_job_id,
        source_type=source.source_type,
        source_id=source.source_id,
        db_path=db_path,
    )

    if test_mode:
        target_words = TEST_MODE_TARGET_WORDS
        target_duration_sec = TEST_MODE_TARGET_DURATION_SEC
    elif job_run_cfg is not None and job_run_cfg.target_words is not None:
        target_words = job_run_cfg.target_words
        target_duration_sec = (
            max(30, round(job_run_cfg.target_duration_minutes * 60.0))
            if job_run_cfg.target_duration_minutes is not None
            else max(30, round(target_words / WORDS_PER_SECOND))
        )
    elif job_run_cfg is not None and job_run_cfg.target_duration_minutes is not None:
        target_duration_sec = max(30, round(job_run_cfg.target_duration_minutes * 60.0))
        target_words = max(1, round(target_duration_sec * WORDS_PER_SECOND))
    else:
        target_words = max(1, len(source.raw_text.split()))
        target_duration_sec = max(30, round(target_words / WORDS_PER_SECOND))

    if test_mode:
        draft_chunks: list[tuple[str, str | None]] = [(source.raw_text, None)]
    else:
        draft_chunks = [
            (chunk, None) for chunk in _split_text_into_chunks(source.raw_text, TARGET_WORDS_PER_BLOCK)
        ]

    total_chunks = len(draft_chunks)
    polished_chunks: list[tuple[str, str | None]] = []
    for idx, (chunk_text, chapter_hint) in enumerate(draft_chunks, start=1):
        input_words = _word_count(chunk_text)
        chunk_target_words = target_words if total_chunks == 1 else max(90, input_words)
        section_note = (
            "1/1 (full story)"
            if total_chunks == 1
            else f"{idx}/{total_chunks} ({'opening' if idx == 1 else 'continuation'})"
        )
        polish_prompt = _render_prompt(
            prompts_root,
            PROMPT_POLISH,
            language=channel_cfg.language,
            title=source.title,
            section_note=section_note,
            target_words=chunk_target_words,
            source_text=chunk_text,
        )
        logger.info("Job %s: aplicando pulido oral (%d/%d)...", resolved_job_id, idx, total_chunks)
        polish_resp = track(
            provider.generate(
                system=polish_prompt,
                prompt="Return the polished spoken-word narration.",
                temperature=temperature,
                max_tokens=_estimate_max_tokens(chunk_target_words, is_json=False, configured=configured_max_tokens),
            )
        )
        polished_text = str(polish_resp.content).strip()
        output_words = _word_count(polished_text)
        reference_words = min(input_words, chunk_target_words) if test_mode else input_words
        if not polished_text or (
            reference_words > 0 and output_words < reference_words * (1.0 - MAX_WORD_LOSS_RATIO)
        ):
            final_polished = chunk_text
        else:
            final_polished = polished_text
        polished_chunks.append((final_polished, chapter_hint))

    total_min_scenes, total_max_scenes = _compute_scene_range(channel_cfg, target_words, test_mode)
    chunk_scene_ranges = _split_range_evenly(total_min_scenes, total_max_scenes, len(polished_chunks))
    chunk_results: list[tuple[ScriptDocument, str | None]] = []
    for idx, ((polished_part, chapter_hint), (min_sc, max_sc)) in enumerate(
        zip(polished_chunks, chunk_scene_ranges),
        start=1,
    ):
        section_note = (
            "1/1 (full story)"
            if len(polished_chunks) == 1
            else f"{idx}/{len(polished_chunks)} ({'opening' if idx == 1 else 'continuation'})"
        )
        segment_prompt = _render_prompt(
            prompts_root,
            PROMPT_SEGMENT,
            job_id=resolved_job_id,
            channel_id=channel_cfg.channel_id,
            title=source.title,
            language=channel_cfg.language,
            target_duration_sec=target_duration_sec,
            section_note=section_note,
            min_scenes=min_sc,
            max_scenes=max_sc,
            polished_text=polished_part,
        )
        seg_input_words = _word_count(polished_part)
        part_words = max(90, seg_input_words)
        segment_resp = track(
            provider.generate(
                system=segment_prompt,
                prompt="Return the segmented ScriptDocument JSON.",
                json_schema=ScriptDocument,
                temperature=min(temperature, 0.4),
                max_tokens=_estimate_max_tokens(part_words, is_json=True, configured=configured_max_tokens),
            )
        )
        chunk_script = segment_resp.content
        assert isinstance(chunk_script, ScriptDocument)
        chunk_results.append((chunk_script, chapter_hint))

    merged_scenes: list[dict[str, object]] = []
    next_scene_id = 1
    for chunk_script, chapter_hint in chunk_results:
        for local_idx, scene in enumerate(chunk_script.scenes):
            scene_data = scene.model_dump()
            scene_data["scene_id"] = next_scene_id
            if local_idx == 0 and scene_data.get("chapter_title") is None and chapter_hint:
                scene_data["chapter_title"] = chapter_hint
            merged_scenes.append(scene_data)
            next_scene_id += 1

    script_payload = {
        "job_id": resolved_job_id,
        "channel_id": channel_cfg.channel_id,
        "title": chunk_results[0][0].title,
        "language": channel_cfg.language,
        "target_duration_sec": target_duration_sec,
        "scenes": merged_scenes,
    }
    return ScriptDocument.model_validate(script_payload), source
