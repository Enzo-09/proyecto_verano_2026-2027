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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from src.db import create_job, get_job, init_db, mark_source_processed, update_job_stage
from src.models import (
    BlockWriterOutput,
    BlocksProgressDocument,
    ChannelConfig,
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
from src.sources.reddit import (
    build_source_from_pinned_post,
    fetch_next_reddit_story,
    fetch_reddit_story_by_id,
)
from src.utils import generate_job_id, get_logger, load_effective_channel_config

SOURCE_FILENAME = "01_source.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
BLUEPRINT_FILENAME = "02a_blueprint.json"
BLOCKS_PROGRESS_FILENAME = "02a_blocks_progress.json"
SCRIPT_QA_FILENAME = "02b_script_qa.json"
SCRIPT_FILENAME = "02_script.json"

PROMPT_FACT_CHECK = "01_fact_check.md"
PROMPT_OUTLINE = "01a_outline.md"
PROMPT_BLOCK_WRITER = "01b_block_writer.md"
PROMPT_SCRIPT_QA = "01c_script_qa.md"
PROMPT_POLISH = "oral_polish.md"
PROMPT_SEGMENT = "scene_segmentation.md"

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


def run_deterministic_qa(
    blocks: list[GeneratedBlockRecord],
    *,
    channel_mode: str = "archive_documentary",
    historical_card: HistoricalCard | None = None,
) -> list[ScriptQAIssue]:
    """Ejecuta validaciones deterministas de clichés, repetición, anacronismos y tono por modo."""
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
        if channel_mode == "sleep_history":
            for meta_phrase in detect_sleep_meta_phrases(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=meta_phrase,
                        fix_instruction=(
                            f"Remove academic/meta-historical phrase '{meta_phrase}' and rewrite in "
                            "immersive present-tense or gentle second-person sensory narration."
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
            cleaned = segment_text.strip()
            if not cleaned:
                continue
            scenes.append(
                Scene(
                    scene_id=scene_id,
                    chapter_title=block.title if seg_idx == 0 else None,
                    narration_text=cleaned,
                    visual_prompt=anchors[anchor_idx % len(anchors)],
                    mood=mood,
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

    if not force and script_path.is_file():
        try:
            existing_script = load_json_model(ScriptDocument, script_path)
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

    # ------------------------------------------------------------------
    # Paso 0: Mini fact-check y ficha histórica (`02a_historical_card.json`)
    # ------------------------------------------------------------------
    blueprint = None if force else _try_load_valid_blueprint(blueprint_path)
    historical_card = None if force else _try_load_valid_historical_card(historical_card_path)
    if historical_card is not None:
        logger.info("Job %s: reutilizando ficha histórica existente en %s.", resolved_job_id, historical_card_path)
    elif blueprint is None:
        fact_check_prompt = _render_prompt(
            prompts_root,
            PROMPT_FACT_CHECK,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            topic=topic_for_prompt,
            language=channel_cfg.language,
        )
        logger.info(
            "Job %s: Paso 0 — generando ficha histórica y cultura material (modo=%s)...",
            resolved_job_id,
            channel_cfg.channel_mode,
        )
        card_resp = track(
            provider.generate(
                system=fact_check_prompt,
                prompt=f"Generate the JSON HistoricalCard for topic: {topic_for_prompt}",
                json_schema=HistoricalCard,
                temperature=min(temperature, 0.3),
                max_tokens=_estimate_max_tokens(400, is_json=True, configured=configured_max_tokens),
            )
        )
        historical_card = card_resp.content
        assert isinstance(historical_card, HistoricalCard)
        save_json_model(historical_card, historical_card_path)

    historical_card_json = (
        json.dumps(historical_card.model_dump(), ensure_ascii=False, indent=2)
        if historical_card is not None
        else "(sin ficha histórica previa; usar fact_sheet y evitar anacronismos)"
    )

    # ------------------------------------------------------------------
    # Paso 1: Blueprint (`02a_blueprint.json`)
    # ------------------------------------------------------------------
    if blueprint is not None:
        logger.info("Job %s: reutilizando blueprint existente en %s.", resolved_job_id, blueprint_path)
    else:
        outline_prompt = _render_prompt(
            prompts_root,
            PROMPT_OUTLINE,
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
        outline_resp = track(
            provider.generate(
                system=outline_prompt,
                prompt=outline_user_msg,
                json_schema=ScriptBlueprint,
                temperature=temperature,
                max_tokens=_estimate_max_tokens(max(num_blocks * 250, 600), is_json=True, configured=configured_max_tokens),
            )
        )
        blueprint = outline_resp.content
        assert isinstance(blueprint, ScriptBlueprint)

        if test_mode and len(blueprint.blocks) > 1:
            first_block = blueprint.blocks[0].model_copy(
                update={"block_index": 1, "target_words": min(blueprint.blocks[0].target_words, TEST_MODE_TARGET_WORDS)}
            )
            blueprint = blueprint.model_copy(update={"blocks": [first_block]})
        save_json_model(blueprint, blueprint_path)

    blocks = blueprint.blocks[:1] if test_mode else blueprint.blocks
    total_blocks = len(blocks)
    fact_sheet_json = json.dumps(blueprint.fact_sheet.model_dump(), ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Paso 2: Escritura bloque por bloque con progreso incremental
    # ------------------------------------------------------------------
    existing_progress = None if force else _try_load_blocks_progress(blocks_progress_path)
    completed_by_index: dict[int, GeneratedBlockRecord] = {}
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
        block_target_words = TEST_MODE_TARGET_WORDS if test_mode else block_plan.target_words
        current_block_json = json.dumps(block_plan.model_dump(), ensure_ascii=False, indent=2)

        writer_prompt = _render_prompt(
            prompts_root,
            PROMPT_BLOCK_WRITER,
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
        qa_prompt = _render_prompt(
            prompts_root,
            PROMPT_SCRIPT_QA,
            channel_mode=channel_cfg.channel_mode,
            language=channel_cfg.language,
            historical_card_json=historical_card_json,
            fact_sheet_json=fact_sheet_json,
            assembled_blocks_json=assembled_blocks_json,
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

    script = _assemble_script_document(
        job_id=resolved_job_id,
        channel_cfg=channel_cfg,
        blueprint=blueprint,
        blocks=generated_blocks,
        target_duration_sec=target_duration_sec,
        test_mode=test_mode,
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
