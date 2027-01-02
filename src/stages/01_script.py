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
import inspect
import json
import math
import os
import re
import tempfile
import unicodedata
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from src.checkpoints import (
    compute_stage_input_components,
    hash_input_components,
    is_stage_checkpoint_valid,
    load_stage_status,
    record_stage_status,
)
from src.confession_coherence import (
    CONFESSION_COHERENCE_CATEGORIES,
    INTRODUCTION_CATEGORIES,
    align_narrator_gender,
    apply_confession_coherence_fixes,
    confession_aita_phrase,
    find_block_coherence_issues,
    find_cliche_companies,
    find_introduction_issues,
    introduction_phrase,
    fix_confession_text,
    resolve_protagonist_gender,
)
from src.confession_names import BannedNameReplacer, confession_name_genders
from src.db import create_job, get_job, init_db, mark_source_processed, update_job_stage
from src.fact_pack import FACT_PACK_FILENAME, fetch_wikipedia_fact_pack
from src.i18n import (
    estimate_effective_wpm,
    estimate_words_per_second,
    is_spanish_language,
    normalize_language_code,
)
from src.models import (
    BlockWriterOutput,
    BlocksProgressDocument,
    BlueprintBlock,
    CastBible,
    ConfessionLeads,
    ChannelConfig,
    ContemporaryConfessionOutline,
    ContemporaryBlockWriterOutput,
    ContemporarySceneRegenerationOutput,
    EnvironmentLock,
    FactPack,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    JobRunConfig,
    Scene,
    SceneRegenerationOutput,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAIssue,
    ScriptQAReport,
    SleepSceneBible,
    SleepWorldState,
    SourceDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    load_json_model,
    save_json_model,
)
from src.providers.llm import (
    LLMProvider,
    LLMResponse,
    OpenAICompatibleLLM,
    SCENE_REGEN_INITIAL_MAX_TOKENS,
    extract_json_payload,
    log_effective_models,
)
from src.script_guards import (
    CONFESSION_DIALOGUE_REPAIR_SCENE_TARGET,
    DeterministicQAGateError,
    DuplicateSentenceIssue,
    PerspectiveViolationError,
    SceneContinuityOrRestartError,
    _BLOCKING_QA_GATE_CATEGORIES,
    ConfessionSceneRole,
    compute_dialogue_stats_for_texts,
    compute_direct_dialogue_ratio,
    compute_script_global_dialogue_stats,
    dedupe_confession_opening_hook,
    describe_confession_narrated_events,
    detect_confession_dialogue_rewrite_issues,
    detect_confession_new_repetitions,
    detect_confession_rewrite_regressions,
    evaluate_confession_global_dialogue,
    find_cast_role_contradictions,
    find_confession_premature_resolution,
    add_confession_update_headers,
    confession_plot_text,
    clean_cast_entities,
    find_placeholder_entity_names,
    find_cast_entity_conflicts,
    find_client_list_collisions,
    find_confession_employers,
    move_hook_quote_out_of_question,
    trim_confession_filler,
    find_confession_update_markers,
    find_confession_updates_problem,
    normalize_confession_update_headers,
    detect_confession_missing_updates,
    get_confession_act4_scene_indices,
    resolve_confession_scene_dialogue_target,
    resolve_confession_scene_role,
    resolve_confession_scene_word_budgets,
    select_confession_dialogue_repair_positions,
    split_confession_update_sections,
    SceneStoryBibleError,
    SceneStoryBibleIssue,
    ScopeLeakIssue,
    log_script_console_qa_report,
    run_post_assembly_coherence_check,
    build_forbidden_repeated_facts_block,
    check_historical_temporal_consistency,
    collect_overlap_excluded_entities,
    collect_verified_brief_corpus,
    collect_verified_brief_timeline_years,
    detect_canned_restart_openings,
    detect_character_name_collision,
    detect_chronological_regression,
    detect_configurable_banned_cliches,
    detect_configurable_banned_names,
    detect_consecutive_chronological_progression_issues,
    detect_consecutive_scene_overlap,
    detect_consecutive_scenes_overlaps,
    detect_date_premise_reintroduction,
    detect_documentary_prop_list_dump,
    detect_duplicate_sentences_across_scenes,
    detect_duplicate_sentences_in_scene,
    detect_early_resolution_spoiler,
    detect_encyclopedic_filler,
    detect_english_token_leakage_in_spanish,
    detect_excessive_in_period_scene_openings,
    detect_fact_pack_contradictions,
    detect_foreign_language_and_charset,
    detect_generic_documentary_opening,
    detect_intra_scene_chronological_chaos,
    detect_invented_dialogue,
    detect_meta_leaks,
    detect_premature_wrapup_cliches,
    detect_pulp_fictionalization,
    detect_repeated_scene_opening,
    detect_repeated_scene_openings,
    detect_repeated_stock_phrase_overuse,
    detect_repetitive_in_year_openings,
    detect_rhetorical_contradictions,
    detect_same_starter_monotony,
    detect_scene1_outro_patterns,
    detect_scene1_weak_opening,
    detect_scene_continuity_or_restart,
    detect_scene_scope_leak,
    detect_script_meta_commentary,
    detect_second_person_perspective,
    detect_simultaneity_across_different_years,
    validate_confession_outline,
    detect_unverified_person_entities,
    detect_unverified_quotes_against_fact_pack,
    is_unnatural_or_ungrammatical_chapter_title,
    detect_sleep_abrupt_scene_jump,
    detect_sleep_alert_words,
    detect_sleep_archetype_leakage,
    detect_sleep_cliche_ai_names,
    detect_sleep_daytime_contradictions,
    detect_sleep_environment_contradictions,
    detect_sleep_fast_dialogue,
    detect_sleep_intra_block_scene_jump,
    detect_sleep_past_tense_shift,
    detect_sleep_perspective_shift,
    detect_sleep_physical_illogic,
    detect_sleep_procedural_transitions,
    detect_sleep_repeated_objects,
    detect_sleep_sensory_adjective_overuse,
    detect_consecutive_sensory_motif_repetition,
    detect_sleep_sensory_motif_repetition,
    detect_sleep_syntactic_monotony,
    detect_sleep_the_noun_opener_monotony,
    detect_sleep_unsafe_vocabulary,
    detect_sleep_world_state_contradictions,
    detect_sleep_you_anaphora,
    detect_sleep_you_opener_monotony,
    detect_structural_markers,
    detect_truncated_block_ending,
    detect_unbalanced_spanish_punctuation,
    enforce_script_qa_gate,
    is_historical_anchors_disabled,
    extract_chronological_years,
    extract_concrete_object_phrases,
    extract_consecutive_scene_avoid_phrases,
    extract_forbidden_entities_and_years_from_continuity_issues,
    extract_signed_years,
    extract_sleep_sensory_motifs,
    format_cast_bible_prompt_block,
    format_signed_year,
    format_signed_year_range,
    infer_default_era,
    infer_sleep_narrative_perspective,
    log_script_console_qa_report,
    normalize_channel_mode,
    normalize_spanish_dialogue_quotes,
    normalize_spanish_narration,
    normalize_story_bible_outline,
    paragraph_starts_with_in_year,
    parse_time_window,
    parse_year_mentions,
    repair_timeline_date_contradictions_deterministically,
    resolve_starter_monotony_thresholds,
    run_script_console_qa_gate,
    scene_text_similarity,
    scene_starts_with_in_period,
    strip_out_of_window_years_from_beat,
    strip_script_meta_sentences,
    trim_to_last_complete_sentence,
    validate_scene_against_story_bible,
    validate_script_for_audio,
    validate_script_scenes_against_story_bible,
    validate_section_against_fact_sheet,
    validate_story_bible_outline,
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
    anchor_script_title_to_topic,
    collect_zocalo_texts,
    extract_primary_subject,
    format_topic_mismatch_message,
    read_topic_lock,
    topic_coverage,
    topic_fingerprint,
    validate_topic_alignment,
    write_topic_lock,
)
from src.tts_text_normalizer import (
    normalize_dialogue_voice_tags,
    protect_dialogue_voice_tags,
    restore_dialogue_voice_tags,
    sanitize_display_text,
    sanitize_text_for_tts,
    strip_dialogue_voice_tags,
    strip_script_dialogue_voice_tags,
)
from src.utils import generate_job_id, get_logger, load_effective_channel_config
from src.visual_scenes import (
    _extract_year_bounds,
    _has_fake_code_year_in_date_field,
    _is_epilogue_scene_from_outline,
    is_broken_or_incomplete_bullet,
    validate_scenes_visual_payload,
)

SOURCE_FILENAME = "01_source.json"
HISTORICAL_CARD_FILENAME = "02a_historical_card.json"
FACT_SHEET_FILENAME = "02a_fact_sheet.json"
SLEEP_SCENE_BIBLE_FILENAME = "02a_sleep_scene_bible.json"
STORY_BIBLE_FILENAME = "02a_story_bible.json"
CAST_BIBLE_FILENAME = "02a_cast_bible.json"
LEGACY_STALE_SCRIPT_ARTIFACTS: tuple[str, ...] = ("01_outline.json", "01_story_bible.json")
BLUEPRINT_FILENAME = "02a_blueprint.json"
BLOCKS_PROGRESS_FILENAME = "02a_blocks_progress.json"
SCRIPT_QA_FILENAME = "02b_script_qa.json"
SCRIPT_FILENAME = "02_script.json"
# Pasos que se informan al iniciar la etapa. `metadata` corre después, en `package`, con la misma resolución.
SCRIPT_MODEL_STEPS = (
    ("outline, elenco y segmentación", "structured"),
    ("escenas", "prose"),
    ("reparación y expansión", "prose"),
    ("auditoría QA", "structured"),
    ("metadata (etapa package)", "structured"),
)
FAILED_SCRIPT_DRAFT_RELPATH = Path("debug") / "02_script_failed.json"
SCRIPT_PREFLIGHT_QA_REPORT_FILENAME = "02_script_qa_report.json"

PROMPT_CAST_BIBLE_CONFESIONES = "01_cast_bible_confesiones_venganza.md"

PROMPT_FACT_CHECK = "01_fact_check.md"
PROMPT_FACT_SHEET_ARCHIVE = "01_fact_sheet_archive.md"
PROMPT_FACT_CHECK_SLEEP = "01_fact_check_sleep.md"
PROMPT_FACT_CHECK_RELATOS_NOCTURNOS = "01_fact_check_relatos_nocturnos.md"
PROMPT_FACT_CHECK_CONFESIONES_VENGANZA = "01_fact_check_confesiones_venganza.md"
PROMPT_OUTLINE = "01a_outline.md"
PROMPT_OUTLINE_ARCHIVE = "01a_outline_archive.md"
PROMPT_OUTLINE_SLEEP = "01a_outline_sleep.md"
PROMPT_OUTLINE_RELATOS_NOCTURNOS = "01a_outline_relatos_nocturnos.md"
PROMPT_OUTLINE_CONFESIONES_VENGANZA = "01a_outline_confesiones_venganza.md"
PROMPT_BLOCK_WRITER = "01b_block_writer.md"
PROMPT_BLOCK_WRITER_ARCHIVE = "01b_block_writer_archive.md"
PROMPT_BLOCK_WRITER_SLEEP = "01b_block_writer_sleep.md"
PROMPT_BLOCK_WRITER_RELATOS_NOCTURNOS = "01b_block_writer_relatos_nocturnos.md"
PROMPT_BLOCK_WRITER_CONFESIONES_VENGANZA = "01b_block_writer_confesiones_venganza.md"
PROMPT_SCRIPT_QA = "01c_script_qa.md"
PROMPT_SCRIPT_QA_ARCHIVE = "01c_script_qa_archive.md"
PROMPT_SCRIPT_QA_SLEEP = "01c_script_qa_sleep.md"
PROMPT_SCRIPT_QA_RELATOS_NOCTURNOS = "01c_script_qa_relatos_nocturnos.md"
PROMPT_SCRIPT_QA_CONFESIONES_VENGANZA = "01c_script_qa_confesiones_venganza.md"
PROMPT_POLISH = "oral_polish.md"
PROMPT_SEGMENT = "scene_segmentation.md"
PROMPT_REWRITE_SECTION = "01d_rewrite_section.md"
PROMPT_TOPIC_LOCK_RETRY = "01e_topic_lock_retry.md"
PROMPT_SCRIPT_PREFLIGHT_QA = "01f_script_preflight_qa.md"
PROMPT_SCRIPT_PREFLIGHT_QA_CONFESIONES_VENGANZA = "01f_script_preflight_qa_confesiones_venganza.md"
PROMPT_SCRIPT_PREFLIGHT_QA_RELATOS_NOCTURNOS = "01f_script_preflight_qa_relatos_nocturnos.md"
PROMPT_FIX_LANGUAGE_PARAGRAPH = "01g_fix_language_paragraph.md"
PROMPT_REGENERATE_SCENE_ARCHIVE = "01h_regenerate_scene_archive.md"
PROMPT_EXPAND_SHORT_SCENE = "01i_expand_short_scene.md"
PROMPT_EXPAND_SHORT_SCENE_CONFESIONES_VENGANZA = "01i_expand_short_scene_confesiones_venganza.md"
PROMPT_EXPAND_SHORT_SCENE_RELATOS_NOCTURNOS = "01i_expand_short_scene_relatos_nocturnos.md"
PROMPT_REWRITE_SCENE_OPENING = "01j_rewrite_scene_opening.md"
PROMPT_REWRITE_SCENE1_OPENING = "01k_rewrite_scene1_opening.md"
PROMPT_FIX_PERSPECTIVE_SCENE = "01l_fix_perspective_scene.md"
PROMPT_REPAIR_SCENE_QA = "01m_repair_scene_qa.md"
PROMPT_REPAIR_SCENE_QA_SLEEP = "01m_repair_scene_qa_sleep.md"
PROMPT_REPAIR_SCENE_QA_CONFESIONES_VENGANZA = "01m_repair_scene_qa_confesiones_venganza.md"
PROMPT_REPAIR_SCENE_QA_RELATOS_NOCTURNOS = "01m_repair_scene_qa_relatos_nocturnos.md"
PROMPT_REPAIR_SENTENCE_SURGICAL = "01n_repair_sentence_surgical.md"
PROMPT_REPAIR_TEMPORAL_WINDOW_SURGICAL = "01o_repair_temporal_window_surgical.md"
PROMPT_REPAIR_VISUAL_METADATA_ONLY = "01p_repair_visual_metadata_only.md"
PROMPT_REPAIR_SCENE_DIALOGUE_CONFESIONES = "01q_repair_scene_dialogue_confesiones_venganza.md"
PROMPT_DIALOGUE_ALERT_CONFESIONES = "01r_dialogue_alert_confesiones_venganza.md"
PROMPT_REPAIR_SCENE_UPDATES_CONFESIONES = "01s_repair_scene_updates_confesiones_venganza.md"
PROMPT_REPAIR_INTRODUCTION_CONFESIONES = "01t_repair_introduction_confesiones_venganza.md"
PROMPT_NO_IN_YEAR_OPENING_HINT = "01_no_in_year_opening_hint.md"
PROMPT_SLEEP_PERSPECTIVE_SECOND_PERSON = "01_sleep_perspective_second_person.md"
PROMPT_SLEEP_PERSPECTIVE_THIRD_PERSON = "01_sleep_perspective_third_person.md"
MAX_PERSPECTIVE_REPAIR_RETRIES = 2
MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES = 2
# Reparación global de diálogo: escenas intentadas (un intento cada una) por corrida del gate.
MAX_CONFESSION_DIALOGUE_SCENE_REPAIRS = 3
# Mientras el diálogo acumulado no supere el objetivo del canal por este margen, el próximo Acto 2 o 3 recibe la alerta.
CONFESSION_DIALOGUE_ALERT_MARGIN = 0.02
# Reescrituras dirigidas del Acto 4 cuando le faltan las Actualizaciones, antes del último recurso determinístico.
MAX_CONFESSION_UPDATES_REPAIR_ATTEMPTS = 2
# Reescrituras de la frase que presenta mal a un personaje, por escena, cada vez que se controla.
MAX_CONFESSION_INTRODUCTION_REPAIR_ATTEMPTS = 2
# Extensión que suman las dos Actualizaciones a la escena reescrita.
CONFESSION_UPDATES_WORD_RANGE = (160, 320)
_CONFESSION_DIALOGUE_CATEGORIES = frozenset({"confession_low_dialogue", "confession_low_dialogue_global"})
_CONFESSION_PLOT_CATEGORIES = frozenset(
    {"confession_premature_resolution", "confession_repeated_outcome", "confession_role_contradiction", "confession_entity_collision"}
) | CONFESSION_COHERENCE_CATEGORIES
# Al redactar, un bloque se reintenta si su diálogo queda por debajo de esta fracción del objetivo de su función.
CONFESSION_BLOCK_DIALOGUE_RETRY_RATIO = 0.75
# Un bloque por debajo de esta fracción de su presupuesto se reescribe antes de seguir; la expansión completa el resto.
CONFESSION_BLOCK_MIN_LENGTH_RATIO = 0.35
# Una reparación de diálogo que deja la escena por debajo de esta fracción de su largo se descarta.
CONFESSION_DIALOGUE_REPAIR_MIN_LENGTH_RATIO = 0.7
# Dramatizar alarga el texto (1.2 a 1.5 veces con `gemma3:12b`); más que esto ya es agregar hechos.
CONFESSION_DIALOGUE_REPAIR_MAX_LENGTH_RATIO = 1.6
CONFESSION_WORDS_PER_DIALOGUE_LINE = 11

_MODE_PROMPT_MAP: dict[tuple[str, str], str] = {
    (PROMPT_FACT_CHECK, "archive_documentary"): PROMPT_FACT_SHEET_ARCHIVE,
    (PROMPT_FACT_CHECK, "sleep_history"): PROMPT_FACT_CHECK_SLEEP,
    (PROMPT_FACT_CHECK, "relatos_nocturnos"): PROMPT_FACT_CHECK_RELATOS_NOCTURNOS,
    (PROMPT_FACT_CHECK, "confesiones_venganza"): PROMPT_FACT_CHECK_CONFESIONES_VENGANZA,
    (PROMPT_OUTLINE, "archive_documentary"): PROMPT_OUTLINE_ARCHIVE,
    (PROMPT_OUTLINE, "sleep_history"): PROMPT_OUTLINE_SLEEP,
    (PROMPT_OUTLINE, "relatos_nocturnos"): PROMPT_OUTLINE_RELATOS_NOCTURNOS,
    (PROMPT_OUTLINE, "confesiones_venganza"): PROMPT_OUTLINE_CONFESIONES_VENGANZA,
    (PROMPT_BLOCK_WRITER, "archive_documentary"): PROMPT_BLOCK_WRITER_ARCHIVE,
    (PROMPT_BLOCK_WRITER, "sleep_history"): PROMPT_BLOCK_WRITER_SLEEP,
    (PROMPT_BLOCK_WRITER, "relatos_nocturnos"): PROMPT_BLOCK_WRITER_RELATOS_NOCTURNOS,
    (PROMPT_BLOCK_WRITER, "confesiones_venganza"): PROMPT_BLOCK_WRITER_CONFESIONES_VENGANZA,
    (PROMPT_SCRIPT_QA, "archive_documentary"): PROMPT_SCRIPT_QA_ARCHIVE,
    (PROMPT_SCRIPT_QA, "sleep_history"): PROMPT_SCRIPT_QA_SLEEP,
    (PROMPT_SCRIPT_QA, "relatos_nocturnos"): PROMPT_SCRIPT_QA_RELATOS_NOCTURNOS,
    (PROMPT_SCRIPT_QA, "confesiones_venganza"): PROMPT_SCRIPT_QA_CONFESIONES_VENGANZA,
    (PROMPT_SCRIPT_PREFLIGHT_QA, "confesiones_venganza"): PROMPT_SCRIPT_PREFLIGHT_QA_CONFESIONES_VENGANZA,
    (PROMPT_SCRIPT_PREFLIGHT_QA, "relatos_nocturnos"): PROMPT_SCRIPT_PREFLIGHT_QA_RELATOS_NOCTURNOS,
    (PROMPT_EXPAND_SHORT_SCENE, "confesiones_venganza"): PROMPT_EXPAND_SHORT_SCENE_CONFESIONES_VENGANZA,
    (PROMPT_EXPAND_SHORT_SCENE, "relatos_nocturnos"): PROMPT_EXPAND_SHORT_SCENE_RELATOS_NOCTURNOS,
    (PROMPT_REPAIR_SCENE_QA, "sleep_history"): PROMPT_REPAIR_SCENE_QA_SLEEP,
    (PROMPT_REPAIR_SCENE_QA, "confesiones_venganza"): PROMPT_REPAIR_SCENE_QA_CONFESIONES_VENGANZA,
    (PROMPT_REPAIR_SCENE_QA, "relatos_nocturnos"): PROMPT_REPAIR_SCENE_QA_RELATOS_NOCTURNOS,
}

WORDS_PER_SECOND = 2.5
TEST_MODE_TARGET_WORDS = 105
TEST_MODE_TARGET_DURATION_SEC = 40
SMOKE_MODE_SCENES = 2
SMOKE_MODE_TARGET_DURATION_SEC = 22
SMOKE_MODE_TARGET_WORDS = 58
NORMAL_ORIGINAL_MIN_WORDS = 3000
TARGET_WORDS_PER_BLOCK = 300
TARGET_WORDS_PER_CHAPTER = 225
ARCHIVE_SCENE_MIN_WORDS = 180
ARCHIVE_SCENE_TARGET_WORDS = 220
ARCHIVE_SCENE_MAX_WORDS = 260
ARCHIVE_MAX_SCENES_CAP = 16
CHAPTER_LEVEL_MAX_SCENES_CAP = 12
WORD_COUNT_GATE_MIN_RATIO = 0.85
PER_SCENE_MIN_WORDS_RATIO = 0.80
MAX_WORD_COUNT_EXPANSION_ROUNDS = 2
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
CONSECUTIVE_PARAGRAPH_NGRAM_SIZE = 4
CONSECUTIVE_PARAGRAPH_SIMILARITY_THRESHOLD = 0.35
CONSECUTIVE_PARAGRAPH_MIN_SHARED_NGRAMS = 2
CONSECUTIVE_PARAGRAPH_MIN_WORDS = 12
MIN_PARAGRAPH_WORDS_FOR_DEDUP = 15
MONOLITHIC_PARAGRAPH_WORDS = 55
MONOLITHIC_WINDOW_SENTENCES = 2
CONTINUITY_TAIL_SENTENCES = 2
MIN_SHARED_CONTENT_BIGRAMS = 5
MAX_TOPIC_MISMATCH_RETRIES = 2
MAX_SCENE_QA_RETRIES = 3
SCENE_QA_TEMP_STEP = 0.12
SCENE_QA_TEMP_MAX = 0.85
SCENE_QA_REPEAT_PENALTY = 1.15
SCENE_QA_FREQUENCY_PENALTY = 0.35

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
        r"\btapestry\b",
        r"\btestament to\b",
        r"\btestament\s+to\s+the\s+ingenuity\b",
        r"\bfor\s+generations\s+to\s+come\b",
        r"\bcaptivate(?:s|d|ing)?\s+the\s+imagination\b",
        r"\bpushed\s+to\s+new\s+heights\b",
        r"\bdelve(?:s|d|ing)?\b",
        r"\bwhispering shadows\b",
        r"\bsymphony\s+of\s+sensory\s+delights\b",
        r"\bcomforting\s+cocoon\b",
        r"\bexudes\s+a\s+homely\s+atmosphere\b",
        r"\bfill(?:s|ed|ing)?\s+your\s+nostrils\b",
        r"\bgentle\s+embrace\b",
        r"\bsnug\s+embrace\b",
        r"\blullaby\s+for\s+the\s+mind\b",
        r"\bbalm\s+(?:to|for)\s+the\s+soul\b",
        r"\briddle\s+wrapped\s+in\s+a\s+mystery\b",
        r"\bhaunting\s+reminder\b",
        r"\bcontinues\s+to\s+intrigue\s+scholars\s+and\s+enthusiasts\s+alike\b",
        r"\bfraught\s+with\s+danger\b",
        r"\bstood\s+as\s+a\s+testament\b",
        r"\bthe\s+silence\s+(?:is|was)\s+comforting\b",
        r"\ba\s+testament\s+to\s+nature['’]s\s+majesty\b",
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
_DATE_MENTION_RE = re.compile(
    r"\b(?:"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{3,4}|"
    r"\d{1,2}\s+(?:de\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)"
    r"(?:\s+de)?\s+\d{3,4}|"
    r"(?:1[0-9]{3}|20[0-2][0-9])"
    r")\b",
    re.IGNORECASE,
)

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
    preflight_qa_report_path: Path | None = None


def _resolve_mode_prompt(
    prompts_dir: Path,
    base_filename: str,
    channel_mode: str,
    *,
    language: str | None = None,
) -> str:
    """Devuelve la plantilla aislada por idioma (`prompts/es/...`) y modo si existe en `prompts_dir`, o fallback."""
    mode = normalize_channel_mode(channel_mode)
    candidate = _MODE_PROMPT_MAP.get((base_filename, mode))
    lang_code = normalize_language_code(language) if language else None
    if candidate:
        if lang_code and lang_code != "en":
            localized_mode = f"{lang_code}/{candidate}"
            if (prompts_dir / localized_mode).is_file():
                return localized_mode
        if (prompts_dir / candidate).is_file():
            return candidate
    if lang_code and lang_code != "en":
        localized_base = f"{lang_code}/{base_filename}"
        if (prompts_dir / localized_base).is_file():
            return localized_base
    return base_filename


def _build_fact_sheet_from_card(card: HistoricalCard) -> FactSheet:
    """Construye un `FactSheet` estructurado a partir de la ficha histórica del Paso 0."""
    timeline = list(card.verified_timeline) if card.verified_timeline else list(card.key_dates)
    key_dates = list(card.key_dates) if card.key_dates else list(card.verified_timeline)
    key_people = list(card.key_people)
    if not key_people:
        key_people = [ent.name for ent in card.real_entities if ent.type == "person"]
    return FactSheet(
        canonical_subject=card.canonical_subject,
        real_year=card.real_year or card.exact_period,
        real_location=card.real_location or card.specific_location,
        setting_type=card.setting_type,
        exact_location=card.real_location or card.specific_location,
        key_people=key_people,
        entities=list(card.real_entities),
        verified_timeline=timeline,
        key_dates=key_dates,
        confirmed_facts=list(card.verifiable_facts),
        core_mysteries=list(card.core_mysteries),
        forbidden_tangents=list(card.forbidden_tangents),
        verified_quotes=list(card.verified_quotes),
        disputed_or_unknown=list(card.legend_or_unconfirmed),
    )


def _merge_card_into_fact_sheet(fact_sheet: FactSheet, card: HistoricalCard | None) -> FactSheet:
    """Enriquece el `FactSheet` del blueprint con campos verificados del Paso 0 sin duplicar."""
    if card is None:
        return fact_sheet

    canonical_subject = fact_sheet.canonical_subject or card.canonical_subject
    real_year = fact_sheet.real_year or card.real_year or card.exact_period
    real_location = fact_sheet.real_location or card.real_location or fact_sheet.exact_location or card.specific_location
    setting_type = fact_sheet.setting_type or card.setting_type
    exact_location = fact_sheet.exact_location or real_location or card.specific_location

    entities = list(fact_sheet.entities)
    existing_entity_names = {e.name.strip().lower() for e in entities}
    for ent in card.real_entities:
        if ent.name.strip().lower() not in existing_entity_names:
            entities.append(ent)
            existing_entity_names.add(ent.name.strip().lower())

    key_people = list(fact_sheet.key_people)
    existing_people = {p.strip().lower() for p in key_people}
    for person in card.key_people:
        if person.strip().lower() not in existing_people:
            key_people.append(person)
            existing_people.add(person.strip().lower())
    if not key_people:
        key_people = [ent.name for ent in entities if ent.type == "person"]

    key_dates = list(fact_sheet.key_dates)
    existing_dates = {(kd.date.strip().lower(), kd.event.strip().lower()) for kd in key_dates}
    for kd in (*card.key_dates, *card.verified_timeline):
        pair = (kd.date.strip().lower(), kd.event.strip().lower())
        if pair not in existing_dates:
            key_dates.append(kd)
            existing_dates.add(pair)

    verified_timeline = list(fact_sheet.verified_timeline)
    existing_tl = {(kd.date.strip().lower(), kd.event.strip().lower()) for kd in verified_timeline}
    for kd in (*card.verified_timeline, *key_dates):
        pair = (kd.date.strip().lower(), kd.event.strip().lower())
        if pair not in existing_tl:
            verified_timeline.append(kd)
            existing_tl.add(pair)

    confirmed = list(fact_sheet.confirmed_facts)
    existing_confirmed = {f.strip().lower() for f in confirmed}
    for fact in card.verifiable_facts:
        if fact.strip().lower() not in existing_confirmed:
            confirmed.append(fact)
            existing_confirmed.add(fact.strip().lower())

    core_mysteries = list(fact_sheet.core_mysteries)
    existing_mysteries = {m.strip().lower() for m in core_mysteries}
    for mystery in card.core_mysteries:
        if mystery.strip().lower() not in existing_mysteries:
            core_mysteries.append(mystery)
            existing_mysteries.add(mystery.strip().lower())

    forbidden_tangents = list(fact_sheet.forbidden_tangents)
    existing_tangents = {t.strip().lower() for t in forbidden_tangents}
    for tangent in card.forbidden_tangents:
        if tangent.strip().lower() not in existing_tangents:
            forbidden_tangents.append(tangent)
            existing_tangents.add(tangent.strip().lower())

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
        canonical_subject=canonical_subject,
        real_year=real_year,
        real_location=real_location,
        setting_type=setting_type,
        exact_location=exact_location,
        key_people=key_people,
        entities=entities,
        verified_timeline=verified_timeline,
        key_dates=key_dates,
        confirmed_facts=confirmed,
        core_mysteries=core_mysteries,
        forbidden_tangents=forbidden_tangents,
        verified_quotes=verified_quotes,
        disputed_or_unknown=disputed,
    )


_DOC_ARC_LABELS: dict[str, str] = {
    "hook_paradox": "HOOK (primeros 15s en el caso real + tensión inicial sin spoilers)",
    "setting_scene": "CONTEXTO (escenario histórico/geográfico y personas reales)",
    "rising_detail": "DESCUBRIMIENTO (hallazgo inicial y secuencia cronológica)",
    "turning_point": "EVIDENCIA (evidencia física, registros oficiales e investigación)",
    "aftermath": "TEORÍAS (hipótesis principales basadas en evidencia y misterios abiertos)",
    "reflection_outro": "LEGADO (impacto duradero y pregunta final sin resolver)",
}


def compress_previous_scene_summary(
    prev_text: str | None = None,
    *,
    rolling_summary: str | None = None,
    chapter_title: str | None = None,
    max_words: int = 15,
) -> str:
    """Comprime lo ocurrido hasta la escena anterior en exactamente 1 oración (máx. `max_words` palabras).

    Nunca devuelve párrafos crudos ni bloques literales de la escena anterior para evitar eco de contexto.
    """
    source = (rolling_summary or "").strip()
    if not source and chapter_title and chapter_title.strip():
        source = f"Previously covered {chapter_title.strip()}."
    if not source and prev_text and prev_text.strip():
        sents = _split_sentences(prev_text.strip())
        source = sents[0].strip() if sents else prev_text.strip()
    if not source:
        return "(none — opening scene)"

    first_sentence = _split_sentences(source.replace("\n", " "))[0].strip()
    words = [w for w in first_sentence.split() if w]
    if not words:
        return "(none — opening scene)"
    if len(words) > max_words:
        clipped = " ".join(words[:max_words]).rstrip(",;:-–—")
        if clipped and clipped[-1] not in ".!?":
            clipped += "."
        return clipped
    if first_sentence[-1] not in ".!?":
        first_sentence += "."
    return first_sentence


def build_previous_section_summary(prev_record: GeneratedBlockRecord | None) -> str:
    """Devuelve un resumen comprimido de 1 oración (máx. 15 palabras) de lo ocurrido hasta la sección anterior."""
    if prev_record is None:
        return "(none — opening scene)"
    return compress_previous_scene_summary(
        prev_record.narration_text,
        rolling_summary=prev_record.updated_rolling_summary,
        chapter_title=prev_record.title,
        max_words=15,
    )


def resolve_section_arc_objective(block_plan: BlueprintBlock, total_blocks: int) -> str:
    """Devuelve el objetivo narrativo explícito de la sección dentro del arco documental."""
    stage_label = _DOC_ARC_LABELS.get(block_plan.purpose, block_plan.purpose.upper())
    beats_txt = "; ".join(b.strip() for b in block_plan.beats if b.strip())
    return (
        f"Bloque {block_plan.block_index}/{total_blocks} — {stage_label}. "
        f"Título: {block_plan.title}. Puntos clave: {beats_txt}"
    )


PROMPT_ES_ORAL_STYLE_DIRECTIVE = "es/oral_style_directive.md"
PROMPT_ES_ORAL_STYLE_DIRECTIVE_CONFESIONES_VENGANZA = "es/oral_style_directive_confesiones_venganza.md"
PROMPT_ES_ORAL_STYLE_DIRECTIVE_RELATOS_NOCTURNOS = "es/oral_style_directive_relatos_nocturnos.md"


def _build_spanish_oral_style_directive(
    language: str | None,
    *,
    channel_mode: str | None = None,
    base_prompt_name: str | None = None,
    prompts_dir: Path | None = None,
) -> str:
    """Carga desde `prompts/es/oral_style_directive*.md` las directivas de español oral y ritmo TTS."""
    if not is_spanish_language(language):
        return ""
    mode_norm = normalize_channel_mode(channel_mode) if channel_mode else ""
    is_confesiones = mode_norm == "confesiones_venganza" or (
        isinstance(base_prompt_name, str) and "confesiones_venganza" in base_prompt_name
    )
    is_relatos = mode_norm == "relatos_nocturnos" or (
        isinstance(base_prompt_name, str) and "relatos_nocturnos" in base_prompt_name
    )
    if is_confesiones:
        directive_filename = PROMPT_ES_ORAL_STYLE_DIRECTIVE_CONFESIONES_VENGANZA
    elif is_relatos:
        directive_filename = PROMPT_ES_ORAL_STYLE_DIRECTIVE_RELATOS_NOCTURNOS
    else:
        directive_filename = PROMPT_ES_ORAL_STYLE_DIRECTIVE
    roots = [prompts_dir] if prompts_dir is not None else []
    roots.append(Path(__file__).resolve().parent.parent.parent / "prompts")
    for root in roots:
        if root is None:
            continue
        directive_path = root / directive_filename
        if directive_path.is_file():
            content = directive_path.read_text(encoding="utf-8").strip()
            if content:
                return f"\n\n{content}"
    return ""


_CONFESSION_PROMPT_SECTION_RE = re.compile(r"\[\[([A-Z0-9_]+)\]\]\n(.*?)\[\[/\1\]\]\n", re.DOTALL)


def _select_confession_prompt_sections(
    prompt: str,
    *,
    role: ConfessionSceneRole,
    total_scenes: int,
    plain_text: bool = False,
) -> str:
    """Conserva solo las secciones `[[...]]` del template que aplican a la función y al formato de salida de la escena."""
    active = {role.upper(), "SALIDA_TEXTO" if plain_text else "SALIDA_JSON"}
    if role in ("acto_2", "acto_3"):
        active.add("ACTOS_2_3")
    if total_scenes >= 5 and role != "acto_4":
        active.add("NO_ACTO_4")
        if role != "narrator_outro":
            active.add("ANTES_DEL_ACTO_4")
    return _CONFESSION_PROMPT_SECTION_RE.sub(lambda m: m.group(2) if m.group(1) in active else "", prompt)


def _confession_dialogue_prompt_variables(
    role: ConfessionSceneRole,
    *,
    target_words: int,
    min_dialogue_ratio: float,
) -> dict[str, int]:
    """Objetivo de diálogo de la escena en porcentaje y en réplicas: un modelo local cuenta mejor réplicas que palabras."""
    ratio = resolve_confession_scene_dialogue_target(role, min_dialogue_ratio)
    return {
        "scene_dialogue_pct": round(ratio * 100),
        "scene_dialogue_lines": max(3, round(target_words * ratio / CONFESSION_WORDS_PER_DIALOGUE_LINE)),
    }


def _confession_act4_scene_id(items: Sequence[Any]) -> int:
    """`scene_id` (o `block_index`) del Acto 4 que citan los prompts; en guiones cortos sin Acto 4, el último."""
    item = items[(get_confession_act4_scene_indices(items) or [len(items) - 1])[-1]]
    return int(getattr(item, "scene_id", None) or item.block_index)


def _build_confession_dialogue_alert(
    prompts_dir: Path,
    *,
    role: ConfessionSceneRole,
    previous_texts: Sequence[str],
    min_dialogue_ratio: float,
) -> str:
    """Alerta breve para el Acto 2 o 3 si el diálogo acumulado de los bloques previos va por debajo del objetivo + 2 puntos.

    El Acto 4 no la recibe: junto con el pedido de diálogo, los modelos locales omiten las Actualizaciones.
    """
    if role not in ("acto_2", "acto_3") or min_dialogue_ratio <= 0.0 or not previous_texts:
        return ""
    ratio = compute_dialogue_stats_for_texts(previous_texts)[0]
    if ratio >= min_dialogue_ratio + CONFESSION_DIALOGUE_ALERT_MARGIN:
        return ""
    return _render_prompt(prompts_dir, PROMPT_DIALOGUE_ALERT_CONFESIONES, pct=round(ratio * 100)).strip()


def build_confession_forbidden_reveals(blocks: Sequence[BlueprintBlock], current_pos: int) -> str:
    """Resumen corto de lo que la escena en `current_pos` (0-based) no puede adelantar.

    Une `do_not_reveal_yet` del bloque con los beats de los Actos 3 y 4, que contienen la venganza y el desenlace.
    Descarta lo que los beats ya narrados o propios incluyen, para no prohibir lo mismo que se pide escribir.
    """
    if current_pos >= len(blocks):
        return "(nada pendiente)"
    known_beats = [beat for blk in blocks[: current_pos + 1] for beat in blk.beats]
    candidates = list(blocks[current_pos].do_not_reveal_yet[:2])
    for pos in range(current_pos + 1, len(blocks)):
        if resolve_confession_scene_role(pos, len(blocks)) in ("acto_3", "acto_4"):
            candidates += blocks[pos].beats[:3]
    lines: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        norm = _normalize_sentence(item)
        if norm in seen or any(sentence_similarity(item, beat) >= 0.75 for beat in known_beats):
            continue
        seen.add(norm)
        lines.append(f"- {_compact_prompt_text(item, 110)}")
    return "\n".join(lines[:5]) or "(nada pendiente)"


def _confession_block_issues(
    text: str,
    *,
    role: ConfessionSceneRole,
    cast_bible: CastBible | None,
    min_dialogue_ratio: float,
    target_words: int = 0,
    prior_texts: Sequence[str] = (),
    title: str = "",
) -> list[tuple[str, str]]:
    """Pares `(categoría, instrucción)` a corregir en un bloque recién redactado, antes de escribir el siguiente."""
    issues: list[tuple[str, str]] = []
    spoilers = find_confession_premature_resolution(text, role)
    if spoilers:
        issues.append(
            (
                "confession_premature_resolution",
                "Este bloque adelantó el desenlace: "
                + "; ".join(f"'{_compact_prompt_text(sentence, 120)}'" for _label, sentence in spoilers[:3])
                + ". Quita esas oraciones y termina con el conflicto abierto.",
            )
        )
    contradictions = find_cast_role_contradictions(text, cast_bible)
    if contradictions:
        issues.append(
            (
                "confession_role_contradiction",
                "Respeta el vínculo declarado en CAST_BIBLE: "
                + "; ".join(f"escribiste '{phrase}', pero {name} es '{rol}'" for name, rol, phrase in contradictions[:3])
                + ".",
            )
        )
    employer_texts = [*prior_texts] if role in ("acto_4", "narrator_outro") else [*prior_texts, text]
    collisions = find_client_list_collisions(
        text, employers=find_confession_employers(employer_texts, cast_bible), cast_bible=cast_bible
    )
    if collisions:
        issues.append(
            (
                "confession_entity_collision",
                "Un nombre no puede tener dos roles: "
                + "; ".join(f"{name} es {rol}, pero escribiste '{phrase}'" for name, rol, phrase in collisions[:3])
                + ". Los clientes llevan otros nombres.",
            )
        )
    # Sobre el texto ya corregido sin LLM: no se gasta un reintento en lo que el gate arregla solo.
    context = " ".join([title, *prior_texts])
    issues += [
        (category, f"{message[0].upper()}{message[1:]}")
        for category, message, _samples in find_block_coherence_issues(
            fix_confession_text(text, role=role, cast_bible=cast_bible, context=context),
            role=role,
            cast_bible=cast_bible,
            title=title,
            prior_texts=prior_texts,
        )
    ]
    if role == "acto_4" and find_confession_updates_problem(text) is not None:
        issues.append(
            (
                "confession_missing_updates",
                "Faltan las actualizaciones del Acto 4: después del golpe, agrega un párrafo que empiece con "
                "'Actualización:' y otro que empiece con 'Segunda actualización, tres meses después:'.",
            )
        )
        # Un pedido por vez: junto con el de diálogo, los modelos locales omiten las Actualizaciones.
        return issues
    words = _word_count(text)
    if words < target_words * CONFESSION_BLOCK_MIN_LENGTH_RATIO:
        issues.append(
            (
                "confession_short_block",
                f"El bloque quedó en {words} palabras y necesita cerca de {target_words}: desarrolla cada beat completo.",
            )
        )
    dialogue_target = resolve_confession_scene_dialogue_target(role, min_dialogue_ratio)
    ratio = compute_direct_dialogue_ratio(text)[0]
    if ratio < dialogue_target * CONFESSION_BLOCK_DIALOGUE_RETRY_RATIO:
        issues.append(
            (
                "confession_low_dialogue",
                f"Solo el {ratio * 100:.0f}% de las palabras es diálogo directo y este bloque necesita cerca del "
                f"{dialogue_target * 100:.0f}%. Convierte lo narrado en réplicas entre comillas dobles.",
            )
        )
    return issues


def _render_prompt(prompts_dir: Path, filename: str, **variables: object) -> str:
    lang_val = variables.get("language")
    resolved_filename = filename
    if isinstance(lang_val, str) and "/" not in filename and is_spanish_language(lang_val):
        es_candidate = f"es/{filename}"
        if (prompts_dir / es_candidate).is_file():
            resolved_filename = es_candidate
    path = prompts_dir / resolved_filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt no encontrado: {path}")
    text = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace(f"{{{{{key}}}}}", str(value))
    base_name = Path(resolved_filename).name
    if isinstance(lang_val, str) and base_name in {
        PROMPT_BLOCK_WRITER,
        PROMPT_BLOCK_WRITER_ARCHIVE,
        PROMPT_BLOCK_WRITER_SLEEP,
        PROMPT_BLOCK_WRITER_RELATOS_NOCTURNOS,
        PROMPT_BLOCK_WRITER_CONFESIONES_VENGANZA,
        PROMPT_REGENERATE_SCENE_ARCHIVE,
        PROMPT_REPAIR_SCENE_QA,
        PROMPT_REPAIR_SCENE_QA_SLEEP,
        PROMPT_REPAIR_SCENE_QA_CONFESIONES_VENGANZA,
        PROMPT_REPAIR_SENTENCE_SURGICAL,
        PROMPT_EXPAND_SHORT_SCENE,
        PROMPT_EXPAND_SHORT_SCENE_CONFESIONES_VENGANZA,
        PROMPT_POLISH,
    }:
        es_directive = _build_spanish_oral_style_directive(
            lang_val,
            channel_mode=str(variables.get("channel_mode") or ""),
            base_prompt_name=base_name,
            prompts_dir=prompts_dir,
        )
        if es_directive and "DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL" not in text:
            text = text + es_directive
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


def _try_load_valid_story_bible(story_bible_path: Path) -> StoryBible | None:
    if not story_bible_path.is_file():
        return None
    try:
        return load_json_model(StoryBible, story_bible_path)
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


def _resolve_channel_words_per_second(channel_cfg: ChannelConfig) -> float:
    """Devuelve palabras/segundo efectivas según `script.wpm` del canal o heurística de idioma/voz/modo."""
    if channel_cfg.script.wpm is not None:
        return float(channel_cfg.script.wpm) / 60.0
    return estimate_words_per_second(
        channel_cfg.language,
        tts_speed=channel_cfg.tts.speed,
        channel_mode=channel_cfg.channel_mode,
        voice=channel_cfg.tts.voice,
    )


def trim_text_to_sentence_budget(
    text: str,
    *,
    max_words: int | None = None,
    min_words: int = 8,
) -> str:
    """Recorta `text` únicamente en el último cierre de oración completo (nunca a mitad de frase)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return cleaned

    # 1. Eliminar cualquier fragmento truncado al final del texto
    cleaned = trim_to_last_complete_sentence(cleaned, min_remaining_words=min(min_words, max(1, len(cleaned.split()) // 2)))

    # 2. Extraer oraciones completas con su puntuación de cierre
    sentence_spans = list(re.finditer(r'[.!?…](?:["”’\'\)\»]+)?(?=\s+|$)', cleaned))
    if not sentence_spans:
        # Sin puntuación final: cerrar limpiamente con punto para evitar truncamiento abierto
        return cleaned.rstrip(",;:-—– ") + "."

    last_end = sentence_spans[-1].end()
    if last_end < len(cleaned):
        candidate = cleaned[:last_end].strip()
        if candidate:
            cleaned = candidate

    if max_words is None or len(cleaned.split()) <= max_words:
        return cleaned

    # 3. Ajustar al presupuesto de palabras manteniendo siempre el último cierre de oración completo
    best = ""
    for span in sentence_spans:
        candidate = cleaned[: span.end()].strip()
        word_count = len(candidate.split())
        if word_count <= max_words:
            best = candidate
        else:
            break

    if best and len(best.split()) >= min_words:
        return best

    # Si incluso la primera oración supera max_words, conservar la primera oración completa (nunca cortar a mitad de frase)
    first_sentence = cleaned[: sentence_spans[0].end()].strip()
    return first_sentence or cleaned


def trim_script_to_sentence_boundary(
    script: ScriptDocument,
    *,
    max_total_words: int | None = None,
    max_scenes: int | None = None,
) -> ScriptDocument:
    """Asegura que todas las escenas del guion cierren en oración completa y respeten el presupuesto en `--test-mode`/`--smoke`."""
    scenes = list(script.scenes)
    if max_scenes is not None and max_scenes >= 1 and len(scenes) > max_scenes:
        scenes = scenes[:max_scenes]

    per_scene_budget: int | None = None
    if max_total_words is not None and max_total_words > 0 and scenes:
        total_words = sum(len((sc.narration_text or "").split()) for sc in scenes)
        if total_words > max_total_words:
            per_scene_budget = max(15, round(max_total_words / len(scenes)))

    updated_scenes: list[Scene] = []
    for idx, sc in enumerate(scenes, start=1):
        trimmed_text = trim_text_to_sentence_budget(
            sc.narration_text,
            max_words=per_scene_budget,
            min_words=8,
        )
        updated_scenes.append(
            sc.model_copy(
                update={
                    "scene_id": idx,
                    "narration_text": trimmed_text,
                }
            )
        )

    return script.model_copy(update={"scenes": updated_scenes})


def _compute_original_targets(
    channel_cfg: ChannelConfig,
    test_mode: bool,
    *,
    smoke: bool = False,
    job_run_cfg: JobRunConfig | None = None,
) -> tuple[int, int, int]:
    """Devuelve `(target_words, num_blocks, target_duration_sec)` calibrado por WPM real del idioma/voz."""
    wps = _resolve_channel_words_per_second(channel_cfg)
    if smoke:
        smoke_words = max(45, round(SMOKE_MODE_TARGET_DURATION_SEC * wps))
        return smoke_words, SMOKE_MODE_SCENES, SMOKE_MODE_TARGET_DURATION_SEC
    if test_mode:
        test_words = (
            max(70, round(TEST_MODE_TARGET_DURATION_SEC * wps))
            if is_spanish_language(channel_cfg.language)
            else TEST_MODE_TARGET_WORDS
        )
        return test_words, 1, TEST_MODE_TARGET_DURATION_SEC

    script_cfg = channel_cfg.script
    if job_run_cfg is not None and job_run_cfg.target_words is not None:
        target_words = job_run_cfg.target_words
    elif job_run_cfg is not None and job_run_cfg.target_duration_minutes is not None:
        target_words = max(1, round(job_run_cfg.target_duration_minutes * 60.0 * wps))
    elif script_cfg.target_words is not None:
        target_words = script_cfg.target_words
    elif script_cfg.min_words is not None and script_cfg.max_words is not None:
        target_words = round((script_cfg.min_words + script_cfg.max_words) / 2)
    elif script_cfg.min_words is not None:
        target_words = script_cfg.min_words
    elif script_cfg.max_words is not None:
        target_words = script_cfg.max_words
    elif script_cfg.target_duration_sec is not None:
        target_words = max(1, round(script_cfg.target_duration_sec * wps))
    else:
        target_words = max(channel_cfg.source.min_words, NORMAL_ORIGINAL_MIN_WORDS)

    if job_run_cfg is not None and job_run_cfg.target_duration_minutes is not None:
        target_duration_sec = max(30, round(job_run_cfg.target_duration_minutes * 60.0))
    elif job_run_cfg is not None and job_run_cfg.target_words is not None:
        target_duration_sec = max(60, round(target_words / wps))
    elif script_cfg.target_duration_sec is not None:
        target_duration_sec = script_cfg.target_duration_sec
    else:
        target_duration_sec = max(60, round(target_words / wps))

    is_archive = normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary"
    has_chapter_scene_bounds = (
        (script_cfg.min_scenes is not None and script_cfg.min_scenes <= CHAPTER_LEVEL_MAX_SCENES_CAP)
        or (script_cfg.max_scenes is not None and script_cfg.max_scenes <= CHAPTER_LEVEL_MAX_SCENES_CAP)
    )
    if is_archive:
        ideal_blocks = max(1, round(target_words / ARCHIVE_SCENE_TARGET_WORDS))
        min_compact_blocks = max(1, math.ceil(target_words / ARCHIVE_SCENE_MAX_WORDS))
        low_blocks = script_cfg.min_scenes if script_cfg.min_scenes is not None else 1
        high_cap = (
            max(script_cfg.max_scenes, min_compact_blocks)
            if script_cfg.max_scenes is not None
            else ARCHIVE_MAX_SCENES_CAP
        )
        high_blocks = min(ARCHIVE_MAX_SCENES_CAP, high_cap)
        num_blocks = max(low_blocks, min_compact_blocks, min(high_blocks, ideal_blocks))
        num_blocks = min(ARCHIVE_MAX_SCENES_CAP, num_blocks)
    elif has_chapter_scene_bounds:
        low_blocks = script_cfg.min_scenes if script_cfg.min_scenes is not None else 1
        high_blocks = (
            min(CHAPTER_LEVEL_MAX_SCENES_CAP, script_cfg.max_scenes)
            if script_cfg.max_scenes is not None
            else CHAPTER_LEVEL_MAX_SCENES_CAP
        )
        ideal_blocks = max(1, round(target_words / TARGET_WORDS_PER_CHAPTER))
        num_blocks = max(low_blocks, min(high_blocks, ideal_blocks))
    else:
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


SCRIPT_BLUEPRINT_MIN_MAX_TOKENS = 4096


def _estimate_max_tokens(target_words: int, *, is_json: bool = False, configured: int | None = None) -> int:
    """Calcula un `max_tokens` seguro para evitar truncado mid-sentence según extensión y formato."""
    multiplier = 3.6 if is_json else 2.0
    estimated = max(1400 if is_json else 896, round(target_words * multiplier))
    if configured is not None:
        return max(configured, estimated)
    return estimated


# Piso de salida para una sola escena/bloque en JSON (~533 palabras + campos auxiliares entran con holgura).
SINGLE_SCENE_MIN_MAX_TOKENS = 2000


def _single_scene_max_tokens(target_words: int) -> int:
    """Presupuesto de salida para UNA escena. No usa `llm.max_tokens` como piso: ese valor está dimensionado
    para JSON de múltiples escenas y, pedido acá, solo agranda `num_ctx` sin que el modelo lo use."""
    return max(SINGLE_SCENE_MIN_MAX_TOKENS, _estimate_max_tokens(target_words, is_json=True))


SCENE_REGEN_MAX_PROMPT_CHARS = 11000
# Template + escena completa de `confesiones_venganza` suman 7k–11k chars: con 11000 la compactación recortaba el texto de la
# propia escena a reparar. 20000 chars (~5k tokens) + 2048 de salida siguen entrando en `num_ctx=8192`.
CONFESIONES_SCENE_REGEN_MAX_PROMPT_CHARS = 20000


def _scene_regen_max_tokens(target_words: int) -> int:
    """Presupuesto inicial acotado para `SceneRegenerationOutput` (<= 2048 tokens; 1 sola escena)."""
    estimated = max(768, round(max(40, target_words) * 3.6))
    return min(SCENE_REGEN_INITIAL_MAX_TOKENS, estimated)


def _summarize_adjacent_scene_compact(
    scene: Scene | None,
    *,
    role_label: str,
    max_lines: int = 3,
    max_chars: int = 280,
) -> str:
    """Devuelve un resumen compacto (máx. 2–3 líneas) de la escena `i-1` o `i+1` sin volcar texto crudo."""
    if scene is None:
        return f"(none — {role_label})"
    compressed = compress_previous_scene_summary(
        scene.narration_text,
        chapter_title=scene.chapter_title,
        max_words=18,
    )
    title_part = f" ({scene.chapter_title.strip()})" if scene.chapter_title and scene.chapter_title.strip() else ""
    line = f"Scene {scene.scene_id}{title_part}: {compressed}"
    return _compact_multiline_text(line, max_lines=max_lines, max_chars=max_chars)


def _build_compact_story_bible_for_scene_regen(
    story_bible: StoryBible | None,
    *,
    scene_index: int,
    scene_plan_entry: dict[str, list[str]],
    fact_pack: FactPack | None = None,
    max_chars: int = 1600,
) -> str:
    """Serializa únicamente los hechos/fechas/entidades de la Story Bible asignados a la escena `i`."""
    if story_bible is None:
        return "(no explicit story_bible)"

    current_outline_item = next(
        (item for item in (story_bible.scene_outline or ()) if item.scene_index == scene_index),
        None,
    )
    tw_str = (
        str(getattr(current_outline_item, "time_window", None) or "").strip()
        if current_outline_item is not None
        else ""
    )
    is_open_or_epilogue = bool(getattr(current_outline_item, "is_epilogue", False)) or bool(
        getattr(current_outline_item, "open_end", False)
    )
    tw_era = infer_default_era(tw_str, story_bible.canonical_timeframe)
    tw_bounds = parse_time_window(tw_str, default_era=tw_era) if tw_str else None

    def _fits_window(text_val: str) -> bool:
        if tw_bounds is None or is_open_or_epilogue:
            return True
        yrs = parse_year_mentions(text_val, default_era=tw_era, exclude_contextual_mentions=True)
        if not yrs:
            return True
        return all(tw_bounds[0] <= y <= tw_bounds[1] for y in yrs)

    assigned_years = [
        y for y in list(scene_plan_entry.get("assigned_years", ())) if _fits_window(str(y))
    ][:5]
    if not assigned_years and tw_str:
        assigned_years = [tw_str]

    assigned_entities = list(scene_plan_entry.get("assigned_entities", ()))[:10]
    if not assigned_entities:
        assigned_entities = [story_bible.canonical_subject, *story_bible.canonical_entities[:8]]

    assigned_facts = [
        _compact_prompt_text(f, 160)
        for f in list(scene_plan_entry.get("assigned_facts", ()))
        if str(f).strip() and _fits_window(str(f))
    ][:6]
    if not assigned_facts and current_outline_item is not None:
        for cand in (
            *(getattr(current_outline_item, "events_covered", ()) or ()),
            getattr(current_outline_item, "primary_milestone", None),
            getattr(current_outline_item, "narrative_focus", None),
        ):
            if cand and str(cand).strip() and _fits_window(str(cand)):
                assigned_facts.append(_compact_prompt_text(str(cand), 160))
        assigned_facts = list(dict.fromkeys(assigned_facts))[:6]

    assigned_years_signed = {y for lbl in assigned_years for y in extract_signed_years(lbl)}
    scoped_timeline: list[dict[str, str]] = []
    if assigned_years_signed:
        for entry in story_bible.verified_timeline:
            blob = f"{entry.date} {entry.event}"
            if (set(extract_signed_years(blob)) & assigned_years_signed) and _fits_window(blob):
                scoped_timeline.append(
                    {"date": entry.date, "event": _compact_prompt_text(entry.event, 110)}
                )
            if len(scoped_timeline) >= 4:
                break

    scoped_quotes: list[str] = []
    if fact_pack is not None and fact_pack.verified_quotes:
        scene_blob = " ".join((*assigned_facts, *assigned_entities)).casefold()
        for q in fact_pack.verified_quotes:
            if not _fits_window(q):
                continue
            q_tokens = [
                t for t in _WORD_TOKEN_RE.findall(q.lower()) if len(t) >= 4 and t not in _DEDUP_STOPWORDS
            ]
            if any(tok in scene_blob for tok in q_tokens[:6]):
                scoped_quotes.append(_compact_prompt_text(q, 120))
            if len(scoped_quotes) >= 2:
                break

    do_not_cover = [
        _compact_prompt_text(str(x), 95)
        for x in (getattr(current_outline_item, "do_not_cover_yet", ()) or ())
        if str(x).strip()
    ][:4]

    payload: dict[str, Any] = {
        "canonical_subject": _compact_prompt_text(story_bible.canonical_subject, 100),
        "canonical_location": _compact_prompt_text(story_bible.canonical_location, 100),
        "scene_index": scene_index,
        "scene_title": _compact_prompt_text(
            getattr(current_outline_item, "scene_title", "") or f"Scene {scene_index}", 80
        ),
        "time_window": tw_str or (", ".join(assigned_years) if assigned_years else story_bible.canonical_timeframe),
        "assigned_years": assigned_years,
        "assigned_entities": assigned_entities,
        "assigned_facts": assigned_facts,
    }
    if scoped_timeline:
        payload["timeline"] = scoped_timeline
    if do_not_cover:
        payload["do_not_cover_yet"] = do_not_cover
    if scoped_quotes:
        payload["verified_quotes"] = scoped_quotes

    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) <= max_chars:
        return serialized
    payload.pop("verified_quotes", None)
    payload["assigned_facts"] = [f[:110] for f in assigned_facts[:4]]
    payload["assigned_entities"] = assigned_entities[:6]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return serialized[:max_chars]


def _dedupe_last_attempt_errors(
    reasons: Sequence[str],
    corrections: Sequence[str],
    *,
    max_items: int = 10,
    max_chars: int = 1600,
) -> str:
    """Consolida únicamente los errores del último intento fallido sin duplicados ni historial previo."""
    priority_corrections = [c for c in corrections if "CRITICAL" in str(c or "").upper()]
    other_corrections = [c for c in corrections if "CRITICAL" not in str(c or "").upper()]
    merged: list[str] = []
    seen: set[str] = set()
    for raw in (*priority_corrections, *reasons, *other_corrections):
        cleaned = " ".join(str(raw or "").split()).strip()
        if not cleaned:
            continue
        key = cleaned.lstrip("- ").casefold()
        if key in seen:
            continue
        seen.add(key)
        if len(cleaned) > 340:
            cleaned = cleaned[:339].rstrip() + "…"
        merged.append(cleaned if cleaned.startswith("-") else f"- {cleaned}")
        if len(merged) >= max_items:
            break
    body = _compact_multiline_text("\n".join(merged), max_lines=max_items, max_chars=max_chars)
    return f"CORRECTION_REQUIRED (FIX EVERY ITEM BELOW):\n{body}"


def _compact_scene_regen_prompt_pair(
    system_prompt: str,
    user_prompt: str,
    *,
    max_total_chars: int = SCENE_REGEN_MAX_PROMPT_CHARS,
) -> tuple[str, str]:
    """Garantiza que el prompt combinado de `SceneRegenerationOutput` quede estrictamente bajo `max_total_chars` (< 12k chars con JSON_SCHEMA)."""
    sys_clean = system_prompt.strip()
    usr_clean = user_prompt.strip()
    if len(sys_clean) + len(usr_clean) <= max_total_chars:
        return sys_clean, usr_clean
    if len(usr_clean) > 600:
        usr_clean = usr_clean[:599].rstrip() + "…"
    sys_budget = max(1000, max_total_chars - len(usr_clean))
    if len(sys_clean) > sys_budget:
        head_budget = int(sys_budget * 0.65)
        tail_budget = max(200, sys_budget - head_budget - 40)
        sys_clean = (
            sys_clean[:head_budget].rstrip()
            + "\n...[context compacted]...\n"
            + sys_clean[-tail_budget:].lstrip()
        )
    return sys_clean, usr_clean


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


def build_already_covered_beats(
    previous_blocks: Sequence[GeneratedBlockRecord],
    plan_blocks: Sequence[BlueprintBlock],
) -> str:
    """Lista explícita de beats y años ya cubiertos en escenas anteriores para evitar repetición/re-introducción."""
    if not previous_blocks:
        return "(none yet — this is the first scene)"
    plan_by_index = {plan.block_index: plan for plan in plan_blocks}
    lines: list[str] = []
    for rec in previous_blocks:
        plan = plan_by_index.get(rec.block_index)
        beats = [b.strip() for b in (plan.beats if plan is not None else []) if b.strip()]
        years = sorted(set(re.findall(r"\b(?:1[0-9]{3}|20[0-2][0-9])\b", rec.narration_text)))
        year_tag = f" [years: {', '.join(years)}]" if years else ""
        beats_str = "; ".join(beats) if beats else rec.title
        lines.append(f"- Scene {rec.block_index} ({rec.title}){year_tag}: {beats_str}")
    return "\n".join(lines)


def build_covered_facts_memory(
    previous_blocks: Sequence[GeneratedBlockRecord],
    plan_blocks: Sequence[BlueprintBlock],
) -> str:
    """Construye la lista explícita `covered_facts` de hechos, fechas, ubicaciones y citas ya cubiertos."""
    if not previous_blocks:
        return "(ninguno todavía — este es el primer bloque)"

    plan_by_index = {plan.block_index: plan for plan in plan_blocks}
    items: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        cleaned = " ".join(entry.split()).strip()
        key = _normalize_sentence(cleaned)
        if cleaned and key and key not in seen:
            seen.add(key)
            items.append(cleaned)

    for rec in previous_blocks:
        plan = plan_by_index.get(rec.block_index)
        if plan is not None:
            for fact in plan.exclusive_facts:
                _add(f"[Bloque {rec.block_index}] {fact}")
            for beat in plan.beats:
                _add(f"[Bloque {rec.block_index}] {beat}")
        for fact in rec.new_facts_or_names_introduced:
            _add(f"[Bloque {rec.block_index}] {fact}")
        for date_match in _DATE_MENTION_RE.finditer(rec.narration_text):
            _add(f"[Fecha ya mencionada en bloque {rec.block_index}] {date_match.group(0)}")
        for quote_match in _DIRECT_QUOTE_RE.finditer(rec.narration_text):
            quote_text = " ".join(quote_match.group(1).split()).strip()
            if len(_WORD_TOKEN_RE.findall(quote_text)) >= 3:
                _add(f'[Cita ya usada en bloque {rec.block_index}] "{quote_text}"')

    if not items:
        return "(ninguno registrado todavía)"
    return "\n".join(f"- {item}" for item in items[-40:])


def build_used_imagery_memory(previous_blocks: Sequence[GeneratedBlockRecord]) -> str:
    """Construye la lista explícita `used_imagery` de objetos, escenas y descripciones sensoriales ya usadas."""
    if not previous_blocks:
        return "(ninguna todavía — este es el primer bloque)"

    items: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        cleaned = " ".join(entry.split()).strip()
        key = _normalize_sentence(cleaned)
        if cleaned and key and key not in seen:
            seen.add(key)
            items.append(cleaned)

    for rec in previous_blocks:
        for img in rec.used_imagery:
            _add(f"[Bloque {rec.block_index}] {img}")
        if rec.updated_active_props_and_setting.strip():
            _add(f"[Escenario bloque {rec.block_index}] {rec.updated_active_props_and_setting.strip()}")
        for obj_phrase in extract_concrete_object_phrases(rec.narration_text):
            _add(f"[Objeto ya descrito en bloque {rec.block_index}] {obj_phrase}")

    if not items:
        return "(ninguna registrada todavía)"
    return "\n".join(f"- {item}" for item in items[-35:])


def build_used_sensory_motifs_memory(
    previous_blocks: Sequence[GeneratedBlockRecord],
    prev_world_state: SleepWorldState | None = None,
    *,
    recent_window: int = 3,
) -> str:
    """Construye la lista de exclusión temporal `used_sensory_motifs` desde escenas recientes."""
    items: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        cleaned = " ".join(entry.split()).strip()
        key = cleaned.lower()
        if cleaned and key and key not in seen:
            seen.add(key)
            items.append(cleaned)

    if previous_blocks:
        # Priorizar frases/motivos de la escena inmediatamente anterior (N) para evitar repetición en N+1
        for avoid_phrase in extract_consecutive_scene_avoid_phrases(
            previous_blocks[-1].narration_text,
            max_phrases=6,
        ):
            _add(avoid_phrase)

    if prev_world_state is not None:
        for motif in prev_world_state.used_sensory_motifs:
            _add(motif)

    for rec in reversed(previous_blocks[-recent_window:]):
        if rec.world_state is not None:
            for motif in rec.world_state.used_sensory_motifs:
                _add(motif)
        for motif in extract_sleep_sensory_motifs(rec.narration_text):
            _add(motif)
        for img in rec.used_imagery:
            if len(img.strip()) >= 5:
                _add(img)

    if not items:
        return "(ninguno registrado todavía — este es el primer bloque)"
    return "\n".join(f"- {item}" for item in items[-30:])


def _format_signed_year(year: int) -> str:
    return f"{abs(year)} BC" if year < 0 else str(year)


def _provider_supports_kwarg(provider: LLMProvider, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(provider.generate)
    except (TypeError, ValueError):
        return False
    if kwarg_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _with_task_type(provider: LLMProvider, task_type: str, operation: str | None = None) -> dict[str, Any]:
    """Devuelve `task_type` y `operation` (etiqueta para logs, ej. `generate_scene_5`) si el proveedor los soporta."""
    kwargs: dict[str, Any] = {}
    if _provider_supports_kwarg(provider, "task_type"):
        kwargs["task_type"] = task_type
    if operation is not None and _provider_supports_kwarg(provider, "operation"):
        kwargs["operation"] = operation
    return kwargs


def collect_allowed_years(
    story_bible: StoryBible | None = None,
    fact_pack: FactPack | None = None,
    fact_sheet: FactSheet | None = None,
    historical_card: HistoricalCard | None = None,
) -> list[str]:
    """Devuelve lista ordenada cronológicamente de todos los años válidos (BC y AD) de `story_bible` y `fact_pack`."""
    signed_years: set[int] = set()

    def _absorb(text: str | None) -> None:
        if text:
            signed_years.update(extract_signed_years(text))

    if story_bible is not None:
        _absorb(story_bible.canonical_timeframe)
        for entry in story_bible.verified_timeline:
            _absorb(entry.date)
            _absorb(entry.event)
        for item in story_bible.scene_outline:
            _absorb(item.primary_milestone_date)
            _absorb(item.primary_milestone)

    if fact_pack is not None:
        _absorb(fact_pack.verified_summary)
        for entry in fact_pack.verified_timeline:
            _absorb(entry.date)
            _absorb(entry.event)
        for fact in fact_pack.key_facts:
            _absorb(fact)

    if fact_sheet is not None:
        _absorb(fact_sheet.real_year)
        for entry in fact_sheet.verified_timeline:
            _absorb(entry.date)
            _absorb(entry.event)
        for entry in fact_sheet.key_dates:
            _absorb(entry.date)
            _absorb(entry.event)
        for fact in fact_sheet.confirmed_facts:
            _absorb(fact)

    if historical_card is not None:
        _absorb(historical_card.real_year)
        _absorb(historical_card.exact_period)
        for entry in historical_card.verified_timeline:
            _absorb(entry.date)
            _absorb(entry.event)
        for entry in historical_card.key_dates:
            _absorb(entry.date)
            _absorb(entry.event)

    return [_format_signed_year(y) for y in sorted(signed_years)]


_MODERN_TITLE_CUE_RE = re.compile(
    r"\b(?:imaging|tomography|ct\s+scan|x-?ray|radiography|3d\s+model|digital|modern\s+(?:scan|research|advances)|"
    r"future\s+research|laser|computer\s+model)\b",
    re.IGNORECASE,
)
_ESSAY_GENERIC_TITLE_RE = re.compile(
    r"(?:^\s*(?:conclusion|introduction|overview|summary)\b|"
    r"\b(?:modern\s+research|interdisciplinary\s+approaches|scientific\s+implications|"
    r"legacy\s+and\s+future|archaeological\s+context|historical\s+background|enduring\s+mystery)\b)",
    re.IGNORECASE,
)
_TITLE_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
        "about", "after", "before", "during", "while", "where", "when", "which", "their",
        "there", "these", "those", "were", "have", "been", "being", "also", "more", "most",
        "such", "only", "both", "than", "then", "very", "much", "many", "some", "other",
        "first", "second", "third", "known", "later", "early", "summer", "winter", "spring",
        "autumn", "fall", "century", "years", "year", "made", "used", "found", "part",
    }
)


def _resolve_opening_variety_instruction(prompts_root: Path, prev_scene_text: str | None) -> str:
    """Si la escena anterior arrancó con `In <año/fecha>`, carga la instrucción anti-monotonía desde `prompts/`."""
    if prev_scene_text and scene_starts_with_in_period(prev_scene_text) is not None:
        return _render_prompt(prompts_root, PROMPT_NO_IN_YEAR_OPENING_HINT).strip()
    return "(no additional date-opening restriction for this scene)"


def _extract_primary_year_label(text: str) -> str:
    """Extrae el año o siglo principal más temprano mencionado en un fragmento de narración."""
    if not text:
        return ""
    m_year = re.search(r"\b(1\d{3}|20\d{2})\b", text)
    if m_year:
        return m_year.group(1)
    m_bc = re.search(r"\b(\d{1,4}\s*(?:BC|BCE))\b", text, re.IGNORECASE)
    if m_bc:
        return m_bc.group(1).upper()
    m_cent = re.search(r"\b(\d{1,2}(?:st|nd|rd|th)\s+century(?:\s+(?:BC|BCE))?)\b", text, re.IGNORECASE)
    if m_cent:
        return m_cent.group(1)
    return ""


def _cap_title_words(title: str, max_words: int = 5, max_chars: int = 45) -> str:
    from src.visual_scenes import _DANGLING_END_WORDS

    cleaned = re.sub(r"\s+", " ", (title or "").strip()).strip(" -–—:;,.")
    words = cleaned.split()
    if len(words) > max_words:
        words = words[:max_words]
    while len(words) > 1 and len(" ".join(words)) > max_chars:
        words.pop()
    while len(words) > 1:
        tail = re.sub(r"[^A-Za-zÀ-ÿ0-9]+$", "", words[-1]).casefold()
        if not tail or tail in _DANGLING_END_WORDS:
            words.pop()
        else:
            break
    result = " ".join(words)
    return result.rstrip(" -–—:;,.")


def derive_chapter_title_from_narration(
    narration_text: str,
    *,
    scene_id: int,
    total_scenes: int,
    existing_title: str | None = None,
    used_titles: set[str] | None = None,
) -> str:
    """Deriva o valida un `chapter_title` descriptivo (máx. 5 palabras) alineado al `narration_text` real."""
    used_cf = {t.casefold() for t in (used_titles or set())}
    sentences = _split_sentences(narration_text)
    opening_zone = " ".join(sentences[:2]) if sentences else narration_text
    opening_cf = opening_zone.casefold()
    full_cf = narration_text.casefold()

    opening_year = _extract_primary_year_label(opening_zone)
    primary_year = opening_year or _extract_primary_year_label(narration_text)
    opening_signed = extract_signed_years(opening_year) if opening_year else []

    from src.visual_scenes import _DANGLING_END_WORDS, is_truncated_or_broken_title

    if existing_title and existing_title.strip():
        cand = existing_title.strip()
        cand_words = cand.split()
        cand_years = re.findall(r"\b(1\d{3}|20\d{2})\b", cand)
        has_wrong_year = any(y not in narration_text for y in cand_years)
        is_modern_mismatch = bool(
            _MODERN_TITLE_CUE_RE.search(cand)
            and opening_signed
            and max(opening_signed) < 1950
        )
        cand_content = [
            w.lower()
            for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", cand)
            if w.lower() not in _TITLE_STOPWORDS
        ]
        has_text_overlap = bool(cand_content) and any(
            re.search(rf"(?<!\w){re.escape(w)}(?!\w)", full_cf) for w in cand_content
        )
        if (
            1 <= len(cand_words) <= 5
            and len(cand) <= 45
            and is_truncated_or_broken_title(cand, max_words=5) is None
            and is_unnatural_or_ungrammatical_chapter_title(cand) is None
            and not _ESSAY_GENERIC_TITLE_RE.search(cand)
            and not is_modern_mismatch
            and not has_wrong_year
            and has_text_overlap
            and cand.casefold() not in used_cf
        ):
            return cand

    # Reglas temáticas guiadas primero por las 2 primeras oraciones (foco real de la escena) y luego por el texto completo
    def _pick_base(zone_cf: str, yr: str) -> str | None:
        if any(k in zone_cf for k in ("digital reconstruction", "3d model", "comprehensive model")):
            return f"{yr} Digital Reconstruction" if yr else "Digital Reconstruction Model"
        if any(k in zone_cf for k in ("x-ray", "tomography", "fluorescence", "radiography", "imaging techniques", "advanced imaging")):
            return f"{yr} Advanced Imaging Analysis" if yr else "Advanced Imaging Analysis"
        if any(k in zone_cf for k in ("dna", "genealog", "genetic", "hair samples", "familial dna")):
            return f"{yr} DNA Genealogy Analysis" if yr else "DNA Genealogy Analysis"
        if any(k in zone_cf for k in ("cryptograph", "cipher", "coded message", "handwritten text", "decryption")):
            return f"{yr} Cryptographic Analysis" if yr else "Cryptographic Analysis"
        if any(k in zone_cf for k in ("inscription", "deciphering", "synodic cycle", "greek letters", "manuscript")):
            return f"{yr} Deciphering the Inscriptions" if yr else "Deciphering the Inscriptions"
        if any(k in zone_cf for k in ("inquest", "coroner")):
            return f"{yr} Coroner Inquest" if yr else "The Coroner Inquest"
        if any(k in zone_cf for k in ("suitcase", "cloakroom", "railway station")):
            return f"{yr} Railway Station Suitcase" if yr else "The Unclaimed Suitcase"
        if any(k in zone_cf for k in ("shipwreck", "sponge divers", "sunken ship", "salvage operation", "wreck site")):
            return f"{yr} Shipwreck Discovery" if yr else "The Shipwreck Discovery"
        if any(k in zone_cf for k in ("museum", "first formal study", "first systematic study", "noticed a gear", "noticed the gear")):
            return f"{yr} Athens Museum Study" if (yr and "athens" in zone_cf) else (f"{yr} Museum Examination" if yr else "Initial Museum Examination")
        if any(k in zone_cf for k in ("published a detailed paper", "detailed paper", "epicyclic gear", "detailed analysis")):
            return f"{yr} Epicyclic Gear Study" if (yr and "epicyclic" in full_cf) else (f"{yr} Detailed Mechanism Study" if yr else "Detailed Mechanism Study")
        if any(k in zone_cf for k in ("fascinated", "conservation efforts", "wooden case", "separate pieces", "fragments")):
            return f"{yr} Fragment Analysis Begins" if yr else "Fragment Analysis Begins"
        if any(k in zone_cf for k in ("orrery", "largest gear", "223 teeth", "222 teeth", "bronze gear", "gear wheels")):
            return f"{yr} Bronze Gear Mechanics" if yr else "Bronze Gear Mechanics"
        if any(k in zone_cf for k in ("autopsy", "forensic", "police", "detective")):
            return f"{yr} Forensic Inquiry" if yr else "The Forensic Inquiry"
        if any(k in zone_cf for k in ("witness", "sighting", "eyewitness")):
            return f"{yr} Witness Accounts" if yr else "Witness Accounts"
        if any(k in zone_cf for k in ("rescue", "search party", "survivors")):
            return f"{yr} Rescue Mission" if yr else "The Rescue Mission"
        if any(k in zone_cf for k in ("vanished", "disappearance")) and not any(
            p in full_cf for p in ("expedition", "voyage", "rescue", "antarctic", "polar", "endurance", "lifeboat")
        ):
            return f"{yr} Missing Persons Case" if yr else "The Missing Persons Case"
        if any(k in zone_cf for k in ("expedition", "voyage")):
            if any(p in full_cf for p in ("antarctic", "polar", "weddell", "pack ice", "south pole")):
                return f"{yr} Antarctic Expedition" if yr else "The Antarctic Expedition"
            return f"{yr} Expedition Voyage" if yr else "The Expedition Voyage"
        if any(k in zone_cf for k in ("distress", "morse", "sos", "radio signal", "transmission")):
            return f"{yr} Distress Signal" if yr else "The Distress Signal"
        if any(k in zone_cf for k in ("newspaper", "press", "published", "article", "initial reports", "early reports")):
            return f"{yr} Press Reports" if yr else "Early Press Reports"
        if any(k in zone_cf for k in ("coast guard", "proceedings", "maritime", "merchant marine", "registry", "lloyd")):
            return f"{yr} Maritime Records" if yr else "Official Maritime Records"
        if any(k in zone_cf for k in ("cargo", "sulfuric", "cyanide", "explosion", "fire", "boiler", "fumes")):
            return f"{yr} Cargo Hypothesis" if yr else "The Cargo Hypothesis"
        if any(k in zone_cf for k in ("theory", "theories", "hoax", "legend", "folklore", "unexplained", "mystery")):
            return f"{yr} Competing Theories" if yr else "Competing Theories"
        return None

    base = _pick_base(opening_cf, primary_year) or _pick_base(full_cf, primary_year)
    if not base:
        # Prohibido cortar las primeras N palabras crudas de la oración o emitir genéricos vacíos ("Events of YYYY").
        fallback_nouns = [
            tok.capitalize() if tok.islower() else tok
            for tok in re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'-]{4,}", opening_zone)
            if tok.casefold() not in _TITLE_STOPWORDS
            and tok.casefold() not in _DANGLING_END_WORDS
            and not tok.casefold().endswith(("ed", "ly", "ing"))
        ]
        anchor = fallback_nouns[0] if fallback_nouns else "Archival"
        if primary_year:
            base = f"{primary_year} {anchor} Chronicle"
        else:
            base = f"{anchor} Record {scene_id}"

    candidate = _cap_title_words(base, max_words=5)
    if (
        is_truncated_or_broken_title(candidate, max_words=5) is not None
        or is_unnatural_or_ungrammatical_chapter_title(candidate) is not None
    ):
        candidate = f"{primary_year} Archival Chronicle" if primary_year else f"Archival Record {scene_id}"
    if candidate.casefold() not in used_cf:
        return candidate

    # Desambiguación determinista manteniendo <= 5 palabras completas y gramaticales si otra escena ya usó el mismo título
    _non_noun_title_words = {
        "passed", "remained", "added", "became", "continued", "followed", "yielded",
        "revealed", "claimed", "reported", "suggested", "believed", "seemed", "appeared",
        "triggered", "prompted", "highlighted", "indicated", "confirmed", "failed",
        "emerged", "resurfaced", "began", "started", "ended", "occurred", "happened",
        "pointed", "sparked", "noted", "stated", "showed", "proved", "later", "earlier",
        "simultaneously", "meanwhile", "however", "although", "despite", "following",
        "during", "around", "within", "without", "beneath", "across", "through",
        "years", "months", "days", "decades", "further", "another", "several", "initial",
    }
    extra_tokens = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'-]{4,}", opening_zone)
    cand_cf = candidate.casefold()
    for tok in extra_tokens:
        low = tok.casefold()
        if (
            low in _TITLE_STOPWORDS
            or low in _DANGLING_END_WORDS
            or low in _non_noun_title_words
            or low in cand_cf
            or low.endswith(("ed", "ly", "ing"))
        ):
            continue
        label = tok.capitalize() if tok.islower() else tok
        alt_base = f"{primary_year} {label} Record" if primary_year else f"{label} Findings"
        alt = _cap_title_words(alt_base, max_words=5)
        if (
            alt.casefold() not in used_cf
            and is_truncated_or_broken_title(alt, max_words=5) is None
            and is_unnatural_or_ungrammatical_chapter_title(alt) is None
        ):
            return alt

    return _cap_title_words(f"{primary_year} Archival Record {scene_id}" if primary_year else f"Archival Record {scene_id}", max_words=5)


def align_scene_chapter_titles_to_narration(script: ScriptDocument) -> ScriptDocument:
    """Alinea cada `chapter_title` al `narration_text` ya escrito (máx. 5 palabras descriptivas)."""
    if not script.scenes:
        return script
    total_scenes = len(script.scenes)
    used_titles: set[str] = set()
    updated_scenes: list[Scene] = []
    changed = False

    for sc in script.scenes:
        aligned = derive_chapter_title_from_narration(
            sc.narration_text,
            scene_id=sc.scene_id,
            total_scenes=total_scenes,
            existing_title=sc.chapter_title,
            used_titles=used_titles,
        )
        used_titles.add(aligned)
        if aligned != sc.chapter_title:
            changed = True
            updated_scenes.append(sc.model_copy(update={"chapter_title": aligned}))
        else:
            updated_scenes.append(sc)

    if not changed:
        return script
    return script.model_copy(update={"scenes": updated_scenes})


def _derive_chapter_title_from_block_facts(
    facts: Sequence[str],
    years: Sequence[str],
    *,
    block_index: int,
    total_blocks: int,
    fallback_title: str = "",
) -> str:
    """Deriva un `chapter_title` breve (<= 45 chars) directamente a partir de los hechos y años del bloque."""
    year_span = ""
    if years:
        year_span = years[0] if len(years) == 1 else f"{years[0]}–{years[-1]}"

    combined = " ".join(facts).casefold()
    if any(k in combined for k in ("shipwreck", "sponge diver", "divers", "wreck", "seabed", "recovered")):
        base = f"The {year_span} Shipwreck Discovery" if year_span else "The Shipwreck Discovery"
    elif any(k in combined for k in ("stais", "museum", "first noticed", "initial inspection", "corroded lump")):
        base = f"Initial Museum Study ({year_span})" if year_span else "Initial Museum Study"
    elif any(k in combined for k in ("tomography", "x-ray", "radiography", "ct scan", "imaging", "ppi", "dome")):
        base = f"Modern Imaging ({year_span})" if year_span else "Modern Imaging Scans"
    elif any(k in combined for k in ("eclipse", "saros", "metonic", "calendar", "olympic", "lunar", "planetary")):
        base = "Tracking Eclipses and Cycles"
    elif any(k in combined for k in ("gear", "tooth", "teeth", "pin-and-slot", "epicyclic", "bronze wheel")):
        base = "Inside the Bronze Gear Train"
    elif any(k in combined for k in ("inscription", "text", "greek letters", "front dial", "back dial")):
        base = "Decoding the Hidden Inscriptions"
    elif any(k in combined for k in ("origin", "rhodes", "syracuse", "archimedes", "hipparchus", "workshop")):
        base = "Origins of the Ancient Workshop"
    elif block_index == 1:
        base = f"The {year_span} Anomaly" if year_span else "An Unexplained Artifact"
    elif block_index == total_blocks:
        base = f"Modern Legacy ({year_span})" if year_span else "The Enduring Legacy"
    elif fallback_title.strip():
        base = fallback_title.strip()
    else:
        base = f"Chronicle ({year_span})" if year_span else f"Investigation Part {block_index}"

    return base[:45].rstrip(" -–—:;,")


def partition_fact_pack_into_chronological_blocks(
    fact_pack: FactPack | None,
    fact_sheet: FactSheet | None,
    num_blocks: int,
    *,
    historical_card: HistoricalCard | None = None,
) -> list[dict[str, Any]]:
    """Particiona el `fact_pack` en `num_blocks` bloques cronológicos/temáticos ordenados ANTES del outline.

    Devuelve una lista ordenada `[1..num_blocks]` donde cada bloque contiene:
    `block_index`, `assigned_years`, `assigned_facts`, `assigned_entities` y `suggested_title`.
    """
    n = max(1, int(num_blocks))
    partitions: list[dict[str, Any]] = [
        {
            "block_index": idx,
            "assigned_years": [],
            "assigned_facts": [],
            "assigned_entities": [],
            "suggested_title": "",
        }
        for idx in range(1, n + 1)
    ]

    claimed_fact_norms: set[str] = set()
    claimed_primary_years: dict[int, int] = {}  # signed_year -> block_index (1-based)

    def _is_claimed(text: str) -> bool:
        norm = _normalize_sentence(text)
        if not norm or norm in claimed_fact_norms:
            return True
        return any(
            difflib.SequenceMatcher(None, norm, existing).ratio() >= 0.72
            for existing in claimed_fact_norms
        )

    def _assign_to(block_idx: int, text: str, *, claim_years: bool = True) -> bool:
        cleaned = " ".join(text.split()).strip()
        if not cleaned or _is_claimed(cleaned):
            return False
        fact_years = extract_signed_years(cleaned)
        if any(y in claimed_primary_years and claimed_primary_years[y] != block_idx for y in fact_years):
            return False
        claimed_fact_norms.add(_normalize_sentence(cleaned))
        entry = partitions[block_idx - 1]
        entry["assigned_facts"].append(cleaned)
        for y in fact_years:
            y_label = _format_signed_year(y)
            if y not in claimed_primary_years or claimed_primary_years[y] == block_idx:
                if y_label not in entry["assigned_years"]:
                    entry["assigned_years"].append(y_label)
                if claim_years:
                    claimed_primary_years[y] = block_idx
        return True

    raw_timeline: list[FactSheetDate] = []
    if fact_pack is not None and fact_pack.verified_timeline:
        raw_timeline.extend(fact_pack.verified_timeline)
    if fact_sheet is not None:
        raw_timeline.extend(fact_sheet.verified_timeline or fact_sheet.key_dates)
    elif historical_card is not None:
        raw_timeline.extend(historical_card.verified_timeline or historical_card.key_dates)

    unique_timeline: list[tuple[int, str, str]] = []
    seen_tl_events: set[str] = set()
    seen_tl_years: set[int] = set()
    for entry in raw_timeline:
        date_str = entry.date.strip()
        event_str = entry.event.strip()
        if not date_str or not event_str:
            continue
        ev_norm = _normalize_sentence(event_str)
        if ev_norm in seen_tl_events:
            continue
        years_in_entry = extract_signed_years(date_str) or extract_signed_years(event_str)
        sort_year = years_in_entry[0] if years_in_entry else 99999
        if sort_year != 99999 and sort_year in seen_tl_years and any(
            difflib.SequenceMatcher(None, ev_norm, prev).ratio() >= 0.55 for prev in seen_tl_events
        ):
            continue
        seen_tl_events.add(ev_norm)
        if sort_year != 99999:
            seen_tl_years.add(sort_year)
        unique_timeline.append((sort_year, date_str, event_str))

    unique_timeline.sort(key=lambda item: item[0])

    has_ancient_years = any(item[0] < 0 for item in unique_timeline if item[0] != 99999)
    raw_facts: list[str] = []
    if fact_pack is not None and fact_pack.key_facts:
        raw_facts.extend(fact_pack.key_facts)
    if fact_sheet is not None:
        raw_facts.extend(fact_sheet.confirmed_facts)
    elif historical_card is not None:
        raw_facts.extend(historical_card.verifiable_facts)

    if not has_ancient_years:
        has_ancient_years = any(y < 0 for f in raw_facts for y in extract_signed_years(f))

    has_modern_in_ancient = has_ancient_years and n >= 2 and (
        any(1700 <= item[0] < 99999 for item in unique_timeline)
        or any(y >= 1700 for f in raw_facts for y in extract_signed_years(f))
    )

    if unique_timeline:
        ancient_tl = [item for item in unique_timeline if not (has_modern_in_ancient and 1700 <= item[0] < 99999)]
        modern_tl = [item for item in unique_timeline if has_modern_in_ancient and 1700 <= item[0] < 99999]
        ancient_slots = max(1, n - 1) if (has_modern_in_ancient and n >= 2) else n
        for idx, (_, date_str, event_str) in enumerate(ancient_tl):
            block_idx = min(ancient_slots, (idx * ancient_slots) // max(1, len(ancient_tl)) + 1)
            label = f"{date_str}: {event_str}" if date_str.casefold() not in event_str.casefold() else event_str
            _assign_to(block_idx, label, claim_years=True)
        for _, date_str, event_str in modern_tl:
            label = f"{date_str}: {event_str}" if date_str.casefold() not in event_str.casefold() else event_str
            _assign_to(n, label, claim_years=True)

    for fact in raw_facts:
        cleaned = " ".join(fact.split()).strip()
        if not cleaned or _is_claimed(cleaned):
            continue
        fact_years = extract_signed_years(cleaned)
        # En episodios antiguos (BC), enrutar todo dato de excavación/historiografía moderna (>= 1700)
        # EXCLUSIVAMENTE al bloque final de legado/arqueología.
        if has_ancient_years and n >= 2 and any(y >= 1700 for y in fact_years):
            _assign_to(n, cleaned, claim_years=True)
            continue
        matched_blk_idx: int | None = None
        for y in fact_years:
            if y in claimed_primary_years:
                matched_blk_idx = claimed_primary_years[y]
                break
        if matched_blk_idx is None:
            candidate_range = range(1, n) if (has_modern_in_ancient and n >= 2) else range(1, n + 1)
            matched_blk_idx = min(
                candidate_range,
                key=lambda b_idx: len(partitions[b_idx - 1]["assigned_facts"]),
            )
        _assign_to(matched_blk_idx, cleaned, claim_years=True)

    # Entidades acotadas por bloque + título sugerido derivado de los hechos propios del bloque
    candidate_entities: list[str] = []
    seen_ent: set[str] = set()

    def _collect_ent(name: str | None) -> None:
        if not name or not isinstance(name, str):
            return
        c = " ".join(name.split()).strip()
        if c and c.casefold() not in seen_ent:
            seen_ent.add(c.casefold())
            candidate_entities.append(c)

    if fact_sheet is not None:
        _collect_ent(fact_sheet.canonical_subject)
        for ent_obj in fact_sheet.entities:
            _collect_ent(ent_obj.name)
        for person in fact_sheet.key_people:
            _collect_ent(person)
    if historical_card is not None:
        _collect_ent(historical_card.canonical_subject)
        for ent_obj in historical_card.real_entities:
            _collect_ent(ent_obj.name)
        for person in historical_card.key_people:
            _collect_ent(person)
    if fact_pack is not None:
        _collect_ent(fact_pack.source_title)
        _collect_ent(fact_pack.topic)
        for ent in fact_pack.verified_entities:
            _collect_ent(ent)

    subject_anchor = (
        (fact_sheet.canonical_subject if fact_sheet is not None else None)
        or (historical_card.canonical_subject if historical_card is not None else None)
        or (fact_pack.source_title if fact_pack is not None else None)
        or (fact_pack.topic if fact_pack is not None else None)
    )

    for entry in partitions:
        corpus = " ".join(entry["assigned_facts"]).casefold()
        ents: list[str] = []
        seen_local: set[str] = set()
        if subject_anchor and subject_anchor.strip():
            ents.append(subject_anchor.strip())
            seen_local.add(subject_anchor.strip().casefold())
        for ent in candidate_entities:
            key = ent.casefold()
            if key in seen_local:
                continue
            if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", corpus):
                seen_local.add(key)
                ents.append(ent)
        entry["assigned_entities"] = ents
        entry["suggested_title"] = _derive_chapter_title_from_block_facts(
            entry["assigned_facts"],
            entry["assigned_years"],
            block_index=entry["block_index"],
            total_blocks=n,
        )

    return partitions


def align_blueprint_titles_with_fact_plan(
    blueprint: ScriptBlueprint,
    scene_fact_plan: dict[int, dict[str, list[str]]],
) -> ScriptBlueprint:
    """Alinea títulos de bloques/outline cuando contradicen los años/hechos asignados a su bloque."""
    if not blueprint.blocks or not scene_fact_plan:
        return blueprint

    total_blocks = len(blueprint.blocks)
    updated_blocks: list[BlueprintBlock] = []
    title_by_idx: dict[int, str] = {}
    changed = False

    for blk in blueprint.blocks:
        entry = scene_fact_plan.get(blk.block_index, {})
        facts = entry.get("assigned_facts", [])
        years = entry.get("assigned_years", [])
        signed_years = [y for lbl in years for y in extract_signed_years(lbl)]
        new_title = blk.title

        # Si el título habla de escaneos/imagen moderna pero los años del bloque son anteriores a 1950
        # (ej. 1901 asignado a "Advanced Imaging Techniques"), o si el título es poco natural/gramaticalmente roto,
        # derivar el título desde los hechos del bloque.
        if (
            (
                _MODERN_TITLE_CUE_RE.search(blk.title)
                and signed_years
                and max(signed_years) < 1950
            )
            or is_unnatural_or_ungrammatical_chapter_title(blk.title) is not None
        ):
            new_title = _derive_chapter_title_from_block_facts(
                facts,
                years,
                block_index=blk.block_index,
                total_blocks=total_blocks,
                fallback_title=blk.title,
            )
            changed = True

        # Sincronizar `exclusive_facts` con los hechos disjuntos asignados a este bloque (una sola escena dueña)
        new_exclusive = list(facts) if facts else list(blk.exclusive_facts)
        if new_exclusive != list(blk.exclusive_facts):
            changed = True

        title_by_idx[blk.block_index] = new_title
        if new_title != blk.title or new_exclusive != list(blk.exclusive_facts):
            updated_blocks.append(
                blk.model_copy(update={"title": new_title, "exclusive_facts": new_exclusive})
            )
        else:
            updated_blocks.append(blk)

    if not changed:
        return blueprint

    updated_sb = blueprint.story_bible
    if updated_sb is not None and updated_sb.scene_outline:
        new_outline = []
        for item in updated_sb.scene_outline:
            entry = scene_fact_plan.get(item.scene_index, {})
            assigned_years_item = entry.get("assigned_years", ())
            assigned_facts_item = entry.get("assigned_facts", ())
            updates: dict[str, Any] = {
                "scene_title": title_by_idx.get(item.scene_index, item.scene_title)
            }
            if assigned_years_item and item.primary_milestone_date:
                item_years = set(extract_signed_years(item.primary_milestone_date))
                plan_years = {y for lbl in assigned_years_item for y in extract_signed_years(lbl)}
                if item_years and plan_years and not (item_years & plan_years):
                    updates["primary_milestone_date"] = assigned_years_item[0]
                    if assigned_facts_item:
                        updates["primary_milestone"] = assigned_facts_item[0][:180]
            new_outline.append(item.model_copy(update=updates))
        updated_sb = updated_sb.model_copy(update={"scene_outline": new_outline})

    return blueprint.model_copy(update={"blocks": updated_blocks, "story_bible": updated_sb})


def _get_scene_closed_window_bounds(
    story_bible: StoryBible | None,
    scene_index: int,
    *,
    total_scenes: int | None = None,
) -> tuple[tuple[int, int] | None, str | None, bool]:
    """Devuelve `(tw_bounds, tw_era, is_open_or_exempt)` para la escena `scene_index`.

    Si la escena es final/epílogo, `open_end`, `allow_overview` o `is_flashback`,
    devuelve `(None, era, True)` para no recortar hechos válidos.
    """
    if story_bible is None:
        return None, None, True
    outline_items = list(getattr(story_bible, "scene_outline", ()) or ())
    effective_total = total_scenes if total_scenes is not None else len(outline_items)
    outline_item = next(
        (item for item in outline_items if int(getattr(item, "scene_index", 0) or 0) == scene_index),
        None,
    )
    if outline_item is None:
        return None, infer_default_era(story_bible.canonical_timeframe), True

    is_final = effective_total >= 2 and scene_index >= effective_total
    is_open_or_exempt = (
        is_final
        or bool(getattr(outline_item, "is_epilogue", False))
        or bool(getattr(outline_item, "open_end", False))
        or bool(getattr(outline_item, "allow_overview", False))
        or bool(getattr(outline_item, "is_flashback", False))
    )
    raw_tw = str(getattr(outline_item, "time_window", None) or "").strip()
    tw_era = infer_default_era(raw_tw, story_bible.canonical_timeframe)
    if is_open_or_exempt or not raw_tw:
        return None, tw_era, True
    tw_bounds = parse_time_window(raw_tw, default_era=tw_era)
    return tw_bounds, tw_era, (tw_bounds is None)


def _text_fits_closed_time_window(
    text: str,
    tw_bounds: tuple[int, int] | None,
    *,
    default_era: str | None = None,
    is_open_or_exempt: bool = False,
) -> bool:
    """Devuelve True si todos los años cronológicos de `text` caen dentro de `tw_bounds` (o si no hay ventana cerrada)."""
    if tw_bounds is None or is_open_or_exempt or not text:
        return True
    yrs = parse_year_mentions(text, default_era=default_era, exclude_contextual_mentions=True)
    if not yrs:
        return True
    tw_lo, tw_hi = tw_bounds
    return all(tw_lo <= y <= tw_hi for y in yrs)


def build_disjoint_scene_fact_plan(
    blocks: Sequence[BlueprintBlock],
    fact_pack: FactPack | None,
    fact_sheet: FactSheet,
    *,
    story_bible: StoryBible | None = None,
) -> dict[int, dict[str, list[str]]]:
    """Reparte `key_facts`, `verified_timeline` y `verified_entities` en bloques disjuntos por escena.

    Devuelve `{block_index: {"assigned_facts": [...], "assigned_years": [...], "assigned_entities": [...]}}`.
    Garantiza que dos escenas distintas nunca reciban el mismo hito/evento o el mismo año principal para narrar,
    y que cuando existe `story_bible` ninguna escena no-final con `time_window` cerrado reciba hechos o años
    fuera de su ventana temporal (enrutándolos a escenas posteriores o al epílogo).
    """
    plan: dict[int, dict[str, list[str]]] = {
        blk.block_index: {"assigned_facts": [], "assigned_years": [], "assigned_entities": []}
        for blk in blocks
    }
    if not blocks:
        return plan

    total_scenes = len(blocks)
    window_by_blk: dict[int, tuple[tuple[int, int] | None, str | None, bool]] = {
        blk.block_index: _get_scene_closed_window_bounds(
            story_bible, blk.block_index, total_scenes=total_scenes
        )
        for blk in blocks
    }
    ordered_blk_indices = [blk.block_index for blk in blocks]
    final_blk_idx_for_window = ordered_blk_indices[-1]

    def _fact_fits_block_window(b_idx: int, text: str) -> bool:
        tw_b, tw_era, is_open = window_by_blk.get(b_idx, (None, None, True))
        return _text_fits_closed_time_window(
            text, tw_b, default_era=tw_era, is_open_or_exempt=is_open
        )

    def _find_window_compatible_later_block(from_b_idx: int, text: str) -> int:
        for cand_b_idx in ordered_blk_indices:
            if cand_b_idx <= from_b_idx:
                continue
            if _fact_fits_block_window(cand_b_idx, text):
                return cand_b_idx
        return final_blk_idx_for_window
    claimed_fact_norms: set[str] = set()
    claimed_fact_kw_sets: list[set[str]] = []
    claimed_primary_years: dict[int, int] = {}  # signed_year -> owner block_index

    _fact_stopwords = {
        "that", "this", "with", "from", "were", "have", "been", "into", "their", "about",
        "after", "before", "around", "same", "time", "found", "body", "case", "man", "near",
        "later", "also", "which", "when", "where", "there", "these", "those", "some", "more",
        "other", "over", "under", "through", "during", "between", "within", "without",
    }

    def _fact_keywords(text: str) -> set[str]:
        return {
            tok.lower()
            for tok in re.findall(r"[A-Za-zÀ-ÿ]{4,}", text)
            if tok.lower() not in _fact_stopwords
        }

    def _is_already_claimed(text: str) -> bool:
        norm = _normalize_sentence(text)
        if not norm:
            return True
        if norm in claimed_fact_norms:
            return True
        if any(
            difflib.SequenceMatcher(None, norm, existing).ratio() >= 0.72
            for existing in claimed_fact_norms
        ):
            return True
        kw = _fact_keywords(text)
        if len(kw) >= 3:
            for prev_kw in claimed_fact_kw_sets:
                shared = kw & prev_kw
                min_len = min(len(kw), len(prev_kw))
                if min_len >= 3 and len(shared) >= 3 and (len(shared) / min_len) >= 0.60:
                    return True
        return False

    def _assign_to(block_idx: int, text: str, *, claim_years: bool = True) -> bool:
        cleaned = " ".join(text.split()).strip()
        if not cleaned or _is_already_claimed(cleaned):
            return False
        if story_bible is not None and not _fact_fits_block_window(block_idx, cleaned):
            block_idx = _find_window_compatible_later_block(block_idx, cleaned)
        fact_years = extract_signed_years(cleaned)
        # No asignar a esta escena un hecho cuyo año ya pertenece exclusivamente a OTRA escena
        if any(y in claimed_primary_years and claimed_primary_years[y] != block_idx for y in fact_years):
            return False
        norm = _normalize_sentence(cleaned)
        claimed_fact_norms.add(norm)
        kw = _fact_keywords(cleaned)
        if kw:
            claimed_fact_kw_sets.append(kw)
        plan[block_idx]["assigned_facts"].append(cleaned)
        for y in fact_years:
            y_label = _format_signed_year(y)
            if y not in claimed_primary_years or claimed_primary_years[y] == block_idx:
                if y_label not in plan[block_idx]["assigned_years"]:
                    plan[block_idx]["assigned_years"].append(y_label)
                if claim_years:
                    claimed_primary_years[y] = block_idx
        return True

    # 1) Recopilar eventos cronológicos únicos del FactPack (prioritario) y FactSheet
    raw_timeline: list[FactSheetDate] = []
    if fact_pack is not None and fact_pack.verified_timeline:
        raw_timeline.extend(fact_pack.verified_timeline)
    raw_timeline.extend(fact_sheet.verified_timeline or fact_sheet.key_dates)

    unique_timeline: list[tuple[int, str, str]] = []
    seen_tl_events: set[str] = set()
    seen_tl_years: set[int] = set()
    for entry in raw_timeline:
        date_str = entry.date.strip()
        event_str = entry.event.strip()
        if not date_str or not event_str:
            continue
        ev_norm = _normalize_sentence(event_str)
        if ev_norm in seen_tl_events:
            continue
        years_in_entry = extract_signed_years(date_str) or extract_signed_years(event_str)
        sort_year = years_in_entry[0] if years_in_entry else 99999
        # Evitar dos hitos duplicados para el mismo año si describen casi lo mismo
        if sort_year != 99999 and sort_year in seen_tl_years and any(
            difflib.SequenceMatcher(None, ev_norm, prev).ratio() >= 0.55 for prev in seen_tl_events
        ):
            continue
        seen_tl_events.add(ev_norm)
        if sort_year != 99999:
            seen_tl_years.add(sort_year)
        unique_timeline.append((sort_year, date_str, event_str))

    unique_timeline.sort(key=lambda item: item[0])

    raw_facts: list[str] = []
    if fact_pack is not None and fact_pack.key_facts:
        raw_facts.extend(fact_pack.key_facts)
    raw_facts.extend(fact_sheet.confirmed_facts)

    has_ancient_years = any(item[0] < 0 for item in unique_timeline if item[0] != 99999) or any(
        y < 0 for f in raw_facts for y in extract_signed_years(f)
    )
    has_modern_in_ancient = has_ancient_years and total_scenes >= 2 and (
        any(1700 <= item[0] < 99999 for item in unique_timeline)
        or any(y >= 1700 for f in raw_facts for y in extract_signed_years(f))
    )
    final_blk_idx = blocks[-1].block_index

    # Repartir eventos de timeline en orden cronológico ascendente en bloques disjuntos,
    # enrutando toda fecha moderna/arqueológica (>= 1700) en temas antiguos exclusivamente al bloque final.
    if unique_timeline:
        ancient_tl = [item for item in unique_timeline if not (has_modern_in_ancient and 1700 <= item[0] < 99999)]
        modern_tl = [item for item in unique_timeline if has_modern_in_ancient and 1700 <= item[0] < 99999]
        ancient_scene_count = max(1, total_scenes - 1) if (has_modern_in_ancient and total_scenes >= 2) else total_scenes
        for idx, (_, date_str, event_str) in enumerate(ancient_tl):
            scene_pos = min(ancient_scene_count - 1, (idx * ancient_scene_count) // max(1, len(ancient_tl)))
            target_blk_idx = blocks[scene_pos].block_index
            label = f"{date_str}: {event_str}" if date_str.casefold() not in event_str.casefold() else event_str
            _assign_to(target_blk_idx, label, claim_years=True)
        for _, date_str, event_str in modern_tl:
            label = f"{date_str}: {event_str}" if date_str.casefold() not in event_str.casefold() else event_str
            _assign_to(final_blk_idx, label, claim_years=True)

    # 2) Incorporar `exclusive_facts` propios de cada bloque solo si no colisionan con un hecho/año ya asignado
    for blk in blocks:
        for fact in blk.exclusive_facts:
            if has_ancient_years and total_scenes >= 2 and blk.block_index != final_blk_idx:
                if any(y >= 1700 for y in extract_signed_years(fact)):
                    _assign_to(final_blk_idx, fact, claim_years=True)
                    continue
            _assign_to(blk.block_index, fact, claim_years=True)

    # 3) Repartir `key_facts` restantes del FactPack + `confirmed_facts` de FactSheet de forma disjunta
    for fact in raw_facts:
        cleaned = " ".join(fact.split()).strip()
        if not cleaned or _is_already_claimed(cleaned):
            continue
        fact_years = extract_signed_years(cleaned)
        if has_ancient_years and total_scenes >= 2 and any(y >= 1700 for y in fact_years):
            _assign_to(final_blk_idx, cleaned, claim_years=True)
            continue
        # Si el hecho menciona un año ya reclamado por una escena específica, asignarlo a ESA escena
        matched_blk_idx: int | None = None
        for y in fact_years:
            if y in claimed_primary_years:
                matched_blk_idx = claimed_primary_years[y]
                break
        if matched_blk_idx is None:
            candidate_blocks = blocks[:-1] if (has_modern_in_ancient and total_scenes >= 2) else blocks
            # Elegir el bloque con menos hechos asignados para equilibrar
            matched_blk_idx = min(
                (blk.block_index for blk in candidate_blocks),
                key=lambda b_idx: len(plan[b_idx]["assigned_facts"]),
            )
        _assign_to(matched_blk_idx, cleaned, claim_years=True)

    # 4) Fallback: si algún bloque quedó sin hechos asignados, usar sus beats exclusivos (filtrados por time_window)
    for blk in blocks:
        tw_b, tw_era, is_open = window_by_blk.get(blk.block_index, (None, None, True))
        if story_bible is not None and tw_b is not None and not is_open:
            # Barrido de seguridad: ningún hecho/año fuera de time_window puede permanecer en una escena cerrada
            kept_facts: list[str] = []
            for fact_item in plan[blk.block_index]["assigned_facts"]:
                if _text_fits_closed_time_window(fact_item, tw_b, default_era=tw_era, is_open_or_exempt=False):
                    kept_facts.append(fact_item)
                else:
                    dest_idx = _find_window_compatible_later_block(blk.block_index, fact_item)
                    if fact_item not in plan[dest_idx]["assigned_facts"]:
                        plan[dest_idx]["assigned_facts"].append(fact_item)
            plan[blk.block_index]["assigned_facts"] = kept_facts
            plan[blk.block_index]["assigned_years"] = [
                yr_lbl
                for yr_lbl in plan[blk.block_index]["assigned_years"]
                if _text_fits_closed_time_window(yr_lbl, tw_b, default_era=tw_era, is_open_or_exempt=False)
            ]
        if not plan[blk.block_index]["assigned_facts"]:
            for beat in blk.beats:
                cleaned = " ".join(beat.split()).strip()
                if not cleaned:
                    continue
                if story_bible is not None and tw_b is not None and not is_open:
                    cleaned = strip_out_of_window_years_from_beat(
                        cleaned, tw_b[0], tw_b[1], default_era=tw_era
                    ).strip()
                if cleaned:
                    plan[blk.block_index]["assigned_facts"].append(cleaned)

    # 5) Asignar `assigned_entities` acotadas a cada escena (sujeto canónico + entidades mencionadas en la escena)
    candidate_entities: list[str] = []
    seen_ent: set[str] = set()

    def _collect_ent(name: str | None) -> None:
        if not name or not isinstance(name, str):
            return
        cleaned = " ".join(name.split()).strip()
        if cleaned and cleaned.casefold() not in seen_ent:
            seen_ent.add(cleaned.casefold())
            candidate_entities.append(cleaned)

    _collect_ent(fact_sheet.canonical_subject)
    if fact_pack is not None:
        _collect_ent(fact_pack.source_title)
        _collect_ent(fact_pack.topic)
        for ent in fact_pack.verified_entities:
            _collect_ent(ent)
    for ent_obj in fact_sheet.entities:
        _collect_ent(ent_obj.name)
    for person in fact_sheet.key_people:
        _collect_ent(person)

    subject_anchor = (
        fact_sheet.canonical_subject
        or (fact_pack.source_title if fact_pack is not None else None)
        or (fact_pack.topic if fact_pack is not None else None)
    )
    for blk in blocks:
        scene_corpus = " ".join(
            [
                blk.title,
                *blk.beats,
                *plan[blk.block_index]["assigned_facts"],
            ]
        ).casefold()
        scene_ents: list[str] = []
        seen_scene_ents: set[str] = set()
        if subject_anchor and subject_anchor.strip():
            scene_ents.append(subject_anchor.strip())
            seen_scene_ents.add(subject_anchor.strip().casefold())
        for ent in candidate_entities:
            key = ent.casefold()
            if key in seen_scene_ents:
                continue
            if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", scene_corpus):
                seen_scene_ents.add(key)
                scene_ents.append(ent)
        plan[blk.block_index]["assigned_entities"] = scene_ents

    return plan


_ORIGIN_DATE_CUE_RE = re.compile(
    r"\b(?:created|built|constructed|made|crafted|dates?\s+to|dated\s+to|originat\w*|manufactured|bc|bce|century\s+bc)\b",
    re.IGNORECASE,
)
_DISCOVERY_DATE_CUE_RE = re.compile(
    r"\b(?:discover\w*|found|recover\w*|retriev\w*|unearth\w*|salvag\w*|excavat\w*|shipwreck|wreck|divers?)\b",
    re.IGNORECASE,
)
_CENTURY_PERIOD_PHRASE_RE = re.compile(
    r"\b(?:early|mid|late)?\s*\d{1,2}(?:st|nd|rd|th)\s+century(?:\s+(?:BC|BCE|AD|CE))?\b",
    re.IGNORECASE,
)


def extract_origin_vs_discovery_dates(
    fact_pack: FactPack | None,
    fact_sheet: FactSheet | None = None,
    historical_card: HistoricalCard | None = None,
) -> dict[str, str | None]:
    """Separa explícitamente `origin_period` (cuándo se creó/ocurrió) de `discovery_date` (cuándo se halló)."""
    origin_period: str | None = None
    discovery_date: str | None = None

    sentences: list[str] = []
    if fact_pack is not None:
        sentences.extend(_split_sentences(fact_pack.verified_summary))
        for entry in fact_pack.verified_timeline:
            sentences.append(f"{entry.date}: {entry.event}")
        sentences.extend(fact_pack.key_facts)
    if fact_sheet is not None:
        for entry in fact_sheet.verified_timeline:
            sentences.append(f"{entry.date}: {entry.event}")
        sentences.extend(fact_sheet.confirmed_facts)

    for sent in sentences:
        if discovery_date is None and _DISCOVERY_DATE_CUE_RE.search(sent):
            modern_years = [y for y in extract_signed_years(sent) if y > 0]
            if modern_years:
                discovery_date = str(min(modern_years))
        if origin_period is None and _ORIGIN_DATE_CUE_RE.search(sent):
            bc_years = [y for y in extract_signed_years(sent) if y < 0]
            if bc_years:
                if len(bc_years) >= 2:
                    origin_period = f"{_format_signed_year(min(bc_years))}–{_format_signed_year(max(bc_years))}"
                else:
                    origin_period = _format_signed_year(bc_years[0])
            else:
                cm = _CENTURY_PERIOD_PHRASE_RE.search(sent)
                if cm:
                    origin_period = " ".join(cm.group(0).split())

    if origin_period is None and historical_card is not None and historical_card.exact_period:
        ep = historical_card.exact_period.strip()
        if ep and ep != discovery_date:
            origin_period = ep
    if discovery_date is None and fact_sheet is not None and fact_sheet.real_year:
        ry = fact_sheet.real_year.strip()
        if ry and ry != origin_period:
            discovery_date = ry

    return {
        "origin_period": origin_period,
        "discovery_date": discovery_date,
    }


def build_brief_already_covered_bullets(
    prev_items: Sequence[tuple[int, str, str]],
    *,
    max_bullets: int = 3,
) -> str:
    """Devuelve bullets breves de lo ya contado en escenas `1..i-1` marcados como 'YA CUBIERTO — NO REPETIR'."""
    if not prev_items:
        return "(none — this is Scene 1)"
    recent = list(prev_items)[-max_bullets:] if max_bullets > 0 else list(prev_items)
    lines: list[str] = []
    for scene_idx, title, summary in recent:
        brief = " ".join(summary.split()).strip()[:160]
        if brief:
            lines.append(f"- Scene {scene_idx} ({title}) — ALREADY COVERED (DO NOT RE-INTRODUCE OR RE-EXPLAIN): {brief}")
        else:
            lines.append(f"- Scene {scene_idx} ({title}) — ALREADY COVERED (DO NOT RE-INTRODUCE OR RE-EXPLAIN)")
    return "\n".join(lines)


def build_this_scene_only_block(
    *,
    scene_index: int,
    assigned_years: Sequence[str],
    assigned_facts: Sequence[str],
    fallback_beats: Sequence[str] = (),
) -> str:
    """Construye el bloque explícito `THIS SCENE ONLY (must cover)` con la ventana temporal y hechos exclusivos de la escena N."""
    years_str = ", ".join(y.strip() for y in assigned_years if str(y).strip()) or "(focus strictly on this scene's assigned beats)"
    items = [str(f).strip() for f in assigned_facts if str(f).strip()]
    if not items:
        items = [str(b).strip() for b in fallback_beats if str(b).strip()]
    lines = [
        f"Primary time window for Scene {scene_index}: {years_str}",
    ]
    if items:
        for item in items[:6]:
            lines.append(f"- {item[:220]}")
    else:
        lines.append("- Advance directly to this scene's new narrative beat.")
    return "\n".join(lines)


def build_already_covered_all_scenes_block(
    prev_items: Sequence[tuple[int, str, str]],
) -> str:
    """Construye la lista completa `ALREADY COVERED IN SCENES 1..N-1 (DO NOT RE-INTRODUCE OR RE-EXPLAIN)`."""
    if not prev_items:
        return "(none — this is Scene 1)"
    lines: list[str] = []
    for scene_idx, title, summary in prev_items:
        brief = " ".join(str(summary or "").split()).strip()[:150]
        if brief:
            lines.append(f"- Scene {scene_idx} ({title}): {brief}")
        else:
            lines.append(f"- Scene {scene_idx} ({title})")
    return "\n".join(lines)


def build_reserved_for_later_scenes_block(
    *,
    current_scene_index: int,
    blocks: Sequence[Any] = (),
    scene_fact_plan: dict[int, dict[str, list[str]]] | None = None,
    story_bible: StoryBible | None = None,
) -> str:
    """Construye la lista explícita `reserved_for_later_scenes` (hechos/lugares/fechas de escenas posteriores `j > i`)
    para impedir que la Escena 1 o escenas tempranas quemen material reservado a escenas futuras."""
    lines: list[str] = []
    seen_scene_ids: set[int] = set()

    if story_bible is not None and story_bible.scene_outline:
        for item in story_bible.scene_outline:
            sid = int(getattr(item, "scene_index", 0) or 0)
            if sid <= current_scene_index:
                continue
            seen_scene_ids.add(sid)
            tw = str(getattr(item, "time_window", None) or getattr(item, "primary_milestone_date", None) or "").strip()
            plan_entry = (scene_fact_plan or {}).get(sid, {})
            facts = list(getattr(item, "events_covered", ()) or ()) or list(plan_entry.get("assigned_facts", ()))
            if not facts and getattr(item, "narrative_focus", None):
                facts = [str(item.narrative_focus)]
            fact_snippet = "; ".join(" ".join(str(f).split())[:90] for f in facts[:2] if str(f).strip())
            tw_part = f" [{tw}]" if tw else ""
            if fact_snippet:
                lines.append(f"- Scene {sid} ({item.scene_title}{tw_part}): {fact_snippet}")
            else:
                lines.append(f"- Scene {sid} ({item.scene_title}{tw_part})")

    for blk in blocks:
        bid = int(getattr(blk, "block_index", 0) or 0)
        if bid <= current_scene_index or bid in seen_scene_ids:
            continue
        seen_scene_ids.add(bid)
        plan_entry = (scene_fact_plan or {}).get(bid, {})
        years = list(plan_entry.get("assigned_years", ()))
        facts = list(plan_entry.get("assigned_facts", ())) or list(getattr(blk, "exclusive_facts", ()) or ()) or list(getattr(blk, "beats", ()) or ())
        fact_snippet = "; ".join(" ".join(str(f).split())[:90] for f in facts[:2] if str(f).strip())
        tw_part = f" [{', '.join(years[:2])}]" if years else ""
        if fact_snippet:
            lines.append(f"- Scene {bid} ({blk.title}{tw_part}): {fact_snippet}")
        else:
            lines.append(f"- Scene {bid} ({blk.title}{tw_part})")

    if not lines:
        return "(none — this is the final scene)"
    return "\n".join(lines[:8])


def build_scoped_scene_fact_pack_json(
    *,
    scene_index: int,
    scene_plan_entry: dict[str, list[str]],
    story_bible: StoryBible | None,
    fact_pack: FactPack | None,
    fact_sheet: FactSheet | None = None,
    historical_card: HistoricalCard | None = None,
) -> str:
    """Construye un paquete JSON estrictamente acotado a la Escena `i` (SIN `verified_summary` global ni hechos futuros)."""
    assigned_facts = list(scene_plan_entry.get("assigned_facts", ()))
    assigned_years = list(scene_plan_entry.get("assigned_years", ()))
    assigned_entities = list(scene_plan_entry.get("assigned_entities", ()))

    tw_bounds, tw_era, is_open_or_exempt = _get_scene_closed_window_bounds(story_bible, scene_index)
    if tw_bounds is not None and not is_open_or_exempt:
        assigned_facts = [
            af for af in assigned_facts
            if _text_fits_closed_time_window(af, tw_bounds, default_era=tw_era, is_open_or_exempt=False)
        ]
        assigned_years = [
            ay for ay in assigned_years
            if _text_fits_closed_time_window(ay, tw_bounds, default_era=tw_era, is_open_or_exempt=False)
        ]

    subject = (
        (story_bible.canonical_subject if story_bible is not None else None)
        or (fact_sheet.canonical_subject if fact_sheet is not None else None)
        or (fact_pack.source_title if fact_pack is not None else None)
        or (fact_pack.topic if fact_pack is not None else None)
        or ""
    )
    location = (
        (story_bible.canonical_location if story_bible is not None else None)
        or (fact_sheet.real_location if fact_sheet is not None else None)
        or (historical_card.specific_location if historical_card is not None else None)
        or ""
    )

    # Filtrar citas verificadas relevantes solo a esta escena (si existen)
    scoped_quotes: list[str] = []
    if fact_pack is not None and fact_pack.verified_quotes:
        scene_blob = " ".join((*assigned_facts, *assigned_entities)).casefold()
        for q in fact_pack.verified_quotes:
            if tw_bounds is not None and not is_open_or_exempt:
                if not _text_fits_closed_time_window(q, tw_bounds, default_era=tw_era, is_open_or_exempt=False):
                    continue
            q_tokens = [t for t in _WORD_TOKEN_RE.findall(q.lower()) if len(t) >= 4 and t not in _DEDUP_STOPWORDS]
            if any(tok in scene_blob for tok in q_tokens[:6]):
                scoped_quotes.append(q)

    payload: dict[str, Any] = {
        "scene_index": scene_index,
        "canonical_subject": subject,
        "canonical_location": location,
        "assigned_facts": assigned_facts,
        "assigned_years": assigned_years,
        "assigned_entities": assigned_entities,
        "verified_quotes": scoped_quotes,
    }

    if scene_index == 1:
        temporal_split = extract_origin_vs_discovery_dates(fact_pack, fact_sheet, historical_card)
        if temporal_split["origin_period"] or temporal_split["discovery_date"]:
            payload["origin_period"] = temporal_split["origin_period"]
            payload["discovery_date"] = temporal_split["discovery_date"]
            payload["temporal_separation_rule"] = (
                "NEVER conflate origin_period (when the object/event originated) with "
                "discovery_date (when it was found/recovered)."
            )

    return json.dumps(payload, ensure_ascii=False, indent=2)


def _compact_prompt_text(text: str | None, max_chars: int) -> str:
    """Compacta texto de contexto para Paso 2 (PROSE) respetando un presupuesto estricto de caracteres."""
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 1)].rstrip() + "…"


def _compact_multiline_text(text: str | None, *, max_lines: int = 4, max_chars: int = 320) -> str:
    """Recorta listas/viñetas de contexto para Paso 2 a un máximo de líneas y caracteres."""
    raw_lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not raw_lines:
        return "(none)"
    kept: list[str] = []
    total = 0
    for ln in raw_lines[:max_lines]:
        budget = max_chars - total - (1 if kept else 0)
        if budget <= 12:
            break
        piece = ln if len(ln) <= budget else (ln[: budget - 1].rstrip() + "…")
        kept.append(piece)
        total += len(piece) + (1 if len(kept) > 1 else 0)
    return "\n".join(kept) if kept else "(none)"


def _build_compact_historical_card_for_block(historical_card: Any | None) -> str:
    """Devuelve solo cultura material y anacronismos clave de la ficha histórica (sin volcar JSON gigante)."""
    if historical_card is None:
        return "(none)"
    payload = {
        "era": _compact_prompt_text(getattr(historical_card, "era_and_location", ""), 120),
        "materials": list(getattr(historical_card, "period_material_vocabulary", ()) or ())[:6],
        "avoid": list(getattr(historical_card, "anachronisms_to_avoid", ()) or ())[:5],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _build_compact_fact_sheet_for_block(
    fact_sheet: Any | None,
    scene_plan_entry: dict[str, list[str]],
    protagonist_entity: str,
) -> str:
    """Devuelve solo fechas y entidades relevantes para ESTE bloque (sin volcar el `fact_sheet` completo)."""
    entities = list(scene_plan_entry.get("assigned_entities", ()))[:6]
    if not entities and fact_sheet is not None:
        entities = [e.name for e in (getattr(fact_sheet, "entities", ()) or ())[:5]]
    if protagonist_entity and protagonist_entity not in entities:
        entities = [protagonist_entity, *entities[:5]]
    years = list(scene_plan_entry.get("assigned_years", ()))[:5]
    quotes = list(getattr(fact_sheet, "verified_quotes", ()) or ())[:2] if fact_sheet is not None else []
    payload: dict[str, Any] = {
        "protagonist": protagonist_entity,
        "years": years,
        "entities": entities,
    }
    if quotes:
        payload["quotes"] = [_compact_prompt_text(q, 100) for q in quotes]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_scoped_story_bible_json(
    story_bible: StoryBible | None,
    *,
    scene_index: int,
    scene_plan_entry: dict[str, list[str]],
    scene_fact_plan: dict[int, dict[str, list[str]]] | None = None,
) -> str:
    """Particiona estrictamente `StoryBible` por escena: solo el beat, hechos nuevos y fechas asignadas a `scene_index`.

    Las fechas y hechos de escenas previas (`1..scene_index-1`) pasan únicamente en una lista breve
    `ALREADY_COVERED_DO_NOT_REPEAT`. Nunca se vuelca el timeline completo de escenas futuras ni previas.
    """
    if story_bible is None:
        return "(no explicit story_bible)"
    current_outline = [
        item.model_dump()
        for item in story_bible.scene_outline
        if item.scene_index == scene_index
    ]
    current_outline_item = current_outline[0] if current_outline else None

    assigned_years = list(scene_plan_entry.get("assigned_years", ()))
    if not assigned_years and current_outline_item:
        if current_outline_item.get("time_window"):
            assigned_years = [str(current_outline_item["time_window"]).strip()]
        elif current_outline_item.get("primary_milestone_date"):
            assigned_years = [str(current_outline_item["primary_milestone_date"]).strip()]

    assigned_years_signed = {
        y for lbl in assigned_years for y in extract_signed_years(lbl)
    }
    raw_tw_str = str((current_outline_item or {}).get("time_window") or "").strip()
    is_open_end_outline = bool((current_outline_item or {}).get("is_epilogue", False)) or bool(
        (current_outline_item or {}).get("open_end", False)
    )
    tw_era = infer_default_era(raw_tw_str, story_bible.canonical_timeframe)
    tw_bounds = parse_time_window(raw_tw_str, default_era=tw_era) if raw_tw_str else None

    def _fact_fits_closed_window(text_val: str) -> bool:
        """Filtra hechos que contengan años estrictamente fuera de `time_window` cerrado (ej. no pasar 1209 BC a Escena 1 de 1300 BC–1250 BC)."""
        if tw_bounds is None or is_open_end_outline:
            return True
        yrs = parse_year_mentions(text_val, default_era=tw_era, exclude_contextual_mentions=True)
        if not yrs:
            return True
        tw_lo, tw_hi = tw_bounds
        return all(tw_lo <= y <= tw_hi for y in yrs)

    if tw_bounds is not None and not is_open_end_outline:
        assigned_years = [ay for ay in assigned_years if _fact_fits_closed_window(ay)]
        if not assigned_years and raw_tw_str:
            assigned_years = [raw_tw_str]
        assigned_years_signed = {
            y for lbl in assigned_years for y in extract_signed_years(lbl)
        }
        if current_outline_item is not None:
            raw_ev_cov = list(current_outline_item.get("events_covered") or ())
            if raw_ev_cov:
                current_outline_item = {
                    **current_outline_item,
                    "events_covered": [ev for ev in raw_ev_cov if _fact_fits_closed_window(str(ev))],
                }

    if assigned_years_signed:
        scoped_timeline = [
            entry.model_dump()
            for entry in story_bible.verified_timeline
            if bool(set(extract_signed_years(f"{entry.date} {entry.event}")) & assigned_years_signed)
            and _fact_fits_closed_window(f"{entry.date} {entry.event}")
        ]
    else:
        scoped_timeline = []

    raw_verified_facts = list(getattr(story_bible, "verified_facts", ()) or ())
    scoped_verified_facts: list[dict[str, Any]] = []
    if raw_verified_facts:
        for grp in raw_verified_facts:
            grp_dict = grp.model_dump()
            if tw_bounds is not None and not is_open_end_outline:
                filtered_confirmed = [
                    cf for cf in grp_dict.get("confirmed_facts", []) if _fact_fits_closed_window(cf)
                ]
                grp_header = f"{grp.event_or_expedition} {grp.date_range or ''}"
                grp_header_yrs = parse_year_mentions(grp_header, default_era=tw_era, exclude_contextual_mentions=True)
                header_fits = (not grp_header_yrs) or all(tw_bounds[0] <= y <= tw_bounds[1] for y in grp_header_yrs)
                if not filtered_confirmed and not header_fits:
                    continue
                if grp_dict.get("confirmed_facts") and not filtered_confirmed:
                    continue
                grp_dict["confirmed_facts"] = filtered_confirmed
                scoped_verified_facts.append(grp_dict)
            elif assigned_years_signed:
                grp_yrs = set(
                    extract_signed_years(
                        f"{grp.event_or_expedition} {grp.date_range or ''} {' '.join(grp.confirmed_facts)}"
                    )
                )
                if grp_yrs & assigned_years_signed:
                    scoped_verified_facts.append(grp_dict)
            else:
                scoped_verified_facts.append(grp_dict)
        if not scoped_verified_facts and (tw_bounds is None or is_open_end_outline):
            scoped_verified_facts = [grp.model_dump() for grp in raw_verified_facts]

    assigned_facts = list(scene_plan_entry.get("assigned_facts", ()))
    if assigned_facts and tw_bounds is not None and not is_open_end_outline:
        assigned_facts = [af for af in assigned_facts if _fact_fits_closed_window(af)]
    if not assigned_facts and current_outline_item:
        milestone = str(current_outline_item.get("primary_milestone") or "").strip()
        focus = str(current_outline_item.get("narrative_focus") or "").strip()
        if milestone and _fact_fits_closed_window(milestone):
            assigned_facts.append(milestone)
        if focus and focus != milestone and _fact_fits_closed_window(focus):
            assigned_facts.append(focus)

    scoped_entities = list(scene_plan_entry.get("assigned_entities", ())) or [
        story_bible.canonical_subject,
        *story_bible.canonical_entities[:6],
    ]

    already_covered: list[str] = []
    seen_covered: set[str] = set()

    def _add_covered(item: str) -> None:
        cleaned = " ".join(str(item or "").split()).strip()
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen_covered:
            seen_covered.add(key)
            already_covered.append(cleaned[:140])

    for prev_outline in story_bible.scene_outline:
        if prev_outline.scene_index >= scene_index:
            continue
        date_prefix = f"[{prev_outline.primary_milestone_date}] " if prev_outline.primary_milestone_date else ""
        fact_label = (prev_outline.primary_milestone or prev_outline.narrative_focus or prev_outline.scene_title).strip()
        _add_covered(f"Scene {prev_outline.scene_index}: {date_prefix}{fact_label}")

    if scene_fact_plan is not None:
        for prev_sid in sorted(sid for sid in scene_fact_plan.keys() if sid < scene_index):
            prev_entry = scene_fact_plan.get(prev_sid) or {}
            prev_years = ", ".join(prev_entry.get("assigned_years", ()))
            prev_facts = prev_entry.get("assigned_facts", ())
            if prev_years:
                _add_covered(f"Scene {prev_sid} dates: {prev_years}")
            for pf in prev_facts[:2]:
                _add_covered(f"Scene {prev_sid} fact: {pf}")

    payload = {
        "canonical_subject": story_bible.canonical_subject,
        "canonical_location": story_bible.canonical_location,
        "time_window": (current_outline_item.get("time_window") if current_outline_item else None)
        or (", ".join(assigned_years) if assigned_years else None),
        "assigned_years_for_this_scene": assigned_years,
        "assigned_facts_for_this_scene": assigned_facts,
        "events_covered": (current_outline_item.get("events_covered") if current_outline_item else None) or [],
        "do_not_cover_yet": (current_outline_item.get("do_not_cover_yet") if current_outline_item else None) or [],
        "assigned_entities": scoped_entities,
        "verified_facts": scoped_verified_facts,
        "scene_timeline_milestones": scoped_timeline,
        "current_scene_outline": current_outline_item,
        "ALREADY_COVERED_DO_NOT_REPEAT": already_covered,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_previous_openings_memory(prev_items: Sequence[tuple[int, str]], *, max_words: int = 16) -> str:
    """Devuelve la primera oración de TODAS las escenas anteriores 1..N-1 para evitar choques a distancia."""
    lines: list[str] = []
    for scene_idx, text in prev_items:
        sents = _split_sentences(text)
        if not sents:
            continue
        words = sents[0].split()
        first_sent = " ".join(words[:max_words]).strip()
        if first_sent:
            lines.append(f'- Scene {scene_idx} opening (FORBIDDEN TO SIMILARLY OPEN): "{first_sent[:180]}"')
    if not lines:
        return "(none — this is Scene 1)"
    return "\n".join(lines)


def build_covered_facts_summary(
    previous_blocks: Sequence[GeneratedBlockRecord],
    all_plan_blocks: Sequence[BlueprintBlock],
) -> str:
    """Resumen explícito de todo lo ya narrado en escenas anteriores 1..N-1 (PROHIBIDO de repetir)."""
    if not previous_blocks:
        return "(none — this is Scene 1)"
    plan_by_idx = {blk.block_index: blk for blk in all_plan_blocks}
    lines: list[str] = []
    for rec in previous_blocks:
        plan = plan_by_idx.get(rec.block_index)
        title = plan.title if plan is not None else rec.title
        summary = " ".join(rec.updated_rolling_summary.split()).strip()
        facts_str = ", ".join(rec.new_facts_or_names_introduced[:6])
        detail = summary[:200] if summary else " ".join(_split_sentences(rec.narration_text)[:2])[:200]
        if facts_str:
            lines.append(f"- Scene {rec.block_index} ({title}) [ALREADY COVERED — DO NOT REPEAT]: {detail} | Facts/years used: {facts_str}")
        else:
            lines.append(f"- Scene {rec.block_index} ({title}) [ALREADY COVERED — DO NOT REPEAT]: {detail}")
    return "\n".join(lines)


def build_assigned_exclusive_facts(
    block_plan: BlueprintBlock,
    all_plan_blocks: Sequence[BlueprintBlock],
    fact_sheet: FactSheet,
    previous_blocks: Sequence[GeneratedBlockRecord],
    *,
    disjoint_scene_plan: dict[int, dict[str, list[str]]] | None = None,
) -> str:
    """Devuelve la lista de hechos concretos exclusivos asignados SOLO al bloque actual."""
    prev_corpus = "\n".join(
        [
            *(rec.narration_text for rec in previous_blocks),
            *(fact for rec in previous_blocks for fact in rec.new_facts_or_names_introduced),
        ]
    )
    prev_norm_sentences = [_normalize_sentence(s) for s in _split_sentences(prev_corpus)]

    def _already_covered_text(candidate: str) -> bool:
        norm = _normalize_sentence(candidate)
        if not norm or len(norm.split()) < 3:
            return False
        return any(
            norm == prev_s or difflib.SequenceMatcher(None, norm, prev_s).ratio() >= 0.78
            for prev_s in prev_norm_sentences
        )

    assigned: list[str] = []
    seen: set[str] = set()

    def _push(text: str) -> None:
        cleaned = " ".join(text.split()).strip()
        key = _normalize_sentence(cleaned)
        if cleaned and key and key not in seen and not _already_covered_text(cleaned):
            seen.add(key)
            assigned.append(cleaned)

    if disjoint_scene_plan is not None and block_plan.block_index in disjoint_scene_plan:
        for fact in disjoint_scene_plan[block_plan.block_index].get("assigned_facts", ()):
            _push(fact)
    else:
        for fact in block_plan.exclusive_facts:
            _push(fact)
    for beat in block_plan.beats:
        _push(beat)

    # Si el blueprint no definió `exclusive_facts` y no hay plan disjunto, particionamos deterministamente
    # los hechos confirmados y fechas de `fact_sheet` para asignar un tramo exclusivo al bloque actual.
    if not assigned and not block_plan.exclusive_facts and all_plan_blocks:
        reserved_norms = [_normalize_sentence(item) for item in block_plan.do_not_reveal_yet]

        def _is_reserved(candidate: str) -> bool:
            cand_norm = _normalize_sentence(candidate)
            if not cand_norm:
                return False
            return any(
                cand_norm == r or difflib.SequenceMatcher(None, cand_norm, r).ratio() >= 0.65
                for r in reserved_norms
                if r
            )

        pool: list[str] = [
            f"{kd.date}: {kd.event}" for kd in fact_sheet.key_dates
        ] + list(fact_sheet.confirmed_facts)
        total = max(1, len(all_plan_blocks))
        pos = next(
            (idx for idx, blk in enumerate(all_plan_blocks) if blk.block_index == block_plan.block_index),
            0,
        )
        for idx, item in enumerate(pool):
            if idx % total == pos and not _is_reserved(item):
                _push(item)

    if not assigned:
        return "\n".join(f"- {beat}" for beat in block_plan.beats)
    return "\n".join(f"- {item}" for item in assigned)


def last_sentences(text: str, count: int = CONTINUITY_TAIL_SENTENCES) -> str:
    """Devuelve las últimas `count` oraciones de `text` (punto de enlace entre bloques)."""
    sentences = _split_sentences(text)
    if not sentences:
        return _tail_words(text, LAST_BLOCK_TAIL_WORDS)
    return _tail_words(" ".join(sentences[-count:]), LAST_BLOCK_TAIL_WORDS)


def last_paragraph(text: str) -> str:
    """Devuelve el último párrafo completo no vacío de `text` para continuidad física entre bloques."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if paragraphs:
        return paragraphs[-1]
    return text.strip()


def build_default_sleep_scene_bible(
    blueprint: ScriptBlueprint,
    historical_card: HistoricalCard | None,
    language: str,
) -> SleepSceneBible:
    """Construye un `SleepSceneBible` determinista cuando el blueprint no incluyó uno explícito."""
    historical_setting = (
        f"{historical_card.specific_location}, {historical_card.exact_period}"
        if historical_card is not None
        else blueprint.era_and_setting
    )
    time_of_day = (
        blueprint.environment_lock.time_of_day
        if blueprint.environment_lock is not None
        else "night"
    )
    raw_locations = [blk.title.strip() for blk in blueprint.blocks if blk.title.strip()]
    dedup_locations: list[str] = []
    seen_locs: set[str] = set()
    for loc in raw_locations:
        key = loc.lower()
        if key not in seen_locs:
            seen_locs.add(key)
            dedup_locations.append(loc)
    fallback_spaces = [
        f"Quiet outer pathway in {historical_setting}",
        f"Sheltered stone courtyard in {historical_setting}",
        f"Dimly lit interior corridor in {historical_setting}",
        f"Warm resting chamber in {historical_setting}",
    ]
    for fb in fallback_spaces:
        if len(dedup_locations) >= 3:
            break
        if fb.lower() not in seen_locs:
            seen_locs.add(fb.lower())
            dedup_locations.append(fb)
    location_progression = dedup_locations[:4]

    sensory_palette: list[str] = []
    if historical_card is not None:
        sensory_palette.extend(historical_card.period_material_vocabulary[:6])
    if blueprint.environment_lock is not None:
        sensory_palette.append(
            f"{blueprint.environment_lock.time_of_day} {blueprint.environment_lock.weather.replace('_', ' ')}"
        )
        sensory_palette.append(blueprint.environment_lock.ambient_sound_profile.replace("_", " "))
    if not sensory_palette:
        sensory_palette.extend(blueprint.visual_anchors[:4])

    return SleepSceneBible(
        historical_setting=historical_setting,
        time_of_day=time_of_day,
        location_progression=location_progression,
        sensory_palette=[item.strip() for item in sensory_palette if item.strip()][:8] or [blueprint.era_and_setting],
        language=language,
    )


_UNKNOWN_WORLD_STATE_RE = re.compile(
    r"\b(?:unknown|not\s+(?:explicitly\s+)?(?:specified|mentioned|stated)|unspecified|n/?a|none)\b",
    re.IGNORECASE,
)


def _merge_sleep_world_state(
    prev_state: SleepWorldState | None,
    new_state: SleepWorldState | None,
    *,
    narration_text: str = "",
) -> SleepWorldState | None:
    """Preserva valores concretos de `prev_state` y acumula `used_sensory_motifs` en `sleep_history`."""
    extracted_motifs = extract_sleep_sensory_motifs(narration_text) if narration_text else []

    def _merge_motifs(*lists: Sequence[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for seq in lists:
            for item in seq:
                cleaned = " ".join(str(item).split()).strip()
                key = cleaned.lower()
                if cleaned and key not in seen:
                    seen.add(key)
                    merged.append(cleaned)
        return merged[-30:]

    if new_state is None:
        if prev_state is None:
            return None
        merged_motifs = _merge_motifs(prev_state.used_sensory_motifs, extracted_motifs)
        return prev_state.model_copy(update={"used_sensory_motifs": merged_motifs})

    if prev_state is None:
        merged_motifs = _merge_motifs(new_state.used_sensory_motifs, extracted_motifs)
        return new_state.model_copy(update={"used_sensory_motifs": merged_motifs})

    updates: dict[str, Any] = {}
    for field_name in (
        "current_location",
        "current_posture",
        "active_light_source",
        "clothing_worn",
        "time_of_night",
        "weather",
        "lighting",
        "last_physical_position",
    ):
        new_val = getattr(new_state, field_name)
        prev_val = getattr(prev_state, field_name)
        if isinstance(new_val, str) and isinstance(prev_val, str):
            if _UNKNOWN_WORLD_STATE_RE.search(new_val) and not _UNKNOWN_WORLD_STATE_RE.search(prev_val):
                updates[field_name] = prev_val
        elif new_val is None and prev_val is not None:
            updates[field_name] = prev_val

    updates["used_sensory_motifs"] = _merge_motifs(
        prev_state.used_sensory_motifs,
        new_state.used_sensory_motifs,
        extracted_motifs,
    )
    return new_state.model_copy(update=updates)


def build_initial_sleep_world_state(
    blueprint: ScriptBlueprint,
    historical_card: HistoricalCard | None,
) -> SleepWorldState:
    """Construye el estado inicial `SleepWorldState` para el Bloque 1 de `sleep_history`."""
    bible = blueprint.sleep_scene_bible
    env_lock = blueprint.environment_lock

    current_location = (
        bible.location_progression[0]
        if bible is not None and bible.location_progression
        else (historical_card.specific_location if historical_card is not None else blueprint.era_and_setting)
    )
    time_of_night = (
        bible.time_of_day
        if bible is not None
        else (env_lock.time_of_day if env_lock is not None else "night")
    )
    weather = (
        env_lock.weather.replace("_", " ")
        if env_lock is not None
        else "calm night air"
    )

    clothing_hint = "warm period-accurate cloak and layered night attire"
    lighting_hint = "soft warm lantern and hearth glow"
    if historical_card is not None:
        garment_re = re.compile(r"\b(?:cloak|coat|tunic|robe|shawl|cape|mantle|wool|linen|boots|shoes)\b", re.IGNORECASE)
        light_re = re.compile(r"\b(?:lamp|lantern|candle|hearth|ember|fire|oil|moon|glow|tallow)\b", re.IGNORECASE)
        garment_terms = [item.strip() for item in historical_card.period_material_vocabulary if garment_re.search(item)]
        light_terms = [item.strip() for item in historical_card.period_material_vocabulary if light_re.search(item)]
        if garment_terms:
            clothing_hint = ", ".join(garment_terms[:2])
        if light_terms:
            lighting_hint = ", ".join(light_terms[:2])

    initial_posture = f"Arriving quietly on foot at {current_location}"
    return SleepWorldState(
        current_location=current_location,
        current_posture=initial_posture,
        active_light_source=lighting_hint,
        used_sensory_motifs=[],
        clothing_worn=clothing_hint,
        time_of_night=time_of_night,
        weather=weather,
        lighting=lighting_hint,
        last_physical_position=initial_posture,
    )


def _derive_canonical_timeframe(
    *,
    existing_timeframe: str | None = None,
    fact_pack: FactPack | None = None,
    fact_sheet: FactSheet | None = None,
    historical_card: HistoricalCard | None = None,
    verified_timeline: Sequence[StoryBibleTimelineEntry] = (),
    era_and_setting: str = "",
) -> str:
    """Deriva `canonical_timeframe` cubriendo TODOS los años verificados (BC y modernos) sin recortar fechas válidas."""
    year_candidates: list[int] = []

    def _collect(text: str | None) -> None:
        if text:
            year_candidates.extend(extract_signed_years(text))

    _collect(existing_timeframe)
    for entry in verified_timeline:
        _collect(entry.date)
        _collect(entry.event)

    if fact_pack is not None:
        _collect(fact_pack.verified_summary)
        for entry in fact_pack.verified_timeline:
            _collect(entry.date)
            _collect(entry.event)
        for fact in fact_pack.key_facts:
            _collect(fact)

    if fact_sheet is not None:
        _collect(fact_sheet.real_year)
        for entry in fact_sheet.verified_timeline:
            _collect(entry.date)
            _collect(entry.event)
        for entry in fact_sheet.key_dates:
            _collect(entry.date)
            _collect(entry.event)

    if historical_card is not None:
        _collect(historical_card.real_year)
        _collect(historical_card.exact_period)
        for entry in historical_card.verified_timeline:
            _collect(entry.date)
            _collect(entry.event)
        for entry in historical_card.key_dates:
            _collect(entry.date)
            _collect(entry.event)

    _collect(era_and_setting)

    if year_candidates:
        min_y, max_y = min(year_candidates), max(year_candidates)
        if min_y == max_y:
            return _format_signed_year(min_y)
        return f"{_format_signed_year(min_y)}-{_format_signed_year(max_y)}"

    return (
        (existing_timeframe or "").strip()
        or (fact_sheet.real_year.strip() if fact_sheet and fact_sheet.real_year else "")
        or (historical_card.exact_period.strip() if historical_card else "")
        or era_and_setting.strip()
    )


def build_story_bible_from_blueprint(
    blueprint: ScriptBlueprint,
    historical_card: HistoricalCard | None = None,
    *,
    fact_pack: FactPack | None = None,
) -> StoryBible:
    """Construye o normaliza la `StoryBible` bloqueada (Single Source of Truth) para `archive_documentary`."""
    fs = blueprint.fact_sheet

    if blueprint.story_bible is not None:
        sb = blueprint.story_bible
        entities = list(sb.canonical_entities)
        seen_ent = {e.strip().casefold() for e in entities if e.strip()}
        if sb.canonical_subject.strip().casefold() not in seen_ent:
            entities.insert(0, sb.canonical_subject.strip())
            seen_ent.add(sb.canonical_subject.strip().casefold())
        outline_items = list(sb.scene_outline)
        covered_indices = {item.scene_index for item in outline_items}
        for blk in blueprint.blocks:
            if blk.block_index not in covered_indices:
                outline_items.append(
                    StoryBibleSceneOutlineItem(
                        scene_index=blk.block_index,
                        scene_title=blk.title,
                        narrative_focus="; ".join(b.strip() for b in blk.beats if b.strip()) or blk.title,
                        primary_milestone_date=None,
                        primary_milestone=None,
                    )
                )
        outline_items.sort(key=lambda item: item.scene_index)
        # Evitar hitos duplicados asignados a dos escenas distintas
        seen_milestones: set[tuple[str, str]] = set()
        deduped_outline: list[StoryBibleSceneOutlineItem] = []
        for item in outline_items:
            if item.primary_milestone_date or item.primary_milestone:
                key = (
                    (item.primary_milestone_date or "").strip().casefold(),
                    (item.primary_milestone or "").strip().casefold(),
                )
                if key in seen_milestones:
                    item = item.model_copy(
                        update={"primary_milestone_date": None, "primary_milestone": None}
                    )
                else:
                    seen_milestones.add(key)
            deduped_outline.append(item)

        # Expandir canonical_timeframe automáticamente con TODOS los años verificados del fact_pack
        derived_tf = (
            _derive_canonical_timeframe(
                existing_timeframe=sb.canonical_timeframe,
                fact_pack=fact_pack,
                fact_sheet=fs,
                historical_card=historical_card,
                verified_timeline=sb.verified_timeline,
                era_and_setting=blueprint.era_and_setting,
            )
            if fact_pack is not None
            else sb.canonical_timeframe
        )
        normalized_sb, _ = normalize_story_bible_outline(
            sb.model_copy(
                update={
                    "canonical_timeframe": derived_tf or sb.canonical_timeframe,
                    "canonical_entities": entities,
                    "scene_outline": deduped_outline,
                }
            ),
            blueprint=blueprint,
        )
        return normalized_sb

    canonical_subject = (
        (fs.canonical_subject or "").strip()
        or (historical_card.canonical_subject.strip() if historical_card and historical_card.canonical_subject else "")
        or blueprint.working_topic.strip()
    )
    canonical_location = (
        (fs.real_location or "").strip()
        or (fs.exact_location or "").strip()
        or (historical_card.real_location.strip() if historical_card and historical_card.real_location else "")
        or (historical_card.specific_location.strip() if historical_card else "")
        or blueprint.era_and_setting.strip()
    )

    # Recopilar hitos cronológicos (FactPack + FactSheet + HistoricalCard)
    raw_timeline = list(fs.verified_timeline or fs.key_dates)
    if not raw_timeline and historical_card is not None:
        raw_timeline = list(historical_card.verified_timeline or historical_card.key_dates)
    if fact_pack is not None and fact_pack.verified_timeline:
        raw_timeline.extend(fact_pack.verified_timeline)

    verified_timeline: list[StoryBibleTimelineEntry] = []
    seen_tl: set[tuple[str, str]] = set()
    seen_tl_year_norms: list[tuple[int, str]] = []
    for item in raw_timeline:
        d_clean = item.date.strip()
        e_clean = item.event.strip()
        if not d_clean or not e_clean:
            continue
        # Descartar fragmentos obviamente truncados de Wikipedia (ej. "in association with genealogist Colleen M.")
        if re.search(r"\b[A-Z]\.$", e_clean) and len(e_clean.split()) >= 8:
            continue
        pair = (d_clean.casefold(), e_clean.casefold())
        if pair in seen_tl:
            continue
        ev_norm = _normalize_sentence(e_clean)
        entry_years = extract_signed_years(d_clean) or extract_signed_years(e_clean)
        primary_yr = entry_years[0] if entry_years else 99999
        # Evitar duplicados del mismo año con descripción muy parecida
        if primary_yr != 99999 and any(
            prev_yr == primary_yr and difflib.SequenceMatcher(None, ev_norm, prev_ev).ratio() >= 0.50
            for prev_yr, prev_ev in seen_tl_year_norms
        ):
            continue
        seen_tl.add(pair)
        seen_tl_year_norms.append((primary_yr, ev_norm))
        verified_timeline.append(StoryBibleTimelineEntry(date=d_clean, event=e_clean))

    verified_timeline.sort(
        key=lambda tl: (extract_signed_years(tl.date) or extract_signed_years(tl.event) or [99999])[0]
    )
    max_tl = max(6, len(blueprint.blocks))
    if len(verified_timeline) > max_tl:
        verified_timeline = verified_timeline[:max_tl]

    # Determinar canonical_timeframe desde TODOS los años verificados (BC y AD)
    canonical_timeframe = _derive_canonical_timeframe(
        fact_pack=fact_pack,
        fact_sheet=fs,
        historical_card=historical_card,
        verified_timeline=verified_timeline,
        era_and_setting=blueprint.era_and_setting,
    )

    if not verified_timeline:
        verified_timeline = [
            StoryBibleTimelineEntry(date=canonical_timeframe, event=canonical_subject)
        ]

    # Entidades canónicas permitidas
    raw_entities: list[str] = [canonical_subject]
    raw_entities.extend(fs.key_people)
    raw_entities.extend(e.name for e in fs.entities)
    if historical_card is not None:
        raw_entities.extend(historical_card.key_people)
        raw_entities.extend(e.name for e in historical_card.real_entities)
    raw_entities.append(canonical_location)

    canonical_entities: list[str] = []
    seen_entities: set[str] = set()
    for ent in raw_entities:
        cleaned = ent.strip()
        if cleaned and cleaned.casefold() not in seen_entities:
            seen_entities.add(cleaned.casefold())
            canonical_entities.append(cleaned)

    # Plan escena por escena desde los bloques del blueprint (cada hito a lo sumo a UNA escena,
    # emparejado por año/contenido real del bloque en lugar de zip ciego por índice)
    scene_outline: list[StoryBibleSceneOutlineItem] = []
    used_tl_indices: set[int] = set()
    for blk in blueprint.blocks:
        focus = "; ".join(b.strip() for b in blk.beats if b.strip()) or blk.title
        blk_text = " ".join([blk.title, *blk.beats, *blk.exclusive_facts])
        blk_years = set(extract_signed_years(blk_text))
        blk_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", blk_text)}

        best_tl_idx: int | None = None
        best_score = 0
        for tl_idx, tl_entry in enumerate(verified_timeline):
            if tl_idx in used_tl_indices:
                continue
            tl_years = set(extract_signed_years(f"{tl_entry.date} {tl_entry.event}"))
            tl_words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", tl_entry.event)}
            score = 0
            if blk_years and tl_years and (blk_years & tl_years):
                score += 10
            score += len(blk_words & tl_words)
            if score > best_score:
                best_score = score
                best_tl_idx = tl_idx

        tl_item: StoryBibleTimelineEntry | None = None
        if best_tl_idx is not None and best_score >= 2:
            used_tl_indices.add(best_tl_idx)
            tl_item = verified_timeline[best_tl_idx]

        is_ancient_episode = any(y < 0 for y in extract_signed_years(canonical_timeframe))
        is_final_blk = blk.block_index >= len(blueprint.blocks)
        effective_blk_years = (
            {y for y in blk_years if y < 1700}
            if (is_ancient_episode and not is_final_blk)
            else blk_years
        )
        inferred_window: str | None = None
        if effective_blk_years:
            y_lo, y_hi = min(effective_blk_years), max(effective_blk_years)
            lo_lbl = f"{abs(y_lo)} BC" if y_lo < 0 else str(y_lo)
            hi_lbl = f"{abs(y_hi)} BC" if y_hi < 0 else str(y_hi)
            inferred_window = lo_lbl if y_lo == y_hi else f"{lo_lbl}–{hi_lbl}"
        elif tl_item is not None:
            tl_yrs = extract_signed_years(tl_item.date)
            if not (is_ancient_episode and not is_final_blk and any(y >= 1700 for y in tl_yrs)):
                inferred_window = tl_item.date

        scene_outline.append(
            StoryBibleSceneOutlineItem(
                scene_index=blk.block_index,
                scene_title=blk.title,
                narrative_focus=focus,
                time_window=inferred_window,
                events_covered=list(blk.exclusive_facts),
                do_not_cover_yet=list(blk.do_not_reveal_yet),
                primary_milestone_date=tl_item.date if tl_item else None,
                primary_milestone=tl_item.event if tl_item else None,
            )
        )

    built_sb = StoryBible(
        canonical_subject=canonical_subject,
        canonical_location=canonical_location,
        canonical_timeframe=canonical_timeframe,
        verified_timeline=verified_timeline,
        canonical_entities=canonical_entities,
        scene_outline=scene_outline,
    )
    normalized_built_sb, _ = normalize_story_bible_outline(built_sb, blueprint=blueprint)
    return normalized_built_sb


def _resolve_scene_outline_item_json(story_bible: StoryBible | None, scene_index: int) -> str:
    """Devuelve el JSON del ítem de `story_bible.scene_outline` correspondiente al índice dado."""
    if story_bible is None or not story_bible.scene_outline:
        return "(no scene_outline item)"
    for item in story_bible.scene_outline:
        if item.scene_index == scene_index:
            return json.dumps(item.model_dump(), ensure_ascii=False, indent=2)
    fallback = story_bible.scene_outline[min(max(0, scene_index - 1), len(story_bible.scene_outline) - 1)]
    return json.dumps(fallback.model_dump(), ensure_ascii=False, indent=2)


def _sync_story_bible_into_fact_sheet(fact_sheet: FactSheet, story_bible: StoryBible) -> FactSheet:
    """Sincroniza `story_bible.verified_timeline` y campos canónicos hacia `fact_sheet` para tarjetas visuales."""
    tl_dates = [FactSheetDate(date=item.date, event=item.event) for item in story_bible.verified_timeline]
    return fact_sheet.model_copy(
        update={
            "canonical_subject": story_bible.canonical_subject,
            "real_location": fact_sheet.real_location or story_bible.canonical_location,
            "verified_timeline": tl_dates or fact_sheet.verified_timeline,
            "key_dates": tl_dates or fact_sheet.key_dates,
        }
    )


def _collect_allowed_proper_nouns(
    blueprint: ScriptBlueprint | None,
    historical_card: HistoricalCard | None,
) -> list[str]:
    """Recopila nombres propios verificados que pueden contener diacríticos legítimos (ej. Niterói)."""
    nouns: list[str] = []
    if blueprint is not None:
        nouns.append(blueprint.working_topic)
        nouns.append(blueprint.era_and_setting)
        if blueprint.sleep_scene_bible is not None:
            nouns.append(blueprint.sleep_scene_bible.historical_setting)
        fs = blueprint.fact_sheet
        for val in (fs.canonical_subject, fs.real_location, fs.exact_location):
            if val:
                nouns.append(val)
        nouns.extend(fs.key_people)
        nouns.extend(e.name for e in fs.entities)
    if historical_card is not None:
        for val in (
            historical_card.canonical_subject,
            historical_card.real_location,
            historical_card.specific_location,
        ):
            if val:
                nouns.append(val)
        nouns.extend(historical_card.key_people)
        nouns.extend(e.name for e in historical_card.real_entities)
    return nouns


@dataclass(frozen=True, slots=True)
class DuplicateParagraph:
    """Párrafo casi duplicado respecto de otro párrafo anterior."""

    block_index: int
    text: str
    origin_block_index: int
    origin_text: str
    score: float


@dataclass(frozen=True, slots=True)
class ConsecutiveParagraphOverlap:
    """Solapamiento alto de n-gramas o frases repetidas entre párrafos consecutivos."""

    block_index: int
    prev_block_index: int
    repeated_phrases: tuple[str, ...]
    similarity: float
    quote: str


def _content_ngram_set(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    if len(tokens) < size:
        return set()
    grams: set[tuple[str, ...]] = set()
    for i in range(len(tokens) - size + 1):
        gram = tuple(tokens[i : i + size])
        content_hits = sum(1 for tok in gram if (len(tok) >= 3 or tok.isdigit()) and tok not in _DEDUP_STOPWORDS)
        if content_hits >= 2:
            grams.add(gram)
    return grams


def detect_consecutive_paragraph_overlaps(
    blocks: Sequence[GeneratedBlockRecord],
    *,
    ngram_size: int = CONSECUTIVE_PARAGRAPH_NGRAM_SIZE,
    similarity_threshold: float = CONSECUTIVE_PARAGRAPH_SIMILARITY_THRESHOLD,
    min_shared_ngrams: int = CONSECUTIVE_PARAGRAPH_MIN_SHARED_NGRAMS,
    min_words: int = CONSECUTIVE_PARAGRAPH_MIN_WORDS,
) -> list[ConsecutiveParagraphOverlap]:
    """Detecta solapamiento alto de n-gramas o frases repetidas entre párrafos consecutivos (intra o inter bloque)."""
    timeline: list[tuple[int, str]] = []
    for block in blocks:
        for para in split_paragraphs_for_dedup(block.narration_text):
            if _word_count(para) >= min_words:
                timeline.append((block.block_index, para))

    overlaps: list[ConsecutiveParagraphOverlap] = []
    for (prev_blk, prev_para), (curr_blk, curr_para) in zip(timeline, timeline[1:]):
        prev_4 = _content_ngram_set(prev_para, ngram_size)
        curr_4 = _content_ngram_set(curr_para, ngram_size)
        shared_4 = sorted(" ".join(g) for g in (prev_4 & curr_4))

        sim = paragraph_ngram_similarity(prev_para, curr_para, ngram_size=PARAGRAPH_NGRAM_SIZE)
        if len(shared_4) >= min_shared_ngrams or sim >= similarity_threshold:
            repeated = tuple(shared_4[:4])
            quote = "; ".join(repeated) if repeated else curr_para[:180]
            overlaps.append(
                ConsecutiveParagraphOverlap(
                    block_index=curr_blk,
                    prev_block_index=prev_blk,
                    repeated_phrases=repeated,
                    similarity=sim,
                    quote=quote[:220],
                )
            )
    return overlaps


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


def _consecutive_blocks_share_year_and_subtopic(
    prev_blk: BlueprintBlock,
    curr_blk: BlueprintBlock,
    *,
    subject_tokens: set[str] | None = None,
) -> bool:
    """Detecta si dos bloques consecutivos comparten el mismo año eje y el mismo subtema principal."""
    prev_text = " ".join([prev_blk.title, *prev_blk.beats, *prev_blk.exclusive_facts])
    curr_text = " ".join([curr_blk.title, *curr_blk.beats, *curr_blk.exclusive_facts])
    prev_years = extract_signed_years(prev_text)
    curr_years = extract_signed_years(curr_text)
    if not prev_years or not curr_years:
        return False
    # Año eje: primer año mencionado en título o beats de cada bloque
    prev_axis = extract_signed_years(prev_blk.title) or prev_years[:1]
    curr_axis = extract_signed_years(curr_blk.title) or curr_years[:1]
    if not (set(prev_axis) & set(curr_axis)):
        return False

    stop = _TITLE_STOPWORDS | {
        "that", "this", "with", "from", "were", "have", "been", "into", "their", "about",
        "after", "before", "around", "same", "time", "found", "case", "later", "also",
        "which", "when", "where", "there", "these", "those", "some", "more", "other",
        "record", "records", "investigation", "mystery", "remains", "unsolved",
    } | (subject_tokens or set())
    prev_kw = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", prev_text) if w.lower() not in stop}
    curr_kw = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", curr_text) if w.lower() not in stop}
    if not prev_kw or not curr_kw:
        return False
    shared = prev_kw & curr_kw
    min_len = min(len(prev_kw), len(curr_kw))
    return len(shared) >= 2 and (len(shared) / max(1, min_len)) >= 0.35


def _merge_consecutive_blueprint_blocks(
    prev_blk: BlueprintBlock,
    curr_blk: BlueprintBlock,
) -> BlueprintBlock:
    """Fusiona dos bloques consecutivos que comparten mismo año eje y subtema principal."""
    merged_beats: list[str] = list(prev_blk.beats)
    seen_beats = {_normalize_sentence(b) for b in merged_beats}
    for beat in curr_blk.beats:
        norm = _normalize_sentence(beat)
        if norm and norm not in seen_beats:
            seen_beats.add(norm)
            merged_beats.append(beat)

    merged_facts: list[str] = list(prev_blk.exclusive_facts)
    seen_facts = {_normalize_sentence(f) for f in merged_facts}
    for fact in curr_blk.exclusive_facts:
        norm = _normalize_sentence(fact)
        if norm and norm not in seen_facts:
            seen_facts.add(norm)
            merged_facts.append(fact)

    merged_reserved: list[str] = list(prev_blk.do_not_reveal_yet)
    seen_res = {_normalize_sentence(r) for r in merged_reserved}
    for item in curr_blk.do_not_reveal_yet:
        norm = _normalize_sentence(item)
        if norm and norm not in seen_res:
            seen_res.add(norm)
            merged_reserved.append(item)

    chosen_title = prev_blk.title
    if (
        is_unnatural_or_ungrammatical_chapter_title(prev_blk.title) is not None
        and is_unnatural_or_ungrammatical_chapter_title(curr_blk.title) is None
    ):
        chosen_title = curr_blk.title

    return prev_blk.model_copy(
        update={
            "title": chosen_title,
            "target_words": prev_blk.target_words + curr_blk.target_words,
            "beats": merged_beats[:6],
            "exclusive_facts": merged_facts,
            "do_not_reveal_yet": merged_reserved[:4],
        }
    )


def sanitize_blueprint_blocks(blueprint: ScriptBlueprint) -> ScriptBlueprint:
    """Elimina bloques duplicados o meta ('Visual Anchors') y fusiona bloques consecutivos con mismo año eje y subtema."""
    if len(blueprint.blocks) <= 1:
        return blueprint

    original_total_words = sum(blk.target_words for blk in blueprint.blocks)
    non_meta = [
        blk for blk in blueprint.blocks if not _BOGUS_META_BLOCK_TITLE_RE.search(blk.title)
    ]
    candidates = non_meta if non_meta else list(blueprint.blocks)
    subject_tokens = {
        w.lower()
        for w in re.findall(
            r"[A-Za-zÀ-ÿ]{4,}",
            f"{blueprint.working_topic} {blueprint.fact_sheet.canonical_subject or ''}",
        )
    }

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
        # Fusionar bloques consecutivos que compartan el mismo año eje y el mismo subtema principal
        if unique_blocks and _consecutive_blocks_share_year_and_subtopic(
            unique_blocks[-1],
            blk,
            subject_tokens=subject_tokens,
        ):
            unique_blocks[-1] = _merge_consecutive_blueprint_blocks(unique_blocks[-1], blk)
            seen_beats_texts[-1] = " ".join(unique_blocks[-1].beats)
            continue
        if norm_title:
            seen_titles.add(norm_title)
        seen_beats_texts.append(beats_joined)
        unique_blocks.append(blk)

    if len(unique_blocks) == len(blueprint.blocks):
        return blueprint

    per_block_words = max(50, round(original_total_words / max(1, len(unique_blocks))))
    reindexed = [
        blk.model_copy(update={"block_index": idx, "target_words": max(50, min(blk.target_words, per_block_words))})
        for idx, blk in enumerate(unique_blocks, start=1)
    ]
    updated_sb = blueprint.story_bible
    if updated_sb is not None and updated_sb.scene_outline:
        new_outline = [
            StoryBibleSceneOutlineItem(
                scene_index=blk.block_index,
                scene_title=blk.title,
                narrative_focus="; ".join(b.strip() for b in blk.beats if b.strip()) or blk.title,
                primary_milestone_date=(
                    updated_sb.scene_outline[blk.block_index - 1].primary_milestone_date
                    if blk.block_index - 1 < len(updated_sb.scene_outline)
                    else None
                ),
                primary_milestone=(
                    updated_sb.scene_outline[blk.block_index - 1].primary_milestone
                    if blk.block_index - 1 < len(updated_sb.scene_outline)
                    else None
                ),
            )
            for blk in reindexed
        ]
        updated_sb = updated_sb.model_copy(update={"scene_outline": new_outline})
    return blueprint.model_copy(update={"blocks": reindexed, "story_bible": updated_sb})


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
                    max_tokens=_estimate_max_tokens(approx_words * 2),
                    **_with_task_type(provider, "prose", f"rewrite_paragraph_scene_{dup.block_index}"),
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


def repair_mixed_language_paragraphs(
    blocks: list[GeneratedBlockRecord],
    *,
    expected_language: str,
    channel_mode: str,
    historical_setting: str,
    allowed_proper_nouns: Sequence[str],
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
) -> tuple[list[GeneratedBlockRecord], int]:
    """Chequeo post-guion de idioma: detecta palabras extranjeras/no-ASCII y corrige el párrafo afectado."""
    logger = get_logger(__name__)
    current = list(blocks)
    repaired_count = 0

    for pos, block in enumerate(current):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", block.narration_text.strip()) if p.strip()]
        if not paragraphs:
            continue
        block_changed = False
        updated_paragraphs: list[str] = []

        for para in paragraphs:
            offenders = detect_foreign_language_and_charset(
                para,
                expected_language=expected_language,
                allowed_proper_nouns=allowed_proper_nouns,
            )
            if not offenders:
                updated_paragraphs.append(para)
                continue

            logger.warning(
                "Bloque %d: detectadas palabras/caracteres fuera de '%s' (%s); corrigiendo párrafo afectado...",
                block.block_index,
                expected_language,
                ", ".join(offenders[:8]),
            )
            approx_words = _word_count(para)
            system_prompt = _render_prompt(
                prompts_root,
                PROMPT_FIX_LANGUAGE_PARAGRAPH,
                language=expected_language,
                channel_mode=channel_mode,
                historical_setting=historical_setting,
                offending_tokens=", ".join(offenders[:10]),
                paragraph_text=para,
            )
            try:
                resp = track(
                    provider.generate(
                        system=system_prompt,
                        prompt=f"Return ONLY the corrected paragraph in {expected_language}.",
                        temperature=min(temperature, 0.2),
                        max_tokens=_estimate_max_tokens(approx_words * 2),
                        **_with_task_type(provider, "prose", f"fix_language_scene_{block.block_index}"),
                    )
                )
            except Exception as exc:
                logger.warning(
                    "Bloque %d: error al corregir párrafo con mezcla de idioma (%s); se conserva original.",
                    block.block_index,
                    exc,
                )
                updated_paragraphs.append(para)
                continue

            if not isinstance(resp.content, str):
                updated_paragraphs.append(para)
                continue
            new_para = _clean_rewritten_paragraph(resp.content)
            new_words = _word_count(new_para)
            if new_words < max(3, round(approx_words * 0.4)) or new_words > approx_words * 2.5 + 20:
                logger.warning(
                    "Bloque %d: corrección de idioma descartada por longitud (%d vs %d palabras).",
                    block.block_index,
                    new_words,
                    approx_words,
                )
                updated_paragraphs.append(para)
                continue

            remaining = detect_foreign_language_and_charset(
                new_para,
                expected_language=expected_language,
                allowed_proper_nouns=allowed_proper_nouns,
            )
            if remaining:
                logger.warning(
                    "Bloque %d: el párrafo corregido aún contenía tokens fuera de idioma (%s).",
                    block.block_index,
                    ", ".join(remaining[:6]),
                )
                if len(remaining) >= len(offenders):
                    updated_paragraphs.append(para)
                    continue

            updated_paragraphs.append(new_para)
            block_changed = True
            repaired_count += 1

        if block_changed:
            current[pos] = block.model_copy(update={"narration_text": "\n\n".join(updated_paragraphs)})

    return current, repaired_count


def _resolve_protagonist_entity(
    blueprint: ScriptBlueprint | None,
    historical_card: HistoricalCard | None,
    fallback_topic: str,
) -> str:
    """Resuelve la entidad protagonista explícita del episodio para anclar la expansión de bloques."""
    if blueprint is not None:
        fs = blueprint.fact_sheet
        if fs.canonical_subject and fs.canonical_subject.strip():
            return fs.canonical_subject.strip()
        if fs.key_people:
            first_person = next((p.strip() for p in fs.key_people if p and p.strip()), "")
            if first_person:
                return first_person
        if fs.entities:
            first_ent = next((e.name.strip() for e in fs.entities if e.name and e.name.strip()), "")
            if first_ent:
                return first_ent
    if historical_card is not None:
        if historical_card.canonical_subject and historical_card.canonical_subject.strip():
            return historical_card.canonical_subject.strip()
        if historical_card.key_people:
            first_person = next((p.strip() for p in historical_card.key_people if p and p.strip()), "")
            if first_person:
                return first_person
        if historical_card.real_entities:
            first_ent = next((e.name.strip() for e in historical_card.real_entities if e.name and e.name.strip()), "")
            if first_ent:
                return first_ent
    return fallback_topic.strip() or "the main subject"


def _render_topic_lock_note(
    prompts_root: Path,
    *,
    topic: str,
    problems: list[str],
    entities: list[str],
    protagonist_entity: str | None = None,
    missing_keywords: Sequence[str] = (),
    missing_entities: Sequence[str] = (),
    generated_preview: str | None = None,
) -> str:
    preview_clean = re.sub(r"\s+", " ", (generated_preview or "").strip())[:180] or "contenido fuera de tema"
    return _render_prompt(
        prompts_root,
        PROMPT_TOPIC_LOCK_RETRY,
        topic=topic,
        protagonist_entity=(protagonist_entity or topic).strip(),
        generated_preview=preview_clean,
        missing_keywords=", ".join(missing_keywords[:10]) or "n/d",
        missing_entities=", ".join(missing_entities[:10]) or "n/d",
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
            FACT_PACK_FILENAME,
            HISTORICAL_CARD_FILENAME,
            FACT_SHEET_FILENAME,
            SLEEP_SCENE_BIBLE_FILENAME,
            STORY_BIBLE_FILENAME,
            BLUEPRINT_FILENAME,
            BLOCKS_PROGRESS_FILENAME,
            SCRIPT_QA_FILENAME,
            SOURCE_FILENAME,
            SCRIPT_FILENAME,
            SCRIPT_PREFLIGHT_QA_REPORT_FILENAME,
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
    fact_pack: FactPack | None = None,
    fact_sheet: FactSheet | None = None,
    story_bible: StoryBible | None = None,
    verified_quotes: Sequence[str] = (),
    plan_blocks: Sequence[BlueprintBlock] = (),
    environment_lock: EnvironmentLock | None = None,
    expected_language: str | None = None,
    sleep_scene_bible: SleepSceneBible | None = None,
    allowed_proper_nouns: Sequence[str] = (),
    overlap_excluded_entities: Sequence[str] = (),
    scene_fact_plan: dict[int, dict[str, list[str]]] | None = None,
    banned_cliches: Sequence[str] = (),
    banned_names: Sequence[str] = (),
    max_same_starter_ratio: float = 0.40,
) -> list[ScriptQAIssue]:
    """Ejecuta validaciones deterministas de clichés, repetición, anacronismos, perspectiva y tono por modo."""
    mode = normalize_channel_mode(channel_mode)
    effective_quotes = list(verified_quotes)
    if historical_card is not None and historical_card.verified_quotes:
        effective_quotes.extend(historical_card.verified_quotes)
    plan_by_index = {plan.block_index: plan for plan in plan_blocks}

    issues: list[ScriptQAIssue] = []
    for block in blocks:
        seen_cliches_in_block: set[str] = set()
        for cliche in detect_banned_cliches(block.narration_text):
            seen_cliches_in_block.add(cliche.casefold())
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="ai_cliche",
                    quote=cliche,
                    fix_instruction=(
                        f"Remove the banned cliche '{cliche}' and rewrite the sentence with simple, "
                        "concrete, period-accurate prose without inflated adjectives."
                    ),
                )
            )
        for cfg_cliche in detect_configurable_banned_cliches(
            block.narration_text,
            extra_cliches=banned_cliches,
            language=expected_language,
        ):
            if cfg_cliche.casefold() in seen_cliches_in_block:
                continue
            seen_cliches_in_block.add(cfg_cliche.casefold())
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="ai_cliche",
                    quote=cfg_cliche,
                    fix_instruction=(
                        f"Remove channel-banned cliche '{cfg_cliche}' and replace with fresh, concrete prose."
                    ),
                )
            )
        if expected_language and is_spanish_language(expected_language):
            for en_tok in detect_english_token_leakage_in_spanish(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=en_tok,
                        fix_instruction=(
                            f"Remove leaked English token '{en_tok}' from Spanish narration "
                            "(use Spanish dates like '1250 a. C.' / 'siglo XIII a. C.' and Spanish labels)."
                        ),
                    )
                )
        for banned_name in detect_configurable_banned_names(
            block.narration_text,
            extra_names=banned_names,
        ):
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="tone_mismatch",
                    quote=banned_name,
                    fix_instruction=(
                        f"Remove banned LLM/cliche character name '{banned_name}' and use grounded, "
                        "historically appropriate references instead."
                    ),
                )
            )
        _, err_starter_ratio, min_starter_count = resolve_starter_monotony_thresholds(channel_mode)
        for starter_issue in detect_same_starter_monotony(
            block.narration_text,
            max_ratio=err_starter_ratio,
            min_count=min_starter_count,
            language=expected_language,
        ):
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="tone_mismatch",
                    quote=starter_issue,
                    fix_instruction=(
                        f"Sentence opening monotony in block {block.block_index} ({starter_issue}). "
                        f"Vary sentence structures so no more than {round(err_starter_ratio * 100)}% of sentences start with the same article or word."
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
        for meta_phrase in detect_script_meta_commentary(block.narration_text):
            issues.append(
                ScriptQAIssue(
                    block_index=block.block_index,
                    type="tone_mismatch",
                    quote=meta_phrase,
                    fix_instruction=(
                        f"Remove forbidden script meta-commentary '{meta_phrase}' from narration_text. "
                        "Write direct spoken documentary narration only; never describe what the scene or chapter does."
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
            is_final_block = block.block_index == max((b.block_index for b in blocks), default=block.block_index)
            for wrapup_cliche in detect_premature_wrapup_cliches(
                block.narration_text,
                is_final_scene=is_final_block,
            ):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="ai_cliche",
                        quote=wrapup_cliche,
                        fix_instruction=(
                            f"Remove premature wrap-up conclusion cliché '{wrapup_cliche}' from non-final "
                            f"block {block.block_index}. Save closing reflections strictly for the final scene."
                        ),
                    )
                )
            for prop_dump in detect_documentary_prop_list_dump(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=prop_dump[:120],
                        fix_instruction=(
                            "Rewrite awkward prop/tool/clothing list dump into natural documentary prose; "
                            "integrate material details only when they serve an action, evidence point, or conflict."
                        ),
                    )
                )
            for filler_hit in detect_encyclopedic_filler(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=filler_hit[:140],
                        fix_instruction=(
                            f"Remove generic encyclopedic filler ('{filler_hit}') and replace with concrete "
                            "case facts, documented clues, or open investigative questions from the verified brief."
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
            for unsafe_word in detect_sleep_unsafe_vocabulary(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=unsafe_word,
                        fix_instruction=(
                            f"Remove unsettling/eerie sleep-unsafe word '{unsafe_word}' (banned even when negated, "
                            "such as 'not oppressive') and replace it with warm, grounded, calming sensory imagery."
                        ),
                    )
                )
            for opener_issue in detect_sleep_you_opener_monotony(block.narration_text, max_you_ratio=0.40):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=opener_issue,
                        fix_instruction=(
                            f"{opener_issue}. Keep 'You [verb]' sentence openings to at most 30-40% of sentences "
                            "per scene and avoid consecutive paragraphs starting with 'You step/listen/feel/notice/pause...'; "
                            "alternate with gentle third-person environmental descriptions (the air, distant sounds, moonlight, hearth warmth)."
                        ),
                    )
                )
            for the_noun_issue in detect_sleep_the_noun_opener_monotony(block.narration_text, max_per_paragraph=2):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=the_noun_issue,
                        fix_instruction=(
                            f"{the_noun_issue}. Never start more than two sentences per paragraph with 'The [noun]...'. "
                            "Vary sentence openings using sensory actions, gentle movement, and soft observations."
                        ),
                    )
                )
            for ai_name in detect_sleep_cliche_ai_names(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=ai_name,
                        fix_instruction=(
                            f"Replace cliché AI character name '{ai_name}' with a grounded, era-appropriate name."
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
            for proc_trans in detect_sleep_procedural_transitions(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=proc_trans,
                        fix_instruction=(
                            f"Remove abrupt procedural transition '{proc_trans}' and flow smoothly "
                            "into the next image without mechanical connectors."
                        ),
                    )
                )
            for adj, dist in detect_sleep_sensory_adjective_overuse(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=adj,
                        fix_instruction=(
                            f"Sensory adjective '{adj}' was repeated within {dist} words (< 150 words). "
                            "Vary vocabulary with fresh, concrete sensory phrasing."
                        ),
                    )
                )
            for past_shift in detect_sleep_past_tense_shift(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=past_shift,
                        fix_instruction=(
                            f"Sleep scripts must stay strictly in 2nd-person PRESENT tense ('You step...', 'You notice...'). "
                            f"Rewrite '{past_shift}' in present tense."
                        ),
                    )
                )
            for anaphora_hit in detect_sleep_you_anaphora(block.narration_text, max_consecutive=2):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=anaphora_hit,
                        fix_instruction=(
                            "Do not start more than 2 consecutive sentences with 'You ...'. "
                            "Alternate sensory subjects (light, air, sound, textures, surroundings)."
                        ),
                    )
                )
            for illogic_hit in detect_sleep_physical_illogic(block.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="prop_contradiction",
                        quote=illogic_hit,
                        fix_instruction=(
                            f"Fix physically illogical action ('{illogic_hit}') so every physical gesture "
                            "makes practical sense for the setting."
                        ),
                    )
                )
            effective_tod = (
                sleep_scene_bible.time_of_day
                if sleep_scene_bible is not None
                else (environment_lock.time_of_day if environment_lock is not None else "night")
            )
            if environment_lock is not None:
                for env_err in detect_sleep_environment_contradictions(
                    block.narration_text,
                    sky_visible=environment_lock.sky_visible,
                    weather=environment_lock.weather,
                    time_of_day=effective_tod,
                ):
                    issues.append(
                        ScriptQAIssue(
                            block_index=block.block_index,
                            type="prop_contradiction",
                            quote=env_err,
                            fix_instruction=(
                                f"Contradicts environment_lock/sleep_scene_bible (time_of_day={effective_tod}, "
                                f"weather={environment_lock.weather}, sky_visible={environment_lock.sky_visible}): "
                                f"remove '{env_err}' and keep weather, fauna, sky, and nocturnal lighting 100% consistent."
                            ),
                        )
                    )
            else:
                for daytime_err in detect_sleep_daytime_contradictions(block.narration_text):
                    issues.append(
                        ScriptQAIssue(
                            block_index=block.block_index,
                            type="prop_contradiction",
                            quote=daytime_err,
                            fix_instruction=(
                                f"Contradicts nocturnal time_of_day='{effective_tod}': remove sunrise/daytime phrasing "
                                f"('{daytime_err}') and keep the entire episode at dusk, night, or quiet pre-dawn."
                            ),
                        )
                    )
        if expected_language:
            foreign_hits = detect_foreign_language_and_charset(
                block.narration_text,
                expected_language=expected_language,
                allowed_proper_nouns=allowed_proper_nouns,
            )
            if foreign_hits:
                issues.append(
                    ScriptQAIssue(
                        block_index=block.block_index,
                        type="tone_mismatch",
                        quote=", ".join(foreign_hits[:6]),
                        fix_instruction=(
                            f"Remove non-{expected_language} words/characters ({', '.join(foreign_hits[:6])}) "
                            f"and rewrite strictly in natural {expected_language}."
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

    if mode == "archive_documentary" and blocks:
        for block_pos, repeated_phrase in detect_repeated_stock_phrase_overuse(
            [b.narration_text for b in blocks],
            phrase="unexplained disappearance",
            max_occurrences=1,
        ):
            target_idx = blocks[block_pos - 1].block_index
            issues.append(
                ScriptQAIssue(
                    block_index=target_idx,
                    type="ai_cliche",
                    quote=repeated_phrase,
                    fix_instruction=(
                        f"'{repeated_phrase}' was already used earlier in the script. Never use "
                        "'unexplained disappearance' more than once across the entire documentary."
                    ),
                )
            )
        first_block = blocks[0]
        for generic_open in detect_generic_documentary_opening(first_block.narration_text):
            issues.append(
                ScriptQAIssue(
                    block_index=first_block.block_index,
                    type="tone_mismatch",
                    quote=generic_open,
                    fix_instruction=(
                        f"Remove generic opening cliché '{generic_open}' in the first 10 seconds. "
                        "Open directly with a disturbing verified fact, paradox, or concrete scene."
                    ),
                )
            )
        first_plan = plan_by_index.get(first_block.block_index)
        reserved_for_later = first_plan.do_not_reveal_yet if first_plan is not None else ()
        for spoiler in detect_early_resolution_spoiler(
            first_block.narration_text,
            do_not_reveal_yet=reserved_for_later,
        ):
            issues.append(
                ScriptQAIssue(
                    block_index=first_block.block_index,
                    type="tone_mismatch",
                    quote=spoiler,
                    fix_instruction=(
                        f"Do not spoil the resolution in the first 30 seconds ('{spoiler}'). "
                        "Open with concrete anomalies and verifiable tension without summarizing the outcome."
                    ),
                )
            )
        for contra_pos, debate_quote, def_quote in detect_rhetorical_contradictions(
            [b.narration_text for b in blocks]
        ):
            target_block = blocks[contra_pos - 1].block_index if 1 <= contra_pos <= len(blocks) else blocks[-1].block_index
            issues.append(
                ScriptQAIssue(
                    block_index=target_block,
                    type="prop_contradiction",
                    quote=debate_quote,
                    fix_instruction=(
                        f"Resolve rhetorical contradiction between definitive claim ('{def_quote}') "
                        f"and open-debate claim ('{debate_quote}'). Keep a single consistent factual stance."
                    ),
                )
            )
        prev_block_in_year = False
        for blk in blocks:
            rep_openings = detect_repetitive_in_year_openings(
                blk.narration_text,
                prev_opened_with_in_year=prev_block_in_year,
            )
            if rep_openings:
                issues.append(
                    ScriptQAIssue(
                        block_index=blk.block_index,
                        type="tone_mismatch",
                        quote=" / ".join(rep_openings[:3]),
                        fix_instruction=(
                            f"Remove repetitive 'In [YEAR],' paragraph openings ({', '.join(rep_openings[:3])}). "
                            "Vary paragraph starts with concrete evidence, action, or direct causal transitions."
                        ),
                    )
                )
            prev_block_in_year = paragraph_starts_with_in_year(blk.narration_text)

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
        paragraphs_by_block = [
            (b.block_index, [p.strip() for p in re.split(r"\n\s*\n", b.narration_text) if p.strip()])
            for b in blocks
        ]
        used_imagery_by_block = [(b.block_index, b.used_imagery) for b in blocks]
        for rep_blk, rep_obj, origin_blk in detect_sleep_repeated_objects(
            paragraphs_by_block,
            used_imagery_by_block=used_imagery_by_block,
        ):
            issues.append(
                ScriptQAIssue(
                    block_index=rep_blk,
                    type="continuity_reset",
                    quote=rep_obj,
                    fix_instruction=(
                        f"Do not re-describe '{rep_obj}' (already described in block {origin_blk} or an earlier paragraph). "
                        "Advance smoothly to a new physical stage and new concrete details."
                    ),
                )
            )
        for blk in blocks:
            for intra_jump in detect_sleep_intra_block_scene_jump(blk.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=blk.block_index,
                        type="continuity_reset",
                        quote=intra_jump,
                        fix_instruction=(
                            f"Abrupt scene teleportation inside block {blk.block_index} ('{intra_jump}'). "
                            "Stay within the single continuous setting defined in sleep_scene_bible or narrate "
                            "a gradual physical movement of 2-3 sentences."
                        ),
                    )
                )
        for prev_blk, curr_blk in zip(blocks, blocks[1:]):
            for jump in detect_sleep_abrupt_scene_jump(prev_blk.narration_text, curr_blk.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=curr_blk.block_index,
                        type="continuity_reset",
                        quote=jump,
                        fix_instruction=(
                            f"Abrupt scene jump between block {prev_blk.block_index} and block {curr_blk.block_index} "
                            f"('{jump}'). Add 2-3 gradual physical transition sentences (walking, opening a door, "
                            "crossing a threshold) following location_progression."
                        ),
                    )
                )
            for ws_type, ws_quote, ws_fix in detect_sleep_world_state_contradictions(
                prev_blk.world_state,
                curr_blk.world_state,
                curr_blk.narration_text,
            ):
                issues.append(
                    ScriptQAIssue(
                        block_index=curr_blk.block_index,
                        type=ws_type,  # type: ignore[arg-type]
                        quote=ws_quote,
                        fix_instruction=ws_fix,
                    )
                )
        motif_blocks_data = [
            (
                b.block_index,
                b.narration_text,
                b.world_state.used_sensory_motifs if b.world_state is not None else (),
            )
            for b in blocks
        ]
        for rep_blk, rep_motif, origin_blk in detect_sleep_sensory_motif_repetition(
            motif_blocks_data,
            window_blocks=2,
        ):
            issues.append(
                ScriptQAIssue(
                    block_index=rep_blk,
                    type="continuity_reset",
                    quote=rep_motif,
                    fix_instruction=(
                        f"Remove repeated sensory motif '{rep_motif}' (already used in block {origin_blk}). "
                        "Use fresh sensory details (different texture, sound, warmth, or weight)."
                    ),
                )
            )
        for blk in blocks:
            for syn_hit in detect_sleep_syntactic_monotony(blk.narration_text):
                issues.append(
                    ScriptQAIssue(
                        block_index=blk.block_index,
                        type="tone_mismatch",
                        quote=syn_hit,
                        fix_instruction=(
                            f"Break syntactic monotony in block {blk.block_index} ({syn_hit}): "
                            "mix long enveloping sentences with short gentle pauses and avoid chaining "
                            "identical 'clause + gerund' (, ...ing) endings."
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
        scene_overlap = detect_consecutive_scene_overlap(
            prev_block.narration_text,
            curr_block.narration_text,
            prev_scene_index=prev_block.block_index,
            scene_index=curr_block.block_index,
            excluded_entities=overlap_excluded_entities,
        )
        if scene_overlap is not None and scene_overlap.severity == "blocker":
            sample_grams = ", ".join(scene_overlap.shared_ngrams[:4])
            issues.append(
                ScriptQAIssue(
                    block_index=curr_block.block_index,
                    type="continuity_reset",
                    quote=sample_grams or curr_block.narration_text[:160],
                    fix_instruction=(
                        f"Scene/block {curr_block.block_index} repeats content from block {prev_block.block_index} "
                        f"(n-gram overlap={scene_overlap.overlap_ratio:.2f}, shared={sample_grams}). "
                        "Do not restart the topic from scratch; continue directly from the last 2-3 sentences "
                        "of the previous scene using only new uncovered facts."
                    ),
                )
            )

    if len(blocks) >= 2:
        cont_issues = detect_scene_continuity_or_restart(
            [b.narration_text for b in blocks],
            threshold=0.25,
            excluded_entities=overlap_excluded_entities,
        )
        for ci in cont_issues:
            target_blk_idx = (
                blocks[ci.scene_index - 1].block_index
                if 1 <= ci.scene_index <= len(blocks)
                else blocks[-1].block_index
            )
            forbidden_block = build_forbidden_repeated_facts_block([ci])
            issues.append(
                ScriptQAIssue(
                    block_index=target_blk_idx,
                    type="continuity_reset",
                    quote=(", ".join(ci.repeated_facts[:4]) or ci.reason)[:200],
                    fix_instruction=(
                        f"SCENE_CONTINUITY_OR_RESTART_ERROR: {ci.reason} "
                        f"{forbidden_block}"
                    ),
                )
            )

    for para_overlap in detect_consecutive_paragraph_overlaps(blocks):
        phrases_hint = (
            f" Repeated n-grams: {', '.join(para_overlap.repeated_phrases)}."
            if para_overlap.repeated_phrases
            else ""
        )
        issues.append(
            ScriptQAIssue(
                block_index=para_overlap.block_index,
                type="continuity_reset",
                quote=para_overlap.quote,
                fix_instruction=(
                    f"High overlap (similarity {para_overlap.similarity:.2f}) between consecutive paragraphs "
                    f"with block {para_overlap.prev_block_index}.{phrases_hint} "
                    "Rewrite this block with strictly new assigned facts/stages and zero repeated phrases."
                ),
            )
        )

    for date_blk, date_snippet, origin_blk in detect_date_premise_reintroduction(
        [(b.block_index, b.narration_text) for b in blocks]
    ):
        issues.append(
            ScriptQAIssue(
                block_index=date_blk,
                type="continuity_reset",
                quote=date_snippet,
                fix_instruction=(
                    f"Do not re-open block {date_blk} by re-introducing the same date/premise ('{date_snippet}') "
                    f"already established in block {origin_blk}. Advance directly into new developments."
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
    if mode == "archive_documentary" and len(blocks) >= 3:
        for reg_pos, earlier_year, prev_max_year in detect_chronological_regression(
            [b.narration_text for b in blocks]
        ):
            reg_block_idx = blocks[reg_pos - 1].block_index
            issues.append(
                ScriptQAIssue(
                    block_index=reg_block_idx,
                    type="continuity_reset",
                    quote=f"{earlier_year} after {prev_max_year}",
                    fix_instruction=(
                        f"Block {reg_block_idx} jumps back chronologically to {earlier_year} after "
                        f"earlier scenes already concluded {prev_max_year}. Keep timeline strictly "
                        "chronological or explicitly frame it as a flashback."
                    ),
                )
            )

    if mode == "archive_documentary" and blocks:
        block_texts = [b.narration_text for b in blocks]
        # Detector determinista de oraciones duplicadas (>= 10 palabras, sim >= 0.70, intra-escena y entre escenas)
        for dup_hit in detect_duplicate_sentences_across_scenes(block_texts):
            target_blk_idx = blocks[dup_hit.scene_index - 1].block_index
            issues.append(
                ScriptQAIssue(
                    block_index=target_blk_idx,
                    type="continuity_reset",
                    quote=dup_hit.sentence[:220],
                    fix_instruction=(
                        f"Duplicate sentence (similarity {dup_hit.similarity:.2f} with Scene "
                        f"{dup_hit.origin_scene_index}). Remove or completely rewrite: {dup_hit.sentence!r}"
                    ),
                )
            )
        # Escena 1 debe abrir con hook concreto (prohibido `^In (the )?\d` o definición enciclopédica)
        for weak_msg in detect_scene1_weak_opening(block_texts[0]):
            issues.append(
                ScriptQAIssue(
                    block_index=blocks[0].block_index,
                    type="tone_mismatch",
                    quote=block_texts[0].strip()[:120],
                    fix_instruction=weak_msg,
                )
            )
        # Aperturas enlatadas de reinicio en bloques 2..N ("The year was 1948.", etc.)
        for restart_pos, restart_snippet in detect_canned_restart_openings(block_texts):
            target_blk_idx = blocks[restart_pos - 1].block_index
            issues.append(
                ScriptQAIssue(
                    block_index=target_blk_idx,
                    type="continuity_reset",
                    quote=restart_snippet[:120],
                    fix_instruction=(
                        f"Remove canned restart opening ({restart_snippet!r}) in block {target_blk_idx}. "
                        "Continue directly from where the previous scene ended without restarting the chronology."
                    ),
                )
            )
        # Chequeo rápido de consistencia histórica/temporal en narración y evidence_bullets contra el brief
        brief_corpus = collect_verified_brief_corpus(
            fact_pack=fact_pack,
            fact_sheet=fact_sheet,
            historical_card=historical_card,
            story_bible=story_bible,
        )
        timeline_years = collect_verified_brief_timeline_years(
            fact_pack=fact_pack,
            fact_sheet=fact_sheet,
            historical_card=historical_card,
            story_bible=story_bible,
        )
        for blk in blocks:
            blk_ref_years: list[int] = []
            if scene_fact_plan and blk.block_index in scene_fact_plan:
                for y_lbl in scene_fact_plan[blk.block_index].get("assigned_years", []):
                    blk_ref_years.extend(extract_signed_years(str(y_lbl)))
            for hc_issue in check_historical_temporal_consistency(
                blk.narration_text,
                scene_id=blk.block_index,
                source="narration",
                reference_years=blk_ref_years,
                brief_corpus=brief_corpus,
                timeline_years=timeline_years,
            ):
                issues.append(
                    ScriptQAIssue(
                        block_index=blk.block_index,
                        type="fact_hallucination" if hc_issue.kind == "ungrounded_actor" else "prop_contradiction",
                        quote=hc_issue.quote[:140],
                        fix_instruction=(
                            f"{hc_issue.reason} Keep every employer, institution, geopolitical claim, and date "
                            "strictly grounded in the verified dossier/brief."
                        ),
                    )
                )
            for bullet in blk.evidence_bullets:
                for hc_issue in check_historical_temporal_consistency(
                    bullet,
                    scene_id=blk.block_index,
                    source="evidence_bullet",
                    reference_years=blk_ref_years,
                    brief_corpus=brief_corpus,
                    timeline_years=timeline_years,
                ):
                    issues.append(
                        ScriptQAIssue(
                            block_index=blk.block_index,
                            type="fact_hallucination" if hc_issue.kind == "ungrounded_actor" else "prop_contradiction",
                            quote=hc_issue.quote[:140],
                            fix_instruction=(
                                f"Evidence File bullet violation: {hc_issue.reason} "
                                "Rewrite evidence_bullets strictly from verified brief facts for this scene."
                            ),
                        )
                    )
        # Máximo 2 escenas (excluyendo Escena 1) arrancando con `^In (the )?(\d{1,4}|early|late)` -> WARNING no bloqueante
        for bad_pos, snippet in detect_excessive_in_period_scene_openings(block_texts, max_allowed=2):
            target_blk_idx = blocks[bad_pos - 1].block_index
            get_logger(__name__).warning(
                "QA determinista: bloque %d abre con '%s' superando el límite sugerido de 2 escenas 'In <año/early/late>' (warning no bloqueante).",
                target_blk_idx,
                snippet,
            )
        # Fuga de alcance (scope_leak): solo bloquea si Escena 1 spoilea > 2 años de escenas futuras; mención aislada = WARNING
        if scene_fact_plan:
            scene_assigned_years = {
                sid: entry.get("assigned_years", [])
                for sid, entry in scene_fact_plan.items()
            }
            for blk in blocks:
                leaks = detect_scene_scope_leak(
                    blk.narration_text,
                    scene_index=blk.block_index,
                    scene_assigned_years=scene_assigned_years,
                )
                if blk.block_index == 1 and len(leaks) > 2:
                    for leak in leaks:
                        issues.append(
                            ScriptQAIssue(
                                block_index=blk.block_index,
                                type="continuity_reset",
                                quote=leak.leaked_year,
                                fix_instruction=leak.reason,
                            )
                        )
                elif leaks:
                    get_logger(__name__).warning(
                        "QA determinista: bloque %d menciona año(s) de escena futura (%s) sin duplicar hechos (warning no bloqueante).",
                        blk.block_index,
                        ", ".join(lk.leaked_year for lk in leaks[:4]),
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


def _clean_llm_narration(text: str, *, language: str | None) -> str:
    """Limpia la narración devuelta por el LLM en una reescritura de escena.

    En español unifica las citas en comillas dobles antes de sanitizar, porque `sanitize_text_for_tts`
    borra las comillas simples y convertiría el diálogo directo en narración. Conserva las etiquetas de segunda
    voz (`[VOZ_FEMENINA]`), que el sanitizador trataría como acotaciones.
    """
    if is_spanish_language(language):
        # Primero las etiquetas: `"[VOZ_FEMENINA]"` parece una cita cerrada para el normalizador de comillas.
        text = normalize_spanish_dialogue_quotes(normalize_dialogue_voice_tags(text))
    text, voice_tags = protect_dialogue_voice_tags(text)
    return restore_dialogue_voice_tags(sanitize_text_for_tts(text).strip() or text.strip(), voice_tags)


def fix_confession_script(
    script: ScriptDocument, channel_mode: str | None, cast_bible: CastBible | None
) -> ScriptDocument:
    """Gancho único y correcciones de coherencia que no necesitan LLM, en `confesiones_venganza` en español."""
    script = enforce_single_confession_hook(script, channel_mode)
    if normalize_channel_mode(channel_mode) != "confesiones_venganza" or not is_spanish_language(script.language):
        return script
    fixed = apply_confession_coherence_fixes(script, cast_bible)
    changed = [new.scene_id for new, old in zip(fixed.scenes, script.scenes) if new != old]
    if changed or fixed.title != script.title:
        get_logger(__name__).info("Coherencia corregida sin LLM (escenas %s, título %r).", changed, fixed.title)
    return fixed


def enforce_single_confession_hook(script: ScriptDocument, channel_mode: str | None) -> ScriptDocument:
    """En `confesiones_venganza`, garantiza que la Escena 1 plantee la pregunta de apertura una sola vez y que no
    termine en una cita, que el TTS leería como pregunta."""
    if channel_mode != "confesiones_venganza" or not script.scenes:
        return script
    first = script.scenes[0]
    deduped = dedupe_confession_opening_hook(first.narration_text, title=script.title)
    fixed = move_hook_quote_out_of_question(deduped) if is_spanish_language(script.language) else deduped
    if fixed == first.narration_text:
        return script
    if deduped != first.narration_text:
        get_logger(__name__).info("Escena %d: gancho inicial repetido eliminado de la narración.", first.scene_id)
    if fixed != deduped:
        get_logger(__name__).info("Escena %d: cita separada de la pregunta de apertura para el TTS.", first.scene_id)
    return script.model_copy(
        update={"scenes": [first.model_copy(update={"narration_text": fixed}), *script.scenes[1:]]}
    )


def sanitize_script_document(script: ScriptDocument) -> ScriptDocument:
    """Sanitizador determinístico obligatorio post-LLM sobre todo texto visible/narrado de `02_script.json`.

    - Elimina todo formato Markdown (`*`, `**`, `_`, `__`, `` ` ``, `#`, `>`, `[texto](url)`) en título,
      títulos de capítulo, narración y `evidence_bullets`.
    - Mantiene años y fechas en dígitos normales (`1940`, `June 5, 1947`) para `display_text`.
    - En español, unifica las citas de la narración en comillas dobles.
    - Conserva en la narración las etiquetas de segunda voz hasta el segmentador de TTS.
    """
    lang = script.language
    clean_title = sanitize_display_text(script.title, language=lang, drop_heading_lines=False) or script.title.strip()
    cleaned_scenes: list[Scene] = []
    for sc in script.scenes:
        # Antes de sanitizar: `sanitize_display_text` borra las comillas simples y el diálogo se perdería.
        narration = (
            normalize_spanish_dialogue_quotes(sc.narration_text) if is_spanish_language(lang) else sc.narration_text
        )
        narration, voice_tags = protect_dialogue_voice_tags(narration)
        clean_narration = restore_dialogue_voice_tags(
            sanitize_display_text(narration, language=lang, drop_heading_lines=True) or narration.strip(),
            voice_tags,
        )
        clean_chapter = (
            sanitize_display_text(sc.chapter_title, language=lang, drop_heading_lines=False) or None
            if sc.chapter_title
            else None
        )
        clean_bullets = [
            cleaned_b
            for raw_b in sc.evidence_bullets
            if (cleaned_b := sanitize_display_text(raw_b, language=lang, drop_heading_lines=False))
        ]
        cleaned_scenes.append(
            sc.model_copy(
                update={
                    "chapter_title": clean_chapter,
                    "narration_text": clean_narration,
                    "evidence_bullets": clean_bullets,
                }
            )
        )
    return script.model_copy(update={"title": clean_title, "scenes": cleaned_scenes})


def _extract_dominant_same_era_bounds(
    years: Sequence[int],
    *,
    preferred_era: str | None = None,
) -> tuple[int, int] | None:
    """Devuelve `(lo, hi)` del grupo predominante de la misma era (BC < 0 o AD > 0), evitando rangos `BC–AD`."""
    if not years:
        return None
    bc_years = sorted({y for y in years if y < 0})
    ad_years = sorted({y for y in years if y > 0})
    if bc_years and not ad_years:
        return (bc_years[0], bc_years[-1])
    if ad_years and not bc_years:
        return (ad_years[0], ad_years[-1])
    if bc_years and ad_years:
        # Nunca mezclar BC con AD en un mismo rango; elegir la era predominante
        if len(bc_years) > len(ad_years):
            return (bc_years[0], bc_years[-1])
        if len(ad_years) > len(bc_years):
            return (ad_years[0], ad_years[-1])
        if preferred_era == "BC":
            return (bc_years[0], bc_years[-1])
        return (ad_years[0], ad_years[-1])
    return None


def derive_scene_date_from_own_context(
    narration_text: str,
    *,
    outline_item: Any | None = None,
    default_era: str | None = None,
    is_epilogue: bool = False,
    language: str = "en",
) -> tuple[str | None, str | None]:
    """Deriva `(primary_year, date_label)` EXCLUSIVAMENTE desde el `time_window` propio de la escena
    y el consenso de años reales en su `narration_text` (ignorando códigos con `/` y outliers de otra era).

    Nunca arrastra fechas de otra escena ni forma rangos absurdos `BC–AD`.
    """
    raw_tw = str(getattr(outline_item, "time_window", None) or "").strip() if outline_item is not None else ""
    raw_pmd = str(getattr(outline_item, "primary_milestone_date", None) or "").strip() if outline_item is not None else ""
    item_is_epilogue = is_epilogue or bool(
        outline_item is not None
        and (bool(getattr(outline_item, "is_epilogue", False)) or bool(getattr(outline_item, "open_end", False)))
    )
    eff_era = infer_default_era(raw_tw, raw_pmd, narration_text) or default_era

    narr_years = parse_year_mentions(
        narration_text or "",
        default_era=eff_era,
        exclude_contextual_mentions=True,
    )
    narr_bounds = _extract_dominant_same_era_bounds(narr_years, preferred_era=eff_era)

    if item_is_epilogue:
        # En epílogos: preferir el rango predominante de la narración (sin mezclar BC–AD),
        # o el `time_window` limpio del epílogo (ej. `1180 BC+` / `1180 a. C.+`), o etiqueta de legado.
        if narr_bounds is not None:
            label = format_signed_year_range(narr_bounds[0], narr_bounds[1], language=language)
            return label, label
        if raw_tw and not _has_fake_code_year_in_date_field(raw_tw, narration_text):
            tw_b = parse_time_window(raw_tw, default_era=eff_era)
            if tw_b is None or not (tw_b[0] < 0 < tw_b[1]):
                return raw_tw, raw_tw
        epilogue_label = "Secuelas y legado" if is_spanish_language(language) else "Aftermath & Legacy"
        return epilogue_label, epilogue_label

    # Escena no-epílogo: priorizar `time_window` propio sobre `primary_milestone_date`,
    # y si la narración tiene un consenso de años claro en la misma era que contradice una fecha vieja,
    # usar el rango real de la narración.
    candidate_raw = raw_tw or raw_pmd
    cand_bounds = parse_time_window(candidate_raw, default_era=eff_era) if candidate_raw else None
    if cand_bounds is not None and cand_bounds[0] < 0 < cand_bounds[1]:
        cand_bounds = None

    if cand_bounds is not None and narr_bounds is not None:
        # Si la narración cae dentro de la ventana (o coincide con ella), mantener el formato limpio de la ventana
        same_era = (cand_bounds[0] < 0 and narr_bounds[0] < 0) or (cand_bounds[0] > 0 and narr_bounds[0] > 0)
        if same_era and cand_bounds[0] <= narr_bounds[0] and narr_bounds[1] <= cand_bounds[1]:
            label = format_signed_year_range(cand_bounds[0], cand_bounds[1], language=language)
            return label, label
        # Si la narración contradice completamente la fecha del outline (desfase de índice o reparación),
        # derivar desde el consenso real de `narration_text`
        label = format_signed_year_range(narr_bounds[0], narr_bounds[1], language=language)
        return label, label

    if narr_bounds is not None:
        label = format_signed_year_range(narr_bounds[0], narr_bounds[1], language=language)
        return label, label

    if cand_bounds is not None:
        label = format_signed_year_range(cand_bounds[0], cand_bounds[1], language=language)
        return label, label

    if candidate_raw and not _has_fake_code_year_in_date_field(candidate_raw, narration_text):
        return candidate_raw, candidate_raw
    return None, None


def _assemble_script_document(
    *,
    job_id: str,
    channel_cfg: ChannelConfig,
    blueprint: ScriptBlueprint,
    blocks: list[GeneratedBlockRecord],
    target_duration_sec: int,
    test_mode: bool,
    requested_topic: str | None = None,
) -> ScriptDocument:
    """Ensambla `02_script.json` desde los bloques verificados y `visual_anchors` sin reescribir prosa."""
    anchors = blueprint.visual_anchors
    pause_ms = 800 if blueprint.tone_profile == "calm_sleep" else 600
    scenes: list[Scene] = []
    scene_id = 1
    anchor_idx = 0

    plan_by_index = {plan.block_index: plan for plan in blueprint.blocks}
    sleep_bible = blueprint.sleep_scene_bible
    total_blocks_count = max(1, len(blocks))

    keep_one_scene_per_block = (
        test_mode
        or (
            channel_cfg.script.max_scenes is not None
            and channel_cfg.script.max_scenes <= CHAPTER_LEVEL_MAX_SCENES_CAP
        )
    )

    for blk_pos, block in enumerate(blocks):
        if keep_one_scene_per_block:
            segments = [block.narration_text.strip()]
        else:
            segments = _split_text_into_chunks(block.narration_text, max_words=130)
            if not segments:
                segments = [block.narration_text.strip()]

        plan_block = plan_by_index.get(block.block_index)
        mood = (
            plan_block.visual_mood
            if plan_block is not None and plan_block.visual_mood
            else _PURPOSE_MOOD_MAP.get(
                (blueprint.tone_profile, block.purpose),
                "calm" if blueprint.tone_profile == "calm_sleep" else "mysterious",
            )
        )

        for seg_idx, segment_text in enumerate(segments):
            cleaned = _clean_llm_narration(segment_text, language=channel_cfg.language)
            if not cleaned:
                continue
            block_primary_year: str | None = None
            block_date_label: str | None = None
            if blueprint.story_bible is not None and blueprint.story_bible.scene_outline:
                outline_item = next(
                    (
                        item
                        for item in blueprint.story_bible.scene_outline
                        if item.scene_index == block.block_index
                    ),
                    None,
                )
                if outline_item is None and block.title:
                    b_title_low = block.title.strip().casefold()
                    outline_item = next(
                        (
                            item
                            for item in blueprint.story_bible.scene_outline
                            if item.scene_title.strip().casefold() == b_title_low
                        ),
                        None,
                    )
                sb_default_era = infer_default_era(
                    blueprint.story_bible.canonical_timeframe,
                    blueprint.era_and_setting,
                )
                blk_is_epilogue = (
                    blk_pos == total_blocks_count - 1
                    and (
                        block.purpose in {"reflection_outro", "aftermath"}
                        or bool(
                            outline_item is not None
                            and (
                                bool(getattr(outline_item, "is_epilogue", False))
                                or bool(getattr(outline_item, "open_end", False))
                            )
                        )
                    )
                )
                if outline_item is not None:
                    block_primary_year, block_date_label = derive_scene_date_from_own_context(
                        cleaned,
                        outline_item=outline_item,
                        default_era=sb_default_era,
                        is_epilogue=blk_is_epilogue,
                        language=channel_cfg.language,
                    )

            base_anchor = anchors[anchor_idx % len(anchors)]
            if sleep_bible is not None:
                loc_list = sleep_bible.location_progression
                loc_idx = min(
                    len(loc_list) - 1,
                    int((blk_pos / total_blocks_count) * len(loc_list)),
                )
                current_loc = loc_list[loc_idx]
                palette_hint = ", ".join(sleep_bible.sensory_palette[:3])
                visual_prompt = (
                    f"{sleep_bible.historical_setting} — {current_loc} ({sleep_bible.time_of_day}); "
                    f"{palette_hint}; {base_anchor}"
                )
            else:
                visual_prompt = base_anchor
                ref_bounds_vp = _extract_year_bounds(block_date_label or block_primary_year)
                vp_bounds_cand = _extract_year_bounds(visual_prompt)
                if ref_bounds_vp is not None and vp_bounds_cand is not None and not (
                    ref_bounds_vp[0] <= vp_bounds_cand[0] <= ref_bounds_vp[1]
                    and ref_bounds_vp[0] <= vp_bounds_cand[1] <= ref_bounds_vp[1]
                ):
                    # Elegir un anchor sin conflicto temporal o construir un prompt alineado a la fecha de la escena
                    compatible_anchor = next(
                        (
                            anc
                            for anc in anchors
                            if (ab := _extract_year_bounds(anc)) is None
                            or (
                                ref_bounds_vp[0] <= ab[0] <= ref_bounds_vp[1]
                                and ref_bounds_vp[0] <= ab[1] <= ref_bounds_vp[1]
                            )
                        ),
                        None,
                    )
                    if compatible_anchor is not None:
                        visual_prompt = compatible_anchor
                    else:
                        visual_prompt = f"{block.title}, {block_primary_year or block_date_label}"

            scenes.append(
                Scene(
                    scene_id=scene_id,
                    chapter_title=block.title if seg_idx == 0 else None,
                    narration_text=cleaned,
                    visual_prompt=visual_prompt,
                    mood=mood,
                    environment=blueprint.environment,
                    pause_after_ms=pause_ms,
                    evidence_bullets=list(block.evidence_bullets) if seg_idx == 0 else [],
                    primary_year=block_primary_year,
                    date_label=block_date_label,
                )
            )
            scene_id += 1
            anchor_idx += 1

    resolved_title, title_was_anchored = anchor_script_title_to_topic(
        blueprint.working_topic,
        requested_topic,
    )
    if title_was_anchored:
        get_logger(__name__).warning(
            "Job %s: el título ensamblado '%s' no contiene el sujeto principal del tema solicitado '%s'; "
            "se corrige automáticamente a '%s'.",
            job_id,
            blueprint.working_topic,
            requested_topic,
            resolved_title,
        )

    return sanitize_script_document(
        ScriptDocument(
            job_id=job_id,
            channel_id=channel_cfg.channel_id,
            title=resolved_title,
            language=channel_cfg.language,
            target_duration_sec=target_duration_sec,
            scenes=scenes,
        )
    )


def _write_json_atomic(payload: dict[str, Any], path: Path) -> Path:
    """Escribe un diccionario JSON en UTF-8 de forma atómica."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _normalize_qa_report_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _fact_pack_covers_blueprint(fact_pack: FactPack, blueprint: ScriptBlueprint) -> bool:
    """Indica si el artículo del `fact_pack` habla del sujeto de la historia.

    Sin `custom_topic` Wikipedia se consulta con el nicho del canal y puede devolver el artículo de otro caso.
    """
    subject = (
        (blueprint.story_bible.canonical_subject if blueprint.story_bible is not None else None)
        or blueprint.fact_sheet.canonical_subject
        or extract_primary_subject(blueprint.working_topic)
    )
    corpus = "\n".join(
        [
            fact_pack.source_title or "",
            fact_pack.verified_summary,
            *(f"{entry.date} {entry.event}" for entry in fact_pack.verified_timeline),
            *fact_pack.verified_entities,
            *fact_pack.key_facts,
        ]
    )
    return topic_coverage(subject, corpus).ok


def _try_load_valid_fact_pack(path: Path) -> FactPack | None:
    if not path.is_file():
        return None
    try:
        return load_json_model(FactPack, path)
    except (OSError, ValidationError):
        return None


_FAKE_CODE_YEAR_RE = re.compile(r"\b\d{3,4}/\d+\b")


def _is_pure_temporal_narration_failure(hard_reasons: Sequence[str]) -> bool:
    """Devuelve True si TODOS los hard blockers de la escena son `time_window_violation` o `chronological_discipline`."""
    if not hard_reasons:
        return False
    return all(
        ("[time_window_violation]" in r or "[chronological_discipline]" in r)
        for r in hard_reasons
    )


def _is_circuit_breaker_degradable_temporal_drift(hard_reasons: Sequence[str]) -> bool:
    """Devuelve True si TODOS los hard blockers restantes son drift temporal puramente narrativo
    (`time_window_violation` o `chaotic decade jumps` intra-escena en `narration_text`).
    """
    if not hard_reasons:
        return False
    for r in hard_reasons:
        if "[time_window_violation]" in r:
            continue
        if "[chronological_discipline]" in r and "jumps chaotically across multiple decades" in r:
            continue
        return False
    return True


def _extract_offending_years_and_sentences(
    scene_text: str,
    hard_reasons: Sequence[str],
    *,
    time_window: str | None,
    default_era: str | None,
) -> tuple[list[str], list[str]]:
    """Extrae los años prohibidos exactos (`offending_years`) y las oraciones exactas del borrador que los mencionan."""
    offending_labels: list[str] = []
    offending_signed: set[int] = set()

    def _add_label(lbl: str) -> None:
        cleaned = lbl.strip()
        if not cleaned:
            return
        if cleaned not in offending_labels:
            offending_labels.append(cleaned)
        for y in parse_year_mentions(cleaned, default_era=default_era, exclude_contextual_mentions=False):
            offending_signed.add(y)

    for r in hard_reasons:
        m = re.search(r"offending text:\s*'([^']+)'", r)
        if m:
            for tok in m.group(1).split(","):
                _add_label(tok)

    tw_bounds = parse_time_window(time_window, default_era=default_era) if time_window else None
    if tw_bounds is not None:
        tw_lo, tw_hi = tw_bounds
        for y in parse_year_mentions(scene_text or "", default_era=default_era, exclude_contextual_mentions=True):
            if y < tw_lo or y > tw_hi:
                if y not in offending_signed:
                    offending_signed.add(y)
                    lbl = format_signed_year(y)
                    if lbl not in offending_labels:
                        offending_labels.append(lbl)

    offending_sentences: list[str] = []
    for sent in _split_sentences(scene_text or ""):
        sent_yrs = set(parse_year_mentions(sent, default_era=default_era, exclude_contextual_mentions=False))
        matched_by_signed = bool(sent_yrs & offending_signed)
        matched_by_literal = any(
            re.search(rf"(?<!\d){re.escape(lbl)}(?!\d)", sent, flags=re.IGNORECASE)
            for lbl in offending_labels
        )
        if matched_by_signed or matched_by_literal:
            offending_sentences.append(sent.strip())

    return offending_labels, offending_sentences


def _scene_visual_metadata_is_coherent(
    scene: Scene,
    *,
    story_bible: StoryBible | None = None,
    outline_item: Any | None = None,
    language: str = "en",
) -> tuple[bool, list[str]]:
    """Verifica que los metadatos visuales de la escena (`date_label`, `primary_year`, `evidence_bullets`,
    `visual_prompt`) sean válidos y coherentes, y que `narration_text` no esté vacío ni truncado.
    """
    issues: list[str] = []
    narr = (scene.narration_text or "").strip()
    if not narr:
        issues.append("narration_text is empty")
    elif detect_truncated_block_ending(narr, language=language) is not None:
        issues.append("narration_text is truncated mid-sentence")

    for field_name, field_val in (("date_label", scene.date_label), ("primary_year", scene.primary_year)):
        if field_val and _FAKE_CODE_YEAR_RE.search(field_val):
            issues.append(f"{field_name} contains code-like fake year ({field_val!r})")

    raw_tw = str(getattr(outline_item, "time_window", None) or "").strip() if outline_item is not None else ""
    is_open_tw = bool(getattr(outline_item, "is_epilogue", False)) or bool(
        getattr(outline_item, "open_end", False)
    ) if outline_item is not None else False
    sb_tf = story_bible.canonical_timeframe if story_bible is not None else None
    scene_era = infer_default_era(raw_tw, scene.date_label, scene.primary_year, sb_tf)

    ref_date = (scene.date_label or scene.primary_year or "").strip()
    ref_bounds = _extract_year_bounds(ref_date, default_era=scene_era) if ref_date else None
    tw_bounds = (
        parse_time_window(raw_tw, default_era=scene_era)
        if (raw_tw and not is_open_tw)
        else None
    )

    if ref_bounds is not None and tw_bounds is not None:
        if ref_bounds[0] < tw_bounds[0] or ref_bounds[1] > tw_bounds[1]:
            issues.append(
                f"scene date metadata {ref_date!r} conflicts with time_window {raw_tw!r}"
            )

    effective_bounds = ref_bounds or tw_bounds

    if scene.visual_prompt:
        vp_bounds = _extract_year_bounds(scene.visual_prompt, default_era=scene_era)
        if vp_bounds is not None and effective_bounds is not None:
            if vp_bounds[0] < effective_bounds[0] or vp_bounds[1] > effective_bounds[1]:
                issues.append(
                    f"visual_prompt year bounds {vp_bounds} conflict with scene visual date bounds {effective_bounds}"
                )

    for idx, bullet in enumerate(scene.evidence_bullets or (), start=1):
        b_err = is_broken_or_incomplete_bullet(bullet)
        if b_err is not None:
            issues.append(f"evidence_bullets[{idx}] invalid: {b_err}")
        b_bounds = _extract_year_bounds(bullet, default_era=scene_era)
        if b_bounds is not None and effective_bounds is not None:
            if b_bounds[0] < effective_bounds[0] or b_bounds[1] > effective_bounds[1]:
                issues.append(
                    f"evidence_bullets[{idx}] year bounds {b_bounds} conflict with scene visual date bounds {effective_bounds}"
                )

    return (len(issues) == 0), issues


def _enforce_per_scene_story_bible_qa(
    *,
    resolved_job_id: str,
    script: ScriptDocument,
    story_bible: StoryBible,
    story_bible_json: str,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
    fact_pack: FactPack | None = None,
    fact_pack_json: str = "(no external fact_pack)",
    verified_quotes: Sequence[str] = (),
    scene_fact_plan: dict[int, dict[str, list[str]]] | None = None,
    blueprint: ScriptBlueprint | None = None,
    on_abort_cleanup: Callable[[], None] | None = None,
) -> ScriptDocument:
    """Audita CADA escena individual de `02_script.json` contra `story_bible` y `fact_pack`.

    Verifica Story Bible, perspectiva en 3.ª persona (`PERSPECTIVE_VIOLATION`),
    anti-looping de aperturas (>60% contra cualquier escena anterior), entidades
    inventadas fuera de `fact_pack.verified_entities`, citas/cifras contradictorias
    y narración pulp. Si una escena falla, regenera SOLO esa escena (hasta
    `MAX_SCENE_QA_RETRIES = 3` reintentos inyectando `CORRECTION_REQUIRED`,
    subiendo `temperature` +0.12 hasta 0.85 y aplicando `repeat_penalty`/`frequency_penalty`).
    """
    logger = get_logger(__name__)
    effective_verified_quotes: list[str] = list(verified_quotes)
    if fact_pack is not None:
        effective_verified_quotes.extend(fact_pack.verified_quotes)
    extra_allowed_entities: list[str] = []
    if fact_pack is not None:
        extra_allowed_entities.append(fact_pack.topic)
        if fact_pack.source_title:
            extra_allowed_entities.append(fact_pack.source_title)

    overlap_excluded_entities = collect_overlap_excluded_entities(
        story_bible=story_bible,
        fact_pack=fact_pack,
        topic=script.title,
    )
    allowed_years_list = collect_allowed_years(story_bible=story_bible, fact_pack=fact_pack)
    allowed_years_text = ", ".join(allowed_years_list) if allowed_years_list else story_bible.canonical_timeframe
    scene_assigned_years_map: dict[int, list[str]] = (
        {sid: list(entry.get("assigned_years", ())) for sid, entry in scene_fact_plan.items()}
        if scene_fact_plan is not None
        else {}
    )

    def _collect_scene_qa_reasons(
        scene_pos: int, candidate_scene: Scene
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Separa hallazgos en HARD blockers (bloquean si persisten) vs. SOFT warnings (nunca abortan el job)."""
        hard_reasons: list[str] = []
        hard_corrections: list[str] = []
        soft_reasons: list[str] = []
        soft_corrections: list[str] = []

        sb_issues = validate_scene_against_story_bible(
            candidate_scene.narration_text,
            story_bible,
            scene_id=candidate_scene.scene_id,
            fact_pack=fact_pack,
        )
        banned_years_in_retry: list[str] = []
        for issue in sb_issues:
            hard_reasons.append(f"- [{issue.kind}] {issue.reason} (offending text: {issue.quote!r})")
            if issue.kind == "out_of_timeframe_year":
                for q_tok in (t.strip() for t in issue.quote.split(",") if t.strip()):
                    if q_tok not in banned_years_in_retry:
                        banned_years_in_retry.append(q_tok)
                hard_corrections.append(
                    f"- FORBIDDEN OUT-OF-RANGE YEAR(S) — DO NOT MENTION: {issue.quote}. "
                    f"Use ONLY verified years from ALLOWED_YEARS: {allowed_years_text}."
                )
            elif issue.kind == "foreign_location":
                hard_corrections.append(
                    f"- FORBIDDEN FOREIGN LOCATION(S) — DO NOT MENTION: {issue.quote}. "
                    f"Stay strictly inside {story_bible.canonical_location}."
                )
            elif issue.kind == "timeline_date_contradiction":
                hard_corrections.append(
                    f"- FORBIDDEN CONTRADICTORY DATE — REMOVE: {issue.quote!r}. {issue.reason}"
                )
            elif issue.kind == "anachronistic_modern_reference":
                for q_tok in (t.strip() for t in issue.quote.split(",") if t.strip()):
                    if q_tok not in banned_years_in_retry:
                        banned_years_in_retry.append(q_tok)
                hard_corrections.append(
                    f"- FORBIDDEN MODERN/ARCHAEOLOGICAL YEAR(S) IN ANCIENT SCENE — REMOVE COMPLETELY: {issue.quote}. "
                    "NEVER mention modern excavation or historiographical dates in intermediate ancient scenes; "
                    "reserve them strictly for the final legacy scene."
                )
            elif issue.kind == "time_window_violation":
                for q_tok in (t.strip() for t in issue.quote.split(",") if t.strip()):
                    if q_tok not in banned_years_in_retry:
                        banned_years_in_retry.append(q_tok)
                hard_corrections.append(
                    f"- FORBIDDEN FUTURE YEAR(S) OUTSIDE TIME WINDOW — REMOVE COMPLETELY: {issue.quote}. "
                    f"Stay strictly inside this scene's assigned time window ({issue.reason})."
                )
            elif issue.kind == "missing_canonical_entity":
                hard_corrections.append(
                    f"- MISSING SUBJECT ANCHOR: Explicitly name '{story_bible.canonical_subject}' "
                    "or a verified entity from story_bible.canonical_entities."
                )
        if banned_years_in_retry:
            hard_corrections.append(
                f"- BANNED_YEARS_IN_THIS_RETRY: [{', '.join(banned_years_in_retry)}]. "
                "DO NOT write ANY of these years anywhere in narration_text in this retry."
            )

        # 1) Perspectiva (PERSPECTIVE_VIOLATION): HARD blocker
        second_person_hits = detect_second_person_perspective(
            candidate_scene.narration_text,
            verified_quotes=effective_verified_quotes,
        )
        if second_person_hits:
            hard_reasons.append(
                f"- [PERSPECTIVE_VIOLATION] Scene {candidate_scene.scene_id} uses forbidden 2nd-person "
                f"pronouns ({', '.join(second_person_hits[:6])}). Rewrite strictly in objective 3rd-person "
                "documentary prose without addressing the viewer as 'you'/'your'."
            )
            hard_corrections.append(
                f"- FORBIDDEN 2ND-PERSON PRONOUNS — REMOVE COMPLETELY: {', '.join(second_person_hits[:6])}."
            )

        # 2) Meta-comentarios / meta-leaks de guion: HARD blocker
        meta_hits = detect_meta_leaks(candidate_scene.narration_text)
        if meta_hits:
            hard_reasons.append(
                f"- [meta_commentary] Scene {candidate_scene.scene_id} contains forbidden meta-leak/meta-commentary "
                f"in narration_text ({', '.join(meta_hits[:4])}). Remove all meta-text and write direct spoken narration only."
            )
            hard_corrections.append(
                f"- FORBIDDEN META-LEAK — REMOVE LITERALLY: {', '.join(repr(m) for m in meta_hits[:4])}."
            )

        # 2b) Clichés y nombres prohibidos configurables por canal + monotonía >40% de inicio de oración: HARD blocker
        channel_banned_names = detect_configurable_banned_names(
            candidate_scene.narration_text,
            extra_names=channel_cfg.script.banned_names,
        )
        if channel_banned_names:
            hard_reasons.append(
                f"- [banned_llm_name] Scene {candidate_scene.scene_id} contains banned LLM/cliche name(s): "
                f"{', '.join(channel_banned_names[:6])}."
            )
            hard_corrections.append(
                f"- FORBIDDEN LLM NAMES — REMOVE COMPLETELY: {', '.join(repr(n) for n in channel_banned_names[:6])}."
            )

        channel_banned_cliches = detect_configurable_banned_cliches(
            candidate_scene.narration_text,
            extra_cliches=channel_cfg.script.banned_cliches,
            language=channel_cfg.language,
        )
        if channel_banned_cliches:
            hard_reasons.append(
                f"- [banned_cliche] Scene {candidate_scene.scene_id} contains banned cliche phrase(s): "
                f"{', '.join(channel_banned_cliches[:6])}."
            )
            hard_corrections.append(
                f"- FORBIDDEN CLICHE PHRASES — REMOVE COMPLETELY: {', '.join(repr(c) for c in channel_banned_cliches[:6])}."
            )

        if is_spanish_language(channel_cfg.language):
            en_leaks_scene = detect_english_token_leakage_in_spanish(candidate_scene.narration_text)
            if en_leaks_scene:
                hard_reasons.append(
                    f"- [english_token_leakage] Scene {candidate_scene.scene_id} contains leaked English token(s) "
                    f"in Spanish narration: {', '.join(en_leaks_scene[:6])}."
                )
                hard_corrections.append(
                    f"- FORBIDDEN ENGLISH TOKENS IN SPANISH — REPLACE WITH SPANISH ('1250 a. C.', etc.): "
                    f"{', '.join(repr(tok) for tok in en_leaks_scene[:6])}."
                )

        _, err_starter_ratio, min_starter_count = resolve_starter_monotony_thresholds(
            channel_cfg.channel_mode
        )
        starter_monotony = detect_same_starter_monotony(
            candidate_scene.narration_text,
            max_ratio=err_starter_ratio,
            min_count=min_starter_count,
            language=channel_cfg.language,
        )
        if starter_monotony:
            hard_reasons.append(
                f"- [starter_monotony] Scene {candidate_scene.scene_id} violates sentence-opening variety: "
                f"{'; '.join(starter_monotony[:2])}."
            )
            hard_corrections.append(
                f"- SENTENCE OPENING MONOTONY — FIX: {'; '.join(starter_monotony[:2])}. "
                f"Vary sentence structures so <={round(err_starter_ratio * 100)}% start with the same article or opening word."
            )

        # 2c) Anti-restart / cross-scene duplication gate (`SCENE_CONTINUITY_OR_RESTART_ERROR`):
        #     compara Escena 1 contra patrones de cierre/outro y Escena i>=2 contra Escena 1 y Escena i-1.
        candidate_sequence = [
            *(s.narration_text for s in scenes[:scene_pos]),
            candidate_scene.narration_text,
            *(s.narration_text for s in scenes[scene_pos + 1 :]),
        ]
        continuity_issues_all = detect_scene_continuity_or_restart(
            candidate_sequence,
            threshold=0.25,
            excluded_entities=overlap_excluded_entities,
        )
        scene_continuity_issues = [
            ci for ci in continuity_issues_all if ci.scene_index == (scene_pos + 1)
        ]
        if scene_continuity_issues:
            era_for_cont = infer_default_era(story_bible.canonical_timeframe)
            for ci in scene_continuity_issues:
                hard_reasons.append(f"- [SCENE_CONTINUITY_OR_RESTART_ERROR] {ci.reason}")
                forb_ents, forb_yrs, src_scenes = extract_forbidden_entities_and_years_from_continuity_issues(
                    [ci], scene_index=scene_pos + 1, default_era=era_for_cont
                )
                src_label = ", ".join(f"Scene {s}" for s in src_scenes) if src_scenes else "an earlier scene"
                if forb_ents or forb_yrs:
                    parts: list[str] = []
                    if forb_ents:
                        parts.append(f"ENTITIES: {', '.join(forb_ents)}")
                    if forb_yrs:
                        parts.append(f"YEARS: {', '.join(forb_yrs)}")
                    hard_corrections.append(
                        f"- SCENE_CONTINUITY_OR_RESTART_ERROR — STRICTLY FORBIDDEN IN THIS RETRY "
                        f"({' | '.join(parts)}) because they were already used in {src_label}. "
                        "DO NOT mention or paraphrase them; focus this scene EXCLUSIVELY on its own assigned exclusive facts."
                    )
                if ci.repeated_facts:
                    hard_corrections.append(
                        f"- SCENE_CONTINUITY_OR_RESTART_ERROR — FORBIDDEN REPEATED FACTS/PHRASES "
                        f"(DO NOT REPEAT): {', '.join(repr(f) for f in ci.repeated_facts[:6])}."
                    )

        # 2d) Disciplina cronológica intra-escena: prohibir conectores de simultaneidad entre años distintos
        #     y saltos caóticos multi-década en escenas no finales.
        curr_outline_for_cd = next(
            (item for item in (story_bible.scene_outline or ()) if item.scene_index == candidate_scene.scene_id),
            None,
        )
        curr_tw_for_cd = curr_outline_for_cd.time_window if curr_outline_for_cd is not None else None
        curr_era_for_cd = infer_default_era(curr_tw_for_cd, story_bible.canonical_timeframe)
        simultaneity_hits = detect_simultaneity_across_different_years(
            candidate_scene.narration_text,
            default_era=curr_era_for_cd,
            time_window=curr_tw_for_cd,
        )
        if simultaneity_hits:
            hard_reasons.append(
                f"- [chronological_discipline] Scene {candidate_scene.scene_id} uses incoherent simultaneity "
                f"connector across different years ({'; '.join(simultaneity_hits[:2])})."
            )
            hard_corrections.append(
                f"- FORBIDDEN SIMULTANEITY ACROSS DIFFERENT YEARS: {'; '.join(simultaneity_hits[:2])}. "
                "NEVER use 'Simultaneously', 'Meanwhile', or 'At the same time' to link events from different years."
            )

        is_first_scene_pos = scene_pos == 0
        is_final_scene_pos = scene_pos == (len(scenes) - 1)
        chaos_hits = detect_intra_scene_chronological_chaos(
            candidate_scene.narration_text,
            is_first_scene=is_first_scene_pos,
            is_final_scene=is_final_scene_pos,
            scene_index=candidate_scene.scene_id,
            default_era=curr_era_for_cd,
            time_window=curr_tw_for_cd,
        )
        if chaos_hits:
            hard_reasons.append(
                f"- [chronological_discipline] Scene {candidate_scene.scene_id} (non-final) jumps chaotically "
                f"across multiple decades ({'; '.join(chaos_hits[:2])}). Stay focused on this scene's assigned time window."
            )
            hard_corrections.append(
                f"- INTRA-SCENE CHRONOLOGICAL CHAOS: {'; '.join(chaos_hits[:2])}. "
                "Keep this scene focused on its single assigned period/block without bouncing across 3–4 decades."
            )

        if candidate_scene.chapter_title:
            bad_title = is_unnatural_or_ungrammatical_chapter_title(
                candidate_scene.chapter_title,
                topic=story_bible.canonical_subject,
            )
            if bad_title:
                soft_reasons.append(
                    f"- [chapter_title_quality] Scene {candidate_scene.scene_id} chapter_title is unnatural: {bad_title}."
                )
                soft_corrections.append(
                    f"- FIX chapter_title: replace {candidate_scene.chapter_title!r} with a natural, grammatical English documentary title (<= 5 words) grounded in {story_bible.canonical_subject!r}."
                )

        if scene_pos >= 2:
            for prog_issue in detect_consecutive_chronological_progression_issues(
                [*scenes[:scene_pos], candidate_scene],
                story_bible=story_bible,
                blueprint=blueprint,
            ):
                if prog_issue.scene_index == candidate_scene.scene_id:
                    if prog_issue.severity == "warning":
                        soft_reasons.append(
                            f"- [chronological_discipline] {prog_issue.reason}."
                        )
                    else:
                        hard_reasons.append(
                            f"- [chronological_discipline] {prog_issue.reason}."
                        )
                        hard_corrections.append(
                            f"- CHRONOLOGICAL PROGRESSION VIOLATION ({prog_issue.kind}): {prog_issue.reason}. "
                            "Advance forward chronologically without rewinding to earlier years or already-resolved crises."
                        )

        # 3) Anti-looping de aperturas (>= 0.70 contra CUALQUIER escena anterior) y overlap consecutivo (>= 0.30): HARD blocker
        colliding_openings: list[tuple[int, str, float, str]] = []
        for prev_idx in range(scene_pos):
            rep_open = detect_repeated_scene_opening(
                scenes[prev_idx].narration_text,
                candidate_scene.narration_text,
                prev_scene_index=scenes[prev_idx].scene_id,
                scene_index=candidate_scene.scene_id,
                threshold=0.70,
            )
            if rep_open is not None:
                prev_sents = _split_sentences(scenes[prev_idx].narration_text)
                exact_prev_first = prev_sents[0] if prev_sents else rep_open.prev_opening
                colliding_openings.append(
                    (scenes[prev_idx].scene_id, exact_prev_first, rep_open.similarity_ratio, rep_open.match_kind)
                )
        if colliding_openings:
            best_prev_sid, best_prev_first, best_sim, best_kind = max(
                colliding_openings, key=lambda item: item[2]
            )
            hard_reasons.append(
                f"- [repeated_scene_opening] Scene {candidate_scene.scene_id} opens with "
                f"{int(round(best_sim * 100))}% similarity ({best_kind}) to "
                f"Scene {best_prev_sid}'s opening ({best_prev_first!r}). "
                "Write a completely fresh opening sentence that advances the documentary from a new angle."
            )
            for prev_sid_hit, prev_first_hit, _, _ in colliding_openings:
                hard_corrections.append(
                    f"- FORBIDDEN DUPLICATE OPENING SENTENCE (exact first sentence of Scene {prev_sid_hit} — "
                    f"DO NOT COPY OR PARAPHRASE): {prev_first_hit!r}."
                )
            hard_corrections.append(
                f"- Start Scene {candidate_scene.scene_id} with a completely different opening sentence, "
                "subject, and event."
            )

        has_overlap_blocker = False
        if scene_pos > 0:
            ov = detect_consecutive_scene_overlap(
                scenes[scene_pos - 1].narration_text,
                candidate_scene.narration_text,
                prev_scene_index=scenes[scene_pos - 1].scene_id,
                scene_index=candidate_scene.scene_id,
                excluded_entities=overlap_excluded_entities,
            )
            if ov is not None:
                if ov.severity == "warning":
                    logger.warning(
                        "Job %s: Escena %d/%d warning no bloqueante de consecutive_scene_overlap con Escena %d "
                        "(overlap=%.2f, shared=%s).",
                        resolved_job_id,
                        candidate_scene.scene_id,
                        len(scenes),
                        scenes[scene_pos - 1].scene_id,
                        ov.overlap_ratio,
                        ", ".join(ov.shared_ngrams[:4]),
                    )
                else:
                    has_overlap_blocker = True
                    hard_reasons.append(
                        f"- [consecutive_scene_overlap] Scene {candidate_scene.scene_id} repeats content from "
                        f"Scene {scenes[scene_pos - 1].scene_id} (n-gram overlap={ov.overlap_ratio:.2f}, "
                        f"shared={', '.join(ov.shared_ngrams[:6])}). Continue directly from the previous scene's "
                        "ending without restarting the topic or repeating covered facts."
                    )
                    forbidden_grams = ", ".join(repr(g) for g in ov.shared_ngrams[:6])
                    hard_corrections.append(
                        f"- FORBIDDEN RECYCLED N-GRAMS / PHRASES (DO NOT USE ANY OF THESE LITERALLY): {forbidden_grams}. "
                        "Rewrite using completely fresh wording and ONLY the new facts assigned to this scene."
                    )

        # 4) Narración ficcionalizada/pulp prohibida en documental
        pulp_hits = detect_pulp_fictionalization(candidate_scene.narration_text)
        if pulp_hits:
            hard_reasons.append(
                f"- [pulp_fictionalization] Scene {candidate_scene.scene_id} contains fictionalized pulp narration "
                f"({', '.join(pulp_hits[:4])}). Use strictly objective, factual documentary prose."
            )
            hard_corrections.append(
                f"- FORBIDDEN PULP PHRASES — REMOVE: {', '.join(repr(p) for p in pulp_hits[:4])}."
            )

        # 4c) Detector determinista de oraciones duplicadas (`duplicate_sentence`, >= 10 palabras, sim >= 0.70): HARD blocker
        prior_scene_pairs = [
            (scenes[p_idx].scene_id, scenes[p_idx].narration_text)
            for p_idx in range(scene_pos)
        ]
        dup_sent_hits = detect_duplicate_sentences_in_scene(
            candidate_scene.narration_text,
            scene_index=candidate_scene.scene_id,
            previous_scenes=prior_scene_pairs,
        )
        for dup in dup_sent_hits:
            loc_label = (
                f"earlier in the SAME Scene {dup.scene_index}"
                if dup.within_same_scene
                else f"Scene {dup.origin_scene_index}"
            )
            hard_reasons.append(
                f"- [duplicate_sentence] Scene {candidate_scene.scene_id} repeats a sentence already used in "
                f"{loc_label} (similarity={dup.similarity:.2f}): {dup.sentence!r}. "
                "Delete or completely rewrite with brand-new facts and wording."
            )
            hard_corrections.append(
                f"- FORBIDDEN DUPLICATE SENTENCE (already used in {loc_label}) — DO NOT REPEAT OR PARAPHRASE: "
                f"{dup.sentence!r}."
            )

        # 4b) Fuga de alcance (`scope_leak`):
        # - HARD blocker SOLO si Escena 1 spoilea más de 2 años de escenas futuras.
        # - SOFT warning (nunca aborta) si es una mención aislada de año sin repetir hechos ni duplicate_sentence.
        if scene_assigned_years_map:
            leaks = detect_scene_scope_leak(
                candidate_scene.narration_text,
                scene_index=candidate_scene.scene_id,
                scene_assigned_years=scene_assigned_years_map,
            )
            if leaks:
                is_hard_scope_leak = (candidate_scene.scene_id == 1 and len(leaks) > 2)
                for leak in leaks:
                    if is_hard_scope_leak:
                        hard_reasons.append(f"- [scope_leak] {leak.reason}")
                        hard_corrections.append(
                            f"- FORBIDDEN FUTURE-SCENE YEAR (scope_leak, reserved for Scene {leak.owner_scene_index}) "
                            f"— DO NOT MENTION: {leak.leaked_year!r}. Stick ONLY to this scene's assigned_facts and assigned_years."
                        )
                    elif not dup_sent_hits and not has_overlap_blocker:
                        soft_reasons.append(f"- [scope_leak] {leak.reason}")
                        soft_corrections.append(
                            f"- AVOID FUTURE-SCENE YEAR (reserved for Scene {leak.owner_scene_index}): {leak.leaked_year!r}."
                        )

        # 4d) Hook en Escena 1 (HARD) y límite de máximo 2 escenas (excluyendo Escena 1) arrancando con `In <year/early/late>` (SOFT)
        if scene_pos == 0:
            for weak_msg in detect_scene1_weak_opening(candidate_scene.narration_text):
                hard_reasons.append(f"- [scene1_weak_opening] {weak_msg}")
                hard_corrections.append(
                    "- SCENE 1 HOOK REQUIRED: Open Scene 1 with a concrete intrigue hook (a paradox, physical "
                    "anomaly, or mystery). FORBIDDEN to start with 'In <year/century>...' or an encyclopedic definition."
                )
        else:
            curr_in_period = scene_starts_with_in_period(candidate_scene.narration_text)
            if curr_in_period is not None:
                # Excluir Escena 1 (p_idx == 0) del conteo; permitir hasta 2 escenas en 2..N
                prior_in_period_count = sum(
                    1
                    for p_idx in range(1, scene_pos)
                    if scene_starts_with_in_period(scenes[p_idx].narration_text) is not None
                )
                if prior_in_period_count >= 2:
                    soft_reasons.append(
                        f"- [excessive_in_period_opening] Scene {candidate_scene.scene_id} starts with "
                        f"{curr_in_period!r}, exceeding the suggested limit of 2 scenes (excluding Scene 1) "
                        "starting with 'In <year/early/late>...'."
                    )
                    soft_corrections.append(
                        f"- PREFER VARIED OPENING: Avoid starting Scene {candidate_scene.scene_id} "
                        f"with 'In <year/early/late>...' ({curr_in_period!r}). Start with a concrete person, "
                        "artifact detail, discovery, or investigative question instead."
                    )

        # 4e) Clichés de cierre prematuro en escenas intermedias (1..N-1): SOFT warning (1 reintento ligero, no aborta)
        is_final_scene = scene_pos == (len(scenes) - 1)
        wrapup_hits = detect_premature_wrapup_cliches(
            candidate_scene.narration_text,
            is_final_scene=is_final_scene,
        )
        if wrapup_hits:
            soft_reasons.append(
                f"- [premature_wrapup_cliche] Scene {candidate_scene.scene_id} (non-final) uses conclusion/filler "
                f"cliche(s): {', '.join(wrapup_hits[:4])}. Only the final scene may conclude; intermediate scenes "
                "must end by opening a transition or unanswered question to the next scene."
            )
            soft_corrections.append(
                f"- AVOID CONCLUSION/FILLER CLICHE(S) IN INTERMEDIATE SCENE: "
                f"{', '.join(repr(w) for w in wrapup_hits[:4])}. End with a forward transition to Scene {candidate_scene.scene_id + 1}."
            )

        # 5) Grounding estricto contra FactPack (entidades inventadas reales, citas falsas, cifras/mecanismos ajenos): HARD blocker
        if fact_pack is not None:
            unverified_people = detect_unverified_person_entities(
                candidate_scene.narration_text,
                fact_pack.verified_entities,
                chapter_title=candidate_scene.chapter_title,
                extra_allowed=extra_allowed_entities,
                fact_pack=fact_pack,
            )
            for finding in unverified_people:
                hard_reasons.append(
                    f"- [unverified_person_entity] Scene {candidate_scene.scene_id} introduces invented/unverified "
                    f"person name '{finding.entity}' in {finding.location} ({finding.context!r}) not present in "
                    "fact_pack.verified_entities. Remove this invented person completely and cite only verified entities."
                )
                if finding.location == "chapter_title":
                    hard_corrections.append(
                        f"- FORBIDDEN INVENTED PERSON NAME IN chapter_title ({candidate_scene.chapter_title!r}) — "
                        f"REMOVE {finding.entity!r} AND RETURN A CORRECTED \"chapter_title\" FIELD IN JSON."
                    )
                else:
                    hard_corrections.append(
                        f"- FORBIDDEN INVENTED PERSON NAME — REMOVE COMPLETELY: {finding.entity!r}."
                    )
            fabricated_quotes = detect_unverified_quotes_against_fact_pack(
                candidate_scene.narration_text,
                fact_pack,
            )
            for fq in fabricated_quotes:
                if fq.startswith("unbalanced_quote:"):
                    hard_reasons.append(
                        f"- [unbalanced_quote] Scene {candidate_scene.scene_id}: {fq}. "
                        "Fix or remove the stray quotation mark so all quotation marks are properly balanced."
                    )
                    hard_corrections.append(
                        f"- UNBALANCED QUOTATION MARK — FIX: {fq}. Ensure every opening '\"' has a matching closing '\"'."
                    )
                else:
                    hard_reasons.append(
                        f"- [unverified_quote] Scene {candidate_scene.scene_id} contains an invented direct quote "
                        f"({fq!r}) absent from fact_pack. Remove fabricated quotation marks and state verified facts in prose."
                    )
                    hard_corrections.append(
                        f"- FORBIDDEN FABRICATED QUOTE — REMOVE: {fq!r}."
                    )
            fp_contradictions = detect_fact_pack_contradictions(
                candidate_scene.narration_text,
                fact_pack,
            )
            for fp_err in fp_contradictions:
                hard_reasons.append(
                    f"- [fact_pack_contradiction] Scene {candidate_scene.scene_id}: {fp_err}. "
                    "Use exclusively figures and mechanisms verified in fact_pack."
                )
                hard_corrections.append(f"- FACT PACK CONTRADICTION — FIX: {fp_err}.")

        return hard_reasons, hard_corrections, soft_reasons, soft_corrections

    scenes = list(script.scenes)
    total_scenes = len(scenes)
    any_initial_issues = False
    for pos, scene in enumerate(scenes):
        h_r, _, s_r, _ = _collect_scene_qa_reasons(pos, scene)
        if h_r or s_r:
            any_initial_issues = True
            break

    if not any_initial_issues:
        logger.info(
            "Job %s: QA por escena contra Story Bible OK (%d/%d escenas válidas).",
            resolved_job_id,
            total_scenes,
            total_scenes,
        )
        return script

    unresolved: dict[int, list[str]] = {}
    supports_freq_penalty = _provider_supports_kwarg(provider, "frequency_penalty")
    supports_repeat_penalty = _provider_supports_kwarg(provider, "repeat_penalty")
    supports_seed = _provider_supports_kwarg(provider, "seed")

    for pos, scene in enumerate(scenes):
        hard_reasons, hard_corrections, soft_reasons, soft_corrections = _collect_scene_qa_reasons(pos, scene)
        if not hard_reasons and not soft_reasons:
            continue

        current_scene = scene

        # Si en Escena 1 el ÚNICO fallo inicial es `scene1_weak_opening`, ejecutar primero una
        # micro-reescritura acotada SOLO a la primera oración (sin regenerar toda la escena).
        if (
            pos == 0
            and hard_reasons
            and all("[scene1_weak_opening]" in r for r in hard_reasons)
        ):
            logger.warning(
                "Job %s: Escena %d/%d presenta únicamente `scene1_weak_opening`; "
                "ejecutando micro-reescritura enfocada SOLO en la primera oración.",
                resolved_job_id,
                current_scene.scene_id,
                total_scenes,
            )
            rewritten_s1 = _rewrite_scene1_weak_opening_only(
                scene_text=current_scene.narration_text,
                weak_opening_reason=" | ".join(r.lstrip("- ") for r in hard_reasons),
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
            )
            if rewritten_s1 and rewritten_s1 != current_scene.narration_text:
                cand_s1 = current_scene.model_copy(update={"narration_text": rewritten_s1})
                new_hard_s1, new_hard_corr_s1, new_soft_s1, new_soft_corr_s1 = _collect_scene_qa_reasons(
                    pos, cand_s1
                )
                # Aceptar solo si no introdujo blockers nuevos distintos de scene1_weak_opening
                non_weak_new = [r for r in new_hard_s1 if "[scene1_weak_opening]" not in r]
                if not non_weak_new:
                    current_scene = cand_s1
                    scenes[pos] = current_scene
                    hard_reasons, hard_corrections, soft_reasons, soft_corrections = (
                        new_hard_s1,
                        new_hard_corr_s1,
                        new_soft_s1,
                        new_soft_corr_s1,
                    )

        max_attempts_for_scene = (
            0
            if (pos == 0 and hard_reasons and all("[scene1_weak_opening]" in r for r in hard_reasons))
            else (MAX_SCENE_QA_RETRIES if hard_reasons else (1 if soft_reasons else 0))
        )

        for attempt in range(1, max_attempts_for_scene + 1):
            active_reasons = hard_reasons + soft_reasons
            active_corrections = (hard_corrections + soft_corrections) or active_reasons
            scene_plan_entry = (
                scene_fact_plan.get(
                    current_scene.scene_id,
                    {"assigned_facts": [], "assigned_years": [], "assigned_entities": []},
                )
                if scene_fact_plan is not None
                else {"assigned_facts": [], "assigned_years": [], "assigned_entities": []}
            )
            assigned_facts_for_scene = scene_plan_entry.get("assigned_facts", [])

            prev_sim = (
                scene_text_similarity(scenes[pos - 1].narration_text, current_scene.narration_text)
                if pos > 0
                else 0.0
            )
            is_near_clone = pos > 0 and prev_sim >= 0.85

            retry_temperature = round(
                min(SCENE_QA_TEMP_MAX, temperature + SCENE_QA_TEMP_STEP * attempt),
                2,
            )
            retry_seed: int | None = None
            if is_near_clone:
                retry_temperature = round(min(0.95, retry_temperature + 0.15), 2)
                retry_seed = 1009 * attempt + current_scene.scene_id * 37
                first_fact = (
                    assigned_facts_for_scene[0]
                    if assigned_facts_for_scene
                    else (current_scene.chapter_title or f"Scene {current_scene.scene_id} focus")
                )
                active_corrections = [
                    (
                        f"- CRITICAL ANTI-CLONE RULE (similarity={prev_sim:.2f} with Scene {scenes[pos - 1].scene_id}): "
                        "Your previous output literally copied the prior scene. DO NOT copy a single sentence from it. "
                        f"YOU MUST START YOUR FIRST SENTENCE DIRECTLY FROM THIS FIRST ASSIGNED FACT OF SCENE {current_scene.scene_id}: "
                        f"{first_fact!r}"
                    ),
                    *active_corrections,
                ]

            correction_required_text = _dedupe_last_attempt_errors(
                active_reasons,
                active_corrections,
            )
            reasons_text = _compact_multiline_text(
                "\n".join(active_reasons),
                max_lines=6,
                max_chars=700,
            )
            curr_ol_for_retry = next(
                (item for item in (story_bible.scene_outline or ()) if item.scene_index == current_scene.scene_id),
                None,
            )
            retry_tw_str = str(getattr(curr_ol_for_retry, "time_window", None) or "").strip() if curr_ol_for_retry else ""
            retry_era = infer_default_era(retry_tw_str, story_bible.canonical_timeframe)
            use_surgical_temporal_edit = (
                attempt >= 2
                and bool(hard_reasons)
                and _is_pure_temporal_narration_failure(hard_reasons)
                and not is_near_clone
            )

            logger.warning(
                "Job %s: Escena %d/%d falló QA por escena (%s, reintento %d/%d, %stemp=%.2f%s): %s",
                resolved_job_id,
                current_scene.scene_id,
                total_scenes,
                "HARD" if hard_reasons else "SOFT",
                attempt,
                max_attempts_for_scene,
                "modo=edición_quirúrgica, " if use_surgical_temporal_edit else "",
                min(0.45, retry_temperature) if use_surgical_temporal_edit else retry_temperature,
                f", seed={retry_seed}" if retry_seed is not None else "",
                " | ".join(r.lstrip("- ")[:120] for r in active_reasons),
            )
            approx_words = max(
                45,
                min(ARCHIVE_SCENE_MAX_WORDS, _word_count(current_scene.narration_text)),
            )

            if use_surgical_temporal_edit:
                offending_years, offending_sentences = _extract_offending_years_and_sentences(
                    current_scene.narration_text,
                    hard_reasons,
                    time_window=retry_tw_str or None,
                    default_era=retry_era,
                )
                offending_years_str = ", ".join(offending_years) if offending_years else "(out-of-window years)"
                offending_sentences_str = (
                    "\n".join(f'- "{s}"' for s in offending_sentences)
                    if offending_sentences
                    else "(inspect the draft below and rewrite or remove any sentence mentioning the forbidden years)"
                )
                surgical_prompt_file = _resolve_mode_prompt(
                    prompts_root,
                    PROMPT_REPAIR_TEMPORAL_WINDOW_SURGICAL,
                    channel_cfg.channel_mode,
                    language=channel_cfg.language,
                )
                surgical_system_prompt = _render_prompt(
                    prompts_root,
                    surgical_prompt_file,
                    scene_id=current_scene.scene_id,
                    total_scenes=total_scenes,
                    channel_name=channel_cfg.name,
                    language=channel_cfg.language,
                    time_window=retry_tw_str or story_bible.canonical_timeframe,
                    offending_years=offending_years_str,
                    offending_sentences=offending_sentences_str,
                    current_draft=current_scene.narration_text,
                )
                surgical_user_prompt = (
                    f"Rewrite or remove ONLY the sentences mentioning [{offending_years_str}] "
                    f"to keep Scene {current_scene.scene_id} strictly within "
                    f"[{retry_tw_str or story_bible.canonical_timeframe}]. Return ONLY valid JSON."
                )
                surgical_system_prompt, surgical_user_prompt = _compact_scene_regen_prompt_pair(
                    surgical_system_prompt,
                    surgical_user_prompt,
                )
                gen_kwargs: dict[str, Any] = {
                    "system": surgical_system_prompt,
                    "prompt": surgical_user_prompt,
                    "json_schema": SceneRegenerationOutput,
                    "temperature": min(0.45, retry_temperature),
                    "max_tokens": _scene_regen_max_tokens(approx_words + 80),
                }
            else:
                # Compactación agresiva para `SceneRegenerationOutput` (< 12k chars):
                # - Solo resumen compacto (máx. 2–3 líneas) de escena i-1 y escena i+1
                # - Solo hechos/fechas/entidades de Story Bible asignados a escena i + lista breve de hechos ya usados
                # - Solo errores del último intento fallido (sin acumular intentos previos)
                prev_one_sentence = _summarize_adjacent_scene_compact(
                    scenes[pos - 1] if pos > 0 else None,
                    role_label="this is the opening scene",
                    max_lines=3,
                    max_chars=280,
                )
                covered_facts_text = _compact_multiline_text(
                    build_already_covered_all_scenes_block(
                        [
                            (
                                prior.scene_id,
                                prior.chapter_title or f"Scene {prior.scene_id}",
                                " ".join(_split_sentences(prior.narration_text)[:1])[:110],
                            )
                            for prior in scenes[:pos]
                        ]
                    ),
                    max_lines=6,
                    max_chars=600,
                )
                this_scene_only_text = _compact_multiline_text(
                    build_this_scene_only_block(
                        scene_index=current_scene.scene_id,
                        assigned_years=scene_plan_entry.get("assigned_years", ()),
                        assigned_facts=assigned_facts_for_scene,
                    ),
                    max_lines=5,
                    max_chars=450,
                )
                previous_openings_text = _compact_multiline_text(
                    build_previous_openings_memory(
                        [(prior.scene_id, prior.narration_text) for prior in scenes[:pos]]
                    ),
                    max_lines=6,
                    max_chars=450,
                )
                assigned_facts_text = _compact_multiline_text(
                    (
                        "\n".join(f"- {f}" for f in assigned_facts_for_scene)
                        if assigned_facts_for_scene
                        else "(follow CURRENT SCENE OUTLINE ITEM strictly without repeating earlier scenes)"
                    ),
                    max_lines=6,
                    max_chars=550,
                )
                assigned_years_for_scene = (
                    ", ".join(scene_plan_entry.get("assigned_years", [])[:5])
                    if scene_plan_entry.get("assigned_years")
                    else "(stay strictly within this scene's assigned facts)"
                )
                assigned_entities_for_scene = (
                    ", ".join(scene_plan_entry.get("assigned_entities", [])[:10])
                    if scene_plan_entry.get("assigned_entities")
                    else story_bible.canonical_subject
                )
                scoped_sb_json = _build_compact_story_bible_for_scene_regen(
                    story_bible,
                    scene_index=current_scene.scene_id,
                    scene_plan_entry=scene_plan_entry,
                    fact_pack=fact_pack,
                    max_chars=1600,
                )
                scoped_fp_json = _compact_prompt_text(
                    build_scoped_scene_fact_pack_json(
                        scene_index=current_scene.scene_id,
                        scene_plan_entry=scene_plan_entry,
                        story_bible=story_bible,
                        fact_pack=fact_pack,
                    ),
                    850,
                )
                next_opening = _summarize_adjacent_scene_compact(
                    scenes[pos + 1] if pos + 1 < total_scenes else None,
                    role_label="this is the closing scene",
                    max_lines=3,
                    max_chars=260,
                )
                failed_text_for_prompt = (
                    "(omitted because the previous attempt cloned the prior scene — write Scene "
                    f"{current_scene.scene_id} completely from scratch starting from its first assigned fact)"
                    if is_near_clone
                    else _compact_prompt_text(current_scene.narration_text, 2200)
                )
                regen_opening_variety = _resolve_opening_variety_instruction(
                    prompts_root,
                    scenes[pos - 1].narration_text if pos > 0 else None,
                )
                curr_continuity_issues = [
                    ci
                    for ci in detect_scene_continuity_or_restart(
                        [s.narration_text for s in scenes],
                        threshold=0.25,
                        excluded_entities=overlap_excluded_entities,
                    )
                    if ci.scene_index == (pos + 1)
                ]
                forbidden_repeated_facts_text = _compact_multiline_text(
                    build_forbidden_repeated_facts_block(
                        curr_continuity_issues,
                        scene_index=pos + 1,
                        default_era=infer_default_era(story_bible.canonical_timeframe),
                    ),
                    max_lines=6,
                    max_chars=500,
                )
                regen_prompt_file = _resolve_mode_prompt(
                    prompts_root,
                    PROMPT_REGENERATE_SCENE_ARCHIVE,
                    channel_cfg.channel_mode,
                    language=channel_cfg.language,
                )
                reserved_later_text = _compact_multiline_text(
                    build_reserved_for_later_scenes_block(
                        current_scene_index=current_scene.scene_id,
                        scene_fact_plan=scene_fact_plan,
                        story_bible=story_bible,
                    ),
                    max_lines=5,
                    max_chars=450,
                )
                regen_prompt = _render_prompt(
                    prompts_root,
                    regen_prompt_file,
                    scene_id=current_scene.scene_id,
                    total_scenes=total_scenes,
                    channel_name=channel_cfg.name,
                    language=channel_cfg.language,
                    story_bible_json=scoped_sb_json,
                    fact_pack_json=scoped_fp_json,
                    current_scene_outline_json=_compact_prompt_text(
                        _resolve_scene_outline_item_json(story_bible, current_scene.scene_id),
                        450,
                    ),
                    assigned_facts=assigned_facts_text,
                    this_scene_only_block=this_scene_only_text,
                    assigned_years=assigned_years_for_scene,
                    assigned_entities=assigned_entities_for_scene,
                    allowed_years=assigned_years_for_scene if scene_fact_plan is not None else allowed_years_text,
                    previous_openings=previous_openings_text,
                    opening_variety_instruction=regen_opening_variety,
                    last_one_sentence=prev_one_sentence,
                    last_two_sentences=prev_one_sentence,
                    last_three_sentences=prev_one_sentence,
                    covered_facts=covered_facts_text,
                    already_covered_facts=covered_facts_text,
                    reserved_for_later_scenes=reserved_later_text,
                    forbidden_repeated_facts=forbidden_repeated_facts_text,
                    next_scene_opening=next_opening,
                    failed_scene_text=failed_text_for_prompt,
                    rejection_reasons=reasons_text,
                    correction_required=correction_required_text,
                    target_words=approx_words,
                )
                regen_user_prompt = (
                    f"{correction_required_text}\n\n"
                    f"Rewrite ONLY scene {current_scene.scene_id} fixing EVERY item above. "
                    "Return ONLY valid JSON."
                )
                regen_prompt, regen_user_prompt = _compact_scene_regen_prompt_pair(
                    regen_prompt,
                    regen_user_prompt,
                )
                gen_kwargs = {
                    "system": regen_prompt,
                    "prompt": regen_user_prompt,
                    "json_schema": SceneRegenerationOutput,
                    "temperature": retry_temperature,
                    "max_tokens": _scene_regen_max_tokens(approx_words + 80),
                }
            if supports_freq_penalty:
                gen_kwargs["frequency_penalty"] = SCENE_QA_FREQUENCY_PENALTY
            if supports_repeat_penalty:
                gen_kwargs["repeat_penalty"] = SCENE_QA_REPEAT_PENALTY
            if supports_seed and retry_seed is not None:
                gen_kwargs["seed"] = retry_seed
            gen_kwargs.update(_with_task_type(provider, "prose", f"regenerate_scene_{current_scene.scene_id}"))

            resp = track(provider.generate(**gen_kwargs))
            output = resp.content
            assert isinstance(output, SceneRegenerationOutput)
            cleaned_text = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
            scene_updates: dict[str, Any] = {"narration_text": cleaned_text}
            if output.chapter_title is not None and output.chapter_title.strip():
                scene_updates["chapter_title"] = output.chapter_title.strip()
            candidate_updated = current_scene.model_copy(update=scene_updates)
            new_hard, new_hard_corr, new_soft, new_soft_corr = _collect_scene_qa_reasons(pos, candidate_updated)

            # Si era un reintento solo por SOFT warning y el reintento introdujo un HARD blocker, conservar la escena previa válida
            if not hard_reasons and new_hard:
                logger.warning(
                    "Job %s: Escena %d/%d reintento ligero por SOFT warning introdujo blocker; se conserva escena válida previa.",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                )
                break

            current_scene = candidate_updated
            scenes[pos] = current_scene
            hard_reasons, hard_corrections, soft_reasons, soft_corrections = (
                new_hard,
                new_hard_corr,
                new_soft,
                new_soft_corr,
            )

            if not hard_reasons:
                if soft_reasons:
                    logger.warning(
                        "Job %s: Escena %d/%d aprobada sin blockers; persiste(n) SOFT warning(s) no bloqueante(s): %s",
                        resolved_job_id,
                        current_scene.scene_id,
                        total_scenes,
                        " | ".join(r.lstrip("- ")[:120] for r in soft_reasons),
                    )
                else:
                    logger.info(
                        "Job %s: Escena %d/%d reparada y aprobada por Story Bible QA en intento %d/%d.",
                        resolved_job_id,
                        current_scene.scene_id,
                        total_scenes,
                        attempt,
                        max_attempts_for_scene,
                    )
                break

        # Fallback dedicado tras 3 reintentos: si persiste `repeated_scene_opening`,
        # reescribir/recortar únicamente la primera oración en una llamada corta dedicada
        # en vez de dejar pasar el duplicado.
        if pos > 0 and any("[repeated_scene_opening]" in r for r in hard_reasons):
            logger.warning(
                "Job %s: Escena %d/%d mantiene apertura duplicada tras %d reintentos; "
                "ejecutando llamada corta dedicada de reescritura de apertura.",
                resolved_job_id,
                current_scene.scene_id,
                total_scenes,
                max_attempts_for_scene,
            )
            rewritten_opening_text = _rewrite_scene_opening_only(
                scene_id=current_scene.scene_id,
                total_scenes=total_scenes,
                scene_text=current_scene.narration_text,
                prior_scenes=[(prior.scene_id, prior.narration_text) for prior in scenes[:pos]],
                prev_scene_text=scenes[pos - 1].narration_text,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
            )
            if rewritten_opening_text and rewritten_opening_text != current_scene.narration_text:
                current_scene = current_scene.model_copy(update={"narration_text": rewritten_opening_text})
                scenes[pos] = current_scene
                hard_reasons, hard_corrections, soft_reasons, soft_corrections = _collect_scene_qa_reasons(
                    pos, current_scene
                )

        # Fallback determinista tras agotar reintentos: si persiste `timeline_date_contradiction`,
        # reemplazar directamente la fecha ofensora por la fecha canónica de `story_bible.verified_timeline`
        # en el mismo formato textual, loguear WARNING y re-validar antes de decidir abortar.
        if any("[timeline_date_contradiction]" in r for r in hard_reasons):
            repaired_date_text, date_replacements = repair_timeline_date_contradictions_deterministically(
                current_scene.narration_text,
                story_bible,
                scene_id=current_scene.scene_id,
                fact_pack=fact_pack,
            )
            if date_replacements and repaired_date_text != current_scene.narration_text:
                repl_summary = ", ".join(
                    f"{old!r} -> {new!r}" for old, new in date_replacements
                )
                logger.warning(
                    "Job %s: Escena %d/%d aplicó fallback determinístico para `timeline_date_contradiction` "
                    "tras %d reintentos (%s); re-validando escena.",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                    max_attempts_for_scene,
                    repl_summary,
                )
                current_scene = current_scene.model_copy(update={"narration_text": repaired_date_text})
                scenes[pos] = current_scene
                hard_reasons, hard_corrections, soft_reasons, soft_corrections = _collect_scene_qa_reasons(
                    pos, current_scene
                )

        # Fallback determinista: si SOLO quedó meta-comentario tras agotar reintentos, limpiar la oración meta
        if hard_reasons and all("[meta_commentary]" in r for r in hard_reasons):
            stripped_text, removed_meta = strip_script_meta_sentences(current_scene.narration_text)
            if removed_meta and stripped_text != current_scene.narration_text:
                current_scene = current_scene.model_copy(update={"narration_text": stripped_text})
                scenes[pos] = current_scene
                hard_reasons, hard_corrections, soft_reasons, soft_corrections = _collect_scene_qa_reasons(
                    pos, current_scene
                )

        # Si en Escena 1 tras los reintentos normales el ÚNICO fallo restante es `scene1_weak_opening`,
        # ejecutar una micro-reescritura enfocada únicamente en la primera oración; y si `scene1_weak_opening`
        # persiste (solo o junto a otros), degradarlo a WARNING no bloqueante en vez de abortar el job.
        if pos == 0 and any("[scene1_weak_opening]" in r for r in hard_reasons):
            if max_attempts_for_scene > 0 and all("[scene1_weak_opening]" in r for r in hard_reasons):
                logger.warning(
                    "Job %s: Escena %d/%d mantiene únicamente `scene1_weak_opening` tras reintentos; "
                    "ejecutando micro-reescritura enfocada en la primera oración.",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                )
                rewritten_s1 = _rewrite_scene1_weak_opening_only(
                    scene_text=current_scene.narration_text,
                    weak_opening_reason=" | ".join(
                        r.lstrip("- ") for r in hard_reasons if "[scene1_weak_opening]" in r
                    ),
                    channel_cfg=channel_cfg,
                    prompts_root=prompts_root,
                    provider=provider,
                    track=track,
                    temperature=temperature,
                    configured_max_tokens=configured_max_tokens,
                )
                if rewritten_s1 and rewritten_s1 != current_scene.narration_text:
                    cand_s1 = current_scene.model_copy(update={"narration_text": rewritten_s1})
                    new_hard_s1, new_hard_corr_s1, new_soft_s1, new_soft_corr_s1 = _collect_scene_qa_reasons(
                        pos, cand_s1
                    )
                    non_weak_new = [r for r in new_hard_s1 if "[scene1_weak_opening]" not in r]
                    if not non_weak_new:
                        current_scene = cand_s1
                        scenes[pos] = current_scene
                        hard_reasons, hard_corrections, soft_reasons, soft_corrections = (
                            new_hard_s1,
                            new_hard_corr_s1,
                            new_soft_s1,
                            new_soft_corr_s1,
                        )

            weak_remaining = [r for r in hard_reasons if "[scene1_weak_opening]" in r]
            if weak_remaining:
                logger.warning(
                    "Job %s: Escena %d/%d mantiene `scene1_weak_opening` tras reintentos; "
                    "degradando a WARNING no bloqueante: %s",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                    " | ".join(r.lstrip("- ")[:140] for r in weak_remaining),
                )
                hard_reasons = [r for r in hard_reasons if "[scene1_weak_opening]" not in r]
                soft_reasons = [*soft_reasons, *weak_remaining]

        # Circuit breaker tras agotar los 3 reintentos (incluyendo edición quirúrgica):
        # Si el ÚNICO problema restante es drift temporal puramente narrativo (`time_window_violation`
        # o `chaotic decade jumps` dentro de `narration_text`) Y los metadatos visuales (`date_label`,
        # `primary_year`, `evidence_bullets`, `visual_prompt`) son válidos y coherentes, degradar a
        # WARNING en lugar de abortar el job con `STORY_BIBLE_SCENE_QA_FAILED` (exit code 1).
        if hard_reasons and _is_circuit_breaker_degradable_temporal_drift(hard_reasons):
            curr_ol_cb = next(
                (item for item in (story_bible.scene_outline or ()) if item.scene_index == current_scene.scene_id),
                None,
            )
            visual_meta_ok, visual_meta_issues = _scene_visual_metadata_is_coherent(
                current_scene,
                story_bible=story_bible,
                outline_item=curr_ol_cb,
                language=script.language,
            )
            if visual_meta_ok:
                logger.warning(
                    "Job %s: Escena %d/%d — circuit breaker activado tras %d reintentos: metadatos visuales "
                    "válidos y coherentes; degradando drift temporal puramente narrativo a WARNING no bloqueante: %s",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                    max_attempts_for_scene,
                    " | ".join(r.lstrip("- ")[:160] for r in hard_reasons),
                )
                soft_reasons = [*soft_reasons, *hard_reasons]
                hard_reasons = []
            else:
                logger.warning(
                    "Job %s: Escena %d/%d — circuit breaker NO aplicado porque los metadatos visuales presentan "
                    "inconsistencias (%s); se mantiene HARD FAIL.",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                    "; ".join(visual_meta_issues[:4]),
                )

        if hard_reasons:
            unresolved[current_scene.scene_id] = hard_reasons
        elif soft_reasons:
            logger.warning(
                "Job %s: Escena %d/%d continúa con SOFT warning(s) no bloqueante(s): %s",
                resolved_job_id,
                current_scene.scene_id,
                total_scenes,
                " | ".join(r.lstrip("- ")[:120] for r in soft_reasons),
            )

    if unresolved:
        details = "; ".join(
            f"Scene {sid}: " + " | ".join(r.lstrip("- ") for r in r_list)
            for sid, r_list in sorted(unresolved.items())
        )
        logger.error(
            "Job %s: QA por escena contra Story Bible falló tras %d reintentos por escena; abortando job. %s",
            resolved_job_id,
            MAX_SCENE_QA_RETRIES,
            details,
        )
        if on_abort_cleanup is not None:
            on_abort_cleanup()
        has_continuity_restart = any(
            any("SCENE_CONTINUITY_OR_RESTART_ERROR" in r for r in r_list)
            for r_list in unresolved.values()
        )
        if has_continuity_restart and all(
            all("SCENE_CONTINUITY_OR_RESTART_ERROR" in r for r in r_list)
            for r_list in unresolved.values()
        ):
            final_cont_issues = detect_scene_continuity_or_restart(
                [s.narration_text for s in scenes],
                threshold=0.25,
                excluded_entities=overlap_excluded_entities,
            )
            repeated_list: list[str] = []
            for ci in final_cont_issues:
                for rf in ci.repeated_facts:
                    if rf not in repeated_list:
                        repeated_list.append(rf)
            raise SceneContinuityOrRestartError(
                f"SCENE_CONTINUITY_OR_RESTART_ERROR (job {resolved_job_id}): "
                f"{len(unresolved)} escena(s) fallaron continuidad/anti-restart tras {MAX_SCENE_QA_RETRIES} reintentos. "
                f"Detalle: {details}",
                issues=final_cont_issues,
                forbidden_repeated_facts=repeated_list,
            )
        raise SceneStoryBibleError(
            f"STORY_BIBLE_SCENE_QA_FAILED (job {resolved_job_id}): "
            f"{len(unresolved)} escena(s) fallaron la validación determinista tras {MAX_SCENE_QA_RETRIES} reintentos. "
            f"Detalle: {details}"
        )

    # Sincronizar `primary_year`/`date_label` de cualquier escena cuya narración fue modificada en QA
    sb_era_sync = infer_default_era(story_bible.canonical_timeframe)
    for pos_sync, sc_sync in enumerate(scenes):
        orig_sc = script.scenes[pos_sync] if pos_sync < len(script.scenes) else None
        if orig_sc is not None and sc_sync.narration_text == orig_sc.narration_text:
            continue
        ol_sync = next(
            (item for item in (story_bible.scene_outline or ()) if item.scene_index == sc_sync.scene_id),
            None,
        )
        is_ep_sync = (pos_sync == len(scenes) - 1) and bool(
            ol_sync is not None
            and (bool(getattr(ol_sync, "is_epilogue", False)) or bool(getattr(ol_sync, "open_end", False)))
        )
        synced_py, synced_dl = derive_scene_date_from_own_context(
            sc_sync.narration_text,
            outline_item=ol_sync,
            default_era=sb_era_sync,
            is_epilogue=is_ep_sync,
            language=channel_cfg.language,
        )
        if synced_py is not None and synced_dl is not None:
            scenes[pos_sync] = sc_sync.model_copy(
                update={"primary_year": synced_py, "date_label": synced_dl}
            )

    return script.model_copy(update={"scenes": scenes})


def _rewrite_scene_opening_only(
    *,
    scene_id: int,
    total_scenes: int,
    scene_text: str,
    prior_scenes: Sequence[tuple[int, str]],
    prev_scene_text: str | None,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
) -> str:
    """Llamada corta dedicada para reescribir únicamente la primera oración de una escena cuya apertura colisiona.

    Si la nueva apertura aún colisiona con una escena anterior y la escena tiene >= 2 oraciones cuya
    segunda oración no colisiona, recorta la primera oración duplicada como respaldo determinista.
    """
    logger = get_logger(__name__)
    sentences = _split_sentences(scene_text)
    if not sentences:
        return scene_text
    current_first = sentences[0]
    rest_of_scene = " ".join(sentences[1:]).strip()

    forbidden_lines: list[str] = []
    for prior_sid, prior_txt in prior_scenes:
        p_sents = _split_sentences(prior_txt)
        if p_sents:
            forbidden_lines.append(f"- Scene {prior_sid}: {p_sents[0]!r}")
    forbidden_text = "\n".join(forbidden_lines) or "(none)"

    opening_variety = _resolve_opening_variety_instruction(prompts_root, prev_scene_text)

    def _collides_with_prior(candidate_text: str) -> bool:
        for prior_sid, prior_txt in prior_scenes:
            if (
                detect_repeated_scene_opening(
                    prior_txt,
                    candidate_text,
                    prev_scene_index=prior_sid,
                    scene_index=scene_id,
                    threshold=0.70,
                )
                is not None
            ):
                return True
        return False

    try:
        rewrite_prompt = _render_prompt(
            prompts_root,
            PROMPT_REWRITE_SCENE_OPENING,
            scene_id=scene_id,
            total_scenes=total_scenes,
            channel_name=channel_cfg.name,
            language=channel_cfg.language,
            opening_variety_instruction=opening_variety,
            forbidden_opening_sentences=forbidden_text,
            current_first_sentence=current_first,
            rest_of_scene=rest_of_scene or "(single-sentence scene)",
        )
        resp = track(
            provider.generate(
                system=rewrite_prompt,
                prompt=(
                    f"Rewrite ONLY the single opening sentence of Scene {scene_id} so it is completely distinct "
                    "from every forbidden opening sentence above. Return ONLY valid JSON."
                ),
                json_schema=SceneRegenerationOutput,
                temperature=round(min(0.85, temperature + 0.25), 2),
                max_tokens=_scene_regen_max_tokens(70),
                **_with_task_type(provider, "prose", f"rewrite_opening_scene_{scene_id}"),
            )
        )
        output = resp.content
        assert isinstance(output, SceneRegenerationOutput)
        cleaned_resp = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
        new_sents = _split_sentences(cleaned_resp)
        new_first = new_sents[0].strip() if new_sents else cleaned_resp.strip()
        if new_first and new_first[-1] not in ".!?":
            new_first = f"{new_first}."
        candidate = f"{new_first} {rest_of_scene}".strip() if rest_of_scene else new_first
        if candidate and not _collides_with_prior(candidate):
            return candidate
    except Exception as exc:
        logger.warning(
            "Escena %d/%d: falló la llamada corta de reescritura de apertura (%s).",
            scene_id,
            total_scenes,
            exc,
        )

    # Respaldo determinista: recortar la primera oración duplicada si el resto es válido y no colisiona
    if rest_of_scene and not _collides_with_prior(rest_of_scene):
        return rest_of_scene
    return scene_text


def _rewrite_scene1_weak_opening_only(
    *,
    scene_text: str,
    weak_opening_reason: str,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
) -> str:
    """Micro-reescritura enfocada únicamente en la primera oración de Escena 1 ante `scene1_weak_opening`."""
    logger = get_logger(__name__)
    sentences = _split_sentences(scene_text)
    if not sentences:
        return scene_text
    current_first = sentences[0]
    rest_of_scene = " ".join(sentences[1:]).strip()

    try:
        rewrite_prompt = _render_prompt(
            prompts_root,
            PROMPT_REWRITE_SCENE1_OPENING,
            channel_name=channel_cfg.name,
            language=channel_cfg.language,
            weak_opening_reason=weak_opening_reason,
            current_first_sentence=current_first,
            rest_of_scene=rest_of_scene or "(single-sentence scene)",
        )
        resp = track(
            provider.generate(
                system=rewrite_prompt,
                prompt=(
                    "Rewrite ONLY the opening sentence of Scene 1 so it removes the dry 'In <year>,' prefix "
                    "(or moves the year to the second sentence) while keeping all facts intact. Return ONLY valid JSON."
                ),
                json_schema=SceneRegenerationOutput,
                temperature=round(min(0.85, temperature + 0.15), 2),
                max_tokens=_scene_regen_max_tokens(90),
                **_with_task_type(provider, "prose", "rewrite_opening_scene_1"),
            )
        )
        output = resp.content
        assert isinstance(output, SceneRegenerationOutput)
        cleaned_resp = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
        if not cleaned_resp:
            return scene_text
        if cleaned_resp[-1] not in ".!?":
            cleaned_resp = f"{cleaned_resp}."
        candidate = f"{cleaned_resp} {rest_of_scene}".strip() if rest_of_scene else cleaned_resp
        if detect_second_person_perspective(candidate) or detect_script_meta_commentary(candidate):
            return scene_text
        return candidate
    except Exception as exc:
        logger.warning("Escena 1: falló la micro-reescritura de `scene1_weak_opening` (%s).", exc)
        return scene_text


def _resolve_sleep_perspective_instruction(
    prompts_root: Path,
    narrative_perspective: str,
) -> str:
    """Carga desde `prompts/` la instrucción de perspectiva fijada para `sleep_history`."""
    prompt_file = (
        PROMPT_SLEEP_PERSPECTIVE_THIRD_PERSON
        if narrative_perspective == "third_person"
        else PROMPT_SLEEP_PERSPECTIVE_SECOND_PERSON
    )
    return _render_prompt(prompts_root, prompt_file).strip()


def enforce_script_perspective_gate(
    *,
    resolved_job_id: str,
    script: ScriptDocument,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
    verified_quotes: Sequence[str] = (),
) -> ScriptDocument:
    """Ejecuta el validador `validate_script_for_audio` en `script` para TODOS los modos y auto-repara
    (hasta 2 pasadas por escena) cualquier `PERSPECTIVE_VIOLATION` antes de guardar `02_script.json`.
    """
    logger = get_logger(__name__)
    mode = normalize_channel_mode(channel_cfg.channel_mode)
    scenes = list(script.scenes)
    total_scenes = len(scenes)
    if total_scenes == 0:
        return script

    is_spanish_script = (script.language or channel_cfg.language or "").strip().lower().startswith("es")
    if is_spanish_script:
        for idx, sc in enumerate(scenes):
            norm_narr = normalize_spanish_narration(sc.narration_text)
            if norm_narr != sc.narration_text:
                logger.info(
                    "[QA GATE SCRIPT-FINAL] Job %s: Escena %d/%d comillas y puntuación "
                    "normalizada determinísticamente antes del QA.",
                    resolved_job_id,
                    sc.scene_id,
                    total_scenes,
                )
                scenes[idx] = sc.model_copy(update={"narration_text": norm_narr})

    initial_violations = validate_script_for_audio(
        [sc.narration_text for sc in scenes],
        channel_mode=mode,
    )
    if not initial_violations:
        return script

    def _find_violating_scene_indices(current_scenes: Sequence[Scene]) -> dict[int, list[str]]:
        narrs = [sc.narration_text for sc in current_scenes]
        bad: dict[int, list[str]] = {}
        if mode == "sleep_history":
            for idx_1based, snippet in detect_sleep_perspective_shift(narrs):
                bad.setdefault(idx_1based, []).append(
                    f"PERSPECTIVE_VIOLATION (sleep_history): forbidden perspective shift in Scene {idx_1based}: {snippet[:120]!r}"
                )
        elif mode == "archive_documentary":
            for idx_1based, sc in enumerate(current_scenes, start=1):
                sp_hits = detect_second_person_perspective(sc.narration_text, verified_quotes=verified_quotes)
                if sp_hits:
                    bad.setdefault(idx_1based, []).append(
                        f"PERSPECTIVE_VIOLATION (archive_documentary): forbidden 2nd-person pronoun(s): {', '.join(sp_hits[:4])}"
                    )
                arch_hits = detect_sleep_archetype_leakage(sc.narration_text)
                if arch_hits:
                    bad.setdefault(idx_1based, []).append(
                        f"MODE_LEAKAGE (archive_documentary): sleep archetype phrase(s): {', '.join(arch_hits[:3])}"
                    )
        return bad

    locked_perspective = (
        infer_sleep_narrative_perspective(scenes[0].narration_text)
        if mode == "sleep_history"
        else "third_person"
    )
    perspective_instruction = _resolve_sleep_perspective_instruction(prompts_root, locked_perspective)

    violating_map = _find_violating_scene_indices(scenes)
    for idx_1based in sorted(violating_map.keys()):
        pos = idx_1based - 1
        if pos < 0 or pos >= total_scenes:
            continue
        current_scene = scenes[pos]
        prev_tail = (
            compress_previous_scene_summary(
                scenes[pos - 1].narration_text,
                chapter_title=scenes[pos - 1].chapter_title,
                max_words=15,
            )
            if pos > 0
            else "(opening scene)"
        )
        for attempt in range(1, MAX_PERSPECTIVE_REPAIR_RETRIES + 1):
            curr_bad = _find_violating_scene_indices(scenes).get(idx_1based, [])
            if not curr_bad:
                break
            violation_detail = " | ".join(curr_bad)
            logger.warning(
                "Job %s: PERSPECTIVE_VIOLATION en Escena %d/%d (modo=%s, perspectiva=%s, intento %d/%d): %s",
                resolved_job_id,
                current_scene.scene_id,
                total_scenes,
                mode,
                locked_perspective,
                attempt,
                MAX_PERSPECTIVE_REPAIR_RETRIES,
                violation_detail,
            )
            approx_words = max(45, _word_count(current_scene.narration_text))
            fix_prompt = _render_prompt(
                prompts_root,
                PROMPT_FIX_PERSPECTIVE_SCENE,
                scene_id=current_scene.scene_id,
                total_scenes=total_scenes,
                channel_name=channel_cfg.name,
                channel_mode=mode,
                language=channel_cfg.language,
                narrative_perspective=locked_perspective,
                narrative_perspective_instruction=perspective_instruction,
                violation_detail=violation_detail,
                prev_scene_tail=prev_tail,
                failed_scene_text=current_scene.narration_text,
                target_words=approx_words,
            )
            resp = track(
                provider.generate(
                    system=fix_prompt,
                    prompt=(
                        f"Rewrite ONLY Scene {current_scene.scene_id} strictly in {locked_perspective} "
                        "to eliminate the PERSPECTIVE_VIOLATION above. Return ONLY valid JSON."
                    ),
                    json_schema=SceneRegenerationOutput,
                    temperature=round(min(0.85, temperature + 0.1 * attempt), 2),
                    max_tokens=_scene_regen_max_tokens(approx_words + 80),
                    **_with_task_type(provider, "prose", f"fix_perspective_scene_{current_scene.scene_id}"),
                )
            )
            output = resp.content
            assert isinstance(output, SceneRegenerationOutput)
            repaired_text = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
            current_scene = current_scene.model_copy(update={"narration_text": repaired_text})
            scenes[pos] = current_scene
            if not _find_violating_scene_indices(scenes).get(idx_1based):
                logger.info(
                    "Job %s: PERSPECTIVE_VIOLATION en Escena %d/%d auto-reparado en intento %d/%d (perspectiva=%s).",
                    resolved_job_id,
                    current_scene.scene_id,
                    total_scenes,
                    attempt,
                    MAX_PERSPECTIVE_REPAIR_RETRIES,
                    locked_perspective,
                )
                break

    final_violations = validate_script_for_audio(
        [sc.narration_text for sc in scenes],
        channel_mode=mode,
    )
    if final_violations:
        detail = " | ".join(final_violations)
        raise PerspectiveViolationError(
            f"Job {resolved_job_id}: PERSPECTIVE_VIOLATION en modo '{mode}' tras "
            f"{MAX_PERSPECTIVE_REPAIR_RETRIES} intentos de reparación en script: {detail}"
        )

    return script.model_copy(update={"scenes": scenes})


def _find_surgical_offending_sentences(
    scene_text: str,
    *,
    scene_id: int,
    findings: Sequence[Any],
    prior_scene_pairs: Sequence[tuple[int, str]],
) -> list[tuple[int, str, str, list[str]]]:
    """Localiza las oraciones exactas ofensoras para reparación quirúrgica (`banned_cliche` / `duplicate_sentence`).

    Devuelve tuplas `(sentence_idx, offending_sentence, category, forbidden_items)`.
    """
    sents = _split_sentences(scene_text)
    if not sents:
        return []

    by_idx: dict[int, dict[str, Any]] = {}

    def _register(idx: int, category: str, item: str) -> None:
        entry = by_idx.setdefault(idx, {"categories": set(), "items": []})
        entry["categories"].add(category)
        cleaned = str(item or "").strip()
        if cleaned and cleaned.casefold() not in {x.casefold() for x in entry["items"]}:
            entry["items"].append(cleaned)

    for finding in findings:
        cat = getattr(finding, "category", "")
        samples = list(getattr(finding, "samples", ()) or ())
        if cat in {"banned_cliche", "confession_filler_prose"}:
            for cliche in samples:
                cliche_cf = str(cliche or "").strip().casefold()
                if not cliche_cf:
                    continue
                for s_idx, sent in enumerate(sents):
                    if cliche_cf in sent.casefold():
                        _register(s_idx, cat, str(cliche))
        elif cat == "consecutive_sensory_repetition":
            for motif in samples:
                motif_clean = str(motif or "").strip()
                motif_cf = motif_clean.casefold()
                if not motif_cf:
                    continue
                matched_any = False
                for s_idx, sent in enumerate(sents):
                    if motif_cf in sent.casefold():
                        _register(s_idx, "consecutive_sensory_repetition", motif_clean)
                        matched_any = True
                if not matched_any:
                    motif_tokens = [
                        w for w in re.findall(r"[a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ']+", motif_cf) if len(w) >= 3
                    ]
                    if motif_tokens:
                        for s_idx, sent in enumerate(sents):
                            sent_low = sent.casefold()
                            hits = sum(1 for tok in motif_tokens if tok[:4] in sent_low)
                            if hits >= max(2, int(round(len(motif_tokens) * 0.75))):
                                _register(s_idx, "consecutive_sensory_repetition", motif_clean)
        elif cat == "duplicate_sentence":
            dup_targets = list(samples)
            for dup_hit in detect_duplicate_sentences_in_scene(
                scene_text,
                scene_index=scene_id,
                previous_scenes=prior_scene_pairs,
            ):
                dup_targets.append(dup_hit.sentence)
            for target in dup_targets:
                target_norm = _normalize_sentence(str(target or ""))
                if not target_norm:
                    continue
                for s_idx, sent in enumerate(sents):
                    sent_norm = _normalize_sentence(sent)
                    if sent_norm == target_norm or (
                        sent_norm and sentence_similarity(sent_norm, target_norm) >= 0.70
                    ):
                        _register(s_idx, "duplicate_sentence", sent)

    results: list[tuple[int, str, str, list[str]]] = []
    for s_idx in sorted(by_idx.keys()):
        cats = "+".join(sorted(by_idx[s_idx]["categories"]))
        results.append((s_idx, sents[s_idx], cats, by_idx[s_idx]["items"]))
    return results


def _repair_offending_sentence_surgically(
    *,
    scene_text: str,
    sentence_idx: int,
    offending_sentence: str,
    issue_category: str,
    forbidden_items: Sequence[str],
    scene_id: int,
    total_scenes: int,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
) -> str:
    """Reescribe quirúrgicamente SOLO la oración ofensora + 1 oración de contexto usando `PROSE`."""
    sents = _split_sentences(scene_text)
    if not sents or sentence_idx < 0 or sentence_idx >= len(sents):
        return scene_text
    if sentence_idx > 0:
        context_sentence = sents[sentence_idx - 1]
    elif sentence_idx + 1 < len(sents):
        context_sentence = sents[sentence_idx + 1]
    else:
        context_sentence = "(no adjacent context sentence)"

    forbidden_text = "\n".join(f'- "{item}"' for item in forbidden_items[:8]) or "- (avoid original phrasing)"
    prompt_sys = _render_prompt(
        prompts_root,
        PROMPT_REPAIR_SENTENCE_SURGICAL,
        scene_id=scene_id,
        total_scenes=total_scenes,
        channel_name=channel_cfg.name,
        channel_mode=normalize_channel_mode(channel_cfg.channel_mode),
        language=channel_cfg.language,
        issue_category=issue_category,
        forbidden_items=forbidden_text,
        context_sentence=context_sentence,
        offending_sentence=offending_sentence,
    )
    resp = track(
        provider.generate(
            system=prompt_sys,
            prompt=(
                f"Rewrite ONLY the single offending sentence from Scene {scene_id} without using any "
                "forbidden or duplicated words/phrases. Return ONLY valid JSON."
            ),
            json_schema=SceneRegenerationOutput,
            temperature=round(min(0.85, temperature + 0.1), 2),
            max_tokens=_scene_regen_max_tokens(max(40, _word_count(offending_sentence) + 40)),
            **_with_task_type(provider, "prose", f"repair_sentence_scene_{scene_id}"),
        )
    )
    output = resp.content
    assert isinstance(output, SceneRegenerationOutput)
    replacement = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
    if not replacement:
        return scene_text
    if offending_sentence in scene_text:
        return scene_text.replace(offending_sentence, replacement, 1)
    updated_sents = list(sents)
    updated_sents[sentence_idx] = replacement
    return " ".join(updated_sents)


# Avisos del gate que una reescritura de diálogo tampoco puede introducir (los errores se controlan todos).
_CONFESSION_DIALOGUE_REPAIR_WARNINGS = frozenset(
    {"cast_bible_violation", "consecutive_scene_overlap", "unbalanced_punctuation"}
)
_TEXT_WRAPPER_RE = re.compile(r'^\s*(?:```\w*|"""|\*{3,})\s*$', re.MULTILINE)
_TEXT_PREAMBLE_RE = re.compile(
    r"^\s*(?:aqu[ií]\s+(?:est[áa]|tienes|va)|(?:el\s+)?texto\s+(?:editado|completo))\b[^\n]{0,80}:\s*\n+", re.IGNORECASE
)


def _confession_plain_text_narration(resp: LLMResponse, *, language: str) -> str:
    """Narración de una respuesta en texto plano, sin envoltorios del modelo y con comillas y etiquetas normalizadas."""
    if not isinstance(resp.content, str):
        raise TypeError(f"se esperaba texto plano y llegó {type(resp.content).__name__}")
    raw = _TEXT_PREAMBLE_RE.sub("", _TEXT_WRAPPER_RE.sub("", resp.content).strip())
    return normalize_dialogue_voice_tags(normalize_spanish_narration(_clean_llm_narration(raw, language=language)))


def _confession_gate_fingerprint(findings: Sequence[Any], scene_ids: Collection[int]) -> set[tuple[str, int | None, str]]:
    """Identifica los fallos del gate en `scene_ids` para comparar un guion antes y después de una reescritura."""
    keys: set[tuple[str, int | None, str]] = set()
    for finding in findings:
        if finding.category in _CONFESSION_DIALOGUE_CATEGORIES:
            continue
        if finding.severity != "error" and finding.category not in _CONFESSION_DIALOGUE_REPAIR_WARNINGS:
            continue
        if finding.scene_id is not None and finding.scene_id not in scene_ids:
            continue
        samples = tuple(finding.samples or ()) if finding.category in _CONFESSION_DIALOGUE_REPAIR_WARNINGS else ()
        keys.update((finding.category, finding.scene_id, str(sample)) for sample in samples or ("",))
    return keys


def _rewrite_confession_scene_dialogue(
    scenes: Sequence[Scene],
    pos: int,
    *,
    cast_bible: CastBible | None,
    language: str,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
) -> str:
    """Pide al LLM la escena `pos` con su discurso indirecto convertido en réplicas `"..."`.

    La respuesta es texto plano: en modo JSON, los modelos locales escriben la comilla de la réplica sin escapar, eso
    cierra el string y la escena llega cortada (caso `20270101_003`, 8 de 8 reparaciones descartadas).
    El Acto 4 se edita por secciones: el modelo nunca recibe los encabezados de Actualización, que se reponen tal cual.
    """
    scene = scenes[pos]
    role = resolve_confession_scene_role(pos, len(scenes))
    sections = (
        split_confession_update_sections(scene.narration_text) if role == "acto_4" else [("", scene.narration_text)]
    )
    prev_tail = last_sentences(scenes[pos - 1].narration_text, count=2) if pos > 0 else "(es la primera escena)"
    target = CONFESSION_DIALOGUE_REPAIR_SCENE_TARGET
    rewritten: list[str] = []
    for header, raw_body in sections:
        body = raw_body.strip()
        ratio, spoken_words, _quotes = compute_direct_dialogue_ratio(body)
        words = _word_count(body)
        if not body or ratio >= target:
            rewritten.append(header + raw_body)
            continue
        system = _select_confession_prompt_sections(
            _render_prompt(
                prompts_root,
                PROMPT_REPAIR_SCENE_DIALOGUE_CONFESIONES,
                scene_id=scene.scene_id,
                total_scenes=len(scenes),
                current_pct=round(ratio * 100),
                target_pct=round(target * 100),
                missing_words=max(1, math.ceil(words * target) - spoken_words),
                min_words=round(words * 0.95),
                max_words=round(words * 1.2),
                cast_bible_block=format_cast_bible_prompt_block(cast_bible),
                prev_scene_tail=prev_tail,
                scene_text=body,
            ),
            role=role,
            total_scenes=len(scenes),
        )
        resp = track(
            provider.generate(
                system=system,
                prompt=(
                    f"Edita el texto completo de la Escena {scene.scene_id} (unas {words} palabras) con más réplicas "
                    'entre comillas dobles ("..."). Responde SOLO con el texto editado.'
                ),
                temperature=temperature,
                max_tokens=_scene_regen_max_tokens(round(words * 1.2) + 100),
                **_with_task_type(provider, "prose", f"repair_dialogue_scene_{scene.scene_id}"),
            )
        )
        edited = _confession_plain_text_narration(resp, language=language)
        if len(sections) > 1 and (
            find_confession_update_markers(edited) or compute_direct_dialogue_ratio(edited)[0] <= ratio
        ):
            edited = body  # esta sección no mejoró: conservar la original sin perder las demás
        lead = raw_body[: len(raw_body) - len(raw_body.lstrip())]
        trail = raw_body[len(raw_body.rstrip()) :]
        rewritten.append(f"{header}{lead}{edited}{trail}")
    return "".join(rewritten)


def _fix_confession_rewrite(
    scenes: Sequence[Scene], pos: int, text: str, *, cast_bible: CastBible | None
) -> str:
    """Corrige sin LLM una reescritura antes de juzgarla, para no descartarla por una coma o una comilla."""
    return fix_confession_text(
        text,
        role=resolve_confession_scene_role(pos, len(scenes)),
        cast_bible=cast_bible,
        context=" ".join(sc.narration_text for sc in scenes),
    )


def _repair_confession_introductions(
    text: str,
    *,
    job_id: str,
    scene_id: int,
    prior_texts: Sequence[str],
    cast_bible: CastBible | None,
    names: BannedNameReplacer,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
) -> str:
    """Reescribe solo la frase que nombra a alguien sin decir quién es o que presenta al narrador como un currículum.

    El LLM recibe el mensaje exacto del control y esa frase, no la escena: al reescribirla entera arreglaba un fallo y
    metía otro (`20270102_002`, 12 reparaciones sin éxito). Hasta `MAX_CONFESSION_INTRODUCTION_REPAIR_ATTEMPTS` intentos.
    """
    logger = get_logger(__name__)
    who_is_who = ["- (sin ficha)"]
    if cast_bible is not None:
        narrator = f"- Quien narra: {cast_bible.protagonist_name or 'sin nombre'}, {cast_bible.narrator_role}"
        antagonist = f"- {cast_bible.antagonist_name}: {cast_bible.antagonist_relation}"
        who_is_who = [narrator, antagonist, *(f"- {item}" for item in cast_bible.supporting_characters)]
    for attempt in range(1, MAX_CONFESSION_INTRODUCTION_REPAIR_ATTEMPTS + 1):
        issues = find_introduction_issues(text, cast_bible=cast_bible, prior_texts=prior_texts)
        if not issues:
            break
        logger.warning(
            "Job %s: Escena %d, reparación puntual de la presentación de personajes (intento %d/%d): %s",
            job_id,
            scene_id,
            attempt,
            MAX_CONFESSION_INTRODUCTION_REPAIR_ATTEMPTS,
            " | ".join(message for issue in issues for message in issue.messages),
        )
        for issue in reversed(issues):  # de atrás para adelante, para no correr las posiciones
            fragment = text[issue.start : issue.end]
            words = _word_count(fragment)
            phrases = [(name, introduction_phrase(name, cast_bible)) for name in issue.names]
            system = _render_prompt(
                prompts_root,
                PROMPT_REPAIR_INTRODUCTION_CONFESIONES,
                channel_name=channel_cfg.name,
                failure_details="\n".join(f"- {message}" for message in issue.messages),
                who_is_who="\n".join(who_is_who),
                suggested_phrases=" ".join(f'En vez de "{name}" escribe "{phrase}".' for name, phrase in phrases if phrase),
                previous_text=last_sentences(text[: issue.start], count=2) or "(es el comienzo de la escena)",
                fragment=fragment,
            )
            sections = {
                "SIN_PRESENTAR": bool(issue.names),
                "CURRICULUM": any(category == "confession_abrupt_introduction" for category, _message in issue.failures),
            }
            resp = track(
                provider.generate(
                    system=_CONFESSION_PROMPT_SECTION_RE.sub(lambda m: m[2] if sections[m[1]] else "", system),
                    prompt="Responde SOLO con el fragmento corregido.",
                    temperature=round(min(0.85, temperature + 0.1 * (attempt - 1)), 2),
                    max_tokens=_scene_regen_max_tokens(words * 2 + 60),
                    **_with_task_type(provider, "prose", f"repair_introduction_scene_{scene_id}"),
                )
            )
            edited = _confession_plain_text_narration(resp, language=channel_cfg.language)
            edited = names.replace([edited], known_text=text)[0]
            candidate = f"{text[: issue.start]}{edited}{text[issue.end :]}"
            problems = _confession_introduction_candidate_issues(
                text, candidate, fragment, edited, cast_bible=cast_bible, prior_texts=prior_texts
            )
            if problems:
                logger.warning(
                    "Job %s: Escena %d, presentación reescrita descartada (%s).", job_id, scene_id, "; ".join(problems)
                )
                continue
            text = candidate
    return text


def _confession_introduction_candidate_issues(
    old_text: str,
    new_text: str,
    old_fragment: str,
    new_fragment: str,
    *,
    cast_bible: CastBible | None,
    prior_texts: Sequence[str],
) -> list[str]:
    """Motivos para descartar una presentación reescrita; vacío si corrige el fallo sin romper el resto de la escena."""
    problems: list[str] = []
    old_words, new_words = _word_count(old_fragment), _word_count(new_fragment)
    if not old_words * 0.5 <= new_words <= old_words * 2 + 25:
        problems.append(f"extensión {old_words} -> {new_words} palabras")
    if new_fragment.count('"') != old_fragment.count('"'):
        problems.append("cambió las réplicas")
    # Restos del prompt que copian los modelos locales: "mi [vínculo] María", "CAST_BIBLE", "$35 años".
    if re.search(r"[\[\]{}_*`]|https?:|\$\s?\d+\s+años", strip_dialogue_voice_tags(new_fragment)):
        problems.append("marcas ajenas a la narración")
    if detect_truncated_block_ending(new_fragment, language=None) and not detect_truncated_block_ending(
        old_fragment, language=None
    ):
        problems.append("frase incompleta")
    known_text = " ".join([cast_bible.model_dump_json() if cast_bible is not None else "", *prior_texts, old_text])
    problems += detect_confession_dialogue_rewrite_issues(old_fragment, new_fragment, known_text=known_text)

    def _broken(text: str) -> tuple[int, set[str]]:
        found = find_block_coherence_issues(text, role=None, cast_bible=cast_bible, prior_texts=prior_texts)
        pending = sum(len(i.messages) for i in find_introduction_issues(text, cast_bible=cast_bible, prior_texts=prior_texts))
        return pending, {category for category, _message, _samples in found if category not in INTRODUCTION_CATEGORIES}

    (old_pending, old_other), (new_pending, new_other) = _broken(old_text), _broken(new_text)
    if new_pending >= old_pending:
        problems.append("el fallo sigue")
    return problems + sorted(new_other - old_other)


def _confession_dialogue_candidate_issues(
    scenes: Sequence[Scene],
    pos: int,
    new_text: str,
    *,
    cast_bible: CastBible | None,
    collect_findings: Callable[[Sequence[Scene]], Sequence[Any]],
) -> list[str]:
    """Motivos para descartar una reescritura de diálogo de la escena `pos`; vacío si se puede aceptar."""
    old_text = scenes[pos].narration_text
    issues: list[str] = []
    if compute_direct_dialogue_ratio(new_text)[0] <= compute_direct_dialogue_ratio(old_text)[0]:
        issues.append("el diálogo de la escena no sube")
    old_words = _word_count(old_text)
    return issues + _confession_rewrite_candidate_issues(
        scenes,
        pos,
        new_text,
        max_words=max(old_words * CONFESSION_DIALOGUE_REPAIR_MAX_LENGTH_RATIO, old_words + 60),
        cast_bible=cast_bible,
        collect_findings=collect_findings,
    )


def _confession_rewrite_candidate_issues(
    scenes: Sequence[Scene],
    pos: int,
    new_text: str,
    *,
    max_words: float,
    cast_bible: CastBible | None,
    collect_findings: Callable[[Sequence[Scene]], Sequence[Any]],
    blocking_only: bool = False,
    check_gate: bool = True,
) -> list[str]:
    """Controles locales y del gate que debe pasar cualquier reescritura de la escena `pos`; vacío si los pasa todos.

    Con `blocking_only` deja pasar lo que el QA gate final solo avisa: frases repetidas de una escena vecina y avisos.
    Con `check_gate=False` quedan los controles locales: los errores nuevos del gate los repara el loop que sigue.
    """
    old_text = scenes[pos].narration_text
    issues: list[str] = []
    old_words, new_words = _word_count(old_text), _word_count(new_text)
    if new_words < old_words * CONFESSION_DIALOGUE_REPAIR_MIN_LENGTH_RATIO:
        issues.append(f"escena recortada ({old_words} -> {new_words} palabras)")
    elif new_words > max_words:
        issues.append(f"escena inflada ({old_words} -> {new_words} palabras)")
    if (truncated := detect_truncated_block_ending(new_text, language=None)) is not None:
        issues.append(f"truncated_block_ending: {truncated}")
    if (unbalanced := detect_unbalanced_spanish_punctuation(new_text)) is not None:
        issues.append(f"unbalanced_punctuation: {unbalanced}")
    if new_text.count('"') % 2:
        issues.append("comillas dobles sin cerrar")
    cast_words = re.findall(r"\w+", cast_bible.model_dump_json().lower()) if cast_bible is not None else []
    repeated = detect_confession_new_repetitions(
        old_text,
        new_text,
        [scenes[i].narration_text for i in (pos - 1, pos + 1) if 0 <= i < len(scenes)],
        ignored_words=set(cast_words),
    )
    if repeated and not blocking_only:
        issues.append(f"repite frases de una escena vecina ({'; '.join(repeated[:3])})")
    known_text = (
        " ".join([cast_bible.model_dump_json(), *(sc.narration_text for sc in scenes)]) if cast_bible is not None else None
    )
    issues += detect_confession_dialogue_rewrite_issues(old_text, new_text, known_text=known_text)
    issues += [
        category
        for category in detect_confession_rewrite_regressions(scenes, pos, new_text, cast_bible=cast_bible)
        if category != "confession_low_dialogue"
    ]
    if issues or not check_gate:
        return issues
    candidate = list(scenes)
    candidate[pos] = scenes[pos].model_copy(update={"narration_text": new_text})
    # También la escena siguiente: ahí informa el gate lo que contradice o repite de la que se reescribe.
    affected = {sc.scene_id for sc in scenes[pos : pos + 2]}
    findings_before, findings_after = (
        [f for f in collect_findings(items) if f.severity == "error" or not blocking_only] for items in (scenes, candidate)
    )
    introduced = _confession_gate_fingerprint(findings_after, affected) - _confession_gate_fingerprint(
        findings_before, affected
    )
    return [f"{category} ({sample})" if sample else category for category, _sid, sample in sorted(introduced, key=str)]


def _repair_confession_global_dialogue(
    scenes: Sequence[Scene],
    *,
    resolved_job_id: str,
    min_dialogue_ratio: float,
    cast_bible: CastBible | None,
    language: str,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    collect_findings: Callable[[Sequence[Scene]], Sequence[Any]],
    max_scene_repairs: int = MAX_CONFESSION_DIALOGUE_SCENE_REPAIRS,
) -> list[Scene]:
    """Lleva el diálogo directo del guion a `min_dialogue_ratio` reescribiendo de a una escena, con rollback.

    Se activa por debajo del objetivo, no solo del piso duro. Cada escena se intenta una sola vez, de menor a mayor
    proporción de diálogo; el candidato se acepta solo si la sube y no introduce ningún fallo nuevo.
    """
    logger = get_logger(__name__)
    current = list(scenes)
    attempted: set[int] = set()
    while len(attempted) < max_scene_repairs:
        ranking = select_confession_dialogue_repair_positions(
            current, min_dialogue_ratio=min_dialogue_ratio, exclude=attempted
        )
        if not ranking:
            break
        pos = ranking[0]
        attempted.add(pos)
        scene = current[pos]
        label = (
            f"Job {resolved_job_id}: reparación de diálogo {len(attempted)}/{max_scene_repairs}, "
            f"Escena {scene.scene_id}/{len(current)}"
        )
        scene_before = compute_direct_dialogue_ratio(scene.narration_text)[0] * 100
        global_before = compute_script_global_dialogue_stats(current)[0] * 100
        logger.info(
            "[QA GATE SCRIPT-FINAL] %s: escena %.1f%%, global %.1f%% (objetivo %.1f%%).",
            label,
            scene_before,
            global_before,
            min_dialogue_ratio * 100,
        )
        try:
            new_text = _rewrite_confession_scene_dialogue(
                current,
                pos,
                cast_bible=cast_bible,
                language=language,
                prompts_root=prompts_root,
                provider=provider,
                track=track,
                temperature=temperature,
            )
        except Exception as exc:
            logger.warning("[QA GATE SCRIPT-FINAL] %s: falló la llamada al LLM (%s); se conserva el original.", label, exc)
            continue
        new_text = _fix_confession_rewrite(current, pos, new_text, cast_bible=cast_bible)
        scene_after = compute_direct_dialogue_ratio(new_text)[0] * 100
        issues = _confession_dialogue_candidate_issues(
            current, pos, new_text, cast_bible=cast_bible, collect_findings=collect_findings
        )
        if issues:
            logger.warning(
                "[QA GATE SCRIPT-FINAL] %s DESCARTADA: escena %.1f%% -> %.1f%%, global sigue en %.1f%%. Motivo: %s.",
                label,
                scene_before,
                scene_after,
                global_before,
                "; ".join(issues),
            )
            continue
        current[pos] = scene.model_copy(update={"narration_text": new_text})
        logger.info(
            "[QA GATE SCRIPT-FINAL] %s ACEPTADA: escena %.1f%% -> %.1f%%, global %.1f%% -> %.1f%%.",
            label,
            scene_before,
            scene_after,
            global_before,
            compute_script_global_dialogue_stats(current)[0] * 100,
        )
    return current


def _rewrite_confession_act4_updates(
    scenes: Sequence[Scene],
    pos: int,
    *,
    problem: str,
    previous_issues: Sequence[str],
    cast_bible: CastBible | None,
    language: str,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
) -> tuple[str, int]:
    """Pide el Acto 4 completo con sus 2 Actualizaciones. Devuelve `(texto_normalizado, palabras_máximas_pedidas)`.

    La respuesta es texto plano por el mismo motivo que en `_rewrite_confession_scene_dialogue`: en JSON, el caso
    `20270101_003` se cortó en la primera comilla en los 2 intentos del redactor y en los 4 de la reparación.
    """
    scene = scenes[pos]
    sections = split_confession_update_sections(scene.narration_text)
    outcome_words = sum(_word_count(body) for header, body in sections if not header)
    min_words = round(outcome_words * 0.9) + CONFESSION_UPDATES_WORD_RANGE[0]
    max_words = round(outcome_words * 1.1) + CONFESSION_UPDATES_WORD_RANGE[1]
    system = _render_prompt(
        prompts_root,
        PROMPT_REPAIR_SCENE_UPDATES_CONFESIONES,
        scene_id=scene.scene_id,
        total_scenes=len(scenes),
        problem=problem,
        min_words=min_words,
        max_words=max_words,
        cast_bible_block=format_cast_bible_prompt_block(cast_bible),
        prev_scene_tail=last_sentences(scenes[pos - 1].narration_text, count=2),
        scene_text=scene.narration_text,
    )
    retry_note = f" El intento anterior se descartó por: {'; '.join(previous_issues[:3])}." if previous_issues else ""
    resp = track(
        provider.generate(
            system=system,
            prompt=(
                f"Escribe la Escena {scene.scene_id} completa.{retry_note} Termina con los dos párrafos que empiezan con "
                "'Actualización:' y 'Segunda actualización, tres meses después:'. Responde SOLO con la escena."
            ),
            temperature=temperature,
            max_tokens=_scene_regen_max_tokens(max_words + 100),
            **_with_task_type(provider, "prose", f"repair_updates_scene_{scene.scene_id}"),
        )
    )
    text = _confession_plain_text_narration(resp, language=language)
    return normalize_confession_update_headers(trim_to_last_complete_sentence(text)), max_words


def _repair_confession_missing_updates(
    scenes: Sequence[Scene],
    *,
    resolved_job_id: str,
    min_dialogue_ratio: float,
    cast_bible: CastBible | None,
    language: str,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    collect_findings: Callable[[Sequence[Scene]], Sequence[Any]],
    max_attempts: int = MAX_CONFESSION_UPDATES_REPAIR_ATTEMPTS,
) -> list[Scene]:
    """Repara `confession_missing_updates` reescribiendo solo el Acto 4, con rollback por intento.

    Si ningún intento pasa todos los controles, el último recurso toma el intento más reciente (o el texto original) y
    antepone los encabezados que falten a los párrafos que ya abren con un salto temporal. Prefiere una versión sin
    errores nuevos del QA gate; si no hay, acepta la que tiene las 2 Actualizaciones y deja el resto a las reparaciones
    siguientes. El QA gate completo se vuelve a correr al final y rechaza el guion si algo sigue fallando.
    """
    logger = get_logger(__name__)
    current = list(scenes)
    missing = detect_confession_missing_updates(current)
    if missing is None:
        return current
    pos = get_confession_act4_scene_indices(current)[-1]
    scene = current[pos]
    label = f"Job {resolved_job_id}: reparación de Actualizaciones, Escena {scene.scene_id}/{len(current)}"

    def _issues(text: str, *, max_words: float, blocking_only: bool = False, check_gate: bool = True) -> list[str]:
        candidate = list(current)
        candidate[pos] = scene.model_copy(update={"narration_text": text})
        issues: list[str] = []
        still_missing = detect_confession_missing_updates(candidate)
        if still_missing is not None:
            issues.append(f"confession_missing_updates: {still_missing[1]}")
        if min_dialogue_ratio > 0.0:
            before = evaluate_confession_global_dialogue(current, min_dialogue_ratio=min_dialogue_ratio)
            after = evaluate_confession_global_dialogue(candidate, min_dialogue_ratio=min_dialogue_ratio)
            if after.ratio < min(before.ratio, after.hard_floor):
                issues.append(f"el diálogo global baja a {after.ratio * 100:.1f}%")
        return issues + _confession_rewrite_candidate_issues(
            current,
            pos,
            text,
            max_words=max_words,
            cast_bible=cast_bible,
            collect_findings=collect_findings,
            blocking_only=blocking_only,
            check_gate=check_gate,
        )

    def _accept(text: str, how: str) -> list[Scene]:
        before_pct = compute_script_global_dialogue_stats(current)[0] * 100
        current[pos] = scene.model_copy(update={"narration_text": text})
        logger.info(
            "[QA GATE SCRIPT-FINAL] %s ACEPTADA (%s): 2/2 Actualizaciones, %d -> %d palabras, diálogo global "
            "%.1f%% -> %.1f%%.",
            label,
            how,
            _word_count(scene.narration_text),
            _word_count(text),
            before_pct,
            compute_script_global_dialogue_stats(current)[0] * 100,
        )
        return current

    original_words = _word_count(scene.narration_text)
    candidates: list[tuple[str, float]] = [
        (scene.narration_text, original_words * CONFESSION_DIALOGUE_REPAIR_MAX_LENGTH_RATIO)
    ]
    issues: list[str] = []
    for attempt in range(1, max_attempts + 1):
        logger.info("[QA GATE SCRIPT-FINAL] %s, intento %d/%d: %s", label, attempt, max_attempts, missing[1])
        try:
            text, asked_words = _rewrite_confession_act4_updates(
                current,
                pos,
                problem=missing[1].split(": ", 1)[-1],
                previous_issues=issues,
                cast_bible=cast_bible,
                language=language,
                prompts_root=prompts_root,
                provider=provider,
                track=track,
                temperature=round(min(0.85, temperature + 0.1 * (attempt - 1)), 2),
            )
        except Exception as exc:
            logger.warning("[QA GATE SCRIPT-FINAL] %s, intento %d: falló la llamada al LLM (%s).", label, attempt, exc)
            continue
        text = _fix_confession_rewrite(current, pos, text, cast_bible=cast_bible)
        max_words = max(original_words * CONFESSION_DIALOGUE_REPAIR_MAX_LENGTH_RATIO, asked_words * 1.4)
        issues = _issues(text, max_words=max_words)
        if not issues:
            return _accept(text, f"intento {attempt}/{max_attempts}")
        logger.warning(
            "[QA GATE SCRIPT-FINAL] %s, intento %d/%d DESCARTADO (%d palabras): %s.",
            label,
            attempt,
            max_attempts,
            _word_count(text),
            "; ".join(issues),
        )
        candidates.insert(0, (text, max_words))

    labeled_candidates = [(add_confession_update_headers(text), max_words) for text, max_words in candidates]
    for check_gate in (True, False):
        for text, max_words in labeled_candidates:
            if not _issues(text, max_words=max_words, blocking_only=True, check_gate=check_gate):
                how = "último recurso determinístico"
                return _accept(text, how if check_gate else f"{how}; quedan otros fallos por reparar")
    logger.error("[QA GATE SCRIPT-FINAL] %s: sin una versión válida tras %d intentos.", label, max_attempts)
    return current


def enforce_script_deterministic_qa_gate(
    *,
    resolved_job_id: str,
    script: ScriptDocument,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    requested_topic: str | None = None,
    test_mode: bool = False,
) -> ScriptDocument:
    """Ejecuta el QA gate determinístico (`starter_monotony`, `banned_cliche`, `banned_llm_name`,
    `meta_commentary`, `duplicate_sentence`, `repeated_scene_opening`, `scene_continuity_or_restart`)
    DENTRO de la etapa `script` antes de guardar `02_script.json`.

    Estrategia de reparación quirúrgica:
    - `banned_cliche` / `duplicate_sentence` (aislados): reescribe SOLO la oración ofensora + 1 oración
      de contexto con el modelo `PROSE` sin usar las palabras prohibidas ni duplicadas.
    - `scene_continuity_or_restart` / `repeated_scene_opening`: regenera SOLO la escena ofensora
      (hasta 2 intentos) con `PROSE`, 0 texto crudo de la escena anterior y bloque explícito `FORBIDDEN_PHRASES`.
    - Otros blockers de escena (`starter_monotony`, `meta_commentary`, `banned_llm_name`): reescribe
      SOLO esa escena (hasta 2 intentos) con `PROSE` y resumen comprimido de 1 oración (máx. 15 palabras).
    - En `confesiones_venganza`, los nombres prohibidos se reemplazan sin LLM (`BannedNameReplacer`) y la presentación de
      personajes se repara con `_repair_confession_introductions`, antes y después del loop.
    - En `confesiones_venganza`, primero `_repair_confession_missing_updates` completa el Acto 4. Los fallos de trama
      (desenlace adelantado o repetido, rol que contradice la Cast Bible) tienen cupo propio de 2 intentos. Se descarta
      toda reescritura que quite una Actualización del Acto 4 o introduzca un fallo de trama nuevo. Al final,
      `_repair_confession_global_dialogue` lleva el diálogo directo al objetivo del canal.
    """
    logger = get_logger(__name__)
    cast_bible = getattr(blueprint, "cast_bible", None) if blueprint is not None else None
    script = fix_confession_script(script, channel_cfg.channel_mode, cast_bible)
    scenes = list(script.scenes)
    total_scenes = len(scenes)
    if total_scenes == 0:
        return script

    is_spanish_script = (script.language or channel_cfg.language or "").strip().lower().startswith("es")
    if is_spanish_script:
        for idx, sc in enumerate(scenes):
            norm_narr = normalize_spanish_narration(sc.narration_text)
            if norm_narr != sc.narration_text:
                logger.info(
                    "[QA GATE SCRIPT-FINAL] Job %s: Escena %d/%d comillas y puntuación "
                    "normalizada determinísticamente antes del QA.",
                    resolved_job_id,
                    sc.scene_id,
                    total_scenes,
                )
                scenes[idx] = sc.model_copy(update={"narration_text": norm_narr})

    mode = normalize_channel_mode(channel_cfg.channel_mode)
    if mode == "confesiones_venganza" and is_spanish_script and not test_mode:
        for idx in get_confession_act4_scene_indices(scenes):
            labeled = normalize_confession_update_headers(scenes[idx].narration_text)
            scenes[idx] = scenes[idx].model_copy(update={"narration_text": labeled})
    _, err_starter_ratio, _ = resolve_starter_monotony_thresholds(mode)
    max_starter_pct = round(err_starter_ratio * 100)
    scene_id_to_pos = {sc.scene_id: idx for idx, sc in enumerate(scenes)}
    min_dialogue_ratio = float(channel_cfg.script.min_dialogue_ratio or 0.0)
    trims_filler = mode == "confesiones_venganza" and is_spanish_script

    def _without_filler(current_scenes: Sequence[Scene], *, drop_mixed: bool = False) -> list[Scene]:
        plot_text = confession_plot_text(script.title, cast_bible)
        result: list[Scene] = []
        for sc in current_scenes:
            trimmed = trim_confession_filler(sc.narration_text, plot_text=plot_text, drop_mixed=drop_mixed)
            if trimmed and trimmed != sc.narration_text:
                logger.info(
                    "[QA GATE SCRIPT-FINAL] Job %s: Escena %d, relleno ambiental recortado (%d palabras menos).",
                    resolved_job_id,
                    sc.scene_id,
                    _word_count(sc.narration_text) - _word_count(trimmed),
                )
                sc = sc.model_copy(update={"narration_text": trimmed})
            result.append(sc)
        return result

    names = BannedNameReplacer(channel_cfg.script.banned_names, seed=resolved_job_id, protected_text=script.title)
    known_names = cast_bible.model_dump_json() if cast_bible is not None else ""

    def _without_banned_names(current_scenes: Sequence[Scene]) -> list[Scene]:
        replaced = names.replace([sc.narration_text for sc in current_scenes], known_text=known_names)
        changed = [sc.scene_id for sc, text in zip(current_scenes, replaced) if text != sc.narration_text]
        if changed:
            logger.info(
                "[QA GATE SCRIPT-FINAL] Job %s: nombres prohibidos reemplazados sin LLM en escenas %s: %s.",
                resolved_job_id,
                changed,
                names.aliases,
            )
        return [sc.model_copy(update={"narration_text": text}) for sc, text in zip(current_scenes, replaced)]

    if trims_filler:
        scenes = _without_banned_names(_without_filler(scenes))

    def _collect_blocking_and_warning_ngrams(
        current_scenes: Sequence[Scene],
    ) -> tuple[dict[int, list[Any]], dict[int, list[str]]]:
        candidate_doc = script.model_copy(update={"scenes": list(current_scenes)})
        report = run_script_console_qa_gate(
            candidate_doc,
            channel_cfg=channel_cfg,
            blueprint=blueprint,
            historical_card=historical_card,
            requested_topic=requested_topic,
            test_mode=test_mode,
        )
        by_scene: dict[int, list[Any]] = {}
        warning_ngrams: dict[int, list[str]] = {}
        for err in report.errors:
            # El relleno se repara, pero no aborta el job: lo que queda lo recorta `trim_confession_filler`.
            if err.category not in _BLOCKING_QA_GATE_CATEGORIES and err.category != "confession_filler_prose":
                continue
            if err.category == "confession_missing_updates" or err.category in (
                _CONFESSION_DIALOGUE_CATEGORIES | INTRODUCTION_CATEGORIES
            ):
                continue  # tienen reparación propia, antes y después de este loop
            sid = err.scene_id
            if isinstance(sid, int) and (sid in scene_id_to_pos or 1 <= sid <= total_scenes):
                by_scene.setdefault(sid, []).append(err)
        for warn in report.warnings:
            if warn.category not in {"lexical_fatigue", "consecutive_scene_overlap"}:
                continue
            sid = warn.scene_id
            if isinstance(sid, int) and (sid in scene_id_to_pos or 1 <= sid <= total_scenes):
                for sample in getattr(warn, "samples", ()) or ():
                    if sample:
                        warning_ngrams.setdefault(sid, []).append(str(sample))
        return by_scene, warning_ngrams

    def _collect_blocking_by_scene(current_scenes: Sequence[Scene]) -> dict[int, list[Any]]:
        return _collect_blocking_and_warning_ngrams(current_scenes)[0]

    def _gate_findings(current_scenes: Sequence[Scene]) -> list[Any]:
        return run_script_console_qa_gate(
            script.model_copy(update={"scenes": list(current_scenes)}),
            channel_cfg=channel_cfg,
            blueprint=blueprint,
            historical_card=historical_card,
            requested_topic=requested_topic,
            test_mode=test_mode,
        ).findings

    def _with_introductions(current_scenes: Sequence[Scene]) -> list[Scene]:
        """Repara, en orden, cada escena donde el gate encontró una presentación fallida de personajes."""
        result = list(current_scenes)
        pending = {f.scene_id for f in _gate_findings(result) if f.category in INTRODUCTION_CATEGORIES}
        for idx, sc in enumerate(result):
            if sc.scene_id not in pending:
                continue
            repaired = _repair_confession_introductions(
                sc.narration_text,
                job_id=resolved_job_id,
                scene_id=sc.scene_id,
                prior_texts=[prior.narration_text for prior in result[:idx]],
                cast_bible=cast_bible,
                names=names,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=track,
                temperature=temperature,
            )
            result[idx] = sc.model_copy(update={"narration_text": repaired})
        return result

    if trims_filler:
        scenes = _with_introductions(scenes)

    if mode == "confesiones_venganza" and any(
        f.category == "confession_missing_updates" and f.severity == "error" for f in _gate_findings(scenes)
    ):
        # Antes que el resto: las reparaciones siguientes ya no pueden quitar las Actualizaciones.
        scenes = _repair_confession_missing_updates(
            scenes,
            resolved_job_id=resolved_job_id,
            min_dialogue_ratio=min_dialogue_ratio,
            cast_bible=cast_bible,
            language=channel_cfg.language,
            prompts_root=prompts_root,
            provider=provider,
            track=track,
            temperature=temperature,
            collect_findings=_gate_findings,
        )

    initial_by_scene = _collect_blocking_by_scene(scenes)

    # Cupo de intentos por (escena, tipo de fallo): que una reparación de continuidad no consuma los intentos
    # de trama. Fuera de `confesiones_venganza` solo existe el cupo "general".
    attempts_by_bucket: dict[tuple[int, str], int] = {}

    def _next_repair_bucket(scene_id: int, findings: Sequence[Any]) -> str | None:
        categories = {f.category for f in findings}
        buckets: list[str] = []
        if mode == "confesiones_venganza":
            if categories & _CONFESSION_PLOT_CATEGORIES:
                buckets.append("plot")
            if categories - _CONFESSION_PLOT_CATEGORIES:
                buckets.append("general")
        elif categories:
            buckets.append("general")
        for bucket in buckets:
            if attempts_by_bucket.get((scene_id, bucket), 0) < MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES:
                return bucket
        return None

    while bool(initial_by_scene):
        blocking_by_scene = _collect_blocking_by_scene(scenes)
        pending_scene_ids = [
            sid
            for sid in sorted(blocking_by_scene.keys())
            if _next_repair_bucket(sid, blocking_by_scene[sid]) is not None
        ]
        if not pending_scene_ids:
            break

        for scene_id in pending_scene_ids:
            pos = scene_id_to_pos.get(scene_id, scene_id - 1)
            while True:
                current_blocking_map, current_warning_ngrams_map = _collect_blocking_and_warning_ngrams(scenes)
                current_findings = current_blocking_map.get(scene_id, [])
                bucket = _next_repair_bucket(scene_id, current_findings)
                if bucket is None:
                    break
                attempt = attempts_by_bucket.get((scene_id, bucket), 0) + 1
                attempts_by_bucket[(scene_id, bucket)] = attempt
                current_scene = scenes[pos]
                finding_categories = {f.category for f in current_findings}
                scene_role = (
                    resolve_confession_scene_role(pos, total_scenes) if mode == "confesiones_venganza" else None
                )
                categories_label = ", ".join(sorted(finding_categories))

                # 1) Reparación quirúrgica de oración única para `banned_cliche` / `duplicate_sentence`
                #    y en el primer intento de `consecutive_sensory_repetition` (si persiste en intento 2,
                #    escala a regeneración dirigida de la escena completa con `FORBIDDEN_PHRASES`).
                is_sentence_surgical_only = bool(finding_categories) and (
                    finding_categories.issubset({"banned_cliche", "duplicate_sentence", "confession_filler_prose"})
                    or (
                        attempt == 1
                        and finding_categories.issubset(
                            {
                                "banned_cliche",
                                "duplicate_sentence",
                                "consecutive_sensory_repetition",
                                "confession_filler_prose",
                            }
                        )
                    )
                )
                if is_sentence_surgical_only:
                    prior_pairs = [
                        (scenes[p_idx].scene_id, scenes[p_idx].narration_text)
                        for p_idx in range(pos)
                    ]
                    surgical_targets = _find_surgical_offending_sentences(
                        current_scene.narration_text,
                        scene_id=scene_id,
                        findings=current_findings,
                        prior_scene_pairs=prior_pairs,
                    )
                    if surgical_targets:
                        logger.info(
                            "[QA GATE SCRIPT-FINAL] Job %s: disparando reparación quirúrgica de oración "
                            "[%s] en Escena %d/%d (%d oración(es) ofensora(s), intento %d/%d).",
                            resolved_job_id,
                            categories_label,
                            scene_id,
                            total_scenes,
                            len(surgical_targets),
                            attempt,
                            MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                        )
                        updated_text = current_scene.narration_text
                        for s_idx, offending_sent, target_cat, forbidden_items in surgical_targets:
                            current_sents = _split_sentences(updated_text)
                            resolved_idx = s_idx
                            if offending_sent in current_sents:
                                resolved_idx = current_sents.index(offending_sent)
                            elif resolved_idx >= len(current_sents):
                                continue
                            updated_text = _repair_offending_sentence_surgically(
                                scene_text=updated_text,
                                sentence_idx=resolved_idx,
                                offending_sentence=offending_sent,
                                issue_category=target_cat,
                                forbidden_items=forbidden_items,
                                scene_id=scene_id,
                                total_scenes=total_scenes,
                                channel_cfg=channel_cfg,
                                prompts_root=prompts_root,
                                provider=provider,
                                track=track,
                                temperature=round(min(0.85, temperature + 0.1 * (attempt - 1)), 2),
                                configured_max_tokens=configured_max_tokens,
                            )
                        if is_spanish_script:
                            updated_text = normalize_spanish_narration(updated_text)
                        if (
                            scene_role == "acto_4"
                            and not test_mode
                            and "confession_missing_updates"
                            in detect_confession_rewrite_regressions(scenes, pos, updated_text)
                        ):
                            logger.warning(
                                "[QA GATE SCRIPT-FINAL] Job %s: reparación de oración de Escena %d/%d descartada en "
                                "intento %d: quitaba una Actualización del Acto 4.",
                                resolved_job_id,
                                scene_id,
                                total_scenes,
                                attempt,
                            )
                            continue
                        scenes[pos] = current_scene.model_copy(update={"narration_text": updated_text})
                        if not _collect_blocking_by_scene(scenes).get(scene_id, []):
                            logger.info(
                                "[QA GATE SCRIPT-FINAL] Job %s: Escena %d/%d reparada quirúrgicamente "
                                "en intento %d/%d.",
                                resolved_job_id,
                                scene_id,
                                total_scenes,
                                attempt,
                                MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                            )
                            break
                        continue

                # 2) Regeneración dirigida de escena para `scene_continuity_or_restart`, `repeated_scene_opening`
                #    y demás blockers de escena (`starter_monotony`, `meta_commentary`, `banned_llm_name`).
                has_continuity_or_opening = bool(
                    finding_categories & {"scene_continuity_or_restart", "repeated_scene_opening"}
                )
                has_continuity_or_dup = bool(
                    finding_categories
                    & {"scene_continuity_or_restart", "repeated_scene_opening", "duplicate_sentence"}
                )

                forbidden_phrases: list[str] = []
                seen_forbidden_norm: set[str] = set()

                def _add_forbidden_phrase(raw_phrase: str) -> None:
                    cleaned_p = str(raw_phrase or "").strip()
                    if not cleaned_p:
                        return
                    key = cleaned_p.casefold()
                    if key not in seen_forbidden_norm:
                        seen_forbidden_norm.add(key)
                        forbidden_phrases.append(cleaned_p)

                for finding in current_findings:
                    if finding.category in {"confession_missing_opening_question", "confession_hook_quote_in_question"}:
                        continue
                    if finding.category in CONFESSION_COHERENCE_CATEGORIES:
                        continue  # se corrigen en su lugar: prohibir "Carlos" o "hermana" borraría al personaje
                    for sample in getattr(finding, "samples", ()) or ():
                        _add_forbidden_phrase(sample)

                # Pasar también n-gramas repetidos de 4+ palabras respecto a la escena anterior
                # (warnings de `lexical_fatigue` / `consecutive_scene_overlap` o solapamiento directo)
                for warn_gram in current_warning_ngrams_map.get(scene_id, ()):
                    _add_forbidden_phrase(warn_gram)
                if "duplicate_sentence" in finding_categories:
                    prior_pairs = [
                        (scenes[p_idx].scene_id, scenes[p_idx].narration_text)
                        for p_idx in range(pos)
                    ]
                    for dup_hit in detect_duplicate_sentences_in_scene(
                        current_scene.narration_text,
                        scene_index=scene_id,
                        previous_scenes=prior_pairs,
                    ):
                        _add_forbidden_phrase(dup_hit.sentence)
                        if dup_hit.origin_sentence and dup_hit.origin_sentence != dup_hit.sentence:
                            _add_forbidden_phrase(dup_hit.origin_sentence)

                if "repeated_scene_opening" in finding_categories:
                    scene_texts_now = [sc.narration_text for sc in scenes]
                    for rep_open in detect_repeated_scene_openings(scene_texts_now, threshold=0.70):
                        if rep_open.scene_index == pos + 1:
                            _add_forbidden_phrase(rep_open.curr_opening)
                            _add_forbidden_phrase(rep_open.prev_opening)

                if forbidden_phrases:
                    forbidden_repeated_phrases_block = (
                        "FORBIDDEN_PHRASES (DO NOT USE, COPY, OR PARAPHRASE ANY OF THESE N-GRAMS/PHRASES):\n"
                        + "\n".join(f'- "{phrase}"' for phrase in forbidden_phrases[:14])
                        + "\n\n"
                    )
                else:
                    forbidden_repeated_phrases_block = ""

                # En `confesiones_venganza`, conservar el cierre exacto (2–3 oraciones) de la escena anterior
                # para que la escena reparada continúe directamente sin reiniciar eventos ni cambiar días.
                if has_continuity_or_opening and mode == "confesiones_venganza" and pos > 0:
                    prev_tail = last_sentences(scenes[pos - 1].narration_text, count=3)
                elif has_continuity_or_opening:
                    prev_tail = "(omitted — zero raw text from previous scene)"
                elif pos > 0:
                    prev_tail = compress_previous_scene_summary(
                        scenes[pos - 1].narration_text,
                        chapter_title=scenes[pos - 1].chapter_title,
                        max_words=15,
                    )
                else:
                    prev_tail = "(opening scene)"

                if "confession_misplaced_updates" in finding_categories:
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA (Escena {scene_id}): elimina por completo los párrafos de Actualización"
                        + (
                            " y deja solo el comentario final del narrador. "
                            if scene_role == "narrator_outro"
                            else " y cualquier desenlace posterior; la escena termina antes de ese salto temporal. "
                        )
                        + "Corrige además los otros fallos listados."
                    )
                elif finding_categories & _CONFESSION_PLOT_CATEGORIES:
                    plot_fixes: list[str] = []
                    if "confession_role_contradiction" in finding_categories:
                        plot_fixes.append(
                            "corrige cada vínculo equivocado para que el personaje tenga exactamente el rol de CAST_BIBLE"
                        )
                    if "confession_entity_collision" in finding_categories:
                        plot_fixes.append(
                            "saca de la lista de clientes al empleador y al antagonista y nombra solo los clientes de la "
                            "TABLA DE ENTIDADES; si no hay tabla, habla de los clientes sin nombrarlos"
                        )
                    if finding_categories & {"confession_premature_resolution", "confession_repeated_outcome"}:
                        plot_fixes.append(
                            "elimina las oraciones listadas en los fallos, sin parafrasearlas ni reemplazarlas por otro "
                            "desenlace, y amplía en su lugar el momento que esta escena sí debe contar"
                        )
                    if finding_categories & CONFESSION_COHERENCE_CATEGORIES:
                        plot_fixes.append("corrige cada fallo listado como indica su mensaje, sin cambiar los hechos")
                    continuity_advance_instruction = f"REGLA CRÍTICA DE TRAMA (Escena {scene_id}): {'; '.join(plot_fixes)}."
                elif has_continuity_or_dup and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA DE CONTINUIDAD (Escena {scene_id}): esta escena reinició un evento ya "
                        "narrado en una escena anterior o cambió el día de la semana de un evento ya fijado. "
                        "Continúa DIRECTAMENTE después del cierre de la escena anterior avanzando al SIGUIENTE "
                        "paso de la historia. PROHIBIDO volver a contar la cena inicial, reabrir el mismo correo/"
                        "contrato o cambiar el día de la semana ya fijado. Nunca reutilices las frases en FORBIDDEN_PHRASES."
                    )
                elif "confession_temporal_contradiction" in finding_categories and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA DE TIMELINE (Escena {scene_id}): esta escena mezcló marcadores temporales "
                        "relativos en orden contradictorio. Alinea todos los marcadores en orden cronológico estricto "
                        "hacia adelante respecto a la escena anterior y elimina las expresiones contradictorias en FORBIDDEN_PHRASES."
                    )
                elif "confession_literary_prose" in finding_categories and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA ANTI-PROSA LITERARIA (Escena {scene_id}): elimina TODAS las metáforas "
                        "rebuscadas o melodramáticas listadas en FORBIDDEN_PHRASES y reescribe la escena como "
                        "alguien contando su historia real a un amigo o en r/confesiones con lenguaje cotidiano directo."
                    )
                elif "confession_hook_quote_in_question" in finding_categories and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA DE PUNTUACIÓN DEL GANCHO (Escena {scene_id}): cierra la pregunta de apertura con "
                        "'?' antes de la cita y pon la cita en la oración siguiente, afirmativa y terminada en punto."
                    )
                elif "confession_filler_prose" in finding_categories and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA ANTI-RELLENO (Escena {scene_id}): elimina el clima, los olores, el paisaje y la "
                        "historia familiar listados en FORBIDDEN_PHRASES, sin reemplazarlos por otra descripción."
                    )
                elif "confession_regionalism_leak" in finding_categories and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA DE ESPAÑOL LATINO NEUTRO (Escena {scene_id}): elimina TODOS los modismos "
                        "o términos de España listados en FORBIDDEN_PHRASES y reemplázalos por español latino neutro "
                        "('computadora', 'auto', 'celular', 'departamento', 'ustedes')."
                    )
                elif "confession_missing_opening_question" in finding_categories and mode == "confesiones_venganza":
                    continuity_advance_instruction = (
                        f"REGLA CRÍTICA DE APERTURA AITA (Escena {scene_id}): abre la PRIMERA oración con una "
                        f"pregunta directa estilo AITA ('{confession_aita_phrase(resolve_protagonist_gender(cast_bible))} "
                        "por [lo que hice]?'), seguida inmediatamente del detonante. Hazla UNA SOLA "
                        "VEZ: no la reformules en la segunda oración ni leas el título."
                    )
                elif has_continuity_or_dup:
                    continuity_advance_instruction = (
                        f"CRITICAL CONTINUITY RULE: Scene {scene_id} repeated phrases, opening, or facts from "
                        "an earlier scene. Advance immediately to the NEXT narrative beat without re-narrating "
                        "earlier events or openings. NEVER reuse, copy, or lightly paraphrase any item in FORBIDDEN_PHRASES."
                    )
                elif "tense_consistency" in finding_categories:
                    expected_tense_val = channel_cfg.script.narrative_tense or "past"
                    continuity_advance_instruction = (
                        f"CRITICAL TENSE RULE: Rewrite ALL non-dialogue narration in Scene {scene_id} strictly in "
                        f"narrative_tense='{expected_tense_val}' (in Spanish past tense: pretérito imperfecto / indefinido) "
                        "and eliminate EVERY offending verb listed in FORBIDDEN_PHRASES."
                    )
                elif "chronological_discipline" in finding_categories:
                    continuity_advance_instruction = (
                        f"CRITICAL CHRONOLOGICAL RULE: Scene {scene_id} jumped backward in time without justification "
                        "in the Story Bible or used incoherent simultaneity across different years. Keep Scene "
                        f"{scene_id} advancing chronologically forward from the previous scene's timeline, remove "
                        "the regressed years listed in FORBIDDEN_PHRASES, and do not rewind to earlier years or "
                        "already-resolved events."
                    )
                elif "pov_violation" in finding_categories:
                    expected_pov = channel_cfg.script.pov_mode or "second_person_pure"
                    if expected_pov == "second_person_pure":
                        continuity_advance_instruction = (
                            f"CRITICAL POV RULE (Scene {scene_id}): Rewrite ONLY Scene {scene_id} strictly in "
                            "pure second-person present POV ('you' / 'your'). Eliminate EVERY parallel third-person "
                            "human protagonist and third-person personal pronoun (he/she/his/her/him) listed in "
                            "FORBIDDEN_PHRASES, turning those observations directly into the listener's own 'you' "
                            "experience while preserving setting, continuity, calm tone, and approximate word count."
                        )
                    else:
                        continuity_advance_instruction = (
                            f"CRITICAL POV RULE (Scene {scene_id}): Rewrite ONLY Scene {scene_id} strictly in "
                            f"pov_mode='{expected_pov}', removing all forbidden pronouns or repeated full names "
                            "listed in FORBIDDEN_PHRASES while preserving continuity, calm tone, and word count."
                        )
                elif "consecutive_sensory_repetition" in finding_categories:
                    continuity_advance_instruction = (
                        f"CRITICAL SENSORY ANTI-REPETITION RULE (Scene {scene_id}): Scene {scene_id} repeated "
                        "a sensory motif/phrase from the immediately preceding scene. Rewrite ONLY the offending "
                        "sentence(s) or phrasing to eliminate EVERY item listed in FORBIDDEN_PHRASES, replacing "
                        "it with fresh, period-accurate sensory imagery while keeping the rest of the scene, "
                        "narrative continuity, calm tone, and approximate word count intact."
                    )
                elif "cast_bible_violation" in finding_categories:
                    allowed_cast_names: list[str] = []
                    if blueprint is not None and getattr(blueprint, "cast_bible", None) is not None:
                        cb = blueprint.cast_bible
                        if getattr(cb, "antagonist_name", None):
                            allowed_cast_names.append(str(cb.antagonist_name))
                        for sc_name in getattr(cb, "supporting_characters", ()) or ():
                            if sc_name:
                                allowed_cast_names.append(str(sc_name))
                    allowed_names_hint = (
                        f" Nombres exactos permitidos en CAST_BIBLE: {', '.join(allowed_cast_names)}."
                        if allowed_cast_names
                        else ""
                    )
                    continuity_advance_instruction = (
                        f"CRITICAL CAST CONTINUITY RULE: Scene {scene_id} violated CAST_BIBLE by introducing "
                        "undeclared character name(s) or contradicting the narrator's grammatical gender. "
                        "Eliminate EVERY undeclared name or contradictory gender marker listed in FORBIDDEN_PHRASES "
                        f"and use ONLY the exact characters, relation, and narrator gender defined in CAST_BIBLE.{allowed_names_hint}"
                    )
                elif "unbalanced_punctuation" in finding_categories:
                    continuity_advance_instruction = (
                        f"CRITICAL SPANISH PUNCTUATION RULE (Scene {scene_id}): Scene {scene_id} has unbalanced "
                        "Spanish question/exclamation marks ('¿...?' or '¡...!'). Fix EVERY question and "
                        "exclamation in the scene so that every '?' has a matching opening '¿' and every '!' "
                        "has a matching opening '¡' (and vice versa), without altering plot, cast, or continuity."
                    )
                elif "truncated_block_ending" in finding_categories:
                    continuity_advance_instruction = (
                        f"CRITICAL ENDING RULE (Scene {scene_id}): Scene {scene_id} ended mid-sentence or with "
                        "incomplete punctuation. Complete the final sentence cleanly with proper closing "
                        "punctuation ('.', '?', '!', or closing quote) while keeping the rest of the scene intact."
                    )
                elif "meta_commentary" in finding_categories:
                    continuity_advance_instruction = (
                        f"CRITICAL META-LEAK RULE (Scene {scene_id}): Scene {scene_id} contained forbidden "
                        "script meta-commentary or stage directions listed in FORBIDDEN_PHRASES. Remove EVERY "
                        "meta-narrative reference (e.g. 'en este capítulo veremos', 'esta escena introduce', "
                        "bracketed directions) and rewrite those lines as pure in-story spoken narration."
                    )
                else:
                    continuity_advance_instruction = (
                        "Advance smoothly to this scene's narrative beat without restarting the story "
                        "or repeating facts already covered."
                    )

                failure_lines = [
                    f"- [{finding.category}] {finding.message}"
                    for finding in current_findings
                ]
                failure_details = "\n".join(failure_lines)
                logger.info(
                    "[QA GATE SCRIPT-FINAL] Job %s: disparando reparación dirigida [%s] en Escena %d/%d "
                    "(intento %d/%d, forbidden_phrases=%d, prev_raw_text=0): %s",
                    resolved_job_id,
                    categories_label,
                    scene_id,
                    total_scenes,
                    attempt,
                    MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                    len(forbidden_phrases),
                    " | ".join(f.message for f in current_findings),
                )
                # Construir bloque de alcance `THIS SCENE ONLY` vs `ALREADY COVERED IN SCENES 1..N-1`
                # para que el reintento localizado sepa exactamente qué hechos nuevos posee la escena N.
                scene_scope_parts: list[str] = []
                no_hist_anchors = is_historical_anchors_disabled(channel_cfg)
                if blueprint is not None and pos < len(blueprint.blocks):
                    bp_blk = blueprint.blocks[pos]
                    blk_years = (
                        []
                        if no_hist_anchors
                        else [
                            _format_signed_year(y)
                            for y in extract_signed_years(" ".join([bp_blk.title, *bp_blk.beats, *bp_blk.exclusive_facts]))
                        ]
                    )
                    this_only_str = build_this_scene_only_block(
                        scene_index=scene_id,
                        assigned_years=list(dict.fromkeys(blk_years))[:4],
                        assigned_facts=bp_blk.exclusive_facts,
                        fallback_beats=bp_blk.beats,
                    )
                    scene_scope_parts.append(f"THIS SCENE ONLY (must cover):\n{this_only_str}")
                if pos > 0:
                    already_cov_str = build_already_covered_all_scenes_block(
                        [
                            (
                                prior.scene_id,
                                prior.chapter_title or f"Scene {prior.scene_id}",
                                " ".join(_split_sentences(prior.narration_text)[:1])[:140],
                            )
                            for prior in scenes[:pos]
                        ]
                    )
                    scene_scope_parts.append(
                        f"ALREADY COVERED IN SCENES 1..{pos} (DO NOT RE-INTRODUCE OR RE-EXPLAIN):\n{already_cov_str}"
                    )
                scene_scope_block = ("\n\n".join(scene_scope_parts) + "\n\n") if scene_scope_parts else ""

                approx_words = max(45, _word_count(current_scene.narration_text))
                if scene_role in ("apertura", "narrator_outro"):
                    # Si se pasaron de largo fue por contar la historia entera: la reparación vuelve a su presupuesto.
                    scene_budget = resolve_confession_scene_word_budgets(
                        total_scenes, channel_cfg.script.target_words or approx_words * total_scenes
                    )[pos]
                    approx_words = min(approx_words, scene_budget)
                repair_prompt_file = _resolve_mode_prompt(
                    prompts_root,
                    PROMPT_REPAIR_SCENE_QA,
                    mode,
                    language=channel_cfg.language,
                )
                cast_bible_block_repair = format_cast_bible_prompt_block(cast_bible)
                repair_prompt = _render_prompt(
                    prompts_root,
                    repair_prompt_file,
                    scene_id=scene_id,
                    total_scenes=total_scenes,
                    channel_name=channel_cfg.name,
                    channel_mode=mode,
                    language=channel_cfg.language,
                    failure_details=failure_details,
                    forbidden_repeated_phrases_block=forbidden_repeated_phrases_block,
                    cast_bible_block=cast_bible_block_repair,
                    intro_card_title=script.title,
                    scene_scope_block=scene_scope_block,
                    continuity_advance_instruction=continuity_advance_instruction,
                    max_same_starter_pct=max_starter_pct,
                    target_words=approx_words,
                    prev_scene_tail=prev_tail,
                    failed_scene_text=current_scene.narration_text,
                    act4_scene_id=_confession_act4_scene_id(scenes),
                    forbidden_reveals=(
                        build_confession_forbidden_reveals(blueprint.blocks, pos)
                        if scene_role is not None and getattr(blueprint, "blocks", None)
                        else "(nada pendiente)"
                    ),
                )
                if scene_role is not None:
                    repair_prompt = _select_confession_prompt_sections(
                        repair_prompt,
                        role=scene_role,
                        total_scenes=total_scenes,
                    )
                if "confession_misplaced_updates" in finding_categories:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} in contemporary first-person Spanish, removing every "
                        "'Actualización' paragraph and any later outcome it reveals, and fixing the other QA "
                        "failures listed above. Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                elif finding_categories & _CONFESSION_PLOT_CATEGORIES:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} in contemporary first-person Spanish, removing the plot errors "
                        "listed above and keeping everything else. Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                elif has_continuity_or_dup:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} advancing to the NEXT narrative beat without repeating "
                        "earlier openings, dialogue, or events and without using ANY phrase in FORBIDDEN_PHRASES. "
                        "Fix every QA failure listed above. Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.90, temperature + 0.15 * attempt), 2)
                elif no_hist_anchors:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} in contemporary first-person Spanish fixing every QA failure "
                        "listed above (remove any past years, eras, or macroeconomic/historical tangents and use only "
                        "everyday modern details and relative dates). Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                elif "pov_violation" in finding_categories:
                    expected_pov = channel_cfg.script.pov_mode or "second_person_pure"
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} strictly maintaining POV '{expected_pov}' "
                        "(eliminate the parallel third-person protagonist / forbidden pronouns in FORBIDDEN_PHRASES "
                        "and keep the listener's perspective, continuity, calm tone, and approximate word count intact). "
                        "Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                elif "consecutive_sensory_repetition" in finding_categories:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} replacing the repeated sensory motif/phrase(s) listed in "
                        "FORBIDDEN_PHRASES with fresh sensory imagery while preserving the rest of the scene, "
                        "spatial continuity, calm tone, and approximate word count. Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                elif "chronological_discipline" in finding_categories:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} fixing the chronological discipline violation listed above: "
                        "keep the narration advancing forward chronologically from the previous scene without "
                        "rewinding to the regressed years in FORBIDDEN_PHRASES. Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                else:
                    repair_user_prompt = (
                        f"Rewrite ONLY Scene {scene_id} fixing all deterministic QA failures listed above "
                        "(vary sentence openings and remove all banned clichés/names/meta-leaks). "
                        "Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)
                if scene_role == "acto_4":
                    repair_user_prompt += (
                        f" Scene {scene_id} is Act 4: KEEP both update paragraphs ('Actualización:' and "
                        "'Segunda actualización, tres meses después:')."
                    )
                if scene_role is not None:
                    # Lo último que lee el modelo es lo que mejor respeta.
                    repair_user_prompt += f" LENGTH: narration_text must have about {approx_words} words."
                repair_prompt, repair_user_prompt = _compact_scene_regen_prompt_pair(
                    repair_prompt,
                    repair_user_prompt,
                    max_total_chars=(
                        SCENE_REGEN_MAX_PROMPT_CHARS
                        if scene_role is None
                        else CONFESIONES_SCENE_REGEN_MAX_PROMPT_CHARS
                    ),
                )
                repair_schema = (
                    ContemporarySceneRegenerationOutput if no_hist_anchors else SceneRegenerationOutput
                )
                resp = track(
                    provider.generate(
                        system=repair_prompt,
                        prompt=repair_user_prompt,
                        json_schema=repair_schema,
                        temperature=repair_temp,
                        max_tokens=_scene_regen_max_tokens(approx_words + 100),
                        **_with_task_type(provider, "prose", f"repair_scene_{scene_id}"),
                    )
                )
                output = resp.content
                assert isinstance(output, (SceneRegenerationOutput, ContemporarySceneRegenerationOutput))
                repaired_text = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
                if is_spanish_script:
                    repaired_text = normalize_spanish_narration(repaired_text)
                if scene_role == "acto_4":
                    repaired_text = normalize_confession_update_headers(repaired_text)
                if scene_role is not None and is_spanish_script:
                    repaired_text = fix_confession_text(
                        names.replace([repaired_text], known_text=f"{known_names} {current_scene.narration_text}")[0],
                        role=scene_role,
                        cast_bible=cast_bible,
                        context=" ".join([script.title, *(sc.narration_text for sc in scenes)]),
                    )
                if scene_role is not None and not test_mode:
                    update_regressions = [
                        category
                        for category in detect_confession_rewrite_regressions(
                            scenes, pos, repaired_text, cast_bible=cast_bible
                        )
                        if category != "confession_low_dialogue"  # lo recupera la reparación global de diálogo
                    ]
                    if update_regressions:
                        logger.warning(
                            "[QA GATE SCRIPT-FINAL] Job %s: reparación [%s] de Escena %d/%d descartada en intento "
                            "%d/%d porque introducía %s; se conserva el texto anterior.",
                            resolved_job_id,
                            categories_label,
                            scene_id,
                            total_scenes,
                            attempt,
                            MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                            ", ".join(update_regressions),
                        )
                        continue
                scenes[pos] = current_scene.model_copy(update={"narration_text": repaired_text})
                remaining = _collect_blocking_by_scene(scenes).get(scene_id, [])
                if not remaining:
                    logger.info(
                        "[QA GATE SCRIPT-FINAL] Job %s: Escena %d/%d auto-reparada por QA determinístico "
                        "en intento %d/%d.",
                        resolved_job_id,
                        scene_id,
                        total_scenes,
                        attempt,
                        MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                    )
                    break

    if mode == "confesiones_venganza" and min_dialogue_ratio > 0.0 and not test_mode:
        scenes = _repair_confession_global_dialogue(
            scenes,
            resolved_job_id=resolved_job_id,
            min_dialogue_ratio=min_dialogue_ratio,
            cast_bible=cast_bible,
            language=channel_cfg.language,
            prompts_root=prompts_root,
            provider=provider,
            track=track,
            temperature=temperature,
            collect_findings=_gate_findings,
        )

    if trims_filler:
        scenes = _without_filler(scenes, drop_mixed=True)
        # Una reparación de la Escena 1 puede volver a meter la cita dentro de la pregunta.
        scenes = list(fix_confession_script(script.model_copy(update={"scenes": scenes}), mode, cast_bible).scenes)
        # Las reescrituras anteriores pueden haber traído otro nombre prohibido o una presentación nueva.
        scenes = _with_introductions(_without_banned_names(scenes))

    # Red de seguridad determinista: si tras los reintentos LLM alguna escena todavía termina truncada,
    # recortar al último fin de oración completo siempre que conserve cuerpo suficiente.
    for pos, sc in enumerate(scenes):
        if detect_truncated_block_ending(sc.narration_text, language=None) is not None:
            trimmed = trim_to_last_complete_sentence(sc.narration_text, min_remaining_words=20)
            if trimmed != sc.narration_text and detect_truncated_block_ending(trimmed, language=None) is None:
                logger.warning(
                    "[QA GATE SCRIPT-FINAL] Job %s: Escena %d seguía truncada tras reintentos; "
                    "se recortó determinísticamente al último fin de oración completo.",
                    resolved_job_id,
                    sc.scene_id,
                )
                scenes[pos] = sc.model_copy(update={"narration_text": trimmed})

    updated_script = script.model_copy(update={"scenes": scenes})
    final_report = run_script_console_qa_gate(
        updated_script,
        channel_cfg=channel_cfg,
        blueprint=blueprint,
        historical_card=historical_card,
        requested_topic=requested_topic,
        test_mode=test_mode,
    )
    # En `confesiones_venganza`, si tras agotar los intentos de auto-repair el ratio global del guion
    # ya cumple la política global (`evaluate_confession_global_dialogue`), degradar `confession_low_dialogue` residual a warning.
    if mode == "confesiones_venganza" and not test_mode:
        if min_dialogue_ratio > 0.0:
            if evaluate_confession_global_dialogue(
                updated_script.scenes, min_dialogue_ratio=min_dialogue_ratio
            ).hard_ok:
                for f_item in final_report.findings:
                    if f_item.category == "confession_low_dialogue" and f_item.severity == "error":
                        # Degradar a warning solo si esa escena tiene >= 1 cita
                        sc_match = next((s for s in updated_script.scenes if s.scene_id == f_item.scene_id), None)
                        if sc_match is not None:
                            _, _, sc_quotes = compute_direct_dialogue_ratio(sc_match.narration_text)
                            if sc_quotes >= 1:
                                f_item.severity = "warning"
        # Si `confession_temporal_contradiction` persiste tras los intentos de auto-repair,
        # degradar a `warning` para no abortar el job completo por matices temporales en narración.
        for f_item in final_report.findings:
            if f_item.category == "confession_temporal_contradiction" and f_item.severity == "error":
                logger.warning(
                    "[QA GATE SCRIPT-FINAL] Job %s: Escena %s mantuvo confession_temporal_contradiction "
                    "tras auto-repair; se degrada a WARNING para no abortar el job.",
                    resolved_job_id,
                    f_item.scene_id,
                )
                f_item.severity = "warning"
    log_script_console_qa_report(resolved_job_id, final_report, stage_label="SCRIPT-FINAL", logger=logger)
    enforce_script_qa_gate(resolved_job_id, final_report, stage_label="SCRIPT-FINAL")
    return updated_script


_SCENE_ERROR_PREFIX_RE = re.compile(r"^scene\s+(\d+)\b", re.IGNORECASE)


def _try_reconcile_tight_bullet_year_range(scene: Scene) -> Scene:
    """Si un `evidence_bullet` cita un año real justificado por `narration_text` dentro de <= 5 años
    de un `date_label`/`primary_year` de año único (ej. `1898` + bullet `1900` -> `1898–1900`),
    ajusta `primary_year`/`date_label` al rango real de la escena en lugar de romper en `video`.
    """
    ref_date = scene.date_label or scene.primary_year
    if _has_fake_code_year_in_date_field(ref_date, scene.narration_text) is not None:
        return scene
    eff_era = infer_default_era(ref_date, scene.narration_text)
    ref_bounds = _extract_year_bounds(ref_date, default_era=eff_era) if ref_date else None
    if ref_bounds is None or ref_bounds[0] != ref_bounds[1]:
        return scene

    narr_years = parse_year_mentions(
        scene.narration_text or "", default_era=eff_era, exclude_contextual_mentions=True
    )
    if not narr_years:
        return scene
    narr_bounds = _extract_dominant_same_era_bounds(narr_years, preferred_era=eff_era)
    if narr_bounds is None:
        return scene
    narr_lo, narr_hi = narr_bounds
    if (narr_hi - narr_lo) > 5:
        return scene

    bullet_years: list[int] = []
    for bullet in scene.evidence_bullets:
        b_bounds = _extract_year_bounds(bullet, default_era=eff_era)
        if b_bounds is not None and not (b_bounds[0] < 0 < b_bounds[1]):
            bullet_years.extend([b_bounds[0], b_bounds[1]])
    if not bullet_years:
        return scene

    combined_lo = min(ref_bounds[0], min(bullet_years))
    combined_hi = max(ref_bounds[1], max(bullet_years))
    # Solo ampliar si todos los años de los bullets están justificados por la narración y el span total <= 5 años
    if combined_lo == ref_bounds[0] and combined_hi == ref_bounds[1]:
        return scene
    if (
        not (combined_lo < 0 < combined_hi)
        and (combined_hi - combined_lo) <= 5
        and all(narr_lo <= y <= narr_hi for y in bullet_years)
    ):
        new_range = format_signed_year_range(combined_lo, combined_hi)
        return scene.model_copy(update={"primary_year": new_range, "date_label": new_range})
    return scene


def _reconcile_scene_visual_date_from_narration(
    scene: Scene,
    *,
    outline_item: Any | None = None,
    default_era: str | None = None,
    is_epilogue: bool = False,
) -> tuple[Scene, bool]:
    """Reconciliación inteligente (Paso 1) ante conflicto entre `scene date` y `evidence_bullets`:
    si `narration_text` y la mayoría de los `evidence_bullets` coinciden en un rango limpio de la misma era
    (ej. `1190 BC–1180 BC`) mientras `date_label`/`primary_year` está desincronizado (ej. `'1237-1209 BC'`),
    actualiza `date_label`/`primary_year` (y `visual_prompt` si arrastraba la fecha vieja) al rango real.

    Nunca oculta códigos falsos tipo `1171/7` o `1171-1948` en `date_label`/`primary_year`.
    """
    ref_date = scene.date_label or scene.primary_year
    # Preservar HARD FAIL si `date_label` / `primary_year` contiene un código falso tipo `1171/7` o `1171-1948`
    if (
        _has_fake_code_year_in_date_field(scene.date_label, scene.narration_text) is not None
        or _has_fake_code_year_in_date_field(scene.primary_year, scene.narration_text) is not None
    ):
        return scene, False

    eff_era = infer_default_era(
        scene.narration_text,
        getattr(outline_item, "time_window", None) if outline_item is not None else None,
        ref_date,
    ) or default_era

    narr_years = parse_year_mentions(
        scene.narration_text or "", default_era=eff_era, exclude_contextual_mentions=True
    )
    narr_bounds = _extract_dominant_same_era_bounds(narr_years, preferred_era=eff_era)
    ref_bounds = _extract_year_bounds(ref_date, default_era=eff_era) if ref_date else None

    if narr_bounds is None:
        return scene, False

    # Si `ref_bounds` ya es válido, no cruza BC–AD y cubre `narr_bounds`, no es un `date_label` desincronizado
    if (
        ref_bounds is not None
        and not (ref_bounds[0] < 0 < ref_bounds[1])
        and ref_bounds[0] <= narr_bounds[0]
        and narr_bounds[1] <= ref_bounds[1]
    ):
        return scene, False

    # Comprobar si la mayoría de los bullets con año coinciden con `narr_bounds` (en la misma era predominante)
    dated_bullets_count = 0
    matching_bullets_count = 0
    for bullet in scene.evidence_bullets or ():
        b_years = parse_year_mentions(bullet, default_era=eff_era, exclude_contextual_mentions=True)
        b_dom = _extract_dominant_same_era_bounds(b_years, preferred_era=eff_era)
        if b_dom is None:
            continue
        dated_bullets_count += 1
        same_era = (b_dom[0] < 0 and narr_bounds[0] < 0) or (b_dom[0] > 0 and narr_bounds[0] > 0)
        if same_era and narr_bounds[0] <= b_dom[0] and b_dom[1] <= narr_bounds[1]:
            matching_bullets_count += 1

    should_update_date = (
        (ref_bounds is not None and ref_bounds[0] < 0 < ref_bounds[1])
        or (dated_bullets_count > 0 and matching_bullets_count * 2 >= dated_bullets_count)
        or (
            ref_bounds is not None
            and (ref_bounds[1] < narr_bounds[0] or ref_bounds[0] > narr_bounds[1])
        )
    )
    if not should_update_date:
        return scene, False

    new_label = format_signed_year_range(narr_bounds[0], narr_bounds[1])
    updates: dict[str, Any] = {"primary_year": new_label, "date_label": new_label}
    # Si `visual_prompt` arrastraba la fecha vieja en conflicto, limpiarla/alinearla también
    if scene.visual_prompt:
        vp_b = _extract_year_bounds(scene.visual_prompt, default_era=eff_era)
        if vp_b is not None and (vp_b[0] < narr_bounds[0] or vp_b[1] > narr_bounds[1]):
            cleaned_vp = strip_out_of_window_years_from_beat(
                scene.visual_prompt, narr_bounds[0], narr_bounds[1], default_era=eff_era
            ).strip()
            if cleaned_vp:
                updates["visual_prompt"] = cleaned_vp
    updated = scene.model_copy(update=updates)
    return updated, (updated != scene)


def _is_visual_metadata_only_error_set(scene_errors: Sequence[str]) -> bool:
    """Devuelve True si TODOS los errores de `VISUAL_PAYLOAD_VALIDATION` de la escena son de metadatos visuales
    (`year discrepancy`, `cross_era_range`, `evidence_bullets`, `fake_code_date`) y no requieren reescribir `narration_text`.
    """
    if not scene_errors:
        return False
    for err in scene_errors:
        low = err.lower()
        if any(
            marker in low
            for marker in (
                "year discrepancy:",
                "cross_era_range:",
                "evidence_bullets[",
                "fake_code_date:",
            )
        ):
            continue
        return False
    return True


def _apply_deterministic_visual_payload_fallback(
    scene: Scene,
    *,
    outline_item: Any | None = None,
    default_era: str | None = None,
    is_epilogue: bool = False,
    language: str = "en",
    logger: Any = None,
    resolved_job_id: str = "",
) -> tuple[Scene, bool]:
    """Fallback determinista post-reparación LLM para conflictos residuales de `date_label`/`evidence_bullets`.

    HARD FAIL preservado (devuelve sin modificar) si:
    - `narration_text` está vacío o truncado mid-sentence,
    - `date_label` / `primary_year` contiene un código falso (`1171/7` o `1171-1948` derivado de código).
    De lo contrario:
    a) Recalcula `date_label`/`primary_year` desde el rango predominante de `narration_text` (sin cruzar BC–AD).
    b) Para bullets rebeldes con años outlier de otra era (ej. `1817` en escena `1190 BC–1180 BC`),
       descarta el bullet si quedan >= 2 válidos, o limpia únicamente la mención del año outlier en ese bullet
       sin tocar `narration_text`, logueando un WARNING claro.
    """
    narr = (scene.narration_text or "").strip()
    if not narr or detect_truncated_block_ending(narr, language=language) is not None:
        return scene, False

    if (
        _has_fake_code_year_in_date_field(scene.date_label, narr) is not None
        or _has_fake_code_year_in_date_field(scene.primary_year, narr) is not None
    ):
        return scene, False

    eff_era = infer_default_era(
        narr,
        getattr(outline_item, "time_window", None) if outline_item is not None else None,
        scene.date_label,
        scene.primary_year,
    ) or default_era

    narr_years = parse_year_mentions(narr, default_era=eff_era, exclude_contextual_mentions=True)
    narr_bounds = _extract_dominant_same_era_bounds(narr_years, preferred_era=eff_era)

    updates: dict[str, Any] = {}
    if narr_bounds is not None:
        new_label = format_signed_year_range(narr_bounds[0], narr_bounds[1])
        if scene.date_label != new_label or scene.primary_year != new_label:
            updates["primary_year"] = new_label
            updates["date_label"] = new_label
        target_bounds = narr_bounds
    elif is_epilogue:
        updates["primary_year"] = "Aftermath & Legacy"
        updates["date_label"] = "Aftermath & Legacy"
        target_bounds = None
    else:
        target_bounds = _extract_year_bounds(scene.date_label or scene.primary_year, default_era=eff_era)

    # Limpiar/descartar bullets con años outlier (ej. `1817` dentro de `1190 BC–1180 BC`)
    orig_bullets = list(scene.evidence_bullets or ())
    if orig_bullets and target_bounds is not None and not is_epilogue:
        lo, hi = target_bounds
        clean_bullets: list[str] = []
        outlier_bullets: list[str] = []
        for bullet in orig_bullets:
            b_bounds = _extract_year_bounds(bullet, default_era=eff_era)
            is_outlier = b_bounds is not None and (
                (b_bounds[0] < 0 < b_bounds[1]) or b_bounds[0] < lo or b_bounds[1] > hi
            )
            if is_outlier:
                outlier_bullets.append(bullet)
            else:
                clean_bullets.append(bullet)

        if outlier_bullets:
            if len(clean_bullets) >= 2:
                # Descartar los bullets con outlier porque quedan >= 2 bullets válidos
                updates["evidence_bullets"] = clean_bullets
                if logger is not None:
                    logger.warning(
                        "[VISUAL PAYLOAD FALLBACK] Job %s: Escena %d — descartado(s) %d bullet(s) con año outlier "
                        "fuera de %s (quedan %d bullets válidos).",
                        resolved_job_id,
                        scene.scene_id,
                        len(outlier_bullets),
                        format_signed_year_range(lo, hi),
                        len(clean_bullets),
                    )
            else:
                # Limpiar únicamente la mención del año outlier en cada bullet visual sin tocar `narration_text`
                repaired_bullets: list[str] = []
                for bullet in orig_bullets:
                    b_bounds = _extract_year_bounds(bullet, default_era=eff_era)
                    is_outlier = b_bounds is not None and (
                        (b_bounds[0] < 0 < b_bounds[1]) or b_bounds[0] < lo or b_bounds[1] > hi
                    )
                    if not is_outlier:
                        repaired_bullets.append(bullet)
                        continue
                    cleaned_b = strip_out_of_window_years_from_beat(
                        bullet, lo, hi, default_era=eff_era
                    ).strip()
                    if cleaned_b and not cleaned_b.endswith((".", "!", "?")):
                        cleaned_b = cleaned_b.rstrip(",;:-–— ") + "."
                    if cleaned_b and is_broken_or_incomplete_bullet(cleaned_b) is None:
                        repaired_bullets.append(cleaned_b)
                if len(repaired_bullets) >= 1:
                    updates["evidence_bullets"] = repaired_bullets
                    if logger is not None:
                        logger.warning(
                            "[VISUAL PAYLOAD FALLBACK] Job %s: Escena %d — limpiada mención de año outlier "
                            "en evidence_bullets para alinearlos con %s (sin tocar narration_text).",
                            resolved_job_id,
                            scene.scene_id,
                            format_signed_year_range(lo, hi),
                        )

    if not updates:
        return scene, False
    updated = scene.model_copy(update=updates)
    return updated, (updated != scene)


def enforce_script_visual_payload_gate(
    *,
    resolved_job_id: str,
    script: ScriptDocument,
    channel_cfg: ChannelConfig,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    fact_pack: FactPack | None = None,
    story_bible: StoryBible | None = None,
    requested_topic: str | None = None,
) -> ScriptDocument:
    """Ejecuta `validate_scenes_visual_payload` (exactamente el mismo validador que `03_video`)
    DENTRO de la etapa `script` antes de guardar/aprobar `02_script.json`.

    Si detecta errores (discrepancias de año en `visual_prompt`/`evidence_bullets`/`chapter_title`/`narration_text`,
    saltos cronológicos consecutivos o títulos genéricos/contaminados), intenta:
    1) Reconciliación determinista de rangos cortos justificados (`1898` -> `1898–1900`).
    2) Reparación dirigida por escena vía LLM (hasta `MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES` intentos)
       inyectando el error exacto de `VISUAL_PAYLOAD_VALIDATION`.
    Si tras los reintentos persisten errores, lanza `RuntimeError("VISUAL_PAYLOAD_VALIDATION_ERROR: ...")`
    antes de persistir `02_script.json`.
    """
    logger = get_logger(__name__)
    mode = normalize_channel_mode(channel_cfg.channel_mode)
    if mode != "archive_documentary" or not script.scenes:
        return script

    effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)
    brief_corpus = collect_verified_brief_corpus(
        fact_pack=fact_pack,
        blueprint=blueprint,
        historical_card=historical_card,
        story_bible=effective_bible,
    )
    timeline_years = collect_verified_brief_timeline_years(
        fact_pack=fact_pack,
        blueprint=blueprint,
        historical_card=historical_card,
        story_bible=effective_bible,
    )

    def _run_validation(current_scenes: Sequence[Scene]) -> list[str]:
        cand = script.model_copy(update={"scenes": list(current_scenes)})
        return validate_scenes_visual_payload(
            cand,
            channel_mode=mode,
            brief_corpus=brief_corpus,
            timeline_years=timeline_years,
            story_bible=effective_bible,
            blueprint=blueprint,
            requested_topic=requested_topic,
        )

    def _group_errors_by_scene(errs: Sequence[str]) -> dict[int, list[str]]:
        grouped: dict[int, list[str]] = {}
        for err in errs:
            m = _SCENE_ERROR_PREFIX_RE.match(err.strip())
            if m:
                grouped.setdefault(int(m.group(1)), []).append(err)
        return grouped

    scenes = list(script.scenes)
    total_scenes = len(scenes)
    scene_id_to_pos = {sc.scene_id: idx for idx, sc in enumerate(scenes)}

    initial_errors = _run_validation(scenes)
    if not initial_errors:
        return script

    story_default_era = infer_default_era(
        getattr(effective_bible, "canonical_timeframe", None) if effective_bible is not None else None,
        getattr(blueprint, "era_and_setting", None) if blueprint is not None else None,
        *(str(sc.date_label or sc.primary_year or "") for sc in scenes),
    )

    def _outline_item_for(scene_obj: Scene, pos_idx: int) -> Any | None:
        if effective_bible is None or not effective_bible.scene_outline:
            return None
        matched = next(
            (item for item in effective_bible.scene_outline if item.scene_index == scene_obj.scene_id),
            None,
        )
        if matched is None and 0 <= pos_idx < len(effective_bible.scene_outline):
            matched = effective_bible.scene_outline[pos_idx]
        return matched

    # Paso 1: reconciliación inteligente determinista:
    # a) Si `narration_text` y la mayoría de `evidence_bullets` coinciden en un rango real mientras `date_label`
    #    está desincronizado (ej. `'1237-1209 BC'` vs `'1190 BC–1180 BC'`), actualizar `date_label`/`primary_year`.
    # b) Reconciliación de rangos cortos justificados (`1898` -> `1898–1900`).
    reconciled_any = False
    for sid in sorted(_group_errors_by_scene(initial_errors).keys()):
        pos = scene_id_to_pos.get(sid, sid - 1)
        if 0 <= pos < total_scenes:
            ol_item = _outline_item_for(scenes[pos], pos)
            ep_flag = _is_epilogue_scene_from_outline(
                scenes[pos], pos, story_bible=effective_bible, blueprint=blueprint
            )
            reconciled_nar, changed_nar = _reconcile_scene_visual_date_from_narration(
                scenes[pos],
                outline_item=ol_item,
                default_era=story_default_era,
                is_epilogue=ep_flag,
            )
            reconciled = _try_reconcile_tight_bullet_year_range(reconciled_nar)
            if changed_nar or reconciled != scenes[pos]:
                logger.info(
                    "[VISUAL PAYLOAD GATE SCRIPT] Job %s: Escena %d reconciliada determinísticamente "
                    "al rango temporal %r (justificado por narración y evidence_bullets).",
                    resolved_job_id,
                    sid,
                    reconciled.date_label,
                )
                scenes[pos] = reconciled
                reconciled_any = True

    if reconciled_any:
        after_reconcile = _run_validation(scenes)
        if not after_reconcile:
            return script.model_copy(update={"scenes": scenes})

    # Paso 2: reparación dirigida por escena vía LLM con el error exacto inyectado
    #         (si el conflicto es solo de metadatos visuales, usar prompt visual-only sin tocar `narration_text`)
    _, err_starter_ratio, _ = resolve_starter_monotony_thresholds(mode)
    max_starter_pct = round(err_starter_ratio * 100)
    attempts_by_scene: dict[int, int] = {}

    while True:
        current_errors = _run_validation(scenes)
        by_scene = _group_errors_by_scene(current_errors)
        pending_scene_ids = [
            sid
            for sid in sorted(by_scene.keys())
            if attempts_by_scene.get(sid, 0) < MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES
        ]
        if not pending_scene_ids:
            break

        for scene_id in pending_scene_ids:
            pos = scene_id_to_pos.get(scene_id, scene_id - 1)
            if pos < 0 or pos >= total_scenes:
                attempts_by_scene[scene_id] = MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES
                continue

            while attempts_by_scene.get(scene_id, 0) < MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES:
                scene_errors = _group_errors_by_scene(_run_validation(scenes)).get(scene_id, [])
                if not scene_errors:
                    break
                attempt = attempts_by_scene.get(scene_id, 0) + 1
                attempts_by_scene[scene_id] = attempt
                current_scene = scenes[pos]

                failure_details = "\n".join(
                    f"- [VISUAL_PAYLOAD_VALIDATION] {err}" for err in scene_errors
                )
                visual_only_repair = _is_visual_metadata_only_error_set(scene_errors)
                logger.info(
                    "[VISUAL PAYLOAD GATE SCRIPT] Job %s: disparando reparación dirigida%s en Escena %d/%d "
                    "(intento %d/%d): %s",
                    resolved_job_id,
                    " (solo metadatos visuales)" if visual_only_repair else "",
                    scene_id,
                    total_scenes,
                    attempt,
                    MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                    " | ".join(scene_errors[:4]),
                )

                approx_words = max(45, _word_count(current_scene.narration_text))
                if visual_only_repair:
                    repair_prompt = _render_prompt(
                        prompts_root,
                        PROMPT_REPAIR_VISUAL_METADATA_ONLY,
                        scene_id=scene_id,
                        total_scenes=total_scenes,
                        channel_name=channel_cfg.name,
                        language=channel_cfg.language,
                        failure_details=failure_details,
                        chapter_title=repr(current_scene.chapter_title),
                        primary_year=repr(current_scene.primary_year),
                        date_label=repr(current_scene.date_label),
                        visual_prompt=repr(current_scene.visual_prompt),
                        evidence_bullets=repr(current_scene.evidence_bullets),
                        narration_text=current_scene.narration_text,
                    )
                    user_prompt_text = (
                        f"Repair ONLY the visual metadata fields (primary_year, date_label, evidence_bullets, "
                        f"visual_prompt) of Scene {scene_id} to resolve the conflict(s) above while keeping "
                        "narration_text unchanged. Return ONLY valid JSON."
                    )
                    repair_temp = min(0.45, round(temperature, 2))
                else:
                    prev_tail = (
                        compress_previous_scene_summary(
                            scenes[pos - 1].narration_text,
                            chapter_title=scenes[pos - 1].chapter_title,
                            max_words=15,
                        )
                        if pos > 0
                        else "(opening scene)"
                    )
                    scene_meta_block = (
                        f"CURRENT SCENE {scene_id} METADATA (fix any conflicting field in your JSON output):\n"
                        f"- chapter_title: {current_scene.chapter_title!r}\n"
                        f"- primary_year: {current_scene.primary_year!r}\n"
                        f"- date_label: {current_scene.date_label!r}\n"
                        f"- visual_prompt: {current_scene.visual_prompt!r}\n"
                        f"- evidence_bullets: {current_scene.evidence_bullets!r}\n\n"
                    )
                    repair_prompt = _render_prompt(
                        prompts_root,
                        PROMPT_REPAIR_SCENE_QA,
                        scene_id=scene_id,
                        total_scenes=total_scenes,
                        channel_name=channel_cfg.name,
                        channel_mode=mode,
                        language=channel_cfg.language,
                        failure_details=failure_details,
                        forbidden_repeated_phrases_block=scene_meta_block,
                        scene_scope_block="",
                        continuity_advance_instruction=(
                            "Fix EVERY temporal/visual_prompt/chapter_title/evidence_bullets/chronological error above. "
                            "Keep ALL fields (`primary_year`, `date_label`, `chapter_title`, `visual_prompt`, `evidence_bullets`, `narration_text`) "
                            "strictly aligned to the same temporal window."
                        ),
                        max_same_starter_pct=max_starter_pct,
                        target_words=approx_words,
                        prev_scene_tail=prev_tail,
                        failed_scene_text=current_scene.narration_text,
                    )
                    user_prompt_text = (
                        f"Repair ONLY Scene {scene_id} to fix every VISUAL_PAYLOAD_VALIDATION error listed above "
                        "(narration_text, chapter_title, visual_prompt, evidence_bullets, primary_year, date_label). "
                        "Return ONLY valid JSON."
                    )
                    repair_temp = round(min(0.85, temperature + 0.1 * attempt), 2)

                repair_prompt, user_prompt_text = _compact_scene_regen_prompt_pair(
                    repair_prompt,
                    user_prompt_text,
                )
                resp = track(
                    provider.generate(
                        system=repair_prompt,
                        prompt=user_prompt_text,
                        json_schema=SceneRegenerationOutput,
                        temperature=repair_temp,
                        max_tokens=_scene_regen_max_tokens(approx_words + 160),
                        **_with_task_type(provider, "prose", f"repair_visual_payload_scene_{scene_id}"),
                    )
                )
                output = resp.content
                assert isinstance(output, SceneRegenerationOutput)
                updates: dict[str, Any] = {}
                if not visual_only_repair:
                    updates["narration_text"] = _clean_llm_narration(
                        output.narration_text, language=channel_cfg.language
                    )
                if output.chapter_title is not None:
                    updates["chapter_title"] = sanitize_display_text(
                        output.chapter_title, language=script.language, drop_heading_lines=False
                    ).strip() or output.chapter_title.strip()
                if output.visual_prompt is not None:
                    updates["visual_prompt"] = sanitize_display_text(
                        output.visual_prompt, language=script.language, drop_heading_lines=False
                    ).strip() or output.visual_prompt.strip()
                if output.evidence_bullets is not None:
                    updates["evidence_bullets"] = [
                        sanitize_display_text(b, language=script.language, drop_heading_lines=False).strip()
                        or b.strip()
                        for b in output.evidence_bullets
                        if b and b.strip()
                    ]
                if output.primary_year is not None:
                    updates["primary_year"] = output.primary_year.strip()
                if output.date_label is not None:
                    updates["date_label"] = output.date_label.strip()

                scenes[pos] = _try_reconcile_tight_bullet_year_range(
                    current_scene.model_copy(update=updates)
                )
                if not _group_errors_by_scene(_run_validation(scenes)).get(scene_id, []):
                    logger.info(
                        "[VISUAL PAYLOAD GATE SCRIPT] Job %s: Escena %d/%d reparada en intento %d/%d.",
                        resolved_job_id,
                        scene_id,
                        total_scenes,
                        attempt,
                        MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
                    )
                    break

    # Paso 3: Fallback determinista post-reparación LLM para conflictos residuales entre `date_label` y `evidence_bullets`
    #         (mantiene HARD FAIL para texto vacío/truncado, conflictos de `visual_prompt`, códigos falsos en `date_label` o < 1 bullet utilizable)
    remaining_errors = _run_validation(scenes)
    if remaining_errors:
        fallback_applied = False
        for sid, s_errs in sorted(_group_errors_by_scene(remaining_errors).items()):
            pos = scene_id_to_pos.get(sid, sid - 1)
            if not (0 <= pos < total_scenes):
                continue
            has_bullet_or_cross_era_conflict = any(
                ("evidence_bullets[" in e or "cross_era_range:" in e) for e in s_errs
            )
            if not has_bullet_or_cross_era_conflict or not _is_visual_metadata_only_error_set(s_errs):
                continue
            ol_item = _outline_item_for(scenes[pos], pos)
            ep_flag = _is_epilogue_scene_from_outline(
                scenes[pos], pos, story_bible=effective_bible, blueprint=blueprint
            )
            had_bullets = bool(scenes[pos].evidence_bullets)
            fb_scene, fb_changed = _apply_deterministic_visual_payload_fallback(
                scenes[pos],
                outline_item=ol_item,
                default_era=story_default_era,
                is_epilogue=ep_flag,
                language=script.language,
                logger=logger,
                resolved_job_id=resolved_job_id,
            )
            if fb_changed and (not had_bullets or len(fb_scene.evidence_bullets) >= 1):
                scenes[pos] = fb_scene
                fallback_applied = True
        if fallback_applied:
            remaining_errors = _run_validation(scenes)

    if remaining_errors:
        raise RuntimeError(
            "VISUAL_PAYLOAD_VALIDATION_ERROR: " + " | ".join(remaining_errors[:8])
        )
    return script.model_copy(update={"scenes": scenes})


def _run_preflight_script_qa(
    *,
    resolved_job_id: str,
    script: ScriptDocument,
    script_path: Path,
    report_path: Path,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
    topic_validator: Callable[[ScriptDocument], TopicValidationResult] | None = None,
    channel_mode: str = "archive_documentary",
    channel_name: str = "",
    cast_bible: CastBible | None = None,
) -> ScriptDocument:
    """Ejecuta el paso automático de QA pre-TTS sobre `02_script.json`.

    Lee el JSON ya generado, lo inyecta en `prompts/01f_script_preflight_qa*.md`
    (resuelto por modo de canal e idioma), valida estrictamente que la salida
    mantenga el contrato `ScriptDocument` y persiste `qa_fixes_applied` y
    `tts_pronunciation_flags` en `02_script_qa_report.json` sin contaminar
    `02_script.json`.
    Ante cualquier error de LLM, JSON malformado o fallo de esquema, hace
    fallback al script original y loguea un warning.
    """
    logger = get_logger(__name__)
    raw_script_json = script_path.read_text(encoding="utf-8")
    total_words = sum(_word_count(scene.narration_text) for scene in script.scenes)

    try:
        preflight_file = _resolve_mode_prompt(
            prompts_root,
            PROMPT_SCRIPT_PREFLIGHT_QA,
            channel_mode,
            language=script.language,
        )
        qa_prompt = _render_prompt(
            prompts_root,
            preflight_file,
            script_json=raw_script_json,
            language=script.language,
            channel_mode=channel_mode,
            channel_name=channel_name or script.channel_id,
            cast_bible_block=format_cast_bible_prompt_block(cast_bible),
        )
        resp = track(
            provider.generate(
                system=qa_prompt,
                prompt="Audit and rewrite the input script JSON. Return ONLY valid JSON.",
                json_schema=None,
                temperature=min(temperature, 0.2),
                max_tokens=_estimate_max_tokens(
                    total_words + 250,
                    is_json=True,
                    configured=configured_max_tokens,
                ),
                **_with_task_type(provider, "structured", "preflight_script_qa"),
            )
        )

        content = resp.content
        if isinstance(content, BaseModel):
            parsed: Any = content.model_dump(mode="python")
        elif isinstance(content, dict):
            parsed = dict(content)
        else:
            parsed = extract_json_payload(str(content))

        if not isinstance(parsed, dict):
            raise ValueError(f"Se esperaba un objeto JSON en QA pre-flight, se recibió {type(parsed).__name__}.")

        script_payload = dict(parsed)
        qa_fixes = _normalize_qa_report_list(script_payload.pop("qa_fixes_applied", None))
        tts_flags = _normalize_qa_report_list(script_payload.pop("tts_pronunciation_flags", None))

        cleaned_script = ScriptDocument.model_validate(script_payload)
        if cleaned_script.job_id != script.job_id:
            raise ValueError(
                f"QA pre-flight alteró `job_id` ({cleaned_script.job_id!r} != {script.job_id!r})."
            )
        if cleaned_script.channel_id != script.channel_id:
            raise ValueError(
                f"QA pre-flight alteró `channel_id` ({cleaned_script.channel_id!r} != {script.channel_id!r})."
            )
        if cleaned_script.language != script.language:
            raise ValueError(
                f"QA pre-flight alteró `language` ({cleaned_script.language!r} != {script.language!r})."
            )
        if topic_validator is not None:
            preflight_topic = topic_validator(cleaned_script)
            if not preflight_topic.ok:
                raise ValueError(
                    "QA pre-flight provocó TOPIC_MISMATCH "
                    f"({' | '.join(preflight_topic.problems)}); se descarta para preservar el guion validado."
                )
        if len(cleaned_script.scenes) != len(script.scenes):
            raise ValueError(
                f"QA pre-flight alteró la cantidad de escenas ({len(cleaned_script.scenes)} != {len(script.scenes)}); "
                "se descarta para evitar recorte/eliminación de capítulos."
            )
        cleaned_words = sum(_word_count(sc.narration_text) for sc in cleaned_script.scenes)
        min_allowed_preflight_words = round(total_words * (1.0 - MAX_WORD_LOSS_RATIO))
        if total_words > 0 and cleaned_words < min_allowed_preflight_words:
            raise ValueError(
                f"QA pre-flight comprimió el guion de {total_words} a {cleaned_words} palabras "
                f"(mínimo permitido: {min_allowed_preflight_words}); se descarta."
            )

        cleaned_script = sanitize_script_document(cleaned_script)
        save_json_model(cleaned_script, script_path)
        _write_json_atomic(
            {
                "status": "applied",
                "qa_fixes_applied": qa_fixes,
                "tts_pronunciation_flags": tts_flags,
            },
            report_path,
        )
        logger.info(
            "Job %s: QA pre-TTS aplicado (%d fixes, %d flags de pronunciación). Reporte: %s",
            resolved_job_id,
            len(qa_fixes),
            len(tts_flags),
            report_path,
        )
        return cleaned_script
    except Exception as exc:
        logger.warning(
            "Job %s: QA pre-TTS falló o devolvió un esquema inválido (%s); "
            "se mantiene el `02_script.json` original (fallback).",
            resolved_job_id,
            exc,
        )
        _write_json_atomic(
            {
                "status": "fallback",
                "error": str(exc),
                "qa_fixes_applied": [],
                "tts_pronunciation_flags": [],
            },
            report_path,
        )
        return script


@dataclass(slots=True)
class WordCountGateResult:
    """Resultado determinista de la compuerta de conteo de palabras post-guion."""

    passed: bool
    total_words: int
    target_words: int
    min_total_words: int
    per_scene_target: int
    per_scene_min: int
    short_scene_ids: list[int]
    estimated_duration_min: float
    scene_targets: dict[int, int]

    def target_for(self, scene_id: int) -> int:
        """Objetivo de palabras de la escena: el de su función si hay presupuesto por escena, o el promedio."""
        return self.scene_targets.get(scene_id, self.per_scene_target)

    def min_for(self, scene_id: int) -> int:
        """Mínimo de palabras de la escena, proporcional a `target_for` si hay presupuesto por escena."""
        target = self.scene_targets.get(scene_id)
        return self.per_scene_min if target is None else max(50, round(target * PER_SCENE_MIN_WORDS_RATIO))


def evaluate_script_word_count_gate(
    script: ScriptDocument,
    *,
    target_words: int,
    min_words_ratio: float = WORD_COUNT_GATE_MIN_RATIO,
    min_scene_words: int | None = None,
    words_per_second: float | None = None,
    scene_word_budgets: Sequence[int] | None = None,
) -> WordCountGateResult:
    """Evalúa de forma determinista si el guion cumple el piso total (>= 85%) y mínimo por escena.

    Con `scene_word_budgets` (una cifra por escena) cada escena se mide contra su presupuesto y no contra el promedio.
    """
    scene_count = max(1, len(script.scenes))
    scene_word_counts = [(scene.scene_id, _word_count(scene.narration_text)) for scene in script.scenes]
    total_words = sum(wc for _, wc in scene_word_counts)
    min_total_words = max(1, round(target_words * min_words_ratio))
    per_scene_target = max(100, round(target_words / scene_count))
    per_scene_min = (
        min_scene_words
        if min_scene_words is not None
        else max(80, round(per_scene_target * PER_SCENE_MIN_WORDS_RATIO))
    )

    scene_targets = (
        {sid: budget for (sid, _wc), budget in zip(scene_word_counts, scene_word_budgets, strict=True)}
        if scene_word_budgets
        else {}
    )

    def _scene_min(sid: int) -> int:
        return max(50, round(scene_targets[sid] * PER_SCENE_MIN_WORDS_RATIO)) if scene_targets else per_scene_min

    short_scene_ids = [sid for sid, wc in scene_word_counts if wc < _scene_min(sid)]
    if total_words < min_total_words and not short_scene_ids:
        short_scene_ids = [
            sid
            for sid, wc in sorted(scene_word_counts, key=lambda item: item[1])
            if wc < scene_targets.get(sid, per_scene_target)
        ] or [min(scene_word_counts, key=lambda item: item[1])[0]]

    passed = total_words >= min_total_words and not short_scene_ids
    wps = (
        words_per_second
        if words_per_second is not None and words_per_second > 0
        else estimate_words_per_second(script.language)
    )
    estimated_duration_min = round((total_words / wps) / 60.0, 2)
    return WordCountGateResult(
        passed=passed,
        total_words=total_words,
        target_words=target_words,
        min_total_words=min_total_words,
        per_scene_target=per_scene_target,
        per_scene_min=per_scene_min,
        short_scene_ids=short_scene_ids,
        estimated_duration_min=estimated_duration_min,
        scene_targets=scene_targets,
    )


def cast_antagonist_in_outline(cast_bible: CastBible, outline_names: Sequence[str]) -> bool:
    """Indica si el antagonista de la ficha es un personaje del outline (compara el nombre de pila, sin tildes)."""

    def _first_name(value: str) -> str:
        decomposed = unicodedata.normalize("NFKD", value.casefold())
        tokens = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).split()
        return tokens[0] if tokens else ""

    # Nombres genéricos ("Yo", "Vecina") no fijan identidad: hacen falta al menos dos personajes para comparar.
    known = {name for name in (_first_name(item) for item in outline_names) if len(name) > 2}
    return len(known) < 2 or _first_name(cast_bible.antagonist_name) in known


def _format_confession_leads(leads: ConfessionLeads | None) -> str:
    """Protagonista y antagonista del outline, como los recibe el prompt de la ficha."""
    if leads is None:
        return "(sin definir)"
    return (
        f"protagonist_name={leads.protagonist_name} | protagonist_gender={leads.protagonist_gender} | "
        f"antagonist_name={leads.antagonist_name} | antagonist_gender={leads.antagonist_gender}"
    )


def _apply_outline_cast(cast_bible: CastBible, blueprint: ScriptBlueprint) -> CastBible:
    """La ficha obedece al outline: mismos nombres y género, y ningún secundario perdido (`20270102_001` perdió a Carlos).

    Quita de la tabla las empresas de relleno ("Abogados Gómez") que sobrevivieron al reintento: el redactor las leería.
    """
    cast_bible = cast_bible.model_copy(
        update={"entities": [e for e in cast_bible.entities if not find_cliche_companies(e.name)]}
    )
    leads = blueprint.confession_leads
    if leads is None:
        return cast_bible

    def _first(name: str) -> str:
        """Nombre de pila, sin el tratamiento de "Dra. Carolina Méndez"."""
        plain = re.sub(r"^(?:Dra?|Sra?|Lic|Don|Doña|Doctora?|Señora?|Licenciad[oa])\b\.?\s*", "", name.strip())
        return (plain.split() or [""])[0].casefold()

    same_antagonist = _first(cast_bible.antagonist_name) == _first(leads.antagonist_name)
    main_cast = {_first(leads.protagonist_name), _first(leads.antagonist_name), "yo", "narrador", "narradora", "protagonista"}
    supporting = [item for item in cast_bible.supporting_characters if _first(item) not in main_cast]
    known = main_cast | {_first(item) for item in supporting}
    for entity in blueprint.fact_sheet.entities:
        if entity.type == "person" and _first(entity.name) not in known and len(supporting) < 4:
            supporting.append(entity.verified_role_or_detail or entity.name)
            known.add(_first(entity.name))
    return cast_bible.model_copy(
        update={
            "protagonist_name": leads.protagonist_name,
            "protagonist_gender": leads.protagonist_gender,
            "narrator_gender": "female" if leads.protagonist_gender == "F" else "male",
            "antagonist_name": cast_bible.antagonist_name if same_antagonist else leads.antagonist_name,
            "antagonist_gender": leads.antagonist_gender,
            "supporting_characters": supporting,
        }
    )


def _minimal_cast_bible(blueprint: ScriptBlueprint) -> CastBible | None:
    """Ficha armada solo con el outline, para no redactar sin género ni vínculos si el LLM no devuelve una válida."""
    leads = blueprint.confession_leads
    if leads is None:
        return None

    def _detail(name: str) -> str:
        first = name.split()[0].casefold()
        return next(
            (e.verified_role_or_detail for e in blueprint.fact_sheet.entities if e.name.casefold().startswith(first)), name
        )

    return _apply_outline_cast(
        CastBible(
            narrator_gender="female" if leads.protagonist_gender == "F" else "male",
            narrator_role=_detail(leads.protagonist_name),
            antagonist_name=leads.antagonist_name,
            antagonist_relation=_detail(leads.antagonist_name),
            core_asset_or_conflict=blueprint.core_angle,
        ),
        blueprint,
    )


_CONFESSION_UPDATE_BEAT_RE = re.compile(r"^\W*(?:(?:primera|segunda|tercera|última)\s+)?actualizaci[oó]n\b", re.IGNORECASE)


def _move_confession_update_beats_to_act4(blueprint: ScriptBlueprint) -> ScriptBlueprint:
    """Lleva al Acto 4 los beats de Actualización que el outline dejó en otro bloque (los modelos chicos usan el cierre)."""
    blocks = list(blueprint.blocks)
    if len(blocks) < 5:
        return blueprint
    act4_pos = get_confession_act4_scene_indices(blocks)[-1]
    moved: list[str] = []
    for pos, block in enumerate(blocks):
        misplaced = [beat for beat in block.beats if _CONFESSION_UPDATE_BEAT_RE.search(beat)]
        if pos == act4_pos or not misplaced:
            continue
        moved.extend(misplaced)
        kept = [beat for beat in block.beats if beat not in misplaced]
        # Un título como "Actualización final: desenlace" le pediría al redactor contar el final fuera del Acto 4.
        title = "Cierre del narrador" if pos > act4_pos and re.search(r"actualizaci[oó]n", block.title, re.IGNORECASE) else block.title
        blocks[pos] = block.model_copy(
            update={"beats": kept or ["Comentario final del narrador y pregunta al público"], "title": title}
        )
    if not moved:
        return blueprint
    act4 = blocks[act4_pos]
    new_beats = [beat for beat in moved if beat not in act4.beats]
    blocks[act4_pos] = act4.model_copy(update={"beats": [*act4.beats, *new_beats]})
    return blueprint.model_copy(update={"blocks": blocks})


def _rebalance_blueprint_target_words(
    blueprint: ScriptBlueprint,
    *,
    target_words: int,
    channel_mode: str | None = None,
) -> ScriptBlueprint:
    """Rebalancea `block.target_words` cuando el LLM asigna presupuestos desfasados respecto al total."""
    if not blueprint.blocks or target_words <= 0:
        return blueprint
    if normalize_channel_mode(channel_mode) == "confesiones_venganza":
        budgets = resolve_confession_scene_word_budgets(len(blueprint.blocks), target_words)
        return blueprint.model_copy(
            update={
                "blocks": [
                    block.model_copy(update={"target_words": budget})
                    for block, budget in zip(blueprint.blocks, budgets, strict=True)
                ]
            }
        )
    if normalize_channel_mode(channel_mode) == "archive_documentary" and len(blueprint.blocks) > 1:
        any_out_of_compact_range = any(
            b.target_words < ARCHIVE_SCENE_MIN_WORDS or b.target_words > ARCHIVE_SCENE_MAX_WORDS
            for b in blueprint.blocks
        )
        current_sum = sum(b.target_words for b in blueprint.blocks)
        if any_out_of_compact_range or not (round(target_words * 0.85) <= current_sum <= round(target_words * 1.25)):
            per_block = max(
                ARCHIVE_SCENE_MIN_WORDS,
                min(ARCHIVE_SCENE_MAX_WORDS, round(target_words / len(blueprint.blocks))),
            )
            updated_blocks = [
                block.model_copy(update={"target_words": per_block})
                for block in blueprint.blocks
            ]
            return blueprint.model_copy(update={"blocks": updated_blocks})
        return blueprint

    current_sum = sum(b.target_words for b in blueprint.blocks)
    if round(target_words * 0.85) <= current_sum <= round(target_words * 1.25):
        return blueprint

    per_block = max(100, round(target_words / len(blueprint.blocks)))
    updated_blocks = [
        block.model_copy(update={"target_words": per_block})
        for block in blueprint.blocks
    ]
    return blueprint.model_copy(update={"blocks": updated_blocks})


def _enforce_script_word_count_gate(
    *,
    resolved_job_id: str,
    script: ScriptDocument,
    script_path: Path,
    channel_cfg: ChannelConfig,
    target_words: int,
    blueprint: ScriptBlueprint | None,
    historical_card: HistoricalCard | None,
    story_bible: StoryBible | None,
    prompts_root: Path,
    provider: LLMProvider,
    track: Callable[[LLMResponse], LLMResponse],
    temperature: float,
    configured_max_tokens: int | None,
) -> ScriptDocument:
    """Compuerta determinista de duración/palabras con expansión dirigida solo a escenas cortas.

    Si `total_words < 85%` de `target_words` o alguna escena queda por debajo del
    mínimo por escena, dispara hasta `MAX_WORD_COUNT_EXPANSION_ROUNDS` pasadas de
    expansión individual usando `prompts/01i_expand_short_scene.md` únicamente sobre
    las escenas cortas, preservando Story Bible y evitando repetición o relleno.
    """
    logger = get_logger(__name__)
    current_script = script
    story_bible_json = (
        json.dumps(story_bible.model_dump(), ensure_ascii=False, indent=2)
        if story_bible is not None
        else "(no explicit story_bible)"
    )
    fact_sheet_json = (
        json.dumps(blueprint.fact_sheet.model_dump(), ensure_ascii=False, indent=2)
        if blueprint is not None
        else "(no explicit fact_sheet)"
    )
    historical_card_json = (
        json.dumps(historical_card.model_dump(), ensure_ascii=False, indent=2)
        if historical_card is not None
        else "(no explicit historical_card)"
    )
    is_archive = normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary"
    is_confesiones = normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza"
    any_expanded = False
    min_dialogue_ratio = float(channel_cfg.script.min_dialogue_ratio or 0.0)
    cast_bible = getattr(blueprint, "cast_bible", None) if blueprint is not None else None
    scene_word_budgets = (
        resolve_confession_scene_word_budgets(len(script.scenes), target_words) if is_confesiones else None
    )

    for round_idx in range(1, MAX_WORD_COUNT_EXPANSION_ROUNDS + 1):
        gate = evaluate_script_word_count_gate(
            current_script,
            target_words=target_words,
            scene_word_budgets=scene_word_budgets,
        )
        if gate.passed:
            logger.info(
                "Job %s: compuerta de palabras OK (%d/%d palabras, piso=%d, escenas=%d, duracion_est=%.2f min).",
                resolved_job_id,
                gate.total_words,
                gate.target_words,
                gate.min_total_words,
                len(current_script.scenes),
                gate.estimated_duration_min,
            )
            break

        logger.warning(
            "Job %s: compuerta de palabras disparada (ronda %d/%d) — total=%d/%d (piso=%d, duracion_est=%.2f min), "
            "escenas cortas (<%d palabras)=%s; expandiendo solo escenas cortas...",
            resolved_job_id,
            round_idx,
            MAX_WORD_COUNT_EXPANSION_ROUNDS,
            gate.total_words,
            gate.target_words,
            gate.min_total_words,
            gate.estimated_duration_min,
            gate.per_scene_min,
            gate.short_scene_ids,
        )

        scenes = list(current_script.scenes)
        total_scenes = len(scenes)
        round_improved = False

        for pos, scene in enumerate(scenes):
            if scene.scene_id not in gate.short_scene_ids:
                continue

            current_words = _word_count(scene.narration_text)
            scene_target_words = gate.target_for(scene.scene_id)
            scene_min_words = gate.min_for(scene.scene_id)
            scene_role = resolve_confession_scene_role(pos, total_scenes) if is_confesiones else None
            prev_tail = _summarize_adjacent_scene_compact(
                scenes[pos - 1] if pos > 0 else None,
                role_label="this is the opening scene",
                max_lines=3,
                max_chars=280,
            )
            next_opening = _summarize_adjacent_scene_compact(
                scenes[pos + 1] if pos + 1 < total_scenes else None,
                role_label="this is the closing scene",
                max_lines=3,
                max_chars=260,
            )
            other_scenes_summary = _compact_multiline_text(
                build_already_covered_all_scenes_block(
                    [
                        (
                            other.scene_id,
                            other.chapter_title or f"Scene {other.scene_id}",
                            " ".join(_split_sentences(other.narration_text)[:1])[:110],
                        )
                        for other in scenes
                        if other.scene_id != scene.scene_id
                    ]
                ),
                max_lines=6,
                max_chars=600,
            )
            compact_historical_card_json = _build_compact_historical_card_for_block(historical_card)
            plan_entry_expand: dict[str, list[str]] = {
                "assigned_years": [],
                "assigned_facts": [],
                "assigned_entities": (
                    list(story_bible.canonical_entities[:8])
                    if story_bible is not None
                    else [
                        (blueprint.fact_sheet.canonical_subject if blueprint is not None else None)
                        or current_script.title
                    ]
                ),
            }
            no_hist_anchors = is_historical_anchors_disabled(channel_cfg)
            this_scene_only_expand = f"Primary focus for Scene {scene.scene_id}: {scene.chapter_title or f'Scene {scene.scene_id}'}"
            if blueprint is not None and pos < len(blueprint.blocks):
                bp_blk = blueprint.blocks[pos]
                blk_years = (
                    []
                    if no_hist_anchors
                    else [
                        _format_signed_year(y)
                        for y in extract_signed_years(" ".join([bp_blk.title, *bp_blk.beats, *bp_blk.exclusive_facts]))
                    ]
                )
                plan_entry_expand["assigned_years"] = list(dict.fromkeys(blk_years))[:4]
                plan_entry_expand["assigned_facts"] = list(bp_blk.exclusive_facts) or list(bp_blk.beats)
                this_scene_only_expand = _compact_multiline_text(
                    build_this_scene_only_block(
                        scene_index=scene.scene_id,
                        assigned_years=plan_entry_expand["assigned_years"],
                        assigned_facts=bp_blk.exclusive_facts,
                        fallback_beats=bp_blk.beats,
                    ),
                    max_lines=5,
                    max_chars=450,
                )
            scene_scoped_sb_json = _build_compact_story_bible_for_scene_regen(
                None if no_hist_anchors else story_bible,
                scene_index=scene.scene_id,
                scene_plan_entry=plan_entry_expand,
                max_chars=1400,
            )
            scene_scoped_fs_json = (
                _build_compact_fact_sheet_for_block(
                    blueprint.fact_sheet,
                    plan_entry_expand,
                    blueprint.fact_sheet.canonical_subject or current_script.title,
                )
                if blueprint is not None
                else "(no explicit fact_sheet)"
            )

            expand_prompt_file = _resolve_mode_prompt(
                prompts_root,
                PROMPT_EXPAND_SHORT_SCENE,
                channel_cfg.channel_mode,
                language=channel_cfg.language,
            )
            cast_bible_block_expand = format_cast_bible_prompt_block(cast_bible)
            expand_prompt = _render_prompt(
                prompts_root,
                expand_prompt_file,
                scene_id=scene.scene_id,
                total_scenes=total_scenes,
                chapter_title=scene.chapter_title or f"Chapter {scene.scene_id}",
                channel_name=channel_cfg.name,
                channel_mode=channel_cfg.channel_mode,
                language=channel_cfg.language,
                topic=current_script.title,
                current_words=current_words,
                target_scene_words=scene_target_words,
                min_scene_words=scene_min_words,
                cast_bible_block=cast_bible_block_expand,
                story_bible_json=scene_scoped_sb_json,
                fact_sheet_json=scene_scoped_fs_json,
                historical_card_json=compact_historical_card_json,
                this_scene_only_block=this_scene_only_expand,
                already_covered_summary=other_scenes_summary,
                prev_scene_tail=prev_tail,
                next_scene_opening=next_opening,
                current_scene_text=(
                    scene.narration_text if is_confesiones else _compact_prompt_text(scene.narration_text, 2200)
                ),
                act4_scene_id=_confession_act4_scene_id(scenes),
                forbidden_reveals=(
                    build_confession_forbidden_reveals(blueprint.blocks, pos)
                    if scene_role is not None and blueprint is not None
                    else "(nada pendiente)"
                ),
                **(
                    _confession_dialogue_prompt_variables(
                        scene_role, target_words=scene_target_words, min_dialogue_ratio=min_dialogue_ratio
                    )
                    if scene_role is not None
                    else {}
                ),
            )
            if scene_role is not None:
                expand_prompt = _select_confession_prompt_sections(
                    expand_prompt,
                    role=scene_role,
                    total_scenes=total_scenes,
                )
            if no_hist_anchors:
                expand_user_prompt = (
                    f"Expand ONLY scene {scene.scene_id} to at least {scene_min_words} words "
                    f"(target ~{scene_target_words} words) with concrete everyday interpersonal detail "
                    "(dialogue, WhatsApp messages, receipts, bank transfers, screenshots, reactions; "
                    "NO historical dates or eras). Return ONLY valid JSON."
                )
            elif is_archive:
                expand_user_prompt = (
                    f"Expand ONLY scene {scene.scene_id} to at least {scene_min_words} words "
                    f"(target ~{scene_target_words} words) with concrete historical detail. "
                    "Return ONLY valid JSON."
                )
            else:
                expand_user_prompt = (
                    f"Expand ONLY scene {scene.scene_id} to at least {scene_min_words} words "
                    f"(target ~{scene_target_words} words) with concrete sensory and narrative detail. "
                    "Return ONLY valid JSON."
                )
            expand_prompt, expand_user_prompt = _compact_scene_regen_prompt_pair(
                expand_prompt,
                expand_user_prompt,
                max_total_chars=(
                    CONFESIONES_SCENE_REGEN_MAX_PROMPT_CHARS if is_confesiones else SCENE_REGEN_MAX_PROMPT_CHARS
                ),
            )

            expand_schema = (
                ContemporarySceneRegenerationOutput if no_hist_anchors else SceneRegenerationOutput
            )
            try:
                resp = track(
                    provider.generate(
                        system=expand_prompt,
                        prompt=expand_user_prompt,
                        json_schema=expand_schema,
                        temperature=min(temperature, 0.5),
                        max_tokens=_scene_regen_max_tokens(scene_target_words + 150),
                        **_with_task_type(provider, "prose", f"expand_scene_{scene.scene_id}"),
                    )
                )
                output = resp.content
                assert isinstance(output, (SceneRegenerationOutput, ContemporarySceneRegenerationOutput))
                cleaned_text = _clean_llm_narration(output.narration_text, language=channel_cfg.language)
                if scene_role == "acto_4":
                    cleaned_text = normalize_confession_update_headers(cleaned_text)
                expanded_words = _word_count(cleaned_text)
                if expanded_words <= current_words:
                    logger.warning(
                        "Job %s: expansión de escena %d/%d no aumentó palabras (%d -> %d); se mantiene original.",
                        resolved_job_id,
                        scene.scene_id,
                        total_scenes,
                        current_words,
                        expanded_words,
                    )
                    continue

                if is_confesiones:
                    regressions = detect_confession_rewrite_regressions(
                        scenes,
                        pos,
                        cleaned_text,
                        min_dialogue_ratio=min_dialogue_ratio,
                        cast_bible=cast_bible,
                    )
                    if regressions:
                        logger.warning(
                            "Job %s: expansión de escena %d/%d introdujo %s; se descarta expansión.",
                            resolved_job_id,
                            scene.scene_id,
                            total_scenes,
                            ", ".join(regressions),
                        )
                        continue

                if is_archive and story_bible is not None:
                    sb_issues = validate_scene_against_story_bible(
                        cleaned_text,
                        story_bible,
                        scene_id=scene.scene_id,
                    )
                    if sb_issues:
                        logger.warning(
                            "Job %s: expansión de escena %d/%d violó Story Bible (%s); se descarta expansión.",
                            resolved_job_id,
                            scene.scene_id,
                            total_scenes,
                            ", ".join(iss.kind for iss in sb_issues),
                        )
                        continue
                    exp_era = infer_default_era(story_bible.canonical_timeframe)
                    sim_hits = detect_simultaneity_across_different_years(
                        cleaned_text, default_era=exp_era
                    )
                    chaos_hits = detect_intra_scene_chronological_chaos(
                        cleaned_text,
                        is_first_scene=(pos == 0),
                        is_final_scene=(pos == total_scenes - 1),
                        scene_index=scene.scene_id,
                        default_era=exp_era,
                    )
                    if sim_hits or chaos_hits:
                        logger.warning(
                            "Job %s: expansión de escena %d/%d rompió disciplina cronológica (%s); se descarta expansión.",
                            resolved_job_id,
                            scene.scene_id,
                            total_scenes,
                            "; ".join((sim_hits + chaos_hits)[:2]),
                        )
                        continue
                    candidate_seq = [
                        *(s.narration_text for s in scenes[:pos]),
                        cleaned_text,
                        *(s.narration_text for s in scenes[pos + 1 :]),
                    ]
                    cont_hits = [
                        ci
                        for ci in detect_scene_continuity_or_restart(
                            candidate_seq,
                            threshold=0.25,
                            excluded_entities=collect_overlap_excluded_entities(
                                story_bible=story_bible,
                                fact_sheet=blueprint.fact_sheet if blueprint is not None else None,
                                topic=current_script.title,
                            ),
                        )
                        if ci.scene_index == (pos + 1)
                    ]
                    if cont_hits:
                        logger.warning(
                            "Job %s: expansión de escena %d/%d introdujo SCENE_CONTINUITY_OR_RESTART_ERROR (%s); se descarta expansión.",
                            resolved_job_id,
                            scene.scene_id,
                            total_scenes,
                            cont_hits[0].reason,
                        )
                        continue

                # Bloquear aperturas duplicadas introducidas por la expansión de escenas cortas
                if is_archive and story_bible is not None:
                    other_scenes_pairs = [
                        (other.scene_id, other.narration_text)
                        for other_pos, other in enumerate(scenes)
                        if other_pos != pos
                    ]
                    has_opening_collision = any(
                        detect_repeated_scene_opening(
                            other_txt,
                            cleaned_text,
                            prev_scene_index=other_sid,
                            scene_index=scene.scene_id,
                            threshold=0.70,
                        )
                        is not None
                        for other_sid, other_txt in other_scenes_pairs
                    )
                    if has_opening_collision:
                        logger.warning(
                            "Job %s: expansión de escena %d/%d introdujo apertura duplicada; "
                            "ejecutando reescritura dedicada de apertura.",
                            resolved_job_id,
                            scene.scene_id,
                            total_scenes,
                        )
                        cleaned_text = _rewrite_scene_opening_only(
                            scene_id=scene.scene_id,
                            total_scenes=total_scenes,
                            scene_text=cleaned_text,
                            prior_scenes=other_scenes_pairs,
                            prev_scene_text=scenes[pos - 1].narration_text if pos > 0 else None,
                            channel_cfg=channel_cfg,
                            prompts_root=prompts_root,
                            provider=provider,
                            track=track,
                            temperature=temperature,
                            configured_max_tokens=configured_max_tokens,
                        )
                        still_colliding = any(
                            detect_repeated_scene_opening(
                                other_txt,
                                cleaned_text,
                                prev_scene_index=other_sid,
                                scene_index=scene.scene_id,
                                threshold=0.70,
                            )
                            is not None
                            for other_sid, other_txt in other_scenes_pairs
                        )
                        if still_colliding:
                            logger.warning(
                                "Job %s: expansión de escena %d/%d mantiene apertura duplicada; se descarta expansión.",
                                resolved_job_id,
                                scene.scene_id,
                                total_scenes,
                            )
                            continue

                scenes[pos] = scene.model_copy(update={"narration_text": cleaned_text})
                round_improved = True
                any_expanded = True
                logger.info(
                    "Job %s: escena %d/%d expandida (%d -> %d palabras).",
                    resolved_job_id,
                    scene.scene_id,
                    total_scenes,
                    current_words,
                    expanded_words,
                )
            except Exception as exc:
                logger.warning(
                    "Job %s: falló la expansión dirigida de escena %d/%d (%s); se conserva texto actual.",
                    resolved_job_id,
                    scene.scene_id,
                    total_scenes,
                    exc,
                )

        if round_improved:
            current_script = sanitize_script_document(current_script.model_copy(update={"scenes": scenes}))
            save_json_model(current_script, script_path)
        else:
            break

    if any_expanded:
        if is_archive:
            current_script = sanitize_script_document(align_scene_chapter_titles_to_narration(current_script))
            save_json_model(current_script, script_path)
        final_gate = evaluate_script_word_count_gate(
            current_script, target_words=target_words, scene_word_budgets=scene_word_budgets
        )
        logger.info(
            "Job %s: tras expansión dirigida — total=%d/%d palabras (piso=%d, escenas=%d, duracion_est=%.2f min, pass=%s).",
            resolved_job_id,
            final_gate.total_words,
            final_gate.target_words,
            final_gate.min_total_words,
            len(current_script.scenes),
            final_gate.estimated_duration_min,
            final_gate.passed,
        )

    return current_script


def _commit_completed_script_stage(
    *,
    run_dir: Path,
    script: ScriptDocument,
    script_path: Path,
    draft_script_path: Path,
    job_id: str,
    channel_id: str,
    input_hash: str,
    input_components: dict[str, str] | None = None,
) -> None:
    """Guarda `02_script.json` y marca `script.status='completed'` (`error=None`) en `stage_status.json` de forma sincronizada y atómica."""
    save_json_model(script, script_path)
    try:
        record_stage_status(
            run_dir,
            job_id=job_id,
            channel_id=channel_id,
            stage="script",
            status="completed",
            input_hash=input_hash,
            input_components=input_components,
            output_files=[SCRIPT_FILENAME],
            error=None,
        )
    except Exception:
        script_path.unlink(missing_ok=True)
        raise
    draft_script_path.unlink(missing_ok=True)


def run_script_stage(
    channel_cfg: ChannelConfig,
    *,
    job_id: str | None = None,
    test_mode: bool = False,
    smoke: bool = False,
    force: bool = False,
    runs_dir: str | Path = "runs",
    prompts_dir: str | Path = "prompts",
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    reddit_fetcher: Callable[..., SourceDocument] | None = None,
    fact_pack_fetcher: Callable[[str], FactPack | None] | None = None,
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
    draft_script_path = run_dir / FAILED_SCRIPT_DRAFT_RELPATH
    preflight_qa_report_path = run_dir / SCRIPT_PREFLIGHT_QA_REPORT_FILENAME
    prompts_root = Path(prompts_dir)

    effective_channel, job_run_cfg = load_effective_channel_config(run_dir, channel_cfg)
    channel_cfg = effective_channel
    effective_test_mode = bool(smoke or test_mode or (job_run_cfg.test_mode if job_run_cfg is not None else False))
    test_mode = effective_test_mode
    script_input_components = compute_stage_input_components(
        "script",
        run_dir,
        channel_cfg,
        test_mode=test_mode,
        smoke=smoke,
        prompts_dir=prompts_root,
    )
    script_input_hash = hash_input_components(script_input_components)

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

    prior_stage_status = load_stage_status(run_dir)
    prior_script_entry = (
        prior_stage_status.stages.get("script") if prior_stage_status is not None else None
    )
    script_was_failed = prior_script_entry is not None and prior_script_entry.status == "failed"
    script_checkpoint_ok = is_stage_checkpoint_valid(run_dir, "script", script_input_hash)

    # Si se relanza por `--force` o tras estado `failed`, limpiar artefactos previos (incluyendo
    # posibles `01_outline.json` / `01_story_bible.json` legados) para no arrastrar datos viejos.
    if force or script_was_failed:
        for stale_name in (
            *LEGACY_STALE_SCRIPT_ARTIFACTS,
            FACT_PACK_FILENAME,
            HISTORICAL_CARD_FILENAME,
            FACT_SHEET_FILENAME,
            SLEEP_SCENE_BIBLE_FILENAME,
            STORY_BIBLE_FILENAME,
            CAST_BIBLE_FILENAME,
            BLUEPRINT_FILENAME,
            BLOCKS_PROGRESS_FILENAME,
            SCRIPT_QA_FILENAME,
            SCRIPT_FILENAME,
            SCRIPT_PREFLIGHT_QA_REPORT_FILENAME,
        ):
            (run_dir / stale_name).unlink(missing_ok=True)
        draft_script_path.unlink(missing_ok=True)
        # Invalidar también cualquier estado previo de `script` en `stage_status.json`
        record_stage_status(
            run_dir,
            job_id=resolved_job_id,
            channel_id=channel_cfg.channel_id,
            stage="script",
            status="running",
            input_hash=script_input_hash,
            input_components=script_input_components,
            output_files=[],
            error=None,
        )
    elif is_historical_anchors_disabled(channel_cfg):
        # En canales contemporáneos (ej. `confesiones_venganza`), eliminar siempre cualquier
        # artefacto histórico previo para impedir fugas desde el origen.
        for hist_name in (
            *LEGACY_STALE_SCRIPT_ARTIFACTS,
            FACT_PACK_FILENAME,
            HISTORICAL_CARD_FILENAME,
            FACT_SHEET_FILENAME,
            STORY_BIBLE_FILENAME,
        ):
            (run_dir / hist_name).unlink(missing_ok=True)

    if not force and not script_was_failed and script_checkpoint_ok and script_path.is_file():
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
                        *LEGACY_STALE_SCRIPT_ARTIFACTS,
                        FACT_PACK_FILENAME,
                        HISTORICAL_CARD_FILENAME,
                        FACT_SHEET_FILENAME,
                        SLEEP_SCENE_BIBLE_FILENAME,
                        STORY_BIBLE_FILENAME,
                        CAST_BIBLE_FILENAME,
                        BLUEPRINT_FILENAME,
                        BLOCKS_PROGRESS_FILENAME,
                        SCRIPT_QA_FILENAME,
                        SOURCE_FILENAME,
                        SCRIPT_FILENAME,
                        SCRIPT_PREFLIGHT_QA_REPORT_FILENAME,
                    ):
                        (run_dir / name).unlink(missing_ok=True)
            if not stale_script_topic:
                logger.info(
                    "Etapa 01 omitida (idempotencia verificada vía stage_status.json): %s ya existe y es válido.",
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
                    preflight_qa_report_path=(
                        preflight_qa_report_path if preflight_qa_report_path.is_file() else None
                    ),
                )
        except ValidationError as exc:
            logger.warning("`%s` existente es inválido; se regenerará: %s", script_path, exc)
    elif not force and script_path.is_file() and not script_checkpoint_ok:
        logger.warning(
            "Job %s: `%s` existe en disco pero `stage_status.json` no confirma `script=completed` "
            "con hash vigente (prior_status=%s); se re-ejecutará la etapa 01.",
            resolved_job_id,
            script_path,
            prior_script_entry.status if prior_script_entry is not None else "missing",
        )
        script_path.unlink(missing_ok=True)

    effective_force_inner = bool(force or script_was_failed)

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
        structured_model=channel_cfg.llm.structured_model,
        prose_model=channel_cfg.llm.prose_model,
        max_tokens=configured_max_tokens,
        num_ctx=resolved_num_ctx,
        debug_dir=run_dir / "debug",
        debug_stage="script",
    )
    if isinstance(provider, OpenAICompatibleLLM) and provider.debug_dir is None:
        provider.set_debug_context(debug_dir=run_dir / "debug", stage="script")
    if isinstance(provider, OpenAICompatibleLLM):
        log_effective_models(
            provider,
            job_id=resolved_job_id,
            steps=SCRIPT_MODEL_STEPS,
            config_label="la config del job" if job_run_cfg is not None else "la config del canal",
            declared_provider=channel_cfg.llm.provider,
        )

    def _track(response: LLMResponse) -> LLMResponse:
        nonlocal total_input_tokens, total_output_tokens, total_cost_usd
        total_input_tokens += response.input_tokens
        total_output_tokens += response.output_tokens
        total_cost_usd += response.estimated_cost_usd
        return response

    latest_script_draft: ScriptDocument | None = None
    try:
        if effective_source_type == "reddit":
            script, source = _run_reddit_pipeline(
                resolved_job_id=resolved_job_id,
                channel_cfg=channel_cfg,
                job_run_cfg=job_run_cfg,
                test_mode=test_mode,
                force=effective_force_inner,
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
                smoke=smoke,
                force=effective_force_inner,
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
                fact_pack_fetcher=fact_pack_fetcher,
            )
            final_blueprint_path = blueprint_path
            final_qa_path = qa_report_path
            final_historical_card_path = historical_card_path if historical_card_path.is_file() else None

        latest_script_draft = script
        no_hist_anchors_stage = is_historical_anchors_disabled(channel_cfg)
        loaded_bp = _try_load_valid_blueprint(blueprint_path) if effective_source_type != "reddit" else None
        loaded_card = (
            None
            if no_hist_anchors_stage
            else (_try_load_valid_historical_card(historical_card_path) if effective_source_type != "reddit" else None)
        )
        loaded_fact_pack = (
            None
            if no_hist_anchors_stage
            else (_try_load_valid_fact_pack(run_dir / FACT_PACK_FILENAME) if effective_source_type != "reddit" else None)
        )
        loaded_story_bible = (
            None
            if no_hist_anchors_stage
            else (
                (
                    _try_load_valid_story_bible(run_dir / STORY_BIBLE_FILENAME)
                    or (loaded_bp.story_bible if loaded_bp is not None else None)
                )
                if effective_source_type != "reddit"
                else None
            )
        )

        script = sanitize_script_document(script)
        latest_script_draft = script
        script = enforce_script_perspective_gate(
            resolved_job_id=resolved_job_id,
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=provider,
            track=_track,
            temperature=temperature,
            configured_max_tokens=configured_max_tokens,
        )
        script = sanitize_script_document(script)
        latest_script_draft = script
        stage_requested_topic = job_run_cfg.custom_topic if job_run_cfg is not None else None
        script = enforce_script_deterministic_qa_gate(
            resolved_job_id=resolved_job_id,
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=provider,
            track=_track,
            temperature=temperature,
            configured_max_tokens=configured_max_tokens,
            blueprint=loaded_bp,
            historical_card=loaded_card,
            requested_topic=stage_requested_topic,
            test_mode=test_mode,
        )
        script = enforce_script_visual_payload_gate(
            resolved_job_id=resolved_job_id,
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=provider,
            track=_track,
            temperature=temperature,
            configured_max_tokens=configured_max_tokens,
            blueprint=loaded_bp,
            historical_card=loaded_card,
            fact_pack=loaded_fact_pack,
            story_bible=loaded_story_bible,
            requested_topic=job_run_cfg.custom_topic if job_run_cfg is not None else None,
        )
        script = sanitize_script_document(script)
        latest_script_draft = script
        # Guardar el borrador únicamente en `debug/02_script_failed.json` durante los gates;
        # `02_script.json` solo se escribe atómicamente al aprobar todos los QA gates sin errores.
        save_json_model(script, draft_script_path)

        preflight_topic_validator: Callable[[ScriptDocument], TopicValidationResult] | None = None
        if effective_source_type != "reddit":
            preflight_verified_quotes: list[str] = []
            if loaded_bp is not None:
                preflight_verified_quotes.extend(loaded_bp.fact_sheet.verified_quotes)
            if loaded_fact_pack is not None:
                preflight_verified_quotes.extend(loaded_fact_pack.verified_quotes)
            preflight_entities = (
                [e.name for e in loaded_bp.fact_sheet.entities]
                if loaded_bp is not None
                else []
            )
            preflight_req_topic = (
                job_run_cfg.custom_topic
                if job_run_cfg is not None and job_run_cfg.custom_topic
                else None
            )
            preflight_check_zocalos = (
                channel_cfg.channel_mode == "archive_documentary"
                and channel_cfg.visual.enable_doc_overlays
            )

            def _validate_preflight_topic(candidate: ScriptDocument) -> TopicValidationResult:
                narrs = [sc.narration_text for sc in candidate.scenes]
                zocs = (
                    collect_zocalo_texts(
                        narrs,
                        historical_card=loaded_card,
                        blueprint=loaded_bp,
                        language=channel_cfg.language,
                    )
                    if preflight_check_zocalos
                    else None
                )
                res = validate_topic_alignment(
                    topic=preflight_req_topic,
                    title=candidate.title,
                    narrations=narrs,
                    entities=preflight_entities,
                    zocalo_texts=zocs,
                )
                if (
                    normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary"
                    and loaded_story_bible is not None
                ):
                    scene_failures = validate_script_scenes_against_story_bible(
                        candidate,
                        loaded_story_bible,
                        fact_pack=loaded_fact_pack,
                    )
                    for sid, s_issues in sorted(scene_failures.items()):
                        for s_issue in s_issues:
                            res.problems.append(f"Scene {sid} [{s_issue.kind}]: {s_issue.reason}")
                for sc in candidate.scenes:
                    meta_hits = detect_meta_leaks(sc.narration_text)
                    if meta_hits:
                        res.problems.append(
                            f"Scene {sc.scene_id} [meta_commentary]: {', '.join(meta_hits[:4])}"
                        )
                    b_names = detect_configurable_banned_names(
                        sc.narration_text,
                        extra_names=channel_cfg.script.banned_names,
                    )
                    if b_names:
                        res.problems.append(
                            f"Scene {sc.scene_id} [banned_llm_name]: {', '.join(b_names[:4])}"
                        )
                    b_cliches = detect_configurable_banned_cliches(
                        sc.narration_text,
                        extra_cliches=channel_cfg.script.banned_cliches,
                        language=channel_cfg.language,
                    )
                    if b_cliches:
                        res.problems.append(
                            f"Scene {sc.scene_id} [banned_cliche]: {', '.join(b_cliches[:4])}"
                        )
                    _, pf_err_starter_ratio, pf_min_starter_count = resolve_starter_monotony_thresholds(
                        channel_cfg.channel_mode
                    )
                    s_mono = detect_same_starter_monotony(
                        sc.narration_text,
                        max_ratio=pf_err_starter_ratio,
                        min_count=pf_min_starter_count,
                        language=channel_cfg.language,
                    )
                    if s_mono:
                        res.problems.append(
                            f"Scene {sc.scene_id} [starter_monotony]: {s_mono[0]}"
                        )
                preflight_excluded_entities = collect_overlap_excluded_entities(
                    story_bible=loaded_story_bible,
                    fact_pack=loaded_fact_pack,
                    topic=candidate.title,
                )
                for ci in detect_scene_continuity_or_restart(
                    narrs,
                    threshold=0.25,
                    excluded_entities=preflight_excluded_entities,
                    channel_mode=channel_cfg.channel_mode,
                ):
                    res.problems.append(
                        f"Scene {ci.scene_index} [SCENE_CONTINUITY_OR_RESTART_ERROR]: {ci.reason}"
                    )
                for ov in detect_consecutive_scenes_overlaps(
                    narrs,
                    excluded_entities=preflight_excluded_entities,
                ):
                    if ov.severity == "blocker":
                        res.problems.append(
                            f"Scene {ov.scene_index} [consecutive_scene_overlap]: overlaps with Scene "
                            f"{ov.prev_scene_index} ({ov.overlap_ratio:.2f})"
                        )
                for rep_open in detect_repeated_scene_openings(narrs, threshold=0.70):
                    res.problems.append(
                        f"Scene {rep_open.scene_index} [repeated_scene_opening]: opens with "
                        f"{int(round(rep_open.similarity_ratio * 100))}% similarity to Scene {rep_open.prev_scene_index}"
                    )
                if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
                    for sc in candidate.scenes:
                        sp_hits = detect_second_person_perspective(
                            sc.narration_text,
                            verified_quotes=preflight_verified_quotes,
                        )
                        if sp_hits:
                            res.problems.append(
                                f"Scene {sc.scene_id} [PERSPECTIVE_VIOLATION]: {', '.join(sp_hits[:4])}"
                            )
                        pulp_hits = detect_pulp_fictionalization(sc.narration_text)
                        if pulp_hits:
                            res.problems.append(
                                f"Scene {sc.scene_id} [pulp_fictionalization]: {', '.join(pulp_hits[:4])}"
                            )
                        if loaded_fact_pack is not None:
                            for unv in detect_unverified_person_entities(
                                sc.narration_text,
                                loaded_fact_pack.verified_entities,
                                chapter_title=sc.chapter_title,
                                extra_allowed=[
                                    loaded_fact_pack.topic,
                                    loaded_fact_pack.source_title or "",
                                ],
                                fact_pack=loaded_fact_pack,
                            ):
                                res.problems.append(
                                    f"Scene {sc.scene_id} [unverified_person_entity]: {unv.entity}"
                                )
                for persp_err in validate_script_for_audio(narrs, channel_mode=channel_cfg.channel_mode):
                    res.problems.append(f"[PERSPECTIVE_VIOLATION]: {persp_err}")
                res.ok = not res.problems
                return res

            preflight_topic_validator = _validate_preflight_topic

        script_before_preflight = script
        script = _run_preflight_script_qa(
            resolved_job_id=resolved_job_id,
            script=script,
            script_path=draft_script_path,
            report_path=preflight_qa_report_path,
            prompts_root=prompts_root,
            provider=provider,
            track=_track,
            temperature=temperature,
            configured_max_tokens=configured_max_tokens,
            topic_validator=preflight_topic_validator,
            channel_mode=channel_cfg.channel_mode,
            channel_name=channel_cfg.name,
            cast_bible=loaded_bp.cast_bible if loaded_bp is not None else None,
        )
        latest_script_draft = script
        if script != script_before_preflight:
            repaired_after_preflight = enforce_script_deterministic_qa_gate(
                resolved_job_id=resolved_job_id,
                script=script,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
                blueprint=loaded_bp,
                historical_card=loaded_card,
                test_mode=test_mode,
            )
            repaired_after_preflight = enforce_script_visual_payload_gate(
                resolved_job_id=resolved_job_id,
                script=repaired_after_preflight,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
                blueprint=loaded_bp,
                historical_card=loaded_card,
                fact_pack=loaded_fact_pack,
                story_bible=loaded_story_bible,
                requested_topic=job_run_cfg.custom_topic if job_run_cfg is not None else None,
            )
            if repaired_after_preflight != script:
                script = sanitize_script_document(repaired_after_preflight)
                latest_script_draft = script
                save_json_model(script, draft_script_path)

        has_explicit_word_target = (
            channel_cfg.script.min_words is not None
            or channel_cfg.script.max_words is not None
            or channel_cfg.script.target_duration_sec is not None
            or (
                job_run_cfg is not None
                and (job_run_cfg.target_words is not None or job_run_cfg.target_duration_minutes is not None)
            )
        )
        if effective_source_type != "reddit" and not test_mode and has_explicit_word_target:
            gate_target_words, _, _ = _compute_original_targets(
                channel_cfg,
                test_mode=False,
                job_run_cfg=job_run_cfg,
            )
            script = _enforce_script_word_count_gate(
                resolved_job_id=resolved_job_id,
                script=script,
                script_path=draft_script_path,
                channel_cfg=channel_cfg,
                target_words=gate_target_words,
                blueprint=loaded_bp,
                historical_card=loaded_card,
                story_bible=loaded_story_bible,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
            )
            latest_script_draft = script
            repaired_after_expand = enforce_script_perspective_gate(
                resolved_job_id=resolved_job_id,
                script=script,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
            )
            repaired_after_expand = enforce_script_deterministic_qa_gate(
                resolved_job_id=resolved_job_id,
                script=repaired_after_expand,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
                blueprint=loaded_bp,
                historical_card=loaded_card,
                test_mode=test_mode,
            )
            repaired_after_expand = enforce_script_visual_payload_gate(
                resolved_job_id=resolved_job_id,
                script=repaired_after_expand,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
                blueprint=loaded_bp,
                historical_card=loaded_card,
                fact_pack=loaded_fact_pack,
                story_bible=loaded_story_bible,
                requested_topic=job_run_cfg.custom_topic if job_run_cfg is not None else None,
            )
            if repaired_after_expand != script:
                script = sanitize_script_document(repaired_after_expand)
                latest_script_draft = script
                save_json_model(script, draft_script_path)

        if test_mode or smoke:
            wps = _resolve_channel_words_per_second(channel_cfg)
            if smoke:
                budget_words = max(50, round(SMOKE_MODE_TARGET_DURATION_SEC * wps * 1.2))
                trimmed_script = trim_script_to_sentence_boundary(
                    script,
                    max_total_words=budget_words,
                    max_scenes=SMOKE_MODE_SCENES,
                )
            else:
                budget_words = max(90, round(TEST_MODE_TARGET_DURATION_SEC * wps * 1.25))
                trimmed_script = trim_script_to_sentence_boundary(
                    script,
                    max_total_words=budget_words,
                )
            if trimmed_script != script:
                script = sanitize_script_document(trimmed_script)
                latest_script_draft = script
                save_json_model(script, draft_script_path)

        if effective_source_type != "reddit":
            write_topic_lock(run_dir / TOPIC_LOCK_FILENAME, topic=lock_topic, fingerprint=lock_fingerprint)

        mark_source_processed(
            source.source_type,
            source.source_id,
            channel_cfg.channel_id,
            db_path=db_path,
        )

        post_assembly_report = run_post_assembly_coherence_check(
            script,
            channel_cfg=channel_cfg,
            blueprint=loaded_bp,
            historical_card=loaded_card,
            fact_pack=loaded_fact_pack,
            requested_topic=job_run_cfg.custom_topic if job_run_cfg is not None else None,
            test_mode=test_mode,
        )
        log_script_console_qa_report(
            resolved_job_id,
            post_assembly_report,
            stage_label="POST-ASSEMBLY",
            logger=logger,
        )
        if post_assembly_report.errors:
            repaired_post_assembly = enforce_script_deterministic_qa_gate(
                resolved_job_id=resolved_job_id,
                script=script,
                channel_cfg=channel_cfg,
                prompts_root=prompts_root,
                provider=provider,
                track=_track,
                temperature=temperature,
                configured_max_tokens=configured_max_tokens,
                blueprint=loaded_bp,
                historical_card=loaded_card,
                test_mode=test_mode,
            )
            if repaired_post_assembly != script:
                script = sanitize_script_document(repaired_post_assembly)
                latest_script_draft = script

        # Las reparaciones y expansiones posteriores al primer gate pueden haber reintroducido la pregunta.
        script = fix_confession_script(
            script, channel_cfg.channel_mode, loaded_bp.cast_bible if loaded_bp is not None else None
        )
        if not channel_cfg.audio.dialogue_voice_shift:
            script = strip_script_dialogue_voice_tags(script)

        # Todos los QA gates aprobaron sin errores: escribir/renombrar atómicamente `02_script.json`
        # y actualizar `stage_status.json` (`status="completed"`, `error=None`) en el mismo paso atómico.
        _commit_completed_script_stage(
            run_dir=run_dir,
            script=script,
            script_path=script_path,
            draft_script_path=draft_script_path,
            job_id=resolved_job_id,
            channel_id=channel_cfg.channel_id,
            input_hash=script_input_hash,
            input_components=script_input_components,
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
            preflight_qa_report_path=(
                preflight_qa_report_path if preflight_qa_report_path.is_file() else None
            ),
        )
    except Exception as exc:
        # Nunca dejar un `02_script.json` envenenado en disco si la etapa falla:
        # persistir el borrador fallido solo en `debug/02_script_failed.json` y borrar `02_script.json`.
        err_summary = f"{type(exc).__name__}: {exc}"[:1000]
        record_stage_status(
            run_dir,
            job_id=resolved_job_id,
            channel_id=channel_cfg.channel_id,
            stage="script",
            status="failed",
            input_hash=script_input_hash,
            input_components=script_input_components,
            output_files=[],
            error=err_summary,
        )
        if latest_script_draft is not None:
            try:
                save_json_model(latest_script_draft, draft_script_path)
            except Exception:
                pass
        script_path.unlink(missing_ok=True)
        update_job_stage(
            resolved_job_id,
            status="failed",
            current_stage="01_script",
            estimated_cost_usd=round(previous_cost + total_cost_usd, 8),
            error_message=err_summary,
            db_path=db_path,
        )
        raise
    finally:
        if isinstance(provider, OpenAICompatibleLLM):
            provider.unload_active_models(verify_release=True)


def _run_original_three_step_pipeline(
    *,
    resolved_job_id: str,
    channel_cfg: ChannelConfig,
    job_run_cfg: JobRunConfig | None,
    test_mode: bool,
    smoke: bool = False,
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
    fact_pack_fetcher: Callable[[str], FactPack | None] | None = None,
) -> tuple[ScriptDocument, SourceDocument]:
    """Ejecuta el pipeline original: Ficha histórica -> Blueprint -> Bloques con memoria -> QA + dedup."""
    logger = get_logger(__name__)
    target_words, num_blocks, target_duration_sec = _compute_original_targets(
        channel_cfg,
        test_mode,
        smoke=smoke,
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
    names = BannedNameReplacer(
        channel_cfg.script.banned_names, seed=resolved_job_id, protected_text=requested_topic or ""
    )
    if names.protected and normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza":
        logger.warning(
            "Job %s: el tema pedido usa nombres prohibidos por el canal (%s); no se reemplazan y el QA gate los va a "
            "rechazar. Cambiá el nombre en el tema.",
            resolved_job_id,
            ", ".join(names.protected),
        )

    fact_pack_path = blueprint_path.parent / FACT_PACK_FILENAME
    fact_sheet_path = blueprint_path.parent / FACT_SHEET_FILENAME
    sleep_bible_path = blueprint_path.parent / SLEEP_SCENE_BIBLE_FILENAME
    story_bible_path = blueprint_path.parent / STORY_BIBLE_FILENAME

    def _discard_topic_caches() -> None:
        for cache_path in (
            fact_pack_path,
            historical_card_path,
            fact_sheet_path,
            sleep_bible_path,
            story_bible_path,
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

    # ------------------------------------------------------------------
    # Paso 00: Grounding externo verificado (`02a_fact_pack.json`, solo archive_documentary)
    # ------------------------------------------------------------------
    fact_pack: FactPack | None = None
    if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
        cached_fp = None if (force or cache_reset) else _try_load_valid_fact_pack(fact_pack_path)
        if cached_fp is not None and cached_fp.topic.strip().casefold() == base_topic.strip().casefold():
            fact_pack = cached_fp
            logger.info("Job %s: reutilizando FactPack verificado existente en %s.", resolved_job_id, fact_pack_path)
        else:
            logger.info(
                "Job %s: Paso 00 — obteniendo FactPack externo verificado para '%s' (lang=%s)...",
                resolved_job_id,
                base_topic,
                channel_cfg.language,
            )
            if fact_pack_fetcher is not None:
                fact_pack = fact_pack_fetcher(base_topic)
            else:
                fact_pack = fetch_wikipedia_fact_pack(base_topic, language=channel_cfg.language)
            if fact_pack is not None:
                save_json_model(fact_pack, fact_pack_path)

    def _discard_unrelated_fact_pack(candidate: ScriptBlueprint) -> bool:
        """Sin tema pedido, borra del run el artículo que trata de otro caso. Devuelve True si lo descartó."""
        if requested_topic or fact_pack is None or _fact_pack_covers_blueprint(fact_pack, candidate):
            return False
        logger.warning(
            "Job %s: el FactPack de Wikipedia (%r) no corresponde a '%s'; se ignora para esta historia.",
            resolved_job_id,
            fact_pack.source_title,
            candidate.working_topic,
        )
        fact_pack_path.unlink(missing_ok=True)
        return True

    if blueprint is not None and _discard_unrelated_fact_pack(blueprint):
        fact_pack = None

    no_fact_pack_text = (
        "(no external fact_pack available; stay strictly anchored to fact_sheet without inventing names or quotes)"
    )
    fact_pack_json = (
        json.dumps(
            {
                "topic": fact_pack.topic,
                "source_title": fact_pack.source_title,
                "source_url": fact_pack.source_url,
                "verified_summary": fact_pack.verified_summary,
                "verified_timeline": [item.model_dump() for item in fact_pack.verified_timeline],
                "verified_entities": fact_pack.verified_entities,
                "key_facts": fact_pack.key_facts,
                "verified_quotes": fact_pack.verified_quotes,
            },
            ensure_ascii=False,
            indent=2,
        )
        if fact_pack is not None
        else no_fact_pack_text
    )

    def _generate_card(extra_note: str | None) -> HistoricalCard:
        fact_check_file = _resolve_mode_prompt(
            prompts_root,
            PROMPT_FACT_CHECK,
            channel_cfg.channel_mode,
            language=channel_cfg.language,
        )
        fact_check_prompt = _render_prompt(
            prompts_root,
            fact_check_file,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            topic=topic_for_prompt,
            language=channel_cfg.language,
            fact_pack_json=fact_pack_json,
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
                **_with_task_type(provider, "structured", "historical_card"),
            )
        )
        card = card_resp.content
        assert isinstance(card, HistoricalCard)
        return card

    if is_historical_anchors_disabled(channel_cfg):
        historical_card = None
        logger.info(
            "Job %s: Paso 0 omitido (anclas históricas desactivadas para modo=%s).",
            resolved_job_id,
            channel_cfg.channel_mode,
        )
    elif historical_card is not None:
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
                            prompts_root,
                            topic=requested_topic,
                            problems=card_problems,
                            entities=[],
                            generated_preview=f"{historical_card.exact_period} — {historical_card.specific_location}",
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
        "(no aplica — historia personal contemporánea sin anclas históricas)"
        if is_historical_anchors_disabled(channel_cfg)
        else (
            json.dumps(historical_card.model_dump(), ensure_ascii=False, indent=2)
            if historical_card is not None
            else "(sin ficha histórica previa; usar fact_sheet y evitar anacronismos)"
        )
    )

    # ------------------------------------------------------------------
    # Paso 1: Blueprint (`02a_blueprint.json`)
    # ------------------------------------------------------------------
    if (
        blueprint is not None
        and normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary"
        and not test_mode
    ):
        cached_sb_probe = (
            _try_load_valid_story_bible(story_bible_path)
            or blueprint.story_bible
            or build_story_bible_from_blueprint(blueprint, historical_card, fact_pack=fact_pack)
        )
        cached_outline_issues = validate_story_bible_outline(
            cached_sb_probe,
            blueprint=blueprint,
            language=channel_cfg.language,
        )
        if cached_outline_issues:
            logger.warning(
                "Job %s: outline/Story Bible cacheado falló el gate cronológico pre-expansión (%d issue(s): %s); "
                "se invalida caché y se regenera desde cero.",
                resolved_job_id,
                len(cached_outline_issues),
                "; ".join(f"[{iss.kind}] {iss.reason}" for iss in cached_outline_issues[:3]),
            )
            blueprint_path.unlink(missing_ok=True)
            story_bible_path.unlink(missing_ok=True)
            blocks_progress_path.unlink(missing_ok=True)
            blueprint = None
            cache_reset = True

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
        if requested_topic:
            anchored_cached_title, cached_title_fixed = anchor_script_title_to_topic(
                blueprint.working_topic,
                requested_topic,
            )
            if cached_title_fixed:
                logger.warning(
                    "Job %s: el título del blueprint cacheado '%s' no contiene el sujeto principal de '%s'; "
                    "se corrige automáticamente a '%s'.",
                    resolved_job_id,
                    blueprint.working_topic,
                    requested_topic,
                    anchored_cached_title,
                )
                blueprint = blueprint.model_copy(update={"working_topic": anchored_cached_title})
                save_json_model(blueprint, blueprint_path)
        logger.info("Job %s: reutilizando blueprint existente en %s.", resolved_job_id, blueprint_path)
    else:
        # Un blueprint nuevo invalida cualquier progreso parcial previo de bloques.
        blocks_progress_path.unlink(missing_ok=True)
        outline_file = _resolve_mode_prompt(
            prompts_root,
            PROMPT_OUTLINE,
            channel_cfg.channel_mode,
            language=channel_cfg.language,
        )
        effective_wpm = (
            float(channel_cfg.script.wpm)
            if channel_cfg.script.wpm is not None
            else estimate_effective_wpm(
                channel_cfg.language,
                tts_speed=channel_cfg.tts.speed,
                channel_mode=channel_cfg.channel_mode,
                voice=channel_cfg.tts.voice,
            )
        )
        pre_partitioned_blocks = (
            partition_fact_pack_into_chronological_blocks(
                fact_pack,
                None,
                num_blocks,
                historical_card=historical_card,
            )
            if (normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary" and fact_pack is not None)
            else []
        )
        pre_partitioned_blocks_json = (
            json.dumps(pre_partitioned_blocks, ensure_ascii=False, indent=2)
            if pre_partitioned_blocks
            else "(no pre-partitioned blocks)"
        )
        outline_prompt = _render_prompt(
            prompts_root,
            outline_file,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            target_minutes=target_minutes_str,
            target_wpm=round(effective_wpm),
            topic=topic_for_prompt,
            language=channel_cfg.language,
            narrative_tense=channel_cfg.script.narrative_tense or "past",
            pov_mode=channel_cfg.script.pov_mode or "second_person_pure",
            historical_card_json=historical_card_json,
            fact_pack_json=fact_pack_json,
            pre_partitioned_blocks_json=pre_partitioned_blocks_json,
            **names.prompt_variables(),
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
            if is_historical_anchors_disabled(channel_cfg):
                require_six_blocks = (
                    normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza"
                    and not test_mode
                    and not smoke
                    and num_blocks == 6
                )
                cont: ContemporaryConfessionOutline | None = None
                for outline_attempt in range(2):
                    attempt_msg = user_msg
                    if outline_attempt > 0 and cont is not None:
                        outline_errs = validate_confession_outline(
                            cont,
                            banned_names=channel_cfg.script.banned_names,
                            require_six_blocks=require_six_blocks,
                        )
                        attempt_msg = (
                            f"{user_msg}\n\nCORRECCIÓN OBLIGATORIA DE OUTLINE:\n"
                            + "\n".join(f"- {err}" for err in outline_errs)
                        )
                    outline_resp = track(
                        provider.generate(
                            system=outline_prompt,
                            prompt=attempt_msg,
                            json_schema=ContemporaryConfessionOutline,
                            temperature=temperature if outline_attempt == 0 else min(temperature, 0.4),
                            max_tokens=max(
                                SCRIPT_BLUEPRINT_MIN_MAX_TOKENS,
                                _estimate_max_tokens(
                                    max(num_blocks * 300, 700), is_json=True, configured=configured_max_tokens
                                ),
                            ),
                            **_with_task_type(provider, "structured", "outline"),
                        )
                    )
                    cont = outline_resp.content
                    assert isinstance(cont, ContemporaryConfessionOutline)
                    if normalize_channel_mode(channel_cfg.channel_mode) != "confesiones_venganza":
                        break
                    # Antes de validar: un nombre prohibido no gasta el reintento del outline.
                    cont = names.replace_in_model(cont, genders=confession_name_genders(cont))
                    outline_errs = validate_confession_outline(
                        cont,
                        banned_names=channel_cfg.script.banned_names,
                        require_six_blocks=require_six_blocks,
                    )
                    if not outline_errs:
                        break
                    logger.warning(
                        "Job %s: outline de confesiones con errores de QA (intento %d/2): %s",
                        resolved_job_id,
                        outline_attempt + 1,
                        "; ".join(outline_errs[:4]),
                    )
                assert cont is not None
                entities = [
                    FactSheetEntity(
                        name=ch.split("(")[0].strip() or ch,
                        type="person",
                        verified_role_or_detail=ch,
                    )
                    for ch in cont.characters
                ]
                strict_timeline = list(cont.timeline) if cont.timeline else list(cont.relative_timeline)
                confirmed_facts = [
                    *( [f"Arquetipo: {cont.premise_archetype}"] if cont.premise_archetype else [] ),
                    f"Vínculo: {cont.relationship}",
                    f"Conflicto: {cont.conflict}",
                    *(f"Timeline: {step}" for step in strict_timeline),
                    *(f"Prueba cotidiana: {p}" for p in cont.modern_props),
                ]
                return ScriptBlueprint(
                    working_topic=align_narrator_gender(cont.working_topic, cont.protagonist_gender),
                    confession_leads=ConfessionLeads(
                        protagonist_name=cont.protagonist_name,
                        protagonist_gender=cont.protagonist_gender,
                        antagonist_name=cont.antagonist_name,
                        antagonist_gender=cont.antagonist_gender,
                    ),
                    era_and_setting=cont.setting,
                    core_angle=cont.core_angle,
                    tone_profile="investigative_documentary",
                    fact_sheet=FactSheet(
                        entities=entities,
                        key_dates=[],
                        confirmed_facts=confirmed_facts,
                        disputed_or_unknown=[],
                    ),
                    visual_anchors=list(cont.visual_anchors),
                    blocks=[
                        BlueprintBlock(
                            block_index=b.block_index,
                            title=b.title,
                            target_words=b.target_words,
                            purpose=b.purpose,
                            beats=list(b.beats),
                            exclusive_facts=[
                                *([f"Ancla temporal: {b.time_anchor}"] if b.time_anchor else []),
                                *list(b.exclusive_facts),
                                *(f"Pista (foreshadowing): {clue}" for clue in b.foreshadowing_clues),
                            ],
                            do_not_reveal_yet=list(b.do_not_reveal_yet),
                        )
                        for b in cont.blocks
                    ],
                )
            outline_resp = track(
                provider.generate(
                    system=outline_prompt,
                    prompt=user_msg,
                    json_schema=ScriptBlueprint,
                    temperature=temperature,
                    max_tokens=max(
                        SCRIPT_BLUEPRINT_MIN_MAX_TOKENS,
                        _estimate_max_tokens(
                            max(num_blocks * 250, 600), is_json=True, configured=configured_max_tokens
                        ),
                    ),
                    **_with_task_type(provider, "structured", "outline"),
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
                        generated_preview=blueprint.working_topic,
                    )
                )
                bp_problems = _blueprint_topic_problems(requested_topic, blueprint)
                if bp_problems:
                    _fail_topic_mismatch(bp_problems)
            anchored_bp_title, bp_title_fixed = anchor_script_title_to_topic(
                blueprint.working_topic,
                requested_topic,
            )
            if bp_title_fixed:
                logger.warning(
                    "Job %s: el título del blueprint '%s' no contiene el sujeto principal de '%s'; "
                    "se corrige automáticamente a '%s'.",
                    resolved_job_id,
                    blueprint.working_topic,
                    requested_topic,
                    anchored_bp_title,
                )
                blueprint = blueprint.model_copy(update={"working_topic": anchored_bp_title})

        if _discard_unrelated_fact_pack(blueprint):
            fact_pack = None
            fact_pack_json = no_fact_pack_text

        # Guard de entidades inventadas en chapter_title del outline (cuando existe fact_pack)
        if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary" and fact_pack is not None:
            fp_extra = [fact_pack.topic, fact_pack.source_title or ""]
            invented_in_outline: list[str] = []
            for blk in blueprint.blocks:
                for hit in detect_unverified_person_entities(
                    "",
                    fact_pack.verified_entities,
                    chapter_title=blk.title,
                    extra_allowed=fp_extra,
                    fact_pack=fact_pack,
                ):
                    if hit.entity not in invented_in_outline:
                        invented_in_outline.append(hit.entity)
            if blueprint.story_bible is not None:
                for sc_item in blueprint.story_bible.scene_outline:
                    for hit in detect_unverified_person_entities(
                        "",
                        fact_pack.verified_entities,
                        chapter_title=sc_item.scene_title,
                        extra_allowed=fp_extra,
                        fact_pack=fact_pack,
                    ):
                        if hit.entity not in invented_in_outline:
                            invented_in_outline.append(hit.entity)
            if invented_in_outline:
                logger.warning(
                    "Job %s: outline introdujo entidad(es) de persona no verificadas en chapter_title (%s); "
                    "regenerando outline...",
                    resolved_job_id,
                    ", ".join(invented_in_outline),
                )
                outline_entity_fix = (
                    "REJECTED OUTLINE: You invented unverified person name(s) in chapter titles: "
                    f"{', '.join(invented_in_outline)}. "
                    "Remove them completely and use ONLY entities listed in fact_pack.verified_entities: "
                    f"{', '.join(fact_pack.verified_entities[:30])}."
                )
                blueprint = _generate_blueprint(outline_entity_fix)

        # Gate determinista pre-expansión del outline/Story Bible (rompe deadlocks cronológicos ANTES de expandir escenas)
        if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary" and not test_mode:
            max_outline_chrono_retries = 2
            for outline_attempt in range(max_outline_chrono_retries):
                prelim_sb = blueprint.story_bible or build_story_bible_from_blueprint(
                    blueprint,
                    historical_card,
                    fact_pack=fact_pack,
                )
                prelim_sb, epilogue_norm_changed = normalize_story_bible_outline(
                    prelim_sb,
                    blueprint=blueprint,
                    language=channel_cfg.language,
                )
                if epilogue_norm_changed:
                    logger.info(
                        "Job %s: escena final del outline normalizada automáticamente como epílogo abierto (`is_epilogue=True`, `open_end=True`, `time_window=%s`).",
                        resolved_job_id,
                        prelim_sb.scene_outline[-1].time_window,
                    )
                    if blueprint.story_bible is not None:
                        blueprint = blueprint.model_copy(update={"story_bible": prelim_sb})
                outline_issues = validate_story_bible_outline(
                    prelim_sb,
                    blueprint=blueprint,
                    language=channel_cfg.language,
                )
                if not outline_issues:
                    break
                issues_summary = "\n".join(f"- [{iss.kind}] {iss.reason}" for iss in outline_issues[:8])
                logger.warning(
                    "Job %s: outline rechazado por gate cronológico pre-expansión (%d issue(s), intento %d/%d):\n%s",
                    resolved_job_id,
                    len(outline_issues),
                    outline_attempt + 1,
                    max_outline_chrono_retries,
                    issues_summary,
                )
                outline_chrono_fix = (
                    "REJECTED OUTLINE — CHRONOLOGICAL / TIME_WINDOW VALIDATION FAILED BEFORE SCENE EXPANSION:\n"
                    f"{issues_summary}\n\n"
                    "FIX EVERY ISSUE ABOVE IN THE OUTLINE:\n"
                    "1. Order all scene `time_window` values strictly chronologically (for BC/BCE, earlier years are larger numbers: "
                    "e.g. 1250 BC -> 1237 BC–1209 BC -> 1200 BC -> 1180 BC, NEVER 1200 BC -> 1250 BC -> 1200 BC).\n"
                    "2. Never assign duplicate or overlapping `time_window` values to different scenes.\n"
                    "3. Place ALL modern archaeology, excavation, or historiography scenes (e.g. 1817, 19th/20th/21st century) "
                    "STRICTLY AT THE VERY END of the outline (final scene(s)), NEVER before an ancient scene.\n"
                    "4. If Scene 1 is a thematic hook/overview rather than the earliest chronological point, set `allow_overview: true` on Scene 1 "
                    "or start Scene 1 at the earliest chronological point without duplicating any later scene's `time_window`."
                )
                blueprint = _generate_blueprint(outline_chrono_fix)

        if smoke:
            per_smoke_words = max(22, round(target_words / SMOKE_MODE_SCENES))
            smoke_blocks = list(blueprint.blocks[:SMOKE_MODE_SCENES])
            if len(smoke_blocks) == 1:
                base_blk = smoke_blocks[0]
                smoke_blocks.append(
                    base_blk.model_copy(
                        update={
                            "block_index": 2,
                            "title": f"{base_blk.title} (Part 2)",
                            "purpose": "reflection_outro",
                            "target_words": per_smoke_words,
                        }
                    )
                )
            smoke_blocks = [
                blk.model_copy(update={"block_index": i, "target_words": per_smoke_words})
                for i, blk in enumerate(smoke_blocks, start=1)
            ]
            blueprint = blueprint.model_copy(update={"blocks": smoke_blocks})
        elif test_mode and len(blueprint.blocks) > 1:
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
            if normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza":
                blueprint = _move_confession_update_beats_to_act4(blueprint)
            blueprint = _rebalance_blueprint_target_words(
                blueprint,
                target_words=target_words,
                channel_mode=channel_cfg.channel_mode,
            )
        if historical_card is not None:
            merged_fs = _merge_card_into_fact_sheet(blueprint.fact_sheet, historical_card)
            blueprint = blueprint.model_copy(update={"fact_sheet": merged_fs})
        if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
            save_json_model(blueprint.fact_sheet, fact_sheet_path)
        if normalize_channel_mode(channel_cfg.channel_mode) == "sleep_history":
            resolved_bible = blueprint.sleep_scene_bible or build_default_sleep_scene_bible(
                blueprint,
                historical_card,
                channel_cfg.language,
            )
            if resolved_bible.language.lower() != channel_cfg.language.lower():
                resolved_bible = resolved_bible.model_copy(update={"language": channel_cfg.language})
            env_lock_update = (
                blueprint.environment_lock.model_copy(update={"time_of_day": resolved_bible.time_of_day})
                if blueprint.environment_lock is not None
                else None
            )
            blueprint = blueprint.model_copy(
                update={"sleep_scene_bible": resolved_bible, "environment_lock": env_lock_update}
            )
            save_json_model(resolved_bible, sleep_bible_path)
        save_json_model(blueprint, blueprint_path)

    if normalize_channel_mode(channel_cfg.channel_mode) == "sleep_history":
        if blueprint.sleep_scene_bible is None:
            resolved_bible = build_default_sleep_scene_bible(
                blueprint,
                historical_card,
                channel_cfg.language,
            )
            blueprint = blueprint.model_copy(update={"sleep_scene_bible": resolved_bible})
            save_json_model(blueprint, blueprint_path)
        if not sleep_bible_path.is_file() or force:
            save_json_model(blueprint.sleep_scene_bible, sleep_bible_path)

    story_bible: StoryBible | None = None
    if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
        cached_story_bible = None if (force or cache_reset or not blueprint_reused) else _try_load_valid_story_bible(story_bible_path)
        if cached_story_bible is not None:
            story_bible = cached_story_bible
        else:
            story_bible = build_story_bible_from_blueprint(
                blueprint,
                historical_card,
                fact_pack=fact_pack,
            )
            synced_fs = _sync_story_bible_into_fact_sheet(blueprint.fact_sheet, story_bible)
            blueprint = blueprint.model_copy(update={"story_bible": story_bible, "fact_sheet": synced_fs})
            save_json_model(story_bible, story_bible_path)
            save_json_model(synced_fs, fact_sheet_path)
            save_json_model(blueprint, blueprint_path)
        logger.info(
            "Job %s: Story Bible bloqueada lista (%s | %s | %s | %d hitos, %d entidades).",
            resolved_job_id,
            story_bible.canonical_subject,
            story_bible.canonical_location,
            story_bible.canonical_timeframe,
            len(story_bible.verified_timeline),
            len(story_bible.canonical_entities),
        )

    cast_bible_path = blueprint_path.parent / CAST_BIBLE_FILENAME
    cast_bible: CastBible | None = blueprint.cast_bible
    if normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza":
        if cast_bible is None and not force and not cache_reset and cast_bible_path.is_file():
            try:
                cast_bible = load_json_model(CastBible, cast_bible_path)
            except (ValidationError, ValueError, OSError):
                cast_bible = None
        if cast_bible is None:
            blocks_summary_lines = [
                f"- Escena {blk.block_index}: {blk.title} — {'; '.join(blk.beats[:2])}"
                for blk in blueprint.blocks
            ]
            cast_bible_prompt = _render_prompt(
                prompts_root,
                PROMPT_CAST_BIBLE_CONFESIONES,
                channel_name=channel_cfg.name,
                channel_mode=channel_cfg.channel_mode,
                language=channel_cfg.language,
                topic=topic_for_prompt,
                era_and_setting=blueprint.era_and_setting,
                core_angle=blueprint.core_angle,
                total_blocks=len(blueprint.blocks),
                blocks_summary="\n".join(blocks_summary_lines),
                outline_characters="\n".join(
                    f"- {entity.verified_role_or_detail or entity.name}" for entity in blueprint.fact_sheet.entities
                )
                or "(sin nombres definidos)",
                confession_leads=_format_confession_leads(blueprint.confession_leads),
                **names.prompt_variables(),
            )
            try:
                cast_bible_request = (
                    f"Genera el JSON CastBible compacto (< 15 líneas) para esta confesión: {topic_for_prompt}. "
                    "Devuelve ÚNICAMENTE JSON válido."
                )
                name_fix = ""
                for cast_attempt in range(1, 3):
                    cb_resp = track(
                        provider.generate(
                            system=cast_bible_prompt,
                            prompt=cast_bible_request + name_fix,
                            json_schema=CastBible,
                            temperature=min(temperature, 0.3),
                            max_tokens=_single_scene_max_tokens(350),
                            **_with_task_type(provider, "structured", "cast_bible"),
                        )
                    )
                    assert isinstance(cb_resp.content, CastBible)
                    cast_bible = cb_resp.content
                    outline_names = [entity.name for entity in blueprint.fact_sheet.entities]
                    entity_problems = [
                        f"'{name}' ya es {kept}, no puede ser también {role}"
                        for name, kept, role in find_cast_entity_conflicts(cast_bible)
                    ] + [
                        f"'{name}' no es un nombre propio: usa un apellido o una marca en español con su rubro, sin la palabra 'cliente'"
                        for name in find_placeholder_entity_names(cast_bible)
                    ] + [
                        f"'{entity.name}' es un nombre de relleno: usa una marca poco común o quita la fila"
                        for entity in cast_bible.entities
                        if find_cliche_companies(entity.name)
                    ]
                    name_fix = ""
                    if entity_problems:
                        detail = "; ".join(entity_problems)
                        logger.warning(
                            "Job %s: tabla de entidades inválida (%s) (intento %d/2).", resolved_job_id, detail, cast_attempt
                        )
                        name_fix = f" Corrige estos nombres de `entities`: {detail}."
                    if cast_antagonist_in_outline(cast_bible, outline_names):
                        if entity_problems:
                            continue
                        break
                    # Dos nombres para el mismo personaje llegan al redactor (ficha y outline) y rompen el gate de tema.
                    logger.warning(
                        "Job %s: la CastBible llama '%s' al antagonista, pero el outline solo nombra a: %s (intento %d/2).",
                        resolved_job_id,
                        cast_bible.antagonist_name,
                        ", ".join(outline_names),
                        cast_attempt,
                    )
                    name_fix += (
                        f" El intento anterior usó '{cast_bible.antagonist_name}', que no existe en el outline: "
                        f"`antagonist_name` debe ser uno de estos nombres: {', '.join(outline_names)}."
                    )
                cast_bible = _apply_outline_cast(clean_cast_entities(cast_bible), blueprint)
                save_json_model(cast_bible, cast_bible_path)
                blueprint = blueprint.model_copy(update={"cast_bible": cast_bible})
                save_json_model(blueprint, blueprint_path)
                logger.info(
                    "Job %s: CastBible generada (narrador=%s/%s | antagonista=%s [%s] | secundarios=%d).",
                    resolved_job_id,
                    cast_bible.narrator_gender,
                    cast_bible.narrator_role,
                    cast_bible.antagonist_name,
                    cast_bible.antagonist_relation,
                    len(cast_bible.supporting_characters),
                )
            except Exception as exc:
                cast_bible = _minimal_cast_bible(blueprint)
                logger.warning(
                    "Job %s: no se pudo generar CastBible estructurada (%s); continuando %s.",
                    resolved_job_id,
                    exc,
                    "sin CastBible" if cast_bible is None else "con la ficha mínima del outline",
                )
                if cast_bible is not None:
                    save_json_model(cast_bible, cast_bible_path)
                    blueprint = blueprint.model_copy(update={"cast_bible": cast_bible})
                    save_json_model(blueprint, blueprint_path)
        elif blueprint.cast_bible is None:
            blueprint = blueprint.model_copy(update={"cast_bible": cast_bible})
            save_json_model(blueprint, blueprint_path)
        # También un blueprint o una ficha reanudados de un job anterior: todo lo que lee el redactor sale de acá.
        clean_blueprint = names.replace_in_model(
            blueprint, genders=confession_name_genders(cast_bible or blueprint.confession_leads)
        )
        if clean_blueprint is not blueprint:
            blueprint, cast_bible = clean_blueprint, clean_blueprint.cast_bible
            logger.warning(
                "Job %s: nombres prohibidos reemplazados en el outline y la CastBible: %s.", resolved_job_id, names.aliases
            )
            save_json_model(blueprint, blueprint_path)
            if cast_bible is not None:
                save_json_model(cast_bible, cast_bible_path)
    cast_bible_block = format_cast_bible_prompt_block(cast_bible)

    blocks = (
        blueprint.blocks[:SMOKE_MODE_SCENES]
        if smoke
        else (blueprint.blocks[:1] if test_mode else blueprint.blocks)
    )
    total_blocks = len(blocks)
    fact_sheet_json = json.dumps(blueprint.fact_sheet.model_dump(), ensure_ascii=False, indent=2)
    story_bible_json = (
        json.dumps(story_bible.model_dump(), ensure_ascii=False, indent=2)
        if story_bible is not None
        else "(no explicit story_bible)"
    )
    environment_lock_json = (
        json.dumps(blueprint.environment_lock.model_dump(), ensure_ascii=False, separators=(",", ":"))
        if blueprint.environment_lock is not None
        else "(keep weather, lighting, sky, and time of day consistent with era_and_setting)"
    )
    sleep_scene_bible_json = (
        json.dumps(blueprint.sleep_scene_bible.model_dump(), ensure_ascii=False, indent=2)
        if blueprint.sleep_scene_bible is not None
        else "(no explicit sleep_scene_bible)"
    )
    allowed_proper_nouns = _collect_allowed_proper_nouns(blueprint, historical_card)
    overlap_excluded_entities = collect_overlap_excluded_entities(
        story_bible=story_bible,
        fact_pack=fact_pack,
        fact_sheet=blueprint.fact_sheet,
        topic=requested_topic or blueprint.working_topic,
    )
    scene_fact_plan = build_disjoint_scene_fact_plan(
        blocks, fact_pack, blueprint.fact_sheet, story_bible=story_bible
    )
    if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary" and fact_pack is not None:
        aligned_bp = align_blueprint_titles_with_fact_plan(blueprint, scene_fact_plan)
        if aligned_bp is not blueprint:
            blueprint = aligned_bp
            story_bible = blueprint.story_bible or story_bible
            blocks = (
                blueprint.blocks[:SMOKE_MODE_SCENES]
                if smoke
                else (blueprint.blocks[:1] if test_mode else blueprint.blocks)
            )
            save_json_model(blueprint, blueprint_path)
            if story_bible is not None:
                save_json_model(story_bible, story_bible_path)
            story_bible_json = (
                json.dumps(story_bible.model_dump(), ensure_ascii=False, indent=2)
                if story_bible is not None
                else "(no explicit story_bible)"
            )
    allowed_years_list = collect_allowed_years(
        story_bible=story_bible,
        fact_pack=fact_pack,
        fact_sheet=blueprint.fact_sheet,
        historical_card=historical_card,
    )
    allowed_years_text = (
        ", ".join(allowed_years_list)
        if allowed_years_list
        else (story_bible.canonical_timeframe if story_bible is not None else blueprint.era_and_setting)
    )

    # ------------------------------------------------------------------
    # Paso 2: Escritura bloque por bloque con progreso incremental
    # ------------------------------------------------------------------
    existing_progress = (
        None if (force or cache_reset or not blueprint_reused) else _try_load_blocks_progress(blocks_progress_path)
    )
    writer_topic = requested_topic or blueprint.working_topic
    protagonist_entity = _resolve_protagonist_entity(blueprint, historical_card, writer_topic)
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
        temperature_override: float | None = None,
        seed_override: int | None = None,
    ) -> GeneratedBlockRecord:
        prev_record = prev_records[-1] if prev_records else None
        rolling_summary = _compact_prompt_text(
            prev_record.updated_rolling_summary
            if prev_record is not None
            else "(inicio del episodio — sin bloques previos)",
            160,
        )
        active_props_and_setting = _compact_prompt_text(
            prev_record.updated_active_props_and_setting
            if prev_record is not None
            else blueprint.era_and_setting,
            160,
        )
        prev_compressed_summary = _compact_prompt_text(build_previous_section_summary(prev_record), 160)
        last_120_words = prev_compressed_summary
        used_facts_and_quotes = _compact_multiline_text(
            build_used_facts_and_quotes_memory(prev_records),
            max_lines=3,
            max_chars=220,
        )
        covered_facts = _compact_multiline_text(
            build_covered_facts_memory(prev_records, blocks),
            max_lines=3,
            max_chars=240,
        )
        covered_facts_summary = _compact_multiline_text(
            build_covered_facts_summary(prev_records, blocks),
            max_lines=3,
            max_chars=240,
        )
        used_imagery = _compact_multiline_text(
            build_used_imagery_memory(prev_records),
            max_lines=3,
            max_chars=200,
        )
        raw_exclusive_facts = build_assigned_exclusive_facts(
            block_plan,
            blocks,
            blueprint.fact_sheet,
            prev_records,
            disjoint_scene_plan=scene_fact_plan,
        )
        assigned_exclusive_facts = _compact_multiline_text(raw_exclusive_facts, max_lines=5, max_chars=420)
        scene_plan_entry = scene_fact_plan.get(
            block_plan.block_index,
            {"assigned_facts": [], "assigned_years": [], "assigned_entities": []},
        )
        assigned_years_for_block = (
            ", ".join(scene_plan_entry["assigned_years"][:6])
            if scene_plan_entry["assigned_years"]
            else "(stay strictly on this scene's assigned facts)"
        )
        assigned_entities_for_block = (
            ", ".join(scene_plan_entry.get("assigned_entities", ())[:8])
            if scene_plan_entry.get("assigned_entities")
            else protagonist_entity
        )
        is_archive_mode = normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary"
        blk_tw_bounds, blk_tw_era, blk_is_open = (
            _get_scene_closed_window_bounds(story_bible, block_plan.block_index, total_scenes=total_blocks)
            if is_archive_mode
            else (None, None, True)
        )
        effective_block_beats = list(block_plan.beats)
        if is_archive_mode and blk_tw_bounds is not None and not blk_is_open:
            window_safe_beats = [
                beat
                for beat in effective_block_beats
                if _text_fits_closed_time_window(
                    beat, blk_tw_bounds, default_era=blk_tw_era, is_open_or_exempt=False
                )
            ]
            if not window_safe_beats:
                window_safe_beats = [
                    cleaned_b
                    for beat in effective_block_beats
                    for cleaned_b in [
                        strip_out_of_window_years_from_beat(
                            beat, blk_tw_bounds[0], blk_tw_bounds[1], default_era=blk_tw_era
                        ).strip()
                    ]
                    if cleaned_b
                ]
            if window_safe_beats:
                effective_block_beats = window_safe_beats
        already_covered_brief = build_already_covered_all_scenes_block(
            [
                (
                    rec.block_index,
                    rec.title,
                    rec.updated_rolling_summary or " ".join(_split_sentences(rec.narration_text)[:1]),
                )
                for rec in prev_records
            ]
        )
        this_scene_only_block = build_this_scene_only_block(
            scene_index=block_plan.block_index,
            assigned_years=scene_plan_entry.get("assigned_years", ()),
            assigned_facts=scene_plan_entry.get("assigned_facts", ()),
            fallback_beats=effective_block_beats,
        )
        temporal_split = (
            extract_origin_vs_discovery_dates(fact_pack, blueprint.fact_sheet, historical_card)
            if (is_archive_mode and block_plan.block_index == 1)
            else {"origin_period": None, "discovery_date": None}
        )
        scene1_temporal_note = (
            f"origin={temporal_split['origin_period'] or 'assigned_facts'} | "
            f"discovery={temporal_split['discovery_date'] or 'assigned_facts'} (never mix in one clause)"
            if (is_archive_mode and block_plan.block_index == 1)
            else "(follow assigned_years strictly)"
        )
        previous_openings = _compact_multiline_text(
            build_previous_openings_memory(
                [(rec.block_index, rec.narration_text) for rec in prev_records[-5:]],
                max_words=8,
            ),
            max_lines=4,
            max_chars=220,
        )
        last_one_sentence = prev_compressed_summary
        last_two_sentences = prev_compressed_summary
        last_three_sentences = prev_compressed_summary
        prev_last_paragraph = prev_compressed_summary
        is_confesiones_mode = normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza"
        if is_confesiones_mode:
            if prev_record is not None and prev_record.narration_text.strip():
                prev_scene_exact_tail = last_sentences(prev_record.narration_text, count=3)
            else:
                prev_scene_exact_tail = "(Escena 1 — inicio de la confesión; abre directamente en el evento disparador)"
            completed_beat_lines: list[str] = []
            cb_beats = list(getattr(cast_bible, "scene_beats", ()) or ()) if cast_bible is not None else []
            for rec in prev_records:
                cb_hint = (
                    cb_beats[rec.block_index - 1].strip()
                    if 0 <= rec.block_index - 1 < len(cb_beats)
                    else ""
                )
                first_sent = " ".join(_split_sentences(rec.narration_text)[:1]).strip()[:140]
                # Lo que el bloque contó de verdad; el beat planificado solo cubre un resumen vacío.
                summary_piece = rec.updated_rolling_summary or cb_hint or first_sent
                narrated_events = describe_confession_narrated_events(rec.narration_text)
                events_note = f" [hechos ya contados: {'; '.join(narrated_events[:3])}]" if narrated_events else ""
                completed_beat_lines.append(
                    f"- Escena {rec.block_index}: {_compact_prompt_text(summary_piece, 180)}{events_note}"
                )
            completed_beats_text = (
                "\n".join(completed_beat_lines)
                if completed_beat_lines
                else "(Ninguno todavía — esta es la Escena 1)"
            )
        else:
            prev_scene_exact_tail = prev_compressed_summary
            completed_beats_text = already_covered_brief
        block_target_words = (
            block_plan.target_words
            if smoke
            else (TEST_MODE_TARGET_WORDS if test_mode else block_plan.target_words)
        )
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
            "beats": effective_block_beats[:4],
        }
        if filtered_reserved:
            block_payload["do_not_reveal_yet"] = filtered_reserved[:3]
        current_block_json = json.dumps(block_payload, ensure_ascii=False, separators=(",", ":"))
        compact_historical_card = _build_compact_historical_card_for_block(historical_card)
        compact_fact_sheet = _build_compact_fact_sheet_for_block(
            blueprint.fact_sheet,
            scene_plan_entry,
            protagonist_entity,
        )

        writer_file = _resolve_mode_prompt(
            prompts_root,
            PROMPT_BLOCK_WRITER,
            channel_cfg.channel_mode,
            language=channel_cfg.language,
        )
        previous_section_summary = prev_compressed_summary
        section_arc_objective = _compact_prompt_text(resolve_section_arc_objective(block_plan, total_blocks), 160)
        scene_beats_text = _compact_multiline_text(
            "\n".join(f"- {beat.strip()}" for beat in effective_block_beats if beat.strip()) or f"- {block_plan.title}",
            max_lines=4,
            max_chars=300,
        )
        scene_key_facts_text = _compact_multiline_text(assigned_exclusive_facts, max_lines=4, max_chars=320)
        if is_confesiones_mode:
            # Beats completos una sola vez (con 300 chars se cortaba la segunda actualización del Acto 4) y,
            # aparte, solo los hechos que los beats no dicen.
            scene_beats_text = _compact_multiline_text(
                "\n".join(f"- {beat.strip()}" for beat in effective_block_beats if beat.strip())
                or f"- {block_plan.title}",
                max_lines=6,
                max_chars=900,
            )
            beat_norms = {_normalize_sentence(beat) for beat in effective_block_beats}
            assigned_exclusive_facts = _compact_multiline_text(
                "\n".join(
                    line
                    for line in raw_exclusive_facts.splitlines()
                    if _normalize_sentence(line.strip().removeprefix("- ")) not in beat_norms
                ),
                max_lines=4,
                max_chars=320,
            )
        prev_world_state = (
            prev_record.world_state
            if (prev_record is not None and prev_record.world_state is not None)
            else (
                build_initial_sleep_world_state(blueprint, historical_card)
                if normalize_channel_mode(channel_cfg.channel_mode) == "sleep_history"
                else None
            )
        )
        if prev_world_state is not None:
            ws_dict = prev_world_state.model_dump()
            if isinstance(ws_dict.get("used_sensory_motifs"), list):
                ws_dict["used_sensory_motifs"] = ws_dict["used_sensory_motifs"][-6:]
            world_state_json = json.dumps(ws_dict, ensure_ascii=False, separators=(",", ":"))
        else:
            world_state_json = "(none)"
        used_sensory_motifs = _compact_multiline_text(
            build_used_sensory_motifs_memory(prev_records, prev_world_state),
            max_lines=4,
            max_chars=260,
        )
        prev_avoid_phrases_list = (
            extract_consecutive_scene_avoid_phrases(prev_record.narration_text, max_phrases=8)
            if prev_record is not None
            else []
        )
        avoid_phrases = (
            ", ".join(f'"{p}"' for p in prev_avoid_phrases_list)
            if prev_avoid_phrases_list
            else "(none)"
        )
        configured_sleep_pov = channel_cfg.script.pov_mode
        if normalize_channel_mode(channel_cfg.channel_mode) == "sleep_history":
            if configured_sleep_pov == "third_person_intimate":
                sleep_narrative_perspective = "third_person"
            elif configured_sleep_pov == "second_person_pure":
                sleep_narrative_perspective = "second_person"
            else:
                sleep_narrative_perspective = (
                    infer_sleep_narrative_perspective(prev_records[0].narration_text)
                    if prev_records
                    else "second_person"
                )
        else:
            sleep_narrative_perspective = "third_person"
        sleep_perspective_instruction = (
            _resolve_sleep_perspective_instruction(prompts_root, sleep_narrative_perspective)
            if normalize_channel_mode(channel_cfg.channel_mode) == "sleep_history"
            else ""
        )
        reserved_for_later_scenes_block = _compact_multiline_text(
            build_reserved_for_later_scenes_block(
                current_scene_index=block_plan.block_index,
                blocks=blocks,
                scene_fact_plan=scene_fact_plan,
                story_bible=story_bible,
            ),
            max_lines=6,
            max_chars=480,
        )
        confession_role = (
            resolve_confession_scene_role(block_plan.block_index - 1, total_blocks) if is_confesiones_mode else None
        )
        confession_variables: dict[str, object] = (
            {
                "intro_card_title": blueprint.working_topic,
                "aita_phrase": confession_aita_phrase(resolve_protagonist_gender(cast_bible)),
                "forbidden_reveals": build_confession_forbidden_reveals(blocks, block_plan.block_index - 1),
                **_confession_dialogue_prompt_variables(
                    confession_role,
                    target_words=block_target_words,
                    min_dialogue_ratio=float(channel_cfg.script.min_dialogue_ratio or 0.0),
                ),
            }
            if confession_role is not None
            else {}
        )
        writer_prompt = _render_prompt(
            prompts_root,
            writer_file,
            block_index=block_plan.block_index,
            total_blocks=total_blocks,
            channel_name=channel_cfg.name,
            channel_mode=channel_cfg.channel_mode,
            language=channel_cfg.language,
            narrative_tense=channel_cfg.script.narrative_tense or "past",
            pov_mode=channel_cfg.script.pov_mode or "second_person_pure",
            narrative_perspective=sleep_narrative_perspective,
            narrative_perspective_instruction=sleep_perspective_instruction,
            protagonist_entity=protagonist_entity,
            cast_bible_block=cast_bible_block,
            era_and_setting=_compact_prompt_text(blueprint.era_and_setting, 140),
            scene_beats=scene_beats_text,
            scene_key_facts=scene_key_facts_text,
            rolling_summary=rolling_summary,
            previous_section_summary=previous_section_summary,
            section_arc_objective=section_arc_objective,
            active_props_and_setting=active_props_and_setting,
            last_120_words=last_120_words,
            used_facts_and_quotes=used_facts_and_quotes,
            covered_facts=already_covered_brief if is_archive_mode else covered_facts,
            covered_facts_summary=already_covered_brief if is_archive_mode else covered_facts_summary,
            already_covered_facts=already_covered_brief if is_archive_mode else covered_facts_summary,
            reserved_for_later_scenes=reserved_for_later_scenes_block,
            used_imagery=used_imagery,
            used_sensory_motifs=used_sensory_motifs,
            avoid_phrases=avoid_phrases,
            assigned_exclusive_facts=assigned_exclusive_facts,
            assigned_facts=assigned_exclusive_facts,
            this_scene_only_block=this_scene_only_block,
            assigned_years=assigned_years_for_block,
            assigned_entities=assigned_entities_for_block,
            already_covered_brief=already_covered_brief,
            scene1_temporal_separation=scene1_temporal_note,
            previous_openings=previous_openings,
            opening_variety_instruction=_compact_prompt_text(
                _resolve_opening_variety_instruction(
                    prompts_root,
                    prev_record.narration_text if prev_record is not None else None,
                ),
                140,
            ),
            allowed_years=assigned_years_for_block if is_archive_mode else allowed_years_text,
            current_block_json=current_block_json,
            historical_card_json=compact_historical_card,
            fact_sheet_json=compact_fact_sheet,
            environment_lock_json=environment_lock_json,
            world_state_json=world_state_json,
            target_words=block_target_words,
            topic=writer_topic,
            last_one_sentence=last_one_sentence,
            last_two_sentences=last_two_sentences,
            last_three_sentences=last_one_sentence if is_archive_mode else last_three_sentences,
            last_paragraph=prev_last_paragraph,
            prev_scene_exact_tail=prev_scene_exact_tail,
            completed_beats=completed_beats_text,
            act4_scene_id=_confession_act4_scene_id(blocks),
            **confession_variables,
        )
        # El Acto 4 se pide en texto plano: en JSON, el modelo cierra el string en la primera comilla de una réplica y el
        # bloque llega cortado antes de la segunda Actualización, también en los reintentos (`20270101_003`).
        plain_text = confession_role == "acto_4" and not test_mode and not smoke
        if confession_role is not None:
            writer_prompt = _select_confession_prompt_sections(
                writer_prompt,
                role=confession_role,
                total_scenes=total_blocks,
                plain_text=plain_text,
            )
        user_parts = [
            f"Write block {block_plan.block_index} of {total_blocks} "
            + ("as plain text, including both update paragraphs." if plain_text else "and return valid JSON.")
        ]
        if confession_role is not None and not test_mode and not smoke:
            # Los modelos locales respetan mejor la extensión si es lo último que leen.
            dialogue_note = (
                f" and about {confession_variables['scene_dialogue_lines']} quoted dialogue lines"
                if confession_variables["scene_dialogue_pct"]
                else ""
            )
            user_parts.append(f"LENGTH: narration_text must have about {block_target_words} words{dialogue_note}.")
            dialogue_alert = _build_confession_dialogue_alert(
                prompts_root,
                role=confession_role,
                previous_texts=[rec.narration_text for rec in prev_records],
                min_dialogue_ratio=float(channel_cfg.script.min_dialogue_ratio or 0.0),
            )
            if dialogue_alert:
                logger.info(
                    "Job %s: bloque %d/%d recibe alerta de diálogo: %s",
                    resolved_job_id,
                    block_plan.block_index,
                    total_blocks,
                    dialogue_alert,
                )
                user_parts.append(dialogue_alert)
        if custom_tone:
            user_parts.append(f"Tone override: {custom_tone}")
        if qa_fix_instructions:
            fixes_joined = "\n".join(f"- {instr}" for instr in qa_fix_instructions)
            user_parts.append(f"QA_FIX_INSTRUCTIONS:\n{fixes_joined}")

        gen_block_kwargs: dict[str, Any] = {
            "system": writer_prompt,
            "prompt": "\n\n".join(user_parts),
            "temperature": temperature_override if temperature_override is not None else temperature,
            "max_tokens": _single_scene_max_tokens(block_target_words),
        }
        if not plain_text:
            gen_block_kwargs["json_schema"] = ContemporaryBlockWriterOutput if is_confesiones_mode else BlockWriterOutput
        if seed_override is not None and _provider_supports_kwarg(provider, "seed"):
            gen_block_kwargs["seed"] = seed_override
        gen_block_kwargs.update(
            _with_task_type(provider, "prose", f"generate_scene_{block_plan.block_index}")
        )
        resp = track(provider.generate(**gen_block_kwargs))
        output = resp.content
        if plain_text:
            act4_text = normalize_confession_update_headers(
                _confession_plain_text_narration(resp, language=channel_cfg.language)
            )
            output = ContemporaryBlockWriterOutput(
                narration_text=act4_text,
                updated_rolling_summary=_compact_prompt_text(last_sentences(act4_text, count=1), 160),
                updated_active_props_and_setting=(
                    prev_record.updated_active_props_and_setting if prev_record is not None else block_plan.title
                ),
            )
        assert isinstance(output, ContemporaryBlockWriterOutput)
        resolved_world_state = _merge_sleep_world_state(
            prev_world_state,
            getattr(output, "world_state", None),
            narration_text=output.narration_text,
        )
        raw_narration = output.narration_text.strip()
        if (channel_cfg.language or "").strip().lower().startswith("es"):
            raw_narration = normalize_spanish_narration(raw_narration)
        raw_narration = normalize_dialogue_voice_tags(raw_narration)
        return GeneratedBlockRecord(
            block_index=block_plan.block_index,
            title=block_plan.title,
            purpose=block_plan.purpose,
            narration_text=raw_narration,
            updated_rolling_summary=output.updated_rolling_summary.strip(),
            updated_active_props_and_setting=output.updated_active_props_and_setting.strip(),
            new_facts_or_names_introduced=[item.strip() for item in output.new_facts_or_names_introduced if item.strip()],
            used_imagery=[item.strip() for item in output.used_imagery if item.strip()],
            evidence_bullets=[item.strip() for item in getattr(output, "evidence_bullets", ()) if item.strip()],
            world_state=resolved_world_state,
        )

    checks_confession_blocks = (
        normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza"
        and not test_mode
        and not smoke
        and total_blocks >= 5
    )
    confession_min_dialogue_ratio = float(channel_cfg.script.min_dialogue_ratio or 0.0)

    target_words_by_block = {blk.block_index: blk.target_words for blk in blocks}

    def _confession_record_issues(rec: GeneratedBlockRecord) -> list[tuple[str, str]]:
        if not checks_confession_blocks:
            return []
        return _confession_block_issues(
            rec.narration_text,
            role=resolve_confession_scene_role(rec.block_index - 1, total_blocks),
            cast_bible=cast_bible,
            min_dialogue_ratio=confession_min_dialogue_ratio,
            target_words=target_words_by_block.get(rec.block_index, 0),
            prior_texts=[prev.narration_text for prev in generated_blocks if prev.block_index < rec.block_index],
            title=blueprint.working_topic,
        )

    def _confession_record_rank(rec: GeneratedBlockRecord) -> tuple[int, float]:
        """Mayor es mejor: primero menos fallos de trama, actualizaciones o extensión y después más diálogo directo."""
        failures = sum(category != "confession_low_dialogue" for category, _fix in _confession_record_issues(rec))
        return -failures, compute_direct_dialogue_ratio(rec.narration_text)[0]

    def _loses_confession_updates(old: GeneratedBlockRecord, new: GeneratedBlockRecord) -> bool:
        """El Acto 4 `old` tenía sus 2 Actualizaciones y el reemplazo `new` no."""
        return (
            checks_confession_blocks
            and resolve_confession_scene_role(old.block_index - 1, total_blocks) == "acto_4"
            and find_confession_updates_problem(old.narration_text) is None
            and find_confession_updates_problem(new.narration_text) is not None
        )

    replaces_names = normalize_channel_mode(channel_cfg.channel_mode) == "confesiones_venganza"

    def _without_banned_names(rec: GeneratedBlockRecord) -> GeneratedBlockRecord:
        if not replaces_names:
            return rec
        known = [cast_bible.model_dump_json()] if cast_bible is not None else []
        known += [other.narration_text for other in generated_blocks]
        return names.replace_in_model(rec, known_text=" ".join(known))

    def _with_introductions(rec: GeneratedBlockRecord) -> GeneratedBlockRecord:
        """Controla la presentación de personajes apenas se escribe o reescribe el bloque."""
        rec = _without_banned_names(rec)
        if not checks_confession_blocks or not is_spanish_language(channel_cfg.language):
            return rec
        repaired = _repair_confession_introductions(
            normalize_spanish_narration(rec.narration_text),
            job_id=resolved_job_id,
            scene_id=rec.block_index,
            prior_texts=[prev.narration_text for prev in generated_blocks if prev.block_index < rec.block_index],
            cast_bible=cast_bible,
            names=names,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=provider,
            track=track,
            temperature=temperature,
        )
        return rec.model_copy(update={"narration_text": repaired})

    generated_blocks: list[GeneratedBlockRecord] = []
    drift_regenerated_blocks: set[int] = set()
    for block_plan in blocks:
        if block_plan.block_index in completed_by_index:
            logger.info(
                "Job %s: Paso 2 — reanudando bloque %d/%d desde progreso guardado.",
                resolved_job_id,
                block_plan.block_index,
                total_blocks,
            )
            generated_blocks.append(_without_banned_names(completed_by_index[block_plan.block_index]))
            continue

        logger.info(
            "Job %s: Paso 2 — escribiendo bloque %d/%d (%s, ~%d palabras)...",
            resolved_job_id,
            block_plan.block_index,
            total_blocks,
            block_plan.title,
            block_plan.target_words
            if smoke
            else (TEST_MODE_TARGET_WORDS if test_mode else block_plan.target_words),
        )
        record = _generate_single_block(block_plan, prev_records=list(generated_blocks))
        if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary":
            prev_text = generated_blocks[-1].narration_text if generated_blocks else None
            drift_issues = validate_section_against_fact_sheet(
                record.narration_text,
                fact_sheet=blueprint.fact_sheet,
                historical_card=historical_card,
                block_index=block_plan.block_index,
                prev_block_text=prev_text,
                is_hook=(block_plan.block_index == 1 and block_plan.purpose == "hook_paradox"),
            )
            immediate_reasons: list[str] = [issue.kind for issue in drift_issues]
            immediate_instructions: list[str] = [issue.fix_instruction for issue in drift_issues]

            meta_hits = detect_script_meta_commentary(record.narration_text)
            if meta_hits:
                immediate_reasons.append("meta_commentary")
                immediate_instructions.append(
                    f"Remove forbidden script meta-commentary ({', '.join(meta_hits[:4])}) from narration_text. "
                    "Write pure spoken documentary narration only — never describe what the scene or chapter does."
                )

            if prev_text:
                scene_ov = detect_consecutive_scene_overlap(
                    prev_text,
                    record.narration_text,
                    prev_scene_index=generated_blocks[-1].block_index,
                    scene_index=block_plan.block_index,
                    excluded_entities=overlap_excluded_entities,
                )
                if scene_ov is not None:
                    if scene_ov.severity == "warning":
                        logger.warning(
                            "Job %s: Bloque %d/%d warning no bloqueante de consecutive_scene_overlap con Bloque %d "
                            "(overlap=%.2f, shared=%s).",
                            resolved_job_id,
                            block_plan.block_index,
                            total_blocks,
                            generated_blocks[-1].block_index,
                            scene_ov.overlap_ratio,
                            ", ".join(scene_ov.shared_ngrams[:4]),
                        )
                    else:
                        immediate_reasons.append("consecutive_scene_overlap")
                        immediate_instructions.append(
                            f"Scene {block_plan.block_index} repeats content from Scene {generated_blocks[-1].block_index} "
                            f"(n-gram overlap={scene_ov.overlap_ratio:.2f}, shared={', '.join(scene_ov.shared_ngrams[:4])}). "
                            "Do not restart the topic from scratch; continue directly from the last 2-3 sentences of the "
                            "previous scene and introduce only new facts not listed in covered_facts."
                        )

            # Perspectiva 3.ª persona (PERSPECTIVE_VIOLATION)
            block_verified_quotes = list(blueprint.fact_sheet.verified_quotes) + (
                list(fact_pack.verified_quotes) if fact_pack is not None else []
            )
            sp_hits = detect_second_person_perspective(
                record.narration_text,
                verified_quotes=block_verified_quotes,
            )
            if sp_hits:
                immediate_reasons.append("PERSPECTIVE_VIOLATION")
                immediate_instructions.append(
                    f"Remove forbidden 2nd-person pronouns ({', '.join(sp_hits[:4])}). "
                    "Write strictly in objective 3rd-person documentary prose."
                )

            # Anti-looping de aperturas (>= 0.70 contra cualquier bloque anterior)
            for prior_rec in generated_blocks:
                rep_open = detect_repeated_scene_opening(
                    prior_rec.narration_text,
                    record.narration_text,
                    prev_scene_index=prior_rec.block_index,
                    scene_index=block_plan.block_index,
                    threshold=0.70,
                )
                if rep_open is not None:
                    immediate_reasons.append("repeated_scene_opening")
                    immediate_instructions.append(
                        f"Opening of block {block_plan.block_index} matches block {prior_rec.block_index} by "
                        f"{int(round(rep_open.similarity_ratio * 100))}% ({rep_open.curr_opening!r}). "
                        "Write a completely new opening sentence."
                    )
                    break

            # Anti-clonado literal (>= 0.85 similitud con la escena anterior)
            retry_temp_override: float | None = None
            retry_seed_override: int | None = None
            if prev_text and scene_text_similarity(prev_text, record.narration_text) >= 0.85:
                sim_val = scene_text_similarity(prev_text, record.narration_text)
                first_assigned_fact = (
                    scene_fact_plan.get(block_plan.block_index, {}).get("assigned_facts", [block_plan.title])[0]
                    if scene_fact_plan.get(block_plan.block_index, {}).get("assigned_facts")
                    else block_plan.title
                )
                immediate_reasons.append("near_clone_previous_scene")
                immediate_instructions.insert(
                    0,
                    f"CRITICAL ANTI-CLONE RULE (similarity={sim_val:.2f} with previous scene): "
                    "Do NOT copy the previous scene. START YOUR FIRST SENTENCE DIRECTLY FROM THIS FIRST "
                    f"ASSIGNED FACT OF BLOCK {block_plan.block_index}: {first_assigned_fact!r}",
                )
                retry_temp_override = round(min(0.95, temperature + 0.25), 2)
                retry_seed_override = 2027 + block_plan.block_index * 41

            # Narración pulp/ficcionalizada prohibida
            pulp_hits = detect_pulp_fictionalization(record.narration_text)
            if pulp_hits:
                immediate_reasons.append("pulp_fictionalization")
                immediate_instructions.append(
                    f"Remove fictionalized/pulp narration ({', '.join(pulp_hits[:4])}). "
                    "Maintain strict, objective 3rd-person documentary tone."
                )

            # Fuga de alcance (`scope_leak`): solo bloquea en Paso 2 si Escena 1 spoilea > 2 años de escenas futuras
            scene_assigned_years_map = {
                sid: entry.get("assigned_years", [])
                for sid, entry in scene_fact_plan.items()
            }
            step2_leaks = detect_scene_scope_leak(
                record.narration_text,
                scene_index=block_plan.block_index,
                scene_assigned_years=scene_assigned_years_map,
            )
            if block_plan.block_index == 1 and len(step2_leaks) > 2:
                for leak in step2_leaks:
                    immediate_reasons.append("scope_leak")
                    immediate_instructions.append(leak.reason)
            elif step2_leaks:
                logger.warning(
                    "Job %s: Paso 2 — bloque %d/%d mención aislada de año futuro (%s); warning no bloqueante.",
                    resolved_job_id,
                    block_plan.block_index,
                    total_blocks,
                    ", ".join(lk.leaked_year for lk in step2_leaks[:4]),
                )

            # Límite de máximo 2 aperturas `^In (the )?(\d{1,4}|early|late)` en escenas 2..N -> warning no bloqueante en Paso 2
            if block_plan.block_index > 1:
                curr_in_period = scene_starts_with_in_period(record.narration_text)
                if curr_in_period is not None:
                    prior_in_period = sum(
                        1
                        for r in generated_blocks
                        if r.block_index > 1 and scene_starts_with_in_period(r.narration_text) is not None
                    )
                    if prior_in_period >= 2:
                        logger.warning(
                            "Job %s: Paso 2 — bloque %d/%d abre con %r (warning no bloqueante de excessive_in_period_opening).",
                            resolved_job_id,
                            block_plan.block_index,
                            total_blocks,
                            curr_in_period,
                        )

            # Prohibir cierres de conclusión / clichés de relleno en escenas intermedias (1..N-1)
            wrapup_hits = detect_premature_wrapup_cliches(
                record.narration_text,
                is_final_scene=(block_plan.block_index == total_blocks),
            )
            if wrapup_hits:
                logger.warning(
                    "Job %s: Paso 2 — bloque %d/%d usa cliché de cierre prematuro (%s); warning no bloqueante.",
                    resolved_job_id,
                    block_plan.block_index,
                    total_blocks,
                    ", ".join(wrapup_hits[:4]),
                )

            # Grounding estricto contra FactPack
            if fact_pack is not None:
                fp_extra = [fact_pack.topic, fact_pack.source_title or ""]
                for unv in detect_unverified_person_entities(
                    record.narration_text,
                    fact_pack.verified_entities,
                    chapter_title=block_plan.title,
                    extra_allowed=fp_extra,
                    fact_pack=fact_pack,
                ):
                    immediate_reasons.append("unverified_person_entity")
                    immediate_instructions.append(
                        f"Remove invented person name '{unv.entity}' not present in fact_pack.verified_entities. "
                        "Use only verified entities from fact_pack."
                    )
                for fq in detect_unverified_quotes_against_fact_pack(record.narration_text, fact_pack):
                    if fq.startswith("unbalanced_quote:"):
                        immediate_reasons.append("unbalanced_quote")
                        immediate_instructions.append(
                            f"Fix unbalanced quotation marks ({fq}). Ensure every opening '\"' has a matching closing '\"'."
                        )
                    else:
                        immediate_reasons.append("unverified_quote")
                        immediate_instructions.append(
                            f"Remove fabricated direct quote ({fq!r}) absent from fact_pack."
                        )
                for fp_err in detect_fact_pack_contradictions(record.narration_text, fact_pack):
                    immediate_reasons.append("fact_pack_contradiction")
                    immediate_instructions.append(f"{fp_err}. Use only verified figures and mechanisms from fact_pack.")

            if immediate_instructions:
                logger.warning(
                    "Job %s: Paso 2 — validación post-generación detectó problemas en bloque %d/%d (%s); "
                    "regenerando SOLO esta sección antes de continuar...",
                    resolved_job_id,
                    block_plan.block_index,
                    total_blocks,
                    ", ".join(immediate_reasons),
                )
                if any(
                    issue.kind in {"missing_fact_sheet_entity", "incoherent_location", "incoherent_era_or_century"}
                    for issue in drift_issues
                ):
                    immediate_instructions.append(
                        _render_topic_lock_note(
                            prompts_root,
                            topic=writer_topic,
                            problems=[issue.fix_instruction for issue in drift_issues],
                            entities=[e.name for e in blueprint.fact_sheet.entities],
                            generated_preview=f"{record.title}: {record.narration_text[:120].strip()}",
                        )
                    )
                record = _generate_single_block(
                    block_plan,
                    prev_records=list(generated_blocks),
                    qa_fix_instructions=immediate_instructions,
                    temperature_override=retry_temp_override,
                    seed_override=retry_seed_override,
                )
                drift_regenerated_blocks.add(block_plan.block_index)
        elif normalize_channel_mode(channel_cfg.channel_mode) == "sleep_history":
            sleep_immediate_quotes: list[str] = []
            sleep_immediate_fixes: list[str] = []
            if generated_blocks:
                prev_rec = generated_blocks[-1]
                ws_issues = detect_sleep_world_state_contradictions(
                    prev_rec.world_state,
                    record.world_state,
                    record.narration_text,
                )
                for _, ws_quote, ws_fix in ws_issues:
                    sleep_immediate_quotes.append(ws_quote)
                    sleep_immediate_fixes.append(ws_fix)

            recent_motif_data = [
                (
                    rec.block_index,
                    rec.narration_text,
                    rec.world_state.used_sensory_motifs if rec.world_state is not None else (),
                )
                for rec in (*generated_blocks[-2:], record)
            ]
            for rep_blk, rep_motif, origin_blk in detect_sleep_sensory_motif_repetition(
                recent_motif_data,
                window_blocks=2,
            ):
                if rep_blk == record.block_index:
                    sleep_immediate_quotes.append(f"repeated motif '{rep_motif}'")
                    sleep_immediate_fixes.append(
                        f"Avoid repeating sensory motif '{rep_motif}' (already used in block {origin_blk}); "
                        "replace with a fresh sensory detail."
                    )

            if generated_blocks:
                prev_scene_proxy = type(
                    "_SleepBlockProxy",
                    (),
                    {"scene_id": generated_blocks[-1].block_index, "narration_text": generated_blocks[-1].narration_text},
                )()
                curr_scene_proxy = type(
                    "_SleepBlockProxy",
                    (),
                    {"scene_id": record.block_index, "narration_text": record.narration_text},
                )()
                for rep_sid, rep_motif in detect_consecutive_sensory_motif_repetition(
                    [prev_scene_proxy, curr_scene_proxy]
                ):
                    if rep_sid == record.block_index and f"repeated motif '{rep_motif}'" not in sleep_immediate_quotes:
                        sleep_immediate_quotes.append(f"consecutive_sensory_repetition '{rep_motif}'")
                        sleep_immediate_fixes.append(
                            f"Avoid repeating sensory phrase/motif '{rep_motif}' from scene {generated_blocks[-1].block_index}; "
                            "replace it with a fresh, distinct sensory image before continuing."
                        )

            for syn_hit in detect_sleep_syntactic_monotony(record.narration_text):
                sleep_immediate_quotes.append(syn_hit)
                sleep_immediate_fixes.append(
                    f"Break syntactic monotony ({syn_hit}): vary sentence lengths (mix long enveloping sentences "
                    "with short breathing pauses) and avoid chaining consecutive ', <gerund>ing' clauses."
                )

            if generated_blocks:
                locked_sleep_persp = infer_sleep_narrative_perspective(generated_blocks[0].narration_text)
                persp_shifts = detect_sleep_perspective_shift(
                    [*(rec.narration_text for rec in generated_blocks), record.narration_text]
                )
                curr_pos_1based = len(generated_blocks) + 1
                for shift_pos, shift_snippet in persp_shifts:
                    if shift_pos == curr_pos_1based:
                        sleep_immediate_quotes.append(f"PERSPECTIVE_VIOLATION ({shift_snippet[:80]!r})")
                        sleep_immediate_fixes.append(
                            f"PERSPECTIVE_VIOLATION: Scene 1 locked narrative_perspective={locked_sleep_persp!r}. "
                            f"Rewrite this block strictly in {locked_sleep_persp} without switching perspective "
                            "(no 'you'/'your' if third_person)."
                        )

            if sleep_immediate_fixes:
                logger.warning(
                    "Job %s: Paso 2 — validación sleep detectó ruptura en bloque %d/%d (%s); "
                    "regenerando SOLO esta sección antes de continuar...",
                    resolved_job_id,
                    block_plan.block_index,
                    total_blocks,
                    "; ".join(sleep_immediate_quotes),
                )
                record = _generate_single_block(
                    block_plan,
                    prev_records=list(generated_blocks),
                    qa_fix_instructions=sleep_immediate_fixes,
                )
                drift_regenerated_blocks.add(block_plan.block_index)

        # Sanitización y auto-reparación inmediata post-generación (todos los modos, hasta 2 intentos)
        # para puntuación española desbalanceada (`¿/?`, `¡/!`), truncado real y `meta_commentary`.
        is_es_channel = (channel_cfg.language or "").strip().lower().startswith("es")
        for _repair_attempt in range(1, MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES + 1):
            record = _without_banned_names(record)
            if is_es_channel:
                norm_narr = normalize_spanish_narration(record.narration_text)
                if norm_narr != record.narration_text:
                    logger.info(
                        "Job %s: Paso 2 — bloque %d/%d comillas y puntuación "
                        "sanitizada determinísticamente.",
                        resolved_job_id,
                        block_plan.block_index,
                        total_blocks,
                    )
                    record = record.model_copy(update={"narration_text": norm_narr})

            scene_qa_reasons: list[str] = []
            scene_qa_fixes: list[str] = []

            trunc_err = detect_truncated_block_ending(record.narration_text, language=None)
            if trunc_err is not None:
                scene_qa_reasons.append("truncated_block_ending")
                scene_qa_fixes.append(
                    f"La escena terminó truncada ({trunc_err}). Completa la última oración con puntuación "
                    "de cierre válida (. ? ! ”)."
                )

            if is_es_channel:
                unbal_err = detect_unbalanced_spanish_punctuation(record.narration_text)
                if unbal_err is not None:
                    scene_qa_reasons.append("unbalanced_punctuation")
                    scene_qa_fixes.append(
                        f"Corrige los signos de interrogación/exclamación desbalanceados ({unbal_err}). "
                        "Asegúrate de que cada '?' tenga su signo de apertura '¿' y cada '!' tenga su '¡' "
                        "(y viceversa), sin omitir ninguno."
                    )

            meta_leak_hits = detect_script_meta_commentary(record.narration_text)
            if meta_leak_hits:
                scene_qa_reasons.append("meta_commentary")
                scene_qa_fixes.append(
                    f"Elimina el meta-comentario o acotación de guion prohibida ({', '.join(meta_leak_hits[:4])}) "
                    "de narration_text. Escribe únicamente narración hablada dentro de la historia."
                )

            format_reasons = list(scene_qa_reasons)
            confession_issues = _confession_record_issues(record)
            scene_qa_reasons += [category for category, _fix in confession_issues]
            scene_qa_fixes += [fix for _category, fix in confession_issues]

            if not scene_qa_fixes or INTRODUCTION_CATEGORIES.issuperset(scene_qa_reasons):
                break  # la presentación de personajes se repara después, sin reescribir el bloque

            logger.warning(
                "Job %s: Paso 2 — auto-reparación inmediata de bloque %d/%d (%s, intento %d/%d)...",
                resolved_job_id,
                block_plan.block_index,
                total_blocks,
                ", ".join(scene_qa_reasons),
                _repair_attempt,
                MAX_SCENE_DETERMINISTIC_QA_REPAIR_RETRIES,
            )
            candidate = _generate_single_block(
                block_plan,
                prev_records=list(generated_blocks),
                qa_fix_instructions=scene_qa_fixes,
            )
            drift_regenerated_blocks.add(block_plan.block_index)
            if _loses_confession_updates(record, candidate) or (
                confession_issues
                and not format_reasons
                and _confession_record_rank(candidate) < _confession_record_rank(record)
            ):
                logger.warning(
                    "Job %s: Paso 2 — el reintento del bloque %d/%d no mejoró trama ni diálogo; se conserva el anterior.",
                    resolved_job_id,
                    block_plan.block_index,
                    total_blocks,
                )
                continue
            record = candidate

        generated_blocks.append(_with_introductions(record))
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
                "world_state": rec.world_state.model_dump() if rec.world_state is not None else None,
                "new_facts_or_names_introduced": rec.new_facts_or_names_introduced,
                "used_imagery": rec.used_imagery,
            }
            for rec in current_blocks
        ]
        assembled_blocks_json = json.dumps(assembled_payload, ensure_ascii=False, indent=2)
        qa_file = _resolve_mode_prompt(
            prompts_root,
            PROMPT_SCRIPT_QA,
            channel_cfg.channel_mode,
            language=channel_cfg.language,
        )
        qa_prompt = _render_prompt(
            prompts_root,
            qa_file,
            channel_mode=channel_cfg.channel_mode,
            language=channel_cfg.language,
            historical_card_json=historical_card_json,
            fact_sheet_json=fact_sheet_json,
            fact_pack_json=fact_pack_json,
            story_bible_json=story_bible_json,
            environment_lock_json=environment_lock_json,
            sleep_scene_bible_json=sleep_scene_bible_json,
            assembled_blocks_json=assembled_blocks_json,
            topic=writer_topic,
            cast_bible_block=cast_bible_block,
            intro_card_title=blueprint.working_topic,
        )
        qa_resp = track(
            provider.generate(
                system=qa_prompt,
                prompt="Audit the assembled blocks and return the JSON QA report.",
                json_schema=ScriptQAReport,
                temperature=min(temperature, 0.2),
                max_tokens=_estimate_max_tokens(400, is_json=True, configured=configured_max_tokens),
                **_with_task_type(provider, "structured", "script_qa_audit"),
            )
        )
        llm_qa = qa_resp.content
        assert isinstance(llm_qa, ScriptQAReport)
        det_issues = run_deterministic_qa(
            current_blocks,
            channel_mode=channel_cfg.channel_mode,
            historical_card=historical_card,
            fact_pack=fact_pack,
            fact_sheet=blueprint.fact_sheet,
            story_bible=story_bible,
            verified_quotes=blueprint.fact_sheet.verified_quotes,
            plan_blocks=blocks,
            environment_lock=blueprint.environment_lock,
            expected_language=channel_cfg.language,
            sleep_scene_bible=blueprint.sleep_scene_bible,
            allowed_proper_nouns=allowed_proper_nouns,
            overlap_excluded_entities=overlap_excluded_entities,
            scene_fact_plan=scene_fact_plan,
            banned_cliches=channel_cfg.script.banned_cliches,
            banned_names=channel_cfg.script.banned_names,
            max_same_starter_ratio=channel_cfg.script.max_same_starter_ratio,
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
            regenerated_once.add(target_idx)
            if _loses_confession_updates(generated_blocks[pos], new_record):
                logger.warning(
                    "Job %s: la regeneración del bloque %d/%d perdía las Actualizaciones del Acto 4; se conserva el anterior.",
                    resolved_job_id,
                    target_idx,
                    total_blocks,
                )
                continue
            generated_blocks[pos] = _with_introductions(new_record)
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
            requested_topic=requested_topic,
        )
        narrations = [scene.narration_text for scene in doc.scenes]
        zocalos = (
            collect_zocalo_texts(
                narrations,
                historical_card=historical_card,
                blueprint=blueprint,
                language=channel_cfg.language,
            )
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

    # Anti-repetición entre secciones: reescribir SOLO los párrafos casi duplicados (trigramas)
    blocks_before_dedup = list(generated_blocks)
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
    generated_blocks = [
        old if _loses_confession_updates(old, new) else new
        for old, new in zip(blocks_before_dedup, generated_blocks, strict=True)
    ]
    if rewritten_paragraphs > 0:
        logger.warning(
            "Job %s: se reescribieron %d párrafo(s) casi duplicado(s) entre secciones.",
            resolved_job_id,
            rewritten_paragraphs,
        )
        save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)

    # Validación estricta de idioma post-guion: corregir/regenerar párrafos con palabras extranjeras o no-ASCII
    generated_blocks, repaired_lang_paragraphs = repair_mixed_language_paragraphs(
        generated_blocks,
        expected_language=channel_cfg.language,
        channel_mode=channel_cfg.channel_mode,
        historical_setting=(
            blueprint.sleep_scene_bible.historical_setting
            if blueprint.sleep_scene_bible is not None
            else blueprint.era_and_setting
        ),
        allowed_proper_nouns=allowed_proper_nouns,
        prompts_root=prompts_root,
        provider=provider,
        track=track,
        temperature=temperature,
        configured_max_tokens=configured_max_tokens,
    )
    if repaired_lang_paragraphs > 0:
        logger.warning(
            "Job %s: chequeo post-guion de idioma corrigió %d párrafo(s) con palabras/caracteres fuera de '%s'.",
            resolved_job_id,
            repaired_lang_paragraphs,
            channel_cfg.language,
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

    # Gate final TOPIC_MISMATCH (al final de la etapa script, antes de guardar 02_script.json como válido)
    # con hasta 2 reintentos automáticos indicando exactamente qué entidades/keywords faltaron.
    script, topic_result = _assemble_and_validate(generated_blocks)
    for topic_attempt in range(1, MAX_TOPIC_MISMATCH_RETRIES + 1):
        if topic_result.ok:
            break
        logger.warning(
            "Job %s: TOPIC_MISMATCH al final de `script` (reintento %d/%d) — faltan keywords=[%s], "
            "entidades=[%s]; detalle: %s",
            resolved_job_id,
            topic_attempt,
            MAX_TOPIC_MISMATCH_RETRIES,
            ", ".join(topic_result.missing_topic_keywords) or "n/d",
            ", ".join(topic_result.missing_entities) or "n/d",
            " ".join(topic_result.problems),
        )
        offenders = [
            rec.block_index
            for rec in generated_blocks
            if anchor_hits(validation_topic, entity_names, rec.narration_text) == 0
        ] or [rec.block_index for rec in generated_blocks]
        pos_by_index = {rec.block_index: pos for pos, rec in enumerate(generated_blocks)}
        for target_idx in offenders:
            pos = pos_by_index[target_idx]
            offending_rec = generated_blocks[pos]
            offending_preview = f"{offending_rec.title}: {offending_rec.narration_text[:120].strip()}"
            lock_note = _render_topic_lock_note(
                prompts_root,
                topic=topic_label,
                protagonist_entity=protagonist_entity,
                missing_keywords=topic_result.missing_topic_keywords,
                missing_entities=topic_result.missing_entities,
                problems=topic_result.problems,
                entities=topic_result.candidate_entities,
                generated_preview=offending_preview,
            )
            logger.info(
                "Job %s: regenerando bloque %d/%d por TOPIC_MISMATCH (intento %d/%d)...",
                resolved_job_id,
                target_idx,
                total_blocks,
                topic_attempt,
                MAX_TOPIC_MISMATCH_RETRIES,
            )
            regenerated = _generate_single_block(
                plan_by_index[target_idx],
                prev_records=generated_blocks[:pos],
                qa_fix_instructions=[lock_note],
            )
            topic_block_issues = _confession_record_issues(regenerated)
            if topic_block_issues:
                # La corrección de tema no puede costar las Actualizaciones, la extensión ni el diálogo del bloque.
                retry = _generate_single_block(
                    plan_by_index[target_idx],
                    prev_records=generated_blocks[:pos],
                    qa_fix_instructions=[lock_note, *(fix for _category, fix in topic_block_issues)],
                )
                if _confession_record_rank(retry) > _confession_record_rank(regenerated):
                    regenerated = retry
            if not _loses_confession_updates(generated_blocks[pos], regenerated):
                generated_blocks[pos] = regenerated
        save_json_model(BlocksProgressDocument(blocks=generated_blocks), blocks_progress_path)
        script, topic_result = _assemble_and_validate(generated_blocks)

    if not topic_result.ok:
        logger.error("Job %s: validación de tema final falló tras %d reintentos: %s", resolved_job_id, MAX_TOPIC_MISMATCH_RETRIES, topic_result.problems)
        _discard_topic_caches()
        raise TopicMismatchError(
            format_topic_mismatch_message(resolved_job_id, topic_result, topic_label)
        )
    logger.info(
        "Job %s: validación de tema OK (entidades clave presentes: %s).",
        resolved_job_id,
        ", ".join(topic_result.matched_entities) or "n/d",
    )

    # QA determinista POR ESCENA en `02_script.json` contra `story_bible` (regenera SOLO la escena fallida, máx 3 reintentos)
    if normalize_channel_mode(channel_cfg.channel_mode) == "archive_documentary" and story_bible is not None:
        script = _enforce_per_scene_story_bible_qa(
            resolved_job_id=resolved_job_id,
            script=script,
            story_bible=story_bible,
            story_bible_json=story_bible_json,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=provider,
            track=track,
            temperature=temperature,
            configured_max_tokens=configured_max_tokens,
            fact_pack=fact_pack,
            fact_pack_json=fact_pack_json,
            verified_quotes=blueprint.fact_sheet.verified_quotes,
            scene_fact_plan=scene_fact_plan,
            blueprint=blueprint,
            on_abort_cleanup=_discard_topic_caches,
        )
        script = align_scene_chapter_titles_to_narration(script)

    save_json_model(qa_report, qa_report_path)

    raw_draft = "\n\n".join(rec.narration_text for rec in generated_blocks if rec.narration_text)
    source = SourceDocument(
        source_type="original",
        source_id=f"orig_{resolved_job_id}",
        url=None,
        title=script.title,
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
                **_with_task_type(provider, "prose", f"polish_part_{idx}"),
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
                **_with_task_type(provider, "structured", "segment_scenes"),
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
