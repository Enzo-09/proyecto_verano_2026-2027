"""Etapa 01 — Generación de guion (`01_source.json` -> `02_script.json`).

Implementa ejecución estrictamente idempotente, carga dinámica de prompts desde
`prompts/`, soporte para `--test-mode` (30–45 s) y `--force`, registro de
orígenes procesados en SQLite y acumulación de tokens/costo en el job.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from src.db import create_job, get_job, init_db, mark_source_processed, update_job_stage
from src.models import (
    ChannelConfig,
    JobRunConfig,
    ScriptDocument,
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
SCRIPT_FILENAME = "02_script.json"

PROMPT_OUTLINE = "original_outline.md"
PROMPT_EXPAND = "original_expand_block.md"
PROMPT_EXPAND_CONTINUE = "original_expand_continue.md"
PROMPT_POLISH = "oral_polish.md"
PROMPT_SEGMENT = "scene_segmentation.md"

WORDS_PER_SECOND = 2.5
TEST_MODE_TARGET_WORDS = 105
TEST_MODE_TARGET_DURATION_SEC = 40
NORMAL_ORIGINAL_MIN_WORDS = 3000
TARGET_WORDS_PER_BLOCK = 300
EXPAND_MIN_WORD_RATIO = 0.75
MAX_WORD_LOSS_RATIO = 0.20
PREVIOUS_EXCERPT_WORDS = 180


class OutlineBlock(BaseModel):
    """Bloque narrativo intermedio de la escaleta (solo interno a la etapa 01)."""

    block_index: int = Field(ge=1)
    chapter_title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    key_beats: list[str] = Field(min_length=1)


class StoryOutline(BaseModel):
    """Escaleta intermedia para historias originales (solo interna a la etapa 01)."""

    title: str = Field(min_length=1)
    premise: str = Field(min_length=1)
    characters: list[str] = Field(min_length=1)
    blocks: list[OutlineBlock] = Field(min_length=1)
    final_twist: str = Field(min_length=1)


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
    """Devuelve `(min_scenes, max_scenes)` objetivo para la segmentación."""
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

    custom_topic_text = (
        job_run_cfg.custom_topic
        if job_run_cfg is not None and job_run_cfg.custom_topic
        else "(none — choose an original premise fitting the channel niche)"
    )
    custom_tone_text = (
        job_run_cfg.custom_tone
        if job_run_cfg is not None and job_run_cfg.custom_tone
        else "(default tone for the channel niche)"
    )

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

    provider = llm or OpenAICompatibleLLM(
        model=channel_cfg.llm.model,
        max_tokens=configured_max_tokens,
    )

    def _track(response: LLMResponse) -> LLMResponse:
        nonlocal total_input_tokens, total_output_tokens, total_cost_usd
        total_input_tokens += response.input_tokens
        total_output_tokens += response.output_tokens
        total_cost_usd += response.estimated_cost_usd
        return response

    try:
        if effective_source_type == "reddit":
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
        else:
            target_words, num_blocks, target_duration_sec = _compute_original_targets(
                channel_cfg,
                test_mode,
                job_run_cfg=job_run_cfg,
            )
            mode_note = (
                f"test_mode=true; 1 short block, 90-120 words total (~{TEST_MODE_TARGET_DURATION_SEC}s)"
                if test_mode
                else f"test_mode=false; {num_blocks} blocks, ~{target_words} words total"
            )

            outline_prompt = _render_prompt(
                prompts_root,
                PROMPT_OUTLINE,
                language=channel_cfg.language,
                niche=channel_cfg.niche,
                channel_name=channel_cfg.name,
                custom_topic=custom_topic_text,
                custom_tone=custom_tone_text,
                num_blocks=num_blocks,
                target_words=target_words,
                mode_note=mode_note,
            )
            logger.info(
                "Job %s: generando outline (%d bloque(s), objetivo ~%d palabras)...",
                resolved_job_id,
                num_blocks,
                target_words,
            )
            outline_resp = _track(
                provider.generate(
                    system=outline_prompt,
                    prompt="Generate the JSON outline.",
                    json_schema=StoryOutline,
                    temperature=temperature,
                    max_tokens=_estimate_max_tokens(num_blocks * 200, is_json=True, configured=configured_max_tokens),
                )
            )
            outline = outline_resp.content
            assert isinstance(outline, StoryOutline)

            blocks = outline.blocks[:1] if test_mode else outline.blocks
            total_blocks = len(blocks)
            words_per_block = max(90, round(target_words / total_blocks))
            characters_text = "\n".join(f"- {item}" for item in outline.characters)

            expanded_parts: list[str] = []
            for idx, block in enumerate(blocks, start=1):
                is_final = idx == total_blocks
                ending_rule = (
                    f"FINAL BLOCK. Reveal and pay off the final_twist: {outline.final_twist}"
                    if is_final
                    else "NON-FINAL BLOCK. Do NOT reveal the final twist or resolve the ending yet."
                )
                previous_excerpt = _tail_words(expanded_parts[-1], PREVIOUS_EXCERPT_WORDS) if expanded_parts else "(none)"
                beats_text = "\n".join(f"- {beat}" for beat in block.key_beats)

                expand_prompt = _render_prompt(
                    prompts_root,
                    PROMPT_EXPAND,
                    language=channel_cfg.language,
                    title=outline.title,
                    premise=outline.premise,
                    custom_tone=custom_tone_text,
                    characters=characters_text,
                    block_index=idx,
                    total_blocks=total_blocks,
                    chapter_title=block.chapter_title,
                    target_words=words_per_block,
                    block_summary=block.summary,
                    key_beats=beats_text,
                    previous_excerpt=previous_excerpt,
                    ending_rule=ending_rule,
                )
                logger.info(
                    "Job %s: expandiendo bloque %d/%d (%s)...",
                    resolved_job_id,
                    idx,
                    total_blocks,
                    block.chapter_title,
                )
                block_resp = _track(
                    provider.generate(
                        system=expand_prompt,
                        prompt=f"Write block {idx} of {total_blocks}.",
                        temperature=temperature,
                        max_tokens=_estimate_max_tokens(words_per_block, is_json=False, configured=configured_max_tokens),
                    )
                )
                block_text = str(block_resp.content).strip()
                block_words = _word_count(block_text)
                min_block_words = round(words_per_block * EXPAND_MIN_WORD_RATIO)
                if block_words < min_block_words:
                    missing_words = max(50, words_per_block - block_words)
                    logger.warning(
                        "Job %s: bloque %d/%d devolvió %d palabras (< %d, 75%% de %d); "
                        "reintentando 1 vez para continuar y profundizar la escena (~%d palabras extra)...",
                        resolved_job_id,
                        idx,
                        total_blocks,
                        block_words,
                        min_block_words,
                        words_per_block,
                        missing_words,
                    )
                    continue_prompt = _render_prompt(
                        prompts_root,
                        PROMPT_EXPAND_CONTINUE,
                        language=channel_cfg.language,
                        title=outline.title,
                        block_index=idx,
                        total_blocks=total_blocks,
                        chapter_title=block.chapter_title,
                        target_words=words_per_block,
                        current_words=block_words,
                        missing_words=missing_words,
                        block_summary=block.summary,
                        key_beats=beats_text,
                        ending_rule=ending_rule,
                        current_draft=block_text,
                    )
                    retry_resp = _track(
                        provider.generate(
                            system=continue_prompt,
                            prompt=f"Continue block {idx} of {total_blocks} seamlessly.",
                            temperature=temperature,
                            max_tokens=_estimate_max_tokens(
                                missing_words,
                                is_json=False,
                                configured=configured_max_tokens,
                            ),
                        )
                    )
                    continuation = str(retry_resp.content).strip()
                    if continuation:
                        block_text = f"{block_text}\n\n{continuation}" if block_text else continuation
                        block_words = _word_count(block_text)
                    logger.info(
                        "Job %s: bloque %d/%d tras reintento tiene %d palabras (objetivo ~%d).",
                        resolved_job_id,
                        idx,
                        total_blocks,
                        block_words,
                        words_per_block,
                    )
                expanded_parts.append(block_text)

            expanded_total_words = sum(_word_count(part) for part in expanded_parts)
            logger.info(
                "Job %s: sub-etapa expand completada: %d bloque(s), %d palabras (objetivo ~%d).",
                resolved_job_id,
                len(expanded_parts),
                expanded_total_words,
                target_words,
            )

            raw_draft = "\n\n".join(part for part in expanded_parts if part)
            source = SourceDocument(
                source_type="original",
                source_id=f"orig_{resolved_job_id}",
                url=None,
                title=outline.title,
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
            draft_chunks = [
                (part, block.chapter_title)
                for part, block in zip(expanded_parts, blocks)
                if part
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
            polish_resp = _track(
                provider.generate(
                    system=polish_prompt,
                    prompt="Return the polished spoken-word narration.",
                    temperature=temperature,
                    max_tokens=_estimate_max_tokens(chunk_target_words, is_json=False, configured=configured_max_tokens),
                )
            )
            polished_text = str(polish_resp.content).strip()
            output_words = _word_count(polished_text)
            reference_words = (
                min(input_words, chunk_target_words)
                if (test_mode and effective_source_type == "reddit")
                else input_words
            )
            if not polished_text or (
                reference_words > 0 and output_words < reference_words * (1.0 - MAX_WORD_LOSS_RATIO)
            ):
                loss_pct = (1.0 - (output_words / reference_words)) * 100.0 if reference_words > 0 else 100.0
                logger.warning(
                    "Job %s: oral_polish bloque %d/%d perdió %.1f%% de palabras (%d -> %d); "
                    "se conserva el texto expandido para evitar compresión excesiva.",
                    resolved_job_id,
                    idx,
                    total_chunks,
                    loss_pct,
                    reference_words,
                    output_words,
                )
                final_polished = chunk_text
            else:
                final_polished = polished_text
            polished_chunks.append((final_polished, chapter_hint))

        polish_input_total_words = sum(_word_count(chunk_text) for chunk_text, _ in draft_chunks)
        polished_total_words = sum(_word_count(text) for text, _ in polished_chunks)
        logger.info(
            "Job %s: sub-etapa oral_polish completada: %d bloque(s), %d palabras (entrada: %d).",
            resolved_job_id,
            len(polished_chunks),
            polished_total_words,
            polish_input_total_words,
        )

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
            logger.info(
                "Job %s: segmentando escenas (%d/%d, rango %d-%d)...",
                resolved_job_id,
                idx,
                len(polished_chunks),
                min_sc,
                max_sc,
            )
            seg_input_words = _word_count(polished_part)
            part_words = max(90, seg_input_words)
            segment_resp = _track(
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
            seg_output_words = sum(_word_count(scene.narration_text) for scene in chunk_script.scenes)
            if seg_input_words > 0 and seg_output_words < seg_input_words * (1.0 - MAX_WORD_LOSS_RATIO):
                loss_pct = (1.0 - (seg_output_words / seg_input_words)) * 100.0
                logger.warning(
                    "Job %s: scene_segmentation bloque %d/%d perdió %.1f%% de palabras respecto a su entrada (%d -> %d).",
                    resolved_job_id,
                    idx,
                    len(polished_chunks),
                    loss_pct,
                    seg_input_words,
                    seg_output_words,
                )
            chunk_results.append((chunk_script, chapter_hint))

        segmented_total_words = sum(
            _word_count(scene.narration_text)
            for chunk_script, _ in chunk_results
            for scene in chunk_script.scenes
        )
        logger.info(
            "Job %s: sub-etapa scene_segmentation completada: %d bloque(s), %d escena(s), %d palabras (entrada: %d).",
            resolved_job_id,
            len(chunk_results),
            sum(len(chunk_script.scenes) for chunk_script, _ in chunk_results),
            segmented_total_words,
            polished_total_words,
        )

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
        script = ScriptDocument.model_validate(script_payload)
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
