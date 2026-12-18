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
    ScriptDocument,
    SourceDocument,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse, OpenAICompatibleLLM
from src.sources.reddit import fetch_next_reddit_story
from src.utils import generate_job_id, get_logger

SOURCE_FILENAME = "01_source.json"
SCRIPT_FILENAME = "02_script.json"

PROMPT_OUTLINE = "original_outline.md"
PROMPT_EXPAND = "original_expand_block.md"
PROMPT_POLISH = "oral_polish.md"
PROMPT_SEGMENT = "scene_segmentation.md"

WORDS_PER_SECOND = 2.5
TEST_MODE_TARGET_WORDS = 105
TEST_MODE_TARGET_DURATION_SEC = 40
NORMAL_ORIGINAL_MIN_WORDS = 3000
TARGET_WORDS_PER_BLOCK = 750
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


def _compute_original_targets(channel_cfg: ChannelConfig, test_mode: bool) -> tuple[int, int, int]:
    """Devuelve `(target_words, num_blocks, target_duration_sec)`."""
    if test_mode:
        return TEST_MODE_TARGET_WORDS, 1, TEST_MODE_TARGET_DURATION_SEC
    target_words = max(channel_cfg.source.min_words, NORMAL_ORIGINAL_MIN_WORDS)
    num_blocks = max(3, min(10, round(target_words / TARGET_WORDS_PER_BLOCK)))
    target_duration_sec = max(60, round(target_words / WORDS_PER_SECOND))
    return target_words, num_blocks, target_duration_sec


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

    provider = llm or OpenAICompatibleLLM(model=channel_cfg.llm.model)

    def _track(response: LLMResponse) -> LLMResponse:
        nonlocal total_input_tokens, total_output_tokens, total_cost_usd
        total_input_tokens += response.input_tokens
        total_output_tokens += response.output_tokens
        total_cost_usd += response.estimated_cost_usd
        return response

    try:
        if channel_cfg.source.type == "reddit":
            source = None if force else _try_load_valid_source(source_path)
            if source is None:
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
            else:
                target_words = max(1, len(source.raw_text.split()))
                target_duration_sec = max(30, round(target_words / WORDS_PER_SECOND))

            raw_text_for_polish = source.raw_text
        else:
            target_words, num_blocks, target_duration_sec = _compute_original_targets(channel_cfg, test_mode)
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
                    )
                )
                expanded_parts.append(str(block_resp.content).strip())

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
            raw_text_for_polish = raw_draft

        polish_prompt = _render_prompt(
            prompts_root,
            PROMPT_POLISH,
            language=channel_cfg.language,
            title=source.title,
            target_words=target_words,
            source_text=raw_text_for_polish,
        )
        logger.info("Job %s: aplicando pulido oral...", resolved_job_id)
        polish_resp = _track(
            provider.generate(
                system=polish_prompt,
                prompt="Return the polished spoken-word narration.",
                temperature=temperature,
            )
        )
        polished_text = str(polish_resp.content).strip()

        segment_prompt = _render_prompt(
            prompts_root,
            PROMPT_SEGMENT,
            job_id=resolved_job_id,
            channel_id=channel_cfg.channel_id,
            title=source.title,
            language=channel_cfg.language,
            target_duration_sec=target_duration_sec,
            polished_text=polished_text,
        )
        logger.info("Job %s: segmentando escenas...", resolved_job_id)
        segment_resp = _track(
            provider.generate(
                system=segment_prompt,
                prompt="Return the segmented ScriptDocument JSON.",
                json_schema=ScriptDocument,
                temperature=min(temperature, 0.4),
            )
        )
        raw_script = segment_resp.content
        assert isinstance(raw_script, ScriptDocument)

        script_payload = raw_script.model_dump()
        script_payload.update(
            {
                "job_id": resolved_job_id,
                "channel_id": channel_cfg.channel_id,
                "language": channel_cfg.language,
                "target_duration_sec": target_duration_sec,
            }
        )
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

        logger.info(
            "Etapa 01 completada: job=%s, escenas=%d, tokens_in=%d, tokens_out=%d, costo=$%.6f",
            resolved_job_id,
            len(script.scenes),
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
