"""Tests de integración (con LLM mockeado) para `src/stages/01_script.py` y CLI `script`."""

from __future__ import annotations

import importlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from src.cli import app
from src.db import get_job, is_source_processed
from src.models import (
    AudioConfig,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptDocument,
    SourceConfig,
    SourceDocument,
    TTSConfig,
    VisualConfig,
    load_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
stage_script = importlib.import_module("src.stages.01_script")


class FakeLLM(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "prompt": prompt,
                "json_schema": json_schema,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        assert self._responses, "FakeLLM recibió más llamadas de las esperadas."
        return self._responses.pop(0)


def _sample_script(job_id: str, channel_id: str, title: str = "The Quiet Signal") -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id=channel_id,
        title=title,
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Signal",
                narration_text="At three in the morning, the dead radio clicked on.",
                visual_prompt="Dusty vintage radio glowing softly in a dark wooden room, cinematic lighting",
                mood="mysterious",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=2,
                narration_text="A calm voice read my own name from across the bay.",
                visual_prompt="Foggy harbor at night seen through a rain-streaked window, eerie blue tones",
                mood="tense",
                pause_after_ms=900,
            ),
        ],
    )


def _reddit_channel() -> ChannelConfig:
    return ChannelConfig(
        channel_id="reddit_en",
        name="Reddit EN",
        language="en",
        niche="mystery",
        source=SourceConfig(type="reddit", subreddits=["shortstories"], min_score=50, min_words=100),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.7),
        tts=TTSConfig(provider="openai", voice="alloy"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720"),
        packaging=PackagingConfig(thumbnail_template="tpl.png", brand_colors=["#111111"]),
    )


def test_required_prompt_files_exist() -> None:
    for name in (
        "original_outline.md",
        "original_expand_block.md",
        "original_expand_continue.md",
        "oral_polish.md",
        "scene_segmentation.md",
    ):
        path = PROMPTS_DIR / name
        assert path.is_file(), f"Falta {path}"
        assert path.read_text(encoding="utf-8").strip()


def test_original_test_mode_and_idempotency(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    outline = stage_script.StoryOutline(
        title="The Quiet Signal",
        premise="A coastal keeper hears his own voice on a dead radio.",
        characters=["Mara - radio operator"],
        blocks=[
            stage_script.OutlineBlock(
                block_index=1,
                chapter_title="The Signal",
                summary="The dead radio turns on during a storm.",
                key_beats=["Radio clicks on", "Voice speaks her name"],
            ),
            stage_script.OutlineBlock(
                block_index=2,
                chapter_title="Ignored in test mode",
                summary="Should be skipped in test_mode.",
                key_beats=["Never called"],
            ),
        ],
        final_twist="It was her own recording from ten years earlier.",
    )
    script_doc = _sample_script("20261218_001", "demo_en")

    fake_llm = FakeLLM(
        [
            LLMResponse(content=outline, input_tokens=100, output_tokens=80, model="mock", estimated_cost_usd=0.001),
            LLMResponse(
                content=" ".join(["draft"] * 90),
                input_tokens=120,
                output_tokens=110,
                model="mock",
                estimated_cost_usd=0.002,
            ),
            LLMResponse(
                content=" ".join(["polished"] * 90),
                input_tokens=140,
                output_tokens=100,
                model="mock",
                estimated_cost_usd=0.0015,
            ),
            LLMResponse(content=script_doc, input_tokens=160, output_tokens=150, model="mock", estimated_cost_usd=0.0025),
        ]
    )

    result = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261218_001",
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert result.skipped is False
    assert len(fake_llm.calls) == 4  # outline + 1 block + polish + segment
    assert result.script.target_duration_sec == 40
    assert result.input_tokens == 520
    assert result.output_tokens == 440
    assert result.estimated_cost_usd == 0.007
    assert load_json_model(SourceDocument, result.source_path).source_type == "original"
    assert load_json_model(ScriptDocument, result.script_path) == script_doc
    assert is_source_processed("original", "orig_20261218_001", "demo_en", db_path=db_path)

    job = get_job("20261218_001", db_path=db_path)
    assert job is not None
    assert job["status"] == "completed"
    assert job["test_mode"] is True
    assert job["estimated_cost_usd"] == 0.007

    # Segunda ejecución sin --force: idempotente, 0 llamadas al LLM
    idle_llm = FakeLLM([])
    second = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261218_001",
        test_mode=True,
        force=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=idle_llm,
    )
    assert second.skipped is True
    assert len(idle_llm.calls) == 0

    # Tercera ejecución con --force: regenera y acumula costo
    force_llm = FakeLLM(
        [
            LLMResponse(content=outline, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.001),
            LLMResponse(
                content=" ".join(["draftv2"] * 90),
                input_tokens=10,
                output_tokens=10,
                model="mock",
                estimated_cost_usd=0.001,
            ),
            LLMResponse(
                content=" ".join(["polishedv2"] * 90),
                input_tokens=10,
                output_tokens=10,
                model="mock",
                estimated_cost_usd=0.001,
            ),
            LLMResponse(content=script_doc, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.001),
        ]
    )
    forced = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261218_001",
        test_mode=True,
        force=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=force_llm,
    )
    assert forced.skipped is False
    assert len(force_llm.calls) == 4
    job_after = get_job("20261218_001", db_path=db_path)
    assert job_after is not None
    assert job_after["estimated_cost_usd"] == 0.011


def test_reddit_flow(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    source = SourceDocument(
        source_type="reddit",
        source_id="t3_xyz",
        url="https://www.reddit.com/r/shortstories/comments/xyz/story/",
        title="The Basement Door",
        raw_text=" ".join(["word"] * 120),
        subreddit="shortstories",
        score=500,
        fetched_at=datetime(2026, 12, 18, tzinfo=timezone.utc),
    )
    script_doc = _sample_script("20261218_002", "reddit_en", title="The Basement Door")

    fake_llm = FakeLLM(
        [
            LLMResponse(content="Polished reddit story.", input_tokens=50, output_tokens=60, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=script_doc, input_tokens=70, output_tokens=80, model="mock", estimated_cost_usd=0.002),
        ]
    )

    result = stage_script.run_script_stage(
        _reddit_channel(),
        job_id="20261218_002",
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
        reddit_fetcher=lambda *args, **kwargs: source,
    )

    assert len(fake_llm.calls) == 2  # polish + segment
    assert result.source_path.is_file()
    assert result.script_path.is_file()
    assert is_source_processed("reddit", "t3_xyz", "reddit_en", db_path=db_path)


def test_cli_script_command_accepts_job_flag(tmp_path: Path) -> None:
    fake_result = stage_script.ScriptStageResult(
        job_id="20261218_099",
        script=_sample_script("20261218_099", "demo_en"),
        script_path=tmp_path / "02_script.json",
        source_path=tmp_path / "01_source.json",
        skipped=False,
        input_tokens=10,
        output_tokens=20,
        estimated_cost_usd=0.0001,
    )

    runner = CliRunner()
    with patch.object(stage_script, "run_script_stage", return_value=fake_result) as mocked:
        res = runner.invoke(app, ["script", "--channel", "demo_en", "--job", "20261218_099", "--test-mode"])

    assert res.exit_code == 0, res.output
    assert "Guion generado" in res.output
    mocked.assert_called_once()
    assert mocked.call_args.kwargs["job_id"] == "20261218_099"
    assert mocked.call_args.kwargs["test_mode"] is True


def test_original_long_form_uses_script_config_and_chunks_polish_and_segment(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    assert stage_script._compute_original_targets(channel_cfg, test_mode=True) == (105, 1, 40)

    target_words, num_blocks, target_duration_sec = stage_script._compute_original_targets(channel_cfg, test_mode=False)
    assert target_words == 2350
    assert num_blocks == 8
    assert target_duration_sec == 900

    blocks = [
        stage_script.OutlineBlock(
            block_index=i,
            chapter_title=f"Chapter {i}",
            summary=f"Summary {i}",
            key_beats=[f"Beat {i}A", f"Beat {i}B"],
        )
        for i in range(1, 9)
    ]
    outline = stage_script.StoryOutline(
        title="The Fifteen-Minute Mystery",
        premise="A long-form coastal mystery.",
        characters=["Mara - archivist"],
        blocks=blocks,
        final_twist="The archive was built to hide a second lighthouse.",
    )

    responses: list[LLMResponse] = [
        LLMResponse(content=outline, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.0),
    ]
    # 8 expand calls (~300 words each)
    for i in range(1, 9):
        responses.append(
            LLMResponse(
                content=" ".join([f"draft{i}"] * 300),
                input_tokens=50,
                output_tokens=100,
                model="mock",
                estimated_cost_usd=0.0,
            )
        )
    # 8 polish calls (~300 words each)
    for i in range(1, 9):
        responses.append(
            LLMResponse(
                content=" ".join([f"polished{i}"] * 300),
                input_tokens=50,
                output_tokens=100,
                model="mock",
                estimated_cost_usd=0.0,
            )
        )
    # 8 segment calls (each returning 3 scenes numbered 1..3 without chapter_title on first scene)
    for i in range(1, 9):
        chunk_doc = ScriptDocument(
            job_id="20261218_050",
            channel_id="demo_en",
            title="The Fifteen-Minute Mystery",
            language="en",
            target_duration_sec=900,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title=None,
                    narration_text=" ".join([f"scene{i}a"] * 100),
                    visual_prompt="Moody lighthouse corridor, cinematic lighting",
                    mood="mysterious",
                ),
                Scene(
                    scene_id=2,
                    chapter_title=None,
                    narration_text=" ".join([f"scene{i}b"] * 100),
                    visual_prompt="Rain hitting a stone cliff at night",
                    mood="tense",
                ),
                Scene(
                    scene_id=3,
                    chapter_title=None,
                    narration_text=" ".join([f"scene{i}c"] * 100),
                    visual_prompt="Lantern glowing over wet cobblestones",
                    mood="eerie",
                ),
            ],
        )
        responses.append(
            LLMResponse(content=chunk_doc, input_tokens=50, output_tokens=120, model="mock", estimated_cost_usd=0.0)
        )

    fake_llm = FakeLLM(responses)
    result = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261218_050",
        test_mode=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 25  # 1 outline + 8 expand + 8 polish + 8 segment
    assert all((call["max_tokens"] or 0) >= 4096 for call in fake_llm.calls)
    assert result.script.target_duration_sec == 900
    assert [s.scene_id for s in result.script.scenes] == list(range(1, 25))
    for block_idx in range(8):
        assert result.script.scenes[block_idx * 3].chapter_title == f"Chapter {block_idx + 1}"
    assert sum(len(s.narration_text.split()) for s in result.script.scenes) == 2400


def _capture_stage_logs(caplog: pytest.LogCaptureFixture) -> logging.Logger:
    logger = logging.getLogger(stage_script.__name__)
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=stage_script.__name__)
    return logger


def test_expand_short_block_retries_once_and_logs_substage_word_counts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    outline = stage_script.StoryOutline(
        title="Short Block Story",
        premise="A coastal keeper finds an unlogged tape.",
        characters=["Mara - radio operator"],
        blocks=[
            stage_script.OutlineBlock(
                block_index=1,
                chapter_title="The Tape",
                summary="Mara finds a dusty reel.",
                key_beats=["Finds reel", "Presses play"],
            )
        ],
        final_twist="The voice is hers.",
    )
    script_doc = _sample_script("20261218_060", "demo_en", title="Short Block Story")

    # Initial expand is 40 words (< 75% of 105 = 79); retry adds 20 words (still < 79, must NOT retry twice).
    initial_draft = " ".join(["initial"] * 40)
    continuation = " ".join(["continued"] * 20)
    polished = " ".join(["polished"] * 60)

    fake_llm = FakeLLM(
        [
            LLMResponse(content=outline, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=initial_draft, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=continuation, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=polished, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=script_doc, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
        ]
    )

    logger = _capture_stage_logs(caplog)
    try:
        result = stage_script.run_script_stage(
            channel_cfg,
            job_id="20261218_060",
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
        )
    finally:
        logger.removeHandler(caplog.handler)

    assert len(fake_llm.calls) == 5  # outline + expand + 1 retry + polish + segment
    assert "Continuation Rules" in str(fake_llm.calls[2]["system"])
    saved_source = load_json_model(SourceDocument, result.source_path)
    assert "initial" in saved_source.raw_text
    assert "continued" in saved_source.raw_text
    assert len(saved_source.raw_text.split()) == 60

    messages = [record.getMessage() for record in caplog.records]
    assert any("sub-etapa expand completada" in msg and "60 palabras" in msg for msg in messages)
    assert any("sub-etapa oral_polish completada" in msg and "60 palabras" in msg for msg in messages)
    assert any("sub-etapa scene_segmentation completada" in msg for msg in messages)


def test_oral_polish_excessive_compression_warns_and_preserves_expanded(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    outline = stage_script.StoryOutline(
        title="Compression Guard",
        premise="A test for polish anti-compression.",
        characters=["Mara - archivist"],
        blocks=[
            stage_script.OutlineBlock(
                block_index=1,
                chapter_title="Archive",
                summary="Mara opens the vault.",
                key_beats=["Unlocks door", "Reads ledger"],
            )
        ],
        final_twist="The ledger is blank.",
    )
    expanded_text = " ".join(["expandedtoken"] * 100)
    over_compressed_polish = " ".join(["shorttoken"] * 30)  # 70% loss (> 20%)
    script_doc = ScriptDocument(
        job_id="20261218_061",
        channel_id="demo_en",
        title="Compression Guard",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Archive",
                narration_text=" ".join(["narration"] * 95),
                visual_prompt="Dark stone archive vault, moody lantern light",
                mood="mysterious",
            )
        ],
    )

    fake_llm = FakeLLM(
        [
            LLMResponse(content=outline, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=expanded_text, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(
                content=over_compressed_polish,
                input_tokens=10,
                output_tokens=10,
                model="mock",
                estimated_cost_usd=0.0,
            ),
            LLMResponse(content=script_doc, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
        ]
    )

    logger = _capture_stage_logs(caplog)
    try:
        stage_script.run_script_stage(
            channel_cfg,
            job_id="20261218_061",
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
        )
    finally:
        logger.removeHandler(caplog.handler)

    segment_system_prompt = str(fake_llm.calls[3]["system"])
    assert "expandedtoken" in segment_system_prompt
    assert "shorttoken" not in segment_system_prompt

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("oral_polish" in msg and "conserva el texto expandido" in msg for msg in warnings)


def test_scene_segmentation_word_loss_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    outline = stage_script.StoryOutline(
        title="Segmentation Loss",
        premise="A test for segmentation warning.",
        characters=["Mara - archivist"],
        blocks=[
            stage_script.OutlineBlock(
                block_index=1,
                chapter_title="Archive",
                summary="Mara opens the vault.",
                key_beats=["Unlocks door", "Reads ledger"],
            )
        ],
        final_twist="The ledger is blank.",
    )
    expanded_text = " ".join(["expanded"] * 100)
    polished_text = " ".join(["polished"] * 100)
    # Only 20 words returned by segmentation -> 80% loss (> 20%)
    short_script_doc = ScriptDocument(
        job_id="20261218_062",
        channel_id="demo_en",
        title="Segmentation Loss",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Archive",
                narration_text=" ".join(["short"] * 20),
                visual_prompt="Dark stone archive vault, moody lantern light",
                mood="mysterious",
            )
        ],
    )

    fake_llm = FakeLLM(
        [
            LLMResponse(content=outline, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=expanded_text, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=polished_text, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=short_script_doc, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
        ]
    )

    logger = _capture_stage_logs(caplog)
    try:
        stage_script.run_script_stage(
            channel_cfg,
            job_id="20261218_062",
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
        )
    finally:
        logger.removeHandler(caplog.handler)

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("scene_segmentation" in msg and "perdió" in msg for msg in warnings)
