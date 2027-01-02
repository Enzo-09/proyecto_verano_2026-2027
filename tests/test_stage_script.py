"""Tests unitarios y de integración (con LLM mockeado) para `src/stages/01_script.py` y CLI `script`."""

from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from pydantic import BaseModel
from typer.testing import CliRunner

from src.cli import app
from src.db import get_job, is_source_processed
from src.models import (
    AudioConfig,
    BlockWriterOutput,
    BlocksProgressDocument,
    BlueprintBlock,
    ChannelConfig,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    LLMConfig,
    PackagingConfig,
    Scene,
    SceneRegenerationOutput,
    ScriptBlueprint,
    ScriptConfig,
    ScriptDocument,
    ScriptQAIssue,
    ScriptQAReport,
    SourceConfig,
    SourceDocument,
    TTSConfig,
    VisualConfig,
    load_json_model,
    save_json_model,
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


def _sample_historical_card() -> HistoricalCard:
    return HistoricalCard(
        exact_period="1845",
        thumbnail_date_label="1845",
        specific_location="Greenhithe docks and Victoria Strait, Canadian Arctic",
        verifiable_facts=[
            "HMS Erebus and HMS Terror departed Greenhithe on 19 May 1845.",
            "129 officers and men sailed under Sir John Franklin.",
            "Captain Francis Crozier commanded HMS Terror.",
            "Both ships were trapped in pack ice off King William Island in September 1846.",
            "The crews deserted the vessels in April 1848.",
        ],
        period_material_vocabulary=[
            "wooden ship hulls",
            "hemp rigging",
            "brass sextants",
            "tallow candles",
            "oil lamps",
            "tin provision cans",
        ],
        anachronisms_to_avoid=[
            "radio transmitter",
            "electric flashlight",
            "plastic",
            "carved parchment",
        ],
    )


def _sample_blueprint(num_blocks: int = 2, tone_profile: str = "investigative_documentary") -> ScriptBlueprint:
    purposes = [
        "hook_paradox",
        "setting_scene",
        "rising_detail",
        "turning_point",
        "aftermath",
        "reflection_outro",
    ]
    blocks = [
        BlueprintBlock(
            block_index=i,
            title=f"Franklin Voyage Stage {i}",
            target_words=100,
            purpose=purposes[(i - 1) % len(purposes)],
            beats=[f"Concrete beat {i}A", f"Concrete beat {i}B"],
            do_not_reveal_yet=[f"Later reveal {i}"] if i < num_blocks else [],
        )
        for i in range(1, num_blocks + 1)
    ]
    return ScriptBlueprint(
        working_topic="The Lost Arctic Expedition of 1845",
        era_and_setting="Greenhithe docks and the Canadian Arctic, May 1845",
        core_angle="How two reinforced Royal Navy vessels vanished despite unprecedented preparation.",
        tone_profile=tone_profile,
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(
                    name="Sir John Franklin",
                    type="person",
                    verified_role_or_detail="Royal Navy officer and commander of the 1845 expedition",
                ),
                FactSheetEntity(
                    name="HMS Erebus",
                    type="ship",
                    verified_role_or_detail="Flagship bomb vessel reinforced for polar ice",
                ),
                FactSheetEntity(
                    name="HMS Terror",
                    type="ship",
                    verified_role_or_detail="Second bomb vessel commanded by Captain Francis Crozier",
                ),
            ],
            key_dates=[
                FactSheetDate(date="19 May 1845", event="HMS Erebus and HMS Terror depart Greenhithe, England.")
            ],
            confirmed_facts=[
                "129 officers and men sailed aboard HMS Erebus and HMS Terror on 19 May 1845.",
                "James Fitzjames served as Commander of HMS Erebus under Sir John Franklin.",
            ],
            disputed_or_unknown=[
                "Exact sequence of events after the ships were deserted in April 1848."
            ],
        ),
        visual_anchors=[
            "Timber hulls of HMS Erebus and HMS Terror moored in mist at Greenhithe in 1845",
            "Brass sextant and Admiralty charts spread on a wooden cabin table by oil lamp",
            "Pack ice ridges stretching across Victoria Strait under pale twilight",
            "Stone cairn on King William Island beneath a low grey sky",
            "Snow-covered wooden ship deck with frost on hemp rigging",
            "Historic nautical logbook resting beside a tallow candle",
        ],
        blocks=blocks,
    )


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


def test_required_prompt_files_and_placeholders_exist() -> None:
    expected = {
        "01_fact_check.md": ["{{channel_name}}", "{{channel_mode}}", "{{topic}}", "{{language}}"],
        "01a_outline.md": [
            "{{channel_name}}",
            "{{channel_mode}}",
            "{{target_minutes}}",
            "{{topic}}",
            "{{language}}",
            "{{historical_card_json}}",
        ],
        "01b_block_writer.md": [
            "{{block_index}}",
            "{{total_blocks}}",
            "{{channel_name}}",
            "{{channel_mode}}",
            "{{language}}",
            "{{rolling_summary}}",
            "{{active_props_and_setting}}",
            "{{last_120_words}}",
            "{{used_facts_and_quotes}}",
            "{{current_block_json}}",
            "{{historical_card_json}}",
            "{{fact_sheet_json}}",
            "{{target_words}}",
        ],
        "01c_script_qa.md": [
            "{{channel_mode}}",
            "{{language}}",
            "{{historical_card_json}}",
            "{{fact_sheet_json}}",
            "{{assembled_blocks_json}}",
        ],
    }
    for name, placeholders in expected.items():
        path = PROMPTS_DIR / name
        assert path.is_file(), f"Falta {path}"
        content = path.read_text(encoding="utf-8")
        for token in placeholders:
            assert token in content, f"Falta placeholder {token} en {name}"


def test_channel_configs_define_explicit_channel_mode_and_language() -> None:
    bedtime_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")
    assert bedtime_cfg.channel_mode == "sleep_history"
    assert bedtime_cfg.language == "en"

    uncharted_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    assert uncharted_cfg.channel_mode == "archive_documentary"
    assert uncharted_cfg.language == "en"

    misterio_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "misterio_es.yaml")
    assert misterio_cfg.channel_mode == "archive_documentary"
    assert misterio_cfg.language == "es"

    demo_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    assert demo_cfg.channel_mode == "archive_documentary"
    assert demo_cfg.language == "en"


def test_original_test_mode_three_steps_and_idempotency(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    card = _sample_historical_card()
    blueprint = _sample_blueprint(num_blocks=2)
    block1 = BlockWriterOutput(
        narration_text=(
            "On 19 May 1845, HMS Erebus and HMS Terror slipped away from Greenhithe under Sir John Franklin. "
            "Brass instruments gleamed beside Admiralty charts as tidewater carried both reinforced hulls toward open sea."
        ),
        updated_rolling_summary="HMS Erebus and HMS Terror depart Greenhithe on 19 May 1845 under Sir John Franklin.",
        updated_active_props_and_setting="Greenhithe docks, morning mist, oil lamp and brass sextant, Franklin and crew.",
        new_facts_or_names_introduced=["19 May 1845", "HMS Erebus", "HMS Terror", "Sir John Franklin"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    fake_llm = FakeLLM(
        [
            LLMResponse(content=card, input_tokens=40, output_tokens=50, model="mock", estimated_cost_usd=0.0005),
            LLMResponse(content=blueprint, input_tokens=100, output_tokens=80, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=block1, input_tokens=120, output_tokens=110, model="mock", estimated_cost_usd=0.002),
            LLMResponse(content=qa_pass, input_tokens=140, output_tokens=60, model="mock", estimated_cost_usd=0.0015),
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
    assert len(fake_llm.calls) == 5  # historical_card + blueprint + 1 block (test_mode) + QA + preflight QA
    assert result.script.target_duration_sec == 40
    assert result.input_tokens == 400
    assert result.output_tokens == 300
    assert result.estimated_cost_usd == 0.005
    assert result.historical_card_path is not None and result.historical_card_path.is_file()
    assert result.blueprint_path is not None and result.blueprint_path.is_file()
    assert result.qa_report_path is not None and result.qa_report_path.is_file()

    saved_card = load_json_model(HistoricalCard, result.historical_card_path)
    assert saved_card.exact_period == "1845"
    assert saved_card.thumbnail_date_label == "1845"
    saved_bp = load_json_model(ScriptBlueprint, result.blueprint_path)
    assert len(saved_bp.blocks) == 1
    saved_qa_raw = json.loads(result.qa_report_path.read_text(encoding="utf-8"))
    assert saved_qa_raw["pass"] is True
    assert saved_qa_raw["severity"] == "none"

    assert load_json_model(SourceDocument, result.source_path).source_type == "original"
    assert load_json_model(ScriptDocument, result.script_path) == result.script
    assert is_source_processed("original", "orig_20261218_001", "demo_en", db_path=db_path)

    job = get_job("20261218_001", db_path=db_path)
    assert job is not None
    assert job["status"] == "completed"
    assert job["test_mode"] is True
    assert job["estimated_cost_usd"] == 0.005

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
            LLMResponse(content=card, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=blueprint, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=block1, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=qa_pass, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.001),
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
    assert len(force_llm.calls) == 5
    job_after = get_job("20261218_001", db_path=db_path)
    assert job_after is not None
    assert job_after["estimated_cost_usd"] == 0.009


def test_continuity_handoff_passes_rolling_state_and_exact_120_words_and_resumes(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    # This unit test exercises 2-block continuity resume without triggering the long-form word-count gate.
    channel_cfg = channel_cfg.model_copy(update={"script": ScriptConfig()})
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_010"
    run_dir = runs_dir / job_id

    blueprint = _sample_blueprint(num_blocks=2)
    block1_words = ["Franklin", *(f"alpha{i}" for i in range(2, 140)), "alpha140."]  # 140 words
    block1_text = " ".join(block1_words)
    expected_tail_120 = " ".join(block1_words[-120:])

    # Pre-seed Step 1 (blueprint) + Block 1 progress to verify incremental resume!
    save_json_model(blueprint, run_dir / stage_script.BLUEPRINT_FILENAME)
    save_json_model(
        BlocksProgressDocument(
            blocks=[
                GeneratedBlockRecord(
                    block_index=1,
                    title=blueprint.blocks[0].title,
                    purpose=blueprint.blocks[0].purpose,
                    narration_text=block1_text,
                    updated_rolling_summary="Summary after block 1 with brass oil lamp.",
                    updated_active_props_and_setting="Wooden cabin, night, brass oil lamp, Sir John Franklin.",
                    new_facts_or_names_introduced=["Sir John Franklin", "HMS Erebus"],
                )
            ]
        ),
        run_dir / stage_script.BLOCKS_PROGRESS_FILENAME,
    )

    block2_out = BlockWriterOutput(
        narration_text=" ".join(f"beta{i}" for i in range(1, 90))
        + " Sir John Franklin kept the Arctic expedition of HMS Erebus moving north.",
        updated_rolling_summary="Summary after block 2 continuing the voyage north.",
        updated_active_props_and_setting="Deck of HMS Erebus, dawn, frost on hemp lines, James Fitzjames.",
        new_facts_or_names_introduced=["James Fitzjames"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    # Only 2 LLM calls expected: Block 2 + QA (Blueprint and Block 1 resumed from disk!)
    fake_llm = FakeLLM(
        [
            LLMResponse(content=block2_out, input_tokens=100, output_tokens=90, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=qa_pass, input_tokens=120, output_tokens=40, model="mock", estimated_cost_usd=0.0),
        ]
    )

    result = stage_script.run_script_stage(
        channel_cfg,
        job_id=job_id,
        test_mode=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 3
    block2_system = str(fake_llm.calls[0]["system"])
    assert "Summary after block 1 with brass oil lamp." in block2_system
    assert "Wooden cabin, night, brass oil lamp, Sir John Franklin." in block2_system
    # Cero eco de contexto: nunca se inyectan las 120 palabras crudas de la escena anterior
    assert expected_tail_120 not in block2_system
    assert "alpha20 " not in block2_system
    assert "HMS Erebus" in block2_system
    assert "archive_documentary" in block2_system
    assert len(result.script.scenes) >= 2


def test_deterministic_qa_detects_cliches_and_ngram_overlap_and_regenerates_only_bad_block(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_020"

    card = _sample_historical_card()
    blueprint = _sample_blueprint(num_blocks=2, tone_profile="calm_sleep")
    shared_sentence = "warm clay lamps lit the quiet stone courtyard beside the cedar gate"
    block1_out = BlockWriterOutput(
        narration_text=(
            f"Evening settled across the old town while {shared_sentence}. "
            "Bakers banked their hearth embers and folded linen cloths for morning."
        ),
        updated_rolling_summary="Evening settles over the quiet stone courtyard.",
        updated_active_props_and_setting="Stone courtyard, dusk, warm clay oil lamps, quiet street.",
        new_facts_or_names_introduced=[],
    )
    # Block 2 has BOTH a banned AI cliché ("scent of decay") AND a 5-gram overlap with Block 1!
    block2_bad = BlockWriterOutput(
        narration_text=(
            f"Once again {shared_sentence} while the SCENT OF DECAY drifted through the silent arcade. "
            "A chill ran down his spine beside the archway."
        ),
        updated_rolling_summary="Bad draft with cliche and restart.",
        updated_active_props_and_setting="Stone courtyard, night, clay oil lamps.",
        new_facts_or_names_introduced=[],
    )
    # LLM QA returns "none", proving deterministic Python QA independently catches and escalates to blocker!
    qa_llm_clean = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    # Regenerated Block 2 fixes both issues cleanly
    block2_fixed = BlockWriterOutput(
        narration_text=(
            "Down the lane, a night watchman trimmed the wick of his clay oil lamp and checked the wooden latch. "
            "Cool river air moved gently over the terraced roofs as the neighborhood grew still. "
            "Far to the north, HMS Erebus rode quietly at anchor while Sir John Franklin slept."
        ),
        updated_rolling_summary="The watchman checks the lane as cool river air settles over the town.",
        updated_active_props_and_setting="Quiet lane, night, trimmed clay oil lamp, watchman.",
        new_facts_or_names_introduced=[],
    )
    qa_final_clean = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    fake_llm = FakeLLM(
        [
            LLMResponse(content=card, input_tokens=30, output_tokens=30, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=blueprint, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=block1_out, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=block2_bad, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.0),
            # El control inmediato de motivos sensoriales pide una reescritura, que vuelve a salir mal
            LLMResponse(content=block2_bad, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=qa_llm_clean, input_tokens=50, output_tokens=30, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=block2_fixed, input_tokens=50, output_tokens=50, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=qa_final_clean, input_tokens=50, output_tokens=30, model="mock", estimated_cost_usd=0.0),
        ]
    )

    result = stage_script.run_script_stage(
        channel_cfg,
        job_id=job_id,
        test_mode=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    # 1 historical_card + 1 blueprint + 2 blocks + 1 immediate rewrite + 1 QA + 1 selective regen (ONLY block 2)
    # + 1 final QA + 1 preflight QA = 9 calls
    assert len(fake_llm.calls) == 9
    regen_prompt = str(fake_llm.calls[6]["prompt"])
    assert "QA_FIX_INSTRUCTIONS" in regen_prompt
    assert "scent of decay" in regen_prompt.lower()
    assert "Write block 2 of 2" in regen_prompt

    full_narration = " ".join(scene.narration_text for scene in result.script.scenes)
    assert "scent of decay" not in full_narration.lower()
    assert "night watchman trimmed the wick" in full_narration
    assert result.qa_report_path is not None
    final_qa = load_json_model(ScriptQAReport, result.qa_report_path)
    assert final_qa.passed is True
    assert final_qa.severity == "none"


def test_qa_blocker_retries_at_most_once_per_block(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_021"

    card = _sample_historical_card()
    blueprint = _sample_blueprint(num_blocks=1)
    bad_block = BlockWriterOutput(
        narration_text="The silence was deafening inside the stone chamber of HMS Erebus, where Sir John Franklin waited.",
        updated_rolling_summary="Still contains cliche.",
        updated_active_props_and_setting="Stone chamber, tallow candle.",
        new_facts_or_names_introduced=[],
    )
    blocker_qa = ScriptQAReport(
        passed=False,
        severity="blocker",
        issues=[
            ScriptQAIssue(
                block_index=1,
                type="ai_cliche",
                quote="The silence was deafening",
                fix_instruction="Rewrite without cliches.",
            )
        ],
        blocks_to_regenerate=[1],
    )

    # Even if regenerated block STILL fails QA, stage must stop after 1 retry (total 6 calls, never infinite loop).
    fake_llm = FakeLLM(
        [
            LLMResponse(content=card, input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=blueprint, input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=bad_block, input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=blocker_qa, input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=bad_block, input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=blocker_qa, input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.0),
        ]
    )

    result = stage_script.run_script_stage(
        channel_cfg,
        job_id=job_id,
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 7
    assert result.qa_report_path is not None
    final_qa = load_json_model(ScriptQAReport, result.qa_report_path)
    assert final_qa.passed is False
    assert final_qa.severity == "blocker"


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

    assert len(fake_llm.calls) == 3  # polish + segment + preflight QA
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


def test_deterministic_helpers_unit() -> None:
    cliches = stage_script.detect_banned_cliches(
        "An Eerie Elongated Shadows stretched while drawing us closer to the truth of what happened "
        "that fateful day, leaving historians and scholars to wonder as we delve into darkness."
    )
    lowered = {c.lower() for c in cliches}
    assert "eerie elongated shadows" in lowered
    assert "drawing us closer to the truth" in lowered
    assert "that fateful day" in lowered
    assert "leaving historians and scholars to wonder" in lowered
    assert "delve" in lowered

    overlaps = stage_script.detect_ngram_overlaps(
        "The wooden hull creaked against the winter ice floes near King William Island.",
        "Against the winter ice floes near King William Island, the crew watched quietly.",
    )
    assert overlaps
    assert "against the winter ice floes" in overlaps[0]


def test_anti_repetition_memory_and_sentence_deduplication_over_078() -> None:
    block1 = GeneratedBlockRecord(
        block_index=1,
        title="Opening",
        purpose="hook_paradox",
        narration_text=(
            'At dawn the telegraph clerk logged "All well at Victory Point" in the ledger. '
            "No vessel ever sighted the two hulls again after the pack ice closed."
        ),
        updated_rolling_summary="Opening at Victory Point.",
        updated_active_props_and_setting="Ice ridge, dawn, brass compass.",
        new_facts_or_names_introduced=["Victory Point", "1848"],
    )
    memory = stage_script.build_used_facts_and_quotes_memory([block1])
    assert "Victory Point" in memory
    assert "All well at Victory Point" in memory
    assert "No vessel ever sighted the two hulls again" in memory

    # Block 2 repeats block 1's closing sentence almost word for word (ratio > 0.78)
    block2 = GeneratedBlockRecord(
        block_index=2,
        title="Search",
        purpose="setting_scene",
        narration_text=(
            "Admiralty search sloops entered Lancaster Sound the following summer. "
            "No vessel ever sighted the two hulls again after the pack ice closed!"
        ),
        updated_rolling_summary="Search sloops enter Lancaster Sound.",
        updated_active_props_and_setting="Lancaster Sound, summer fog.",
        new_facts_or_names_introduced=["Lancaster Sound"],
    )

    dups = stage_script.detect_duplicate_sentences([block1, block2])
    assert len(dups) == 1
    assert dups[0][0] == 2
    assert dups[0][2] == 1
    assert dups[0][3] > 0.78

    cleaned, removed_count = stage_script.deduplicate_blocks([block1, block2])
    assert removed_count == 1
    assert "No vessel ever sighted" in cleaned[0].narration_text
    assert "No vessel ever sighted" not in cleaned[1].narration_text
    assert "Admiralty search sloops entered Lancaster Sound" in cleaned[1].narration_text


def test_sleep_history_meta_phrases_and_anachronisms_caught_by_deterministic_qa() -> None:
    card = HistoricalCard(
        exact_period="3rd Century BC",
        thumbnail_date_label="3RD CENTURY BC",
        specific_location="Alexandria, Ptolemaic Egypt",
        verifiable_facts=[
            "The Royal Library of Alexandria collected papyrus scrolls from across the Mediterranean."
        ],
        period_material_vocabulary=["papyrus scrolls", "clay oil lamps", "reed pens"],
        anachronisms_to_avoid=["carved parchment", "electric lights"],
    )
    block = GeneratedBlockRecord(
        block_index=1,
        title="Evening in the Library",
        purpose="setting_scene",
        narration_text=(
            "Some sources suggesting the main hall held thousands of shelves, though the exact layout remains unclear. "
            "A scribe sets down carved parchment beside the warm clay oil lamps."
        ),
        updated_rolling_summary="Scribe in Alexandria library.",
        updated_active_props_and_setting="Alexandria colonnade, dusk, clay oil lamps.",
        new_facts_or_names_introduced=["Alexandria"],
    )

    sleep_issues = stage_script.run_deterministic_qa(
        [block],
        channel_mode="sleep_history",
        historical_card=card,
    )
    issue_types = {(issue.type, issue.quote.lower()) for issue in sleep_issues}
    assert ("tone_mismatch", "some sources suggesting") in issue_types
    assert ("tone_mismatch", "remains unclear") in issue_types
    assert ("prop_contradiction", "carved parchment") in issue_types

    # In archive_documentary, meta-historical phrases are not flagged as sleep tone_mismatch,
    # while anachronisms still are.
    doc_issues = stage_script.run_deterministic_qa(
        [block],
        channel_mode="archive_documentary",
        historical_card=card,
    )
    doc_types = {(issue.type, issue.quote.lower()) for issue in doc_issues}
    assert ("tone_mismatch", "remains unclear") not in doc_types
    assert ("prop_contradiction", "carved parchment") in doc_types


def test_preflight_qa_cleans_script_and_writes_separate_report(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    source = SourceDocument(
        source_type="reddit",
        source_id="t3_preflight_ok",
        url="https://www.reddit.com/r/shortstories/comments/preflight_ok/story/",
        title="The Lead Vessel",
        raw_text=" ".join(["word"] * 120),
        subreddit="shortstories",
        score=200,
        fetched_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    original_script = ScriptDocument(
        job_id="20261222_pf_ok",
        channel_id="reddit_en",
        title="The Lead Vessel",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Opening",
                narration_text="Dr. John inspected the heavy lead box while Prof. Evans watched.",
                visual_prompt="Wooden desk with heavy metal box",
                mood="mysterious",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=2,
                chapter_title="Ending",
                narration_text="St. Jude church bells echoed over the silent harbor.",
                visual_prompt="Quiet stone harbor at twilight",
                mood="calm",
                pause_after_ms=800,
            ),
        ],
    )
    cleaned_payload = original_script.model_dump(mode="python")
    cleaned_payload["scenes"][0]["narration_text"] = (
        "Doctor John inspected the heavy lead box while Professor Evans watched."
    )
    cleaned_payload["scenes"][1]["narration_text"] = (
        "Saint Jude church bells echoed over the silent harbor."
    )
    cleaned_payload["qa_fixes_applied"] = [
        "Expanded honorific abbreviations: Dr. -> Doctor, Prof. -> Professor, St. -> Saint."
    ]
    cleaned_payload["tts_pronunciation_flags"] = [
        {"word": "lead", "scene_id": 1, "context": "heavy lead box (metal)"}
    ]

    fake_llm = FakeLLM(
        [
            LLMResponse(content="Polished story.", input_tokens=20, output_tokens=20, model="mock", estimated_cost_usd=0.001),
            LLMResponse(content=original_script, input_tokens=30, output_tokens=30, model="mock", estimated_cost_usd=0.001),
            LLMResponse(
                content=json.dumps(cleaned_payload),
                input_tokens=40,
                output_tokens=50,
                model="mock",
                estimated_cost_usd=0.002,
            ),
        ]
    )

    result = stage_script.run_script_stage(
        _reddit_channel(),
        job_id="20261222_pf_ok",
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
        reddit_fetcher=lambda *args, **kwargs: source,
    )

    assert len(fake_llm.calls) == 3
    preflight_system = str(fake_llm.calls[2]["system"])
    assert "TTS pre-flight QA validator" in preflight_system
    assert "Dr. John inspected the heavy lead box" in preflight_system

    # 02_script.json must contain the cleaned ScriptDocument with ZERO extra QA keys
    raw_saved_script = json.loads(result.script_path.read_text(encoding="utf-8"))
    assert "qa_fixes_applied" not in raw_saved_script
    assert "tts_pronunciation_flags" not in raw_saved_script
    validated_script = load_json_model(ScriptDocument, result.script_path)
    assert "Doctor John" in validated_script.scenes[0].narration_text
    assert "Professor Evans" in validated_script.scenes[0].narration_text
    assert "Saint Jude" in validated_script.scenes[1].narration_text

    # Auxiliary report holds qa_fixes_applied and tts_pronunciation_flags
    assert result.preflight_qa_report_path is not None
    assert result.preflight_qa_report_path.name == "02_script_qa_report.json"
    report = json.loads(result.preflight_qa_report_path.read_text(encoding="utf-8"))
    assert report["status"] == "applied"
    assert len(report["qa_fixes_applied"]) == 1
    assert len(report["tts_pronunciation_flags"]) == 1
    assert result.estimated_cost_usd == 0.004


def test_preflight_qa_falls_back_on_malformed_json_and_logs_warning(tmp_path: Path, caplog) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    source = SourceDocument(
        source_type="reddit",
        source_id="t3_preflight_bad_json",
        url="https://www.reddit.com/r/shortstories/comments/preflight_bad_json/story/",
        title="Malformed QA",
        raw_text=" ".join(["word"] * 120),
        subreddit="shortstories",
        score=100,
        fetched_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    original_script = _sample_script("20261222_pf_bad_json", "reddit_en", title="Malformed QA")

    fake_llm = FakeLLM(
        [
            LLMResponse(content="Polished story.", input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=original_script, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content="NOT VALID JSON {{{", input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
        ]
    )

    with caplog.at_level("WARNING"):
        result = stage_script.run_script_stage(
            _reddit_channel(),
            job_id="20261222_pf_bad_json",
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
            reddit_fetcher=lambda *args, **kwargs: source,
        )

    assert load_json_model(ScriptDocument, result.script_path) == original_script
    assert result.preflight_qa_report_path is not None
    report = json.loads(result.preflight_qa_report_path.read_text(encoding="utf-8"))
    assert report["status"] == "fallback"
    assert report["qa_fixes_applied"] == []
    assert report["tts_pronunciation_flags"] == []
    assert any("fallback" in rec.message.lower() for rec in caplog.records)


def test_preflight_qa_falls_back_on_schema_violation_and_keeps_original(tmp_path: Path, caplog) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    source = SourceDocument(
        source_type="reddit",
        source_id="t3_preflight_bad_schema",
        url="https://www.reddit.com/r/shortstories/comments/preflight_bad_schema/story/",
        title="Broken Schema QA",
        raw_text=" ".join(["word"] * 120),
        subreddit="shortstories",
        score=100,
        fetched_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
    )
    original_script = _sample_script("20261222_pf_bad_schema", "reddit_en", title="Broken Schema QA")
    broken_payload = {
        "job_id": "20261222_pf_bad_schema",
        "channel_id": "reddit_en",
        "title": "Broken Schema QA",
        "language": "en",
        "target_duration_sec": 40,
        "scenes": [],  # violates min_length=1
        "qa_fixes_applied": ["broke scenes"],
        "tts_pronunciation_flags": [],
    }

    fake_llm = FakeLLM(
        [
            LLMResponse(content="Polished story.", input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=original_script, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=json.dumps(broken_payload), input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
        ]
    )

    with caplog.at_level("WARNING"):
        result = stage_script.run_script_stage(
            _reddit_channel(),
            job_id="20261222_pf_bad_schema",
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
            reddit_fetcher=lambda *args, **kwargs: source,
        )

    assert load_json_model(ScriptDocument, result.script_path) == original_script
    assert result.preflight_qa_report_path is not None
    report = json.loads(result.preflight_qa_report_path.read_text(encoding="utf-8"))
    assert report["status"] == "fallback"
    assert any("fallback" in rec.message.lower() for rec in caplog.records)


def test_horror_nosleep_en_targets_12_to_15_minutes_and_8_to_10_chapters() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    assert cfg.script.target_duration_sec == 810
    assert cfg.script.min_words == 1800
    assert cfg.script.max_words == 2250
    assert cfg.script.min_scenes == 8
    assert cfg.script.max_scenes == 10

    target_words, num_blocks, target_duration_sec = stage_script._compute_original_targets(cfg, test_mode=False)
    assert 1800 <= target_words <= 2250
    assert 8 <= num_blocks <= 10
    assert 720 <= target_duration_sec <= 900
    assert 200 <= round(target_words / num_blocks) <= 250

    # --test-mode must still produce 30-45s reduced output
    tm_words, tm_blocks, tm_dur = stage_script._compute_original_targets(cfg, test_mode=True)
    assert tm_blocks == 1
    assert 30 <= tm_dur <= 45
    assert tm_words == stage_script.TEST_MODE_TARGET_WORDS


def test_preflight_qa_rejects_scene_dropping_and_compression(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    script_path = tmp_path / "02_script.json"
    report_path = tmp_path / "02_script_qa_report.json"

    scenes = [
        Scene(
            scene_id=i,
            chapter_title=f"Chapter {i}",
            narration_text=" ".join(f"word{i}_{j}" for j in range(210)),
            visual_prompt="Archival photograph of expedition records",
            mood="mysterious",
            pause_after_ms=600,
        )
        for i in range(1, 10)
    ]
    original_script = ScriptDocument(
        job_id="20261223_drop_test",
        channel_id=channel_cfg.channel_id,
        title="The Lost Expedition",
        language="en",
        target_duration_sec=810,
        scenes=scenes,
    )
    save_json_model(original_script, script_path)

    # Preflight tries to drop 4 scenes (9 -> 5) just like the historical bug
    dropped_payload = original_script.model_dump()
    dropped_payload["scenes"] = dropped_payload["scenes"][:5]
    dropped_payload["qa_fixes_applied"] = ["Removed redundant scenes"]
    dropped_payload["tts_pronunciation_flags"] = []

    fake_llm = FakeLLM(
        [
            LLMResponse(
                content=json.dumps(dropped_payload),
                input_tokens=100,
                output_tokens=100,
                model="mock",
                estimated_cost_usd=0.0,
            )
        ]
    )

    result_script = stage_script._run_preflight_script_qa(
        resolved_job_id="20261223_drop_test",
        script=original_script,
        script_path=script_path,
        report_path=report_path,
        prompts_root=PROMPTS_DIR,
        provider=fake_llm,
        track=lambda r: r,
        temperature=0.65,
        configured_max_tokens=4096,
    )
    assert len(result_script.scenes) == 9
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "fallback"
    assert "escenas" in report["error"]


def test_word_count_gate_expands_only_short_scenes(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    script_path = tmp_path / "02_script.json"

    # 9 chapters: scenes 1..7 already have 230 words each; scenes 8 and 9 are short (70 words each).
    # Total = 7*230 + 2*70 = 1750 words, and scenes 8 & 9 are below per_scene_min (~180 words).
    scenes = []
    for i in range(1, 10):
        wc = 230 if i <= 7 else 70
        text = (
            f"In 1845 Sir John Franklin documented stage {i} of the expedition. "
            + " ".join(f"detail{i}x{j}" for j in range(wc - 11))
        )
        scenes.append(
            Scene(
                scene_id=i,
                chapter_title=f"Chapter {i}",
                narration_text=text,
                visual_prompt="Historic archival map",
                mood="mysterious",
                pause_after_ms=600,
            )
        )

    script = ScriptDocument(
        job_id="20261223_gate_test",
        channel_id=channel_cfg.channel_id,
        title="The Lost Arctic Expedition of 1845",
        language="en",
        target_duration_sec=810,
        scenes=scenes,
    )
    save_json_model(script, script_path)

    gate_before = stage_script.evaluate_script_word_count_gate(script, target_words=2025)
    assert not gate_before.passed
    assert gate_before.short_scene_ids == [8, 9]

    expanded_8 = SceneRegenerationOutput(
        narration_text="In 1845 Sir John Franklin recorded Admiralty logs in scene eight. "
        + " ".join(f"expanded8x{j}" for j in range(215))
    )
    expanded_9 = SceneRegenerationOutput(
        narration_text="In 1845 Sir John Franklin left final records in scene nine. "
        + " ".join(f"expanded9x{j}" for j in range(215))
    )
    fake_llm = FakeLLM(
        [
            LLMResponse(content=expanded_8, input_tokens=50, output_tokens=80, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=expanded_9, input_tokens=50, output_tokens=80, model="mock", estimated_cost_usd=0.0),
        ]
    )

    updated = stage_script._enforce_script_word_count_gate(
        resolved_job_id="20261223_gate_test",
        script=script,
        script_path=script_path,
        channel_cfg=channel_cfg,
        target_words=2025,
        blueprint=None,
        historical_card=None,
        story_bible=None,
        prompts_root=PROMPTS_DIR,
        provider=fake_llm,
        track=lambda r: r,
        temperature=0.65,
        configured_max_tokens=4096,
    )

    # Only the 2 short scenes (8 and 9) should have triggered LLM calls
    assert len(fake_llm.calls) == 2
    assert updated.scenes[0].narration_text == scenes[0].narration_text
    assert updated.scenes[6].narration_text == scenes[6].narration_text
    gate_after = stage_script.evaluate_script_word_count_gate(updated, target_words=2025)
    assert gate_after.passed
    assert gate_after.total_words >= gate_after.min_total_words
    assert gate_after.estimated_duration_min >= 12.0
