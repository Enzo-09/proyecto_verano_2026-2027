"""Tests del blindaje de tema, outline anti-repetición y reescritura de párrafos duplicados."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from src.db import get_job
from src.models import (
    BlocksProgressDocument,
    BlockWriterOutput,
    BlueprintBlock,
    FactSheet,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    JobRunConfig,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAReport,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.topic_guard import (
    TOPIC_LOCK_FILENAME,
    TopicMismatchError,
    collect_zocalo_texts,
    extract_topic_keywords,
    find_present_entities,
    read_topic_lock,
    topic_coverage,
    topic_fingerprint,
    validate_topic_alignment,
    write_topic_lock,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
stage_script = importlib.import_module("src.stages.01_script")
stage_audio = importlib.import_module("src.stages.02_audio")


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
        self.calls.append({"system": system, "prompt": prompt, "json_schema": json_schema})
        assert self._responses, "FakeLLM recibió más llamadas de las esperadas."
        return self._responses.pop(0)


def _resp(content: object) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=1, output_tokens=1, model="mock", estimated_cost_usd=0.0)  # type: ignore[arg-type]


def _blueprint(num_blocks: int = 2) -> ScriptBlueprint:
    purposes = ["hook_paradox", "setting_scene", "rising_detail", "turning_point"]
    return ScriptBlueprint(
        working_topic="The Silent Lighthouse of Cape Wren",
        era_and_setting="Cape Wren lighthouse, Scotland, 1901",
        core_angle="Three keepers vanished from a sealed lighthouse.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Cape Wren Lighthouse", type="place", verified_role_or_detail="Sealed tower"),
                FactSheetEntity(name="Keeper Angus Reid", type="person", verified_role_or_detail="Principal keeper"),
                FactSheetEntity(name="Northern Lighthouse Board", type="institution", verified_role_or_detail="Operator"),
            ],
            key_dates=[],
            confirmed_facts=["The lamp was found extinguished."],
            disputed_or_unknown=[],
        ),
        visual_anchors=["Stone tower on a cliff", "Oil lamp in a brass housing"],
        blocks=[
            BlueprintBlock(
                block_index=i,
                title=f"Chapter {i}",
                target_words=100,
                purpose=purposes[(i - 1) % len(purposes)],
                beats=[f"Unique beat {i}A", f"Unique beat {i}B"],
                do_not_reveal_yet=[],
            )
            for i in range(1, num_blocks + 1)
        ],
    )


def _card() -> HistoricalCard:
    return HistoricalCard(
        exact_period="1901",
        thumbnail_date_label="1901",
        specific_location="Cape Wren, Scotland",
        verifiable_facts=[
            "Cape Wren Lighthouse was operated by the Northern Lighthouse Board.",
            "Keeper Angus Reid led the three-man crew.",
        ],
        period_material_vocabulary=["oil lamp", "brass lens"],
        anachronisms_to_avoid=["radio"],
    )


def _record(idx: int, text: str, plan: ScriptBlueprint | None = None) -> GeneratedBlockRecord:
    return GeneratedBlockRecord(
        block_index=idx,
        title=f"Chapter {idx}",
        purpose="hook_paradox",
        narration_text=text,
        updated_rolling_summary=f"Summary after block {idx}.",
        updated_active_props_and_setting="Cape Wren Lighthouse, night.",
        new_facts_or_names_introduced=[],
    )


# ---------------------------------------------------------------------------
# Blindaje de tema
# ---------------------------------------------------------------------------


def test_prompts_have_no_hardcoded_real_topic_examples() -> None:
    forbidden = re.compile(
        r"franklin|erebus|dyatlov|alexandr|alejandr|earhart|ancient rome|129 men|two ships gone|"
        r"frozen in ice|lost expeditions|arctic|ártic|157\.337|one-five-seven|37°n|122°w|"
        r"300 bc - 300 ad|1500 bce|antigüedad clásica",
        re.IGNORECASE,
    )
    offenders = {
        path.name: sorted({m.group(0).lower() for m in forbidden.finditer(path.read_text(encoding="utf-8"))})
        for path in PROMPTS_DIR.glob("*.md")
    }
    offenders = {name: found for name, found in offenders.items() if found}
    assert offenders == {}


def test_topic_keywords_coverage_and_entities() -> None:
    assert extract_topic_keywords("The Dyatlov Pass incident of 1959") == ["dyatlov", "pass", "1959"]
    ok = topic_coverage("The Dyatlov Pass incident of 1959", "In 1959 nine hikers died at Dyatlov Pass.")
    assert ok.ok and ok.required == 2
    off = topic_coverage("The Dyatlov Pass incident of 1959", "Two ships sailed north in 1845.")
    assert not off.ok
    found = find_present_entities(["Sir John Franklin", "HMS Erebus", "Igor Dyatlov"], "Franklin boarded Erebus.")
    assert found == ["Sir John Franklin", "HMS Erebus"]


def test_validate_topic_alignment_requires_topic_and_two_entities_in_script_and_zocalos() -> None:
    entities = ["Cape Wren Lighthouse", "Keeper Angus Reid", "Northern Lighthouse Board"]
    good = validate_topic_alignment(
        topic="Cape Wren lighthouse keepers",
        title="The Silent Lighthouse of Cape Wren",
        narrations=["Keeper Angus Reid trimmed the lamp at the Cape Wren lighthouse keepers' quarters."],
        entities=entities,
        zocalo_texts=["1901 · CAPE WREN ARCHIVE LOG", "Keeper Angus Reid led the crew at Cape Wren lighthouse."],
    )
    assert good.ok, good.problems

    wrong_script = validate_topic_alignment(
        topic="Cape Wren lighthouse keepers",
        title="The Silent Lighthouse of Cape Wren",
        narrations=["Nine hikers pitched a tent on a snowy mountain slope."],
        entities=entities,
    )
    assert not wrong_script.ok
    assert any("guion" in p.lower() for p in wrong_script.problems)

    one_entity = validate_topic_alignment(
        topic=None,
        title="x",
        narrations=["Keeper Angus Reid walked alone along the shore."],
        entities=entities,
    )
    assert not one_entity.ok  # solo 1 de 2 entidades requeridas

    wrong_zocalo = validate_topic_alignment(
        topic="Cape Wren lighthouse keepers",
        title="The Silent Lighthouse of Cape Wren",
        narrations=["Keeper Angus Reid trimmed the lamp at the Cape Wren lighthouse keepers' quarters."],
        entities=entities,
        zocalo_texts=["1845 · GREENHITHE ARCHIVE LOG", "Two ships left England."],
    )
    assert not wrong_zocalo.ok
    assert any("zócalos" in p.lower() for p in wrong_zocalo.problems)


def test_topic_lock_invalidates_cached_artifacts_when_topic_changes(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "job1"
    run_dir.mkdir(parents=True)
    for name in (stage_script.HISTORICAL_CARD_FILENAME, stage_script.BLUEPRINT_FILENAME, stage_script.SCRIPT_FILENAME):
        (run_dir / name).write_text("{}", encoding="utf-8")
    write_topic_lock(
        run_dir / TOPIC_LOCK_FILENAME,
        topic="old topic",
        fingerprint=topic_fingerprint("old topic", language="en", channel_mode="archive_documentary"),
    )

    same = stage_script._enforce_topic_lock(
        run_dir, topic="old topic", language="en", channel_mode="archive_documentary", force=False
    )
    assert same is False and (run_dir / stage_script.BLUEPRINT_FILENAME).is_file()

    changed = stage_script._enforce_topic_lock(
        run_dir, topic="brand new topic", language="en", channel_mode="archive_documentary", force=False
    )
    assert changed is True
    assert not (run_dir / stage_script.BLUEPRINT_FILENAME).exists()
    assert not (run_dir / stage_script.SCRIPT_FILENAME).exists()
    lock = read_topic_lock(run_dir / TOPIC_LOCK_FILENAME)
    assert lock is not None and lock["topic"] == "brand new topic"


def test_stage_fails_with_clear_error_instead_of_rendering_other_topic(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "t.db"
    off_topic = BlockWriterOutput(
        narration_text="Nine hikers pitched their tent on a snowy mountain slope at night and never came back down.",
        updated_rolling_summary="Hikers on a mountain.",
        updated_active_props_and_setting="Snowy slope, tent.",
        new_facts_or_names_introduced=[],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
    llm = FakeLLM([_resp(_card()), _resp(_blueprint()), _resp(off_topic), _resp(qa_pass), _resp(off_topic)])

    with pytest.raises(TopicMismatchError) as exc_info:
        stage_script.run_script_stage(
            channel_cfg,
            job_id="20261220_900",
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=llm,
        )
    assert "TOPIC_MISMATCH" in str(exc_info.value)
    job = get_job("20261220_900", db_path=db_path)
    assert job is not None and job["status"] == "failed" and "TOPIC_MISMATCH" in job["error_message"]
    run_dir = runs_dir / "20261220_900"
    assert not (run_dir / "02_script.json").exists()
    assert not (run_dir / stage_script.BLUEPRINT_FILENAME).exists()  # caché envenenada descartada
    # El reintento de tema incluyó el bloqueo de tema en el prompt del escritor
    assert "BLOQUEO DE TEMA" in str(llm.calls[-1]["prompt"]) or "BLOQUEO DE TEMA" in str(llm.calls[-1]["system"])


def test_audio_stage_guard_blocks_script_from_another_topic(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    run_dir = tmp_path / "runs" / "job_x"
    run_dir.mkdir(parents=True)
    save_json_model(_blueprint(), run_dir / stage_audio.BLUEPRINT_FILENAME)
    save_json_model(_card(), run_dir / stage_audio.HISTORICAL_CARD_FILENAME)

    def _script(text: str) -> ScriptDocument:
        return ScriptDocument(
            job_id="job_x",
            channel_id=channel_cfg.channel_id,
            title="The Silent Lighthouse of Cape Wren",
            language="en",
            target_duration_sec=40,
            scenes=[
                Scene(scene_id=1, narration_text=text, visual_prompt="v", mood="calm", pause_after_ms=600)
            ],
        )

    logger = stage_audio.get_logger("test")
    stage_audio._enforce_topic_guard(
        "job_x",
        run_dir,
        _script("In 1901 Keeper Angus Reid found the Cape Wren Lighthouse lamp extinguished."),
        channel_cfg,
        logger,
    )
    with pytest.raises(TopicMismatchError, match="TOPIC_MISMATCH"):
        stage_audio._enforce_topic_guard(
            "job_x",
            run_dir,
            _script("In 1845 two ships left Greenhithe under Sir John Franklin."),
            channel_cfg,
            logger,
        )


# ---------------------------------------------------------------------------
# Outline anti-repetición y reescritura de párrafos duplicados
# ---------------------------------------------------------------------------


def test_block_writer_prompt_contains_outline_already_covered_and_last_two_sentences(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20261220_901"
    blueprint = _blueprint(num_blocks=2)
    save_json_model(blueprint, run_dir / stage_script.BLUEPRINT_FILENAME)
    prev_text = (
        "First sentence of the opening. Second sentence about the tower. "
        "Third sentence with the lamp. Fourth sentence, the keepers went silent."
    )
    save_json_model(
        BlocksProgressDocument(blocks=[_record(1, prev_text)]),
        run_dir / stage_script.BLOCKS_PROGRESS_FILENAME,
    )
    block2 = BlockWriterOutput(
        narration_text="Keeper Angus Reid logged the last entry at Cape Wren Lighthouse that evening.",
        updated_rolling_summary="s",
        updated_active_props_and_setting="p",
        new_facts_or_names_introduced=[],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
    llm = FakeLLM([_resp(block2), _resp(qa_pass)])
    stage_script.run_script_stage(
        channel_cfg,
        job_id="20261220_901",
        test_mode=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=tmp_path / "t.db",
        llm=llm,
    )
    system = str(llm.calls[0]["system"])
    assert "1. Chapter 1" in system and "2. Chapter 2" in system and "<== BLOQUE ACTUAL" in system
    assert "YA CUBIERTO — NO REPETIR" in system
    assert "Unique beat 1A" in system  # ya cubierto por el bloque 1
    assert "Third sentence with the lamp. Fourth sentence, the keepers went silent." in system
    assert "NO vuelvas a presentar al protagonista" in system


def test_detect_duplicate_paragraphs_flags_only_near_copies() -> None:
    original = (
        "The expedition camped beside the frozen river where the herbalist gathered pine needles "
        "and the group argued about the route through the northern pass before nightfall."
    )
    near_copy = (
        "The expedition camped beside the frozen river where the herbalist gathered pine needles "
        "and the group argued about the route through the pass before nightfall came."
    )
    different = (
        "Months later investigators measured the footprints leading away from the tent and "
        "catalogued every personal object recovered by the search teams in the valley."
    )
    blocks = [
        _record(1, original),
        _record(2, f"{different}\n\n{near_copy}"),
    ]
    dups = stage_script.detect_duplicate_paragraphs(blocks)
    assert len(dups) == 1
    assert dups[0].block_index == 2 and dups[0].origin_block_index == 1
    assert dups[0].text == near_copy


def test_rewrite_duplicate_paragraphs_rewrites_only_the_repeated_section(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    original = (
        "The expedition camped beside the frozen river where the guide gathered pine needles "
        "and the group argued about the route through the northern pass before nightfall."
    )
    near_copy = (
        "The expedition camped beside the frozen river where the guide gathered pine needles "
        "and the group argued about the route through the pass before nightfall came."
    )
    unique = (
        "Months later investigators measured the footprints leading away from the tent and "
        "catalogued every personal object recovered by the search teams in the valley."
    )
    rewritten = (
        "Search teams reached the valley on the ninth day and found the tent slashed open from the inside, "
        "its contents scattered across the packed snow."
    )
    blocks = [_record(1, original), _record(2, f"{unique}\n\n{near_copy}")]
    llm = FakeLLM([_resp(f'"{rewritten}"')])
    new_blocks, count = stage_script.rewrite_duplicate_paragraphs(
        blocks,
        plan_blocks=_blueprint().blocks,
        topic="Cape Wren lighthouse",
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.5,
        configured_max_tokens=None,
    )
    assert count == 1 and len(llm.calls) == 1
    assert new_blocks[0].narration_text == original  # bloque original intacto
    assert unique in new_blocks[1].narration_text  # párrafo único intacto
    assert rewritten in new_blocks[1].narration_text
    assert near_copy not in new_blocks[1].narration_text
    assert near_copy in str(llm.calls[0]["system"]) and original in str(llm.calls[0]["system"])
    assert stage_script.detect_duplicate_paragraphs(new_blocks) == []


def test_topic_lock_file_is_json_and_atomic(tmp_path: Path) -> None:
    path = write_topic_lock(tmp_path / TOPIC_LOCK_FILENAME, topic="t", fingerprint="abc")
    assert json.loads(path.read_text(encoding="utf-8")) == {"topic": "t", "fingerprint": "abc"}


def test_stale_cached_script_from_other_topic_is_invalidated_even_without_lock(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    job_id = "20261220_902"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True)

    job_cfg = JobRunConfig(
        job_id=job_id,
        base_channel="demo_en",
        resolved_channel_config=channel_cfg,
        source_mode="original",
        custom_topic="The Silent Lighthouse of Cape Wren",
        test_mode=True,
    )
    save_json_model(job_cfg, run_dir / "00_job_config.json")

    # Legacy cached script from a completely different topic (without 02a_topic_lock.json)
    stale_script = ScriptDocument(
        job_id=job_id,
        channel_id=channel_cfg.channel_id,
        title="Mountain Hikers of 1959",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="Nine hikers pitched a tent on a snowy mountain pass in 1959.",
                visual_prompt="Snowy tent",
                mood="tense",
                pause_after_ms=600,
            )
        ],
    )
    save_json_model(stale_script, run_dir / "02_script.json")

    on_topic_block = BlockWriterOutput(
        narration_text=(
            "In 1901 Keeper Angus Reid climbed the spiral stairs of Cape Wren Lighthouse "
            "and logged the extinguished lamp for the Northern Lighthouse Board."
        ),
        updated_rolling_summary="Angus Reid logs the extinguished lamp at Cape Wren.",
        updated_active_props_and_setting="Cape Wren Lighthouse lantern room, 1901.",
        new_facts_or_names_introduced=["Keeper Angus Reid", "Cape Wren Lighthouse"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
    llm = FakeLLM([_resp(_card()), _resp(_blueprint()), _resp(on_topic_block), _resp(qa_pass)])

    res = stage_script.run_script_stage(
        channel_cfg,
        job_id=job_id,
        test_mode=True,
        force=False,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=tmp_path / "t.db",
        llm=llm,
    )
    assert res.skipped is False
    assert "Cape Wren Lighthouse" in res.script.scenes[0].narration_text


def test_collect_zocalo_texts_catches_contaminated_historical_card_without_date_match() -> None:
    wrong_card = HistoricalCard(
        exact_period="48 BC",
        thumbnail_date_label="48 BC",
        specific_location="Harbor Port, Mediterranean",
        verifiable_facts=["Scrolls were stored inside stone halls near the harbor."],
        period_material_vocabulary=["papyrus", "clay lamp"],
        anachronisms_to_avoid=[],
    )
    # Short narration without 4-digit modern AD year still produces ARCHIVE LOG zocalo from historical_card
    zocalos = collect_zocalo_texts(
        ["Keeper Angus Reid checked the brass lens at Cape Wren Lighthouse."],
        historical_card=wrong_card,
        blueprint=_blueprint(),
    )
    assert zocalos
    validation = validate_topic_alignment(
        topic="Cape Wren lighthouse keepers",
        title="The Silent Lighthouse of Cape Wren",
        narrations=["Keeper Angus Reid checked the brass lens at Cape Wren Lighthouse keepers station."],
        entities=["Cape Wren Lighthouse", "Keeper Angus Reid"],
        zocalo_texts=zocalos,
    )
    assert not validation.ok
    assert any("zócalos" in p.lower() for p in validation.problems)


def test_sanitize_blueprint_blocks_and_character_reintroduction_and_paraphrased_dedup() -> None:
    bp = ScriptBlueprint(
        working_topic="The Old Apothecary at Dusk",
        era_and_setting="1525, Florence",
        core_angle="Sorting herbs at dusk.",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Giovanni", type="person", verified_role_or_detail="Herbalist"),
                FactSheetEntity(name="Florence Apothecary", type="place", verified_role_or_detail="Workshop"),
            ],
            key_dates=[],
            confirmed_facts=["Herbs were dried at dusk."],
            disputed_or_unknown=[],
        ),
        visual_anchors=["Wooden shelves with herb jars"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Twilight Ritual",
                target_words=300,
                purpose="hook_paradox",
                beats=["Dusk descends over Florence as Giovanni opens the wooden shutters of the shop."],
                do_not_reveal_yet=[],
            ),
            BlueprintBlock(
                block_index=2,
                title="Sorting the Jars",
                target_words=300,
                purpose="rising_detail",
                beats=["He sifts dried lavender and rosemary onto parchment sheets by lantern light."],
                do_not_reveal_yet=[],
            ),
            BlueprintBlock(
                block_index=3,
                title="The Twilight Ritual",
                target_words=300,
                purpose="hook_paradox",
                beats=["Dusk descends over Florence as Giovanni opens the wooden shutters of the shop."],
                do_not_reveal_yet=[],
            ),
            BlueprintBlock(
                block_index=4,
                title="Visual Anchors: Shelves and Jars",
                target_words=300,
                purpose="aftermath",
                beats=["Wooden shelves and jars stand in the quiet shop."],
                do_not_reveal_yet=[],
            ),
        ],
    )
    cleaned_bp = stage_script.sanitize_blueprint_blocks(bp)
    assert [b.title for b in cleaned_bp.blocks] == ["The Twilight Ritual", "Sorting the Jars"]
    assert [b.block_index for b in cleaned_bp.blocks] == [1, 2]

    # Character re-introduction ("Giovanni, a skilled herbalist,") in block 2 is flagged by deterministic QA
    b1 = _record(
        1,
        "At dusk in Florence, Giovanni, a skilled herbalist, opened the shutters and arranged his wooden trays. "
        "On January 28, 1959, the group set up their tent in a remote area of the pass using a military-issue tent "
        "and wooden skis while wearing fur clothing and mittens against the harsh elements.",
    )
    b2 = _record(
        2,
        "Later that evening, Giovanni, a skilled herbalist, lit a second clay lamp beside the mortar. "
        "On January 28, 1959, the expedition set up their tent in the remote area of the pass with their "
        "military-issue tent, wooden skis, fur clothing, and mittens to brave the harsh elements.",
    )
    issues = stage_script.run_deterministic_qa([b1, b2], channel_mode="sleep_history")
    assert any("Giovanni, a skilled herbalist," in issue.quote for issue in issues)
    dups = stage_script.detect_duplicate_paragraphs([b1, b2])
    assert len(dups) >= 1 and dups[0].block_index == 2


def test_zocalo_validation_allows_long_youtube_topic_when_core_keywords_and_entities_match() -> None:
    """Regresión 20261221_001: un título largo con subtítulo no debe hacer fallar los zócalos ARCHIVE LOG."""
    topic = "The Voynich Manuscript: The 600-Year-Old Book Nobody Can Read"
    entities = ["Voynich Manuscript", "Wilfrid Voynich", "Beinecke Library"]
    good = validate_topic_alignment(
        topic=topic,
        title="The Voynich Manuscript: The 600-Year-Old Book Nobody Can Read",
        narrations=[
            "In 1912 Wilfrid Voynich acquired the Voynich Manuscript, a 600-year-old book nobody can read, "
            "now preserved at the Beinecke Library."
        ],
        entities=entities,
        zocalo_texts=[
            "1404 · NORTHERN ITALY ARCHIVE LOG",
            "The Voynich Manuscript was acquired by Wilfrid Voynich in 1912 and later housed at the Beinecke Library.",
        ],
    )
    assert good.ok, good.problems

    off_topic = validate_topic_alignment(
        topic=topic,
        title="The Voynich Manuscript",
        narrations=[
            "In 1912 Wilfrid Voynich acquired the Voynich Manuscript, a 600-year-old book nobody can read, "
            "now preserved at the Beinecke Library."
        ],
        entities=entities,
        zocalo_texts=[
            "1845 · ARCTIC CIRCLE ARCHIVE LOG",
            "Two Royal Navy ships vanished in the frozen northern sea.",
        ],
    )
    assert not off_topic.ok
    assert any("zócalos" in p.lower() for p in off_topic.problems)


def test_historical_card_failure_falls_back_cleanly_in_script_stage(tmp_path: Path) -> None:
    """Si la generación de la ficha histórica opcional falla en el LLM local, debe hacer fallback limpio."""
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "demo_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "t.db"

    on_topic_block = BlockWriterOutput(
        narration_text=(
            "In 1901 Keeper Angus Reid climbed the stairs of Cape Wren Lighthouse "
            "and logged the extinguished lamp for the Northern Lighthouse Board."
        ),
        updated_rolling_summary="Angus Reid logs the extinguished lamp at Cape Wren.",
        updated_active_props_and_setting="Cape Wren Lighthouse lantern room, 1901.",
        new_facts_or_names_introduced=["Keeper Angus Reid", "Cape Wren Lighthouse"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    class FailingCardLLM(FakeLLM):
        def generate(
            self,
            system: str,
            prompt: str,
            json_schema: type[BaseModel] | None = None,
            temperature: float = 0.7,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            if json_schema is HistoricalCard:
                raise ValueError("Simulated truncated JSON from local LLM")
            return super().generate(
                system=system,
                prompt=prompt,
                json_schema=json_schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    llm = FailingCardLLM([_resp(_blueprint()), _resp(on_topic_block), _resp(qa_pass)])
    res = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261221_901",
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=llm,
    )
    assert res.script_path.is_file()
    assert res.historical_card_path is None
    assert len(res.script.scenes) >= 1


def test_deduplicate_blocks_never_leaves_empty_narration_text() -> None:
    sentence = "Keeper Angus Reid climbed the cold stone stairs of Cape Wren Lighthouse under the heavy storm."
    b1 = _record(1, sentence)
    b2 = _record(2, sentence)
    cleaned, removed = stage_script.deduplicate_blocks([b1, b2])
    assert len(cleaned) == 2
    assert all(block.narration_text.strip() for block in cleaned)
    assert removed == 0

