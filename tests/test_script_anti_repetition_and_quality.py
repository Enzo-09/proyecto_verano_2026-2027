"""Tests de memoria anti-repetición, solapamiento consecutivo y calidad narrativa por modo."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from src.models import (
    AudioConfig,
    BlockWriterOutput,
    BlocksProgressDocument,
    BlueprintBlock,
    ChannelConfig,
    EnvironmentLock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    LLMConfig,
    PackagingConfig,
    ScriptBlueprint,
    ScriptQAReport,
    SourceConfig,
    TTSConfig,
    VisualConfig,
    load_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_date_premise_reintroduction,
    detect_early_resolution_spoiler,
    detect_rhetorical_contradictions,
    detect_sleep_environment_contradictions,
    detect_sleep_procedural_transitions,
    detect_sleep_repeated_objects,
    detect_sleep_sensory_adjective_overuse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "prompts"
stage_script = importlib.import_module("src.stages.01_script")


class _FakeLLM(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: type | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append({"system": system, "prompt": prompt, "json_schema": json_schema})
        assert self._responses, "FakeLLM recibió más llamadas de las esperadas."
        return self._responses.pop(0)


def _resp(content: Any) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0)


def _channel(mode: str) -> ChannelConfig:
    return ChannelConfig(
        channel_id="uncharted_doc" if mode == "archive_documentary" else "bedtime_sleep",
        name="Uncharted Archive" if mode == "archive_documentary" else "Bedtime History",
        channel_mode=mode,  # type: ignore[arg-type]
        language="en",
        niche="historical_mysteries" if mode == "archive_documentary" else "sleep_history",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai", model="mock", temperature=0.5),
        tts=TTSConfig(provider="kokoro", voice="edge_like_doc_us" if mode == "archive_documentary" else "edge_like_calm"),
        audio=AudioConfig(ambient_track=None, target_lufs=-16.0),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720", enable_doc_overlays=False),
        packaging=PackagingConfig(thumbnail_template="tpl.html", brand_colors=["#111111"]),
    )


def test_prompts_contain_anti_repetition_placeholders_and_mode_rules() -> None:
    for filename in ("01b_block_writer_archive.md", "01b_block_writer_sleep.md", "01b_block_writer.md"):
        content = (PROMPTS_DIR / filename).read_text(encoding="utf-8")
        assert ("{{covered_facts}}" in content or "{{covered_facts_summary}}" in content), filename
        assert "{{used_imagery}}" in content, filename
        assert "{{assigned_exclusive_facts}}" in content, filename
        assert "NINGUNA sección puede re-introducir la premisa principal" in content, filename

    archive_writer = (PROMPTS_DIR / "01b_block_writer_archive.md").read_text(encoding="utf-8")
    assert "primeros 30 segundos" in archive_writer
    assert "enciclopedia cronológica" in archive_writer
    assert "CONTRADICCIONES RETÓRICAS" in archive_writer

    sleep_writer = (PROMPTS_DIR / "01b_block_writer_sleep.md").read_text(encoding="utf-8")
    for cliche in (
        "symphony of sensory delights",
        "comforting cocoon",
        "exudes a homely atmosphere",
        "fills your nostrils",
        "gentle embrace",
        "snug embrace",
        "testament to",
        "tapestry",
    ):
        assert cliche in sleep_writer, f"Falta cliché '{cliche}' en 01b_block_writer_sleep.md"
    assert "prosa simple, concreta, táctil" in sleep_writer.lower()
    assert "volver a describir los mismos objetos" in sleep_writer.lower()


def test_sleep_ai_cliches_detected_deterministically() -> None:
    text = (
        "A symphony of sensory delights wraps around the room like a comforting cocoon. "
        "The cabin exudes a homely atmosphere as warm pine fills your nostrils. "
        "Wrapped in a gentle embrace and snug embrace, the oak rafters stand as a testament to "
        "a quiet tapestry of winter nights."
    )
    found = {c.lower() for c in stage_script.detect_banned_cliches(text)}
    expected = {
        "symphony of sensory delights",
        "comforting cocoon",
        "exudes a homely atmosphere",
        "fills your nostrils",
        "gentle embrace",
        "snug embrace",
        "testament to",
        "tapestry",
    }
    assert expected.issubset(found)


def test_documentary_early_spoiler_and_rhetorical_contradiction_guards() -> None:
    # Early spoiler in first 30s
    spoiler_hook = (
        "In 1901 three keepers vanished from the stone tower, and investigators eventually concluded that "
        "a sudden rogue wave swept them off the western landing."
    )
    spoilers = detect_early_resolution_spoiler(
        spoiler_hook,
        do_not_reveal_yet=["A rogue wave swept the keepers off the western landing"],
    )
    assert spoilers

    # Anomaly hook without spoiler -> passes
    clean_hook = (
        "On December 26, 1900, the relief tender Hesperus approached the island and found the flagstaff bare. "
        "Two oilskin coats were missing from the entrance peg, yet the third still hung dry beside an untouched meal."
    )
    assert detect_early_resolution_spoiler(
        clean_hook,
        do_not_reveal_yet=["Superintendent Muirhead later proposed a sudden sea surge at the west landing"],
    ) == []

    # Rhetorical contradiction: definitive claim + still debated
    contradictory = [
        "Forensic inspection showed the hull breach was caused by a defective valve in the forward compartment.",
        "More than a century later, the cause of the sinking is still debated by maritime historians.",
    ]
    contras = detect_rhetorical_contradictions(contradictory)
    assert len(contras) == 1
    assert contras[0][0] == 2

    # Hedged hypothesis + still debated -> NOT a contradiction
    hedged = [
        "Some investigators suggested the hull breach was caused by a defective valve in the forward compartment.",
        "More than a century later, the cause of the sinking is still debated by maritime historians.",
    ]
    assert detect_rhetorical_contradictions(hedged) == []


def test_sleep_repeated_objects_and_date_reintroduction_guards() -> None:
    # Repeating the same concrete object descriptor across two paragraphs in sleep_history
    repeated_sleep = [
        (
            1,
            [
                "You step inside from the cold lane and hang your wool coat on the oak peg near the threshold.",
                "At the stove you rinse a copper kettle and set it over low coals while frost settles outside.",
            ],
        ),
        (
            2,
            [
                "Near the doorway your wool coat still hangs beside the latch while the copper kettle hums.",
            ],
        ),
    ]
    violations = detect_sleep_repeated_objects(
        repeated_sleep,
        used_imagery_by_block=[(1, ["wool coat", "copper kettle"]), (2, [])],
    )
    repeated_phrases = {v[1].lower() for v in violations}
    assert "wool coat" in repeated_phrases
    assert "copper kettle" in repeated_phrases

    # Smooth spatial/temporal progression without repeating described objects -> passes
    progressive_sleep = [
        (
            1,
            [
                "You shake snow from your boots on the stone threshold and close the timber door behind you.",
                "You hang your wool coat on the iron peg and rub warmth back into your palms.",
            ],
        ),
        (
            2,
            [
                "At the counter you pour hot barley tea into a stoneware cup and hold it between your hands.",
                "Across the yard, pale snow drifts past the frosted pane as the hearth coals sink to a dim glow.",
            ],
        ),
    ]
    assert detect_sleep_repeated_objects(progressive_sleep) == []

    # Date premise re-introduction in a later block
    date_blocks = [
        (1, "On November 10, 1975, the freighter cleared Superior Bay beneath falling barometric pressure."),
        (2, "On November 10, 1975, the freighter faced heavy gales across the eastern basin."),
        (3, "By November 14, 1975, Coast Guard cutters had recovered two damaged lifeboats."),
    ]
    date_hits = detect_date_premise_reintroduction(date_blocks)
    assert len(date_hits) == 1
    assert date_hits[0][0] == 2


def test_consecutive_paragraph_overlap_triggers_selective_block_regeneration_and_passes_memory(tmp_path: Path) -> None:
    channel_cfg = _channel("archive_documentary")
    card = HistoricalCard(
        exact_period="1901",
        thumbnail_date_label="1901",
        specific_location="Cape Wren, Scotland",
        verifiable_facts=[
            "Relief boat Hesperus arrived on December 26, 1900.",
            "Keeper Angus Reid logged the final weather entry on December 15.",
            "Inspector Robert Muirhead filed his report with the Northern Lighthouse Board.",
        ],
        period_material_vocabulary=["oil lamp", "slate logbook", "oilskin coat", "brass lens"],
        anachronisms_to_avoid=["radar", "satellite"],
        real_entities=[
            FactSheetEntity(name="Cape Wren Lighthouse", type="place", verified_role_or_detail="Offshore lighthouse"),
            FactSheetEntity(name="Keeper Angus Reid", type="person", verified_role_or_detail="Principal keeper"),
            FactSheetEntity(name="Robert Muirhead", type="person", verified_role_or_detail="District superintendent"),
        ],
        key_dates=[
            FactSheetDate(date="December 15, 1900", event="Final logbook entry recorded"),
            FactSheetDate(date="December 26, 1900", event="Relief boat Hesperus arrives"),
        ],
    )
    blueprint = ScriptBlueprint(
        working_topic="The Silent Lighthouse of Cape Wren",
        era_and_setting="December 1900, Cape Wren, Scotland",
        environment="open_water",
        core_angle="Chronological investigation of the Cape Wren disappearance.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            exact_location="Cape Wren, Scotland",
            entities=card.real_entities,
            key_dates=card.key_dates,
            confirmed_facts=card.verifiable_facts,
            disputed_or_unknown=["Exact sequence at the western landing remains unconfirmed."],
        ),
        visual_anchors=["Stone lighthouse tower above dark Atlantic swells", "Slate logbook on a timber desk"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Empty Landing",
                target_words=100,
                purpose="hook_paradox",
                beats=["Relief boat Hesperus approaches a silent Cape Wren Lighthouse."],
                exclusive_facts=["Relief boat Hesperus arrived on December 26, 1900 with no keepers on the quay."],
                do_not_reveal_yet=["Robert Muirhead inspected the torn iron railing at the west landing."],
            ),
            BlueprintBlock(
                block_index=2,
                title="Superintendent Inspection",
                target_words=100,
                purpose="rising_detail",
                beats=["Robert Muirhead examines the slate logbook and west landing damage."],
                exclusive_facts=[
                    "Robert Muirhead measured twisted iron stanchions seventy feet above sea level.",
                    "Keeper Angus Reid wrote the last calm entry on December 15.",
                ],
                do_not_reveal_yet=[],
            ),
        ],
    )

    block1 = BlockWriterOutput(
        narration_text=(
            "At noon on December 26, 1900, the tender Hesperus blew its steam whistle beneath Cape Wren Lighthouse. "
            "No keeper answered from the landing stairs, and the signal flag lay unhoisted in its wooden box."
        ),
        updated_rolling_summary="Hesperus arrives at silent Cape Wren Lighthouse on December 26, 1900.",
        updated_active_props_and_setting="Cape Wren quay, noon, steam whistle, unhoisted flag.",
        new_facts_or_names_introduced=["Hesperus", "December 26, 1900", "Cape Wren Lighthouse"],
        used_imagery=["wooden signal box", "landing stairs"],
    )
    # Block 2 has high consecutive-paragraph n-gram overlap inside the block
    block2_bad = BlockWriterOutput(
        narration_text=(
            "District superintendent Robert Muirhead examined the heavy iron stanchions bent along the western landing "
            "seventy feet above sea level while inspecting Keeper Angus Reid's slate logbook.\n\n"
            "Later that afternoon, Robert Muirhead examined the heavy iron stanchions bent along the western landing "
            "seventy feet above sea level beside Keeper Angus Reid's slate logbook."
        ),
        updated_rolling_summary="Muirhead inspects bent iron stanchions and logbook.",
        updated_active_props_and_setting="Cape Wren western landing and watchroom.",
        new_facts_or_names_introduced=["Robert Muirhead", "Keeper Angus Reid"],
        used_imagery=["bent iron stanchions", "slate logbook"],
    )
    block2_fixed = BlockWriterOutput(
        narration_text=(
            "District superintendent Robert Muirhead climbed to the watchroom and opened the slate logbook left by "
            "Keeper Angus Reid, noting the calm final entry dated December 15.\n\n"
            "Down at the western crane platform, seawater had ripped an iron supply box from its bolts seventy feet "
            "above the tide line and twisted the heavy railing inward."
        ),
        updated_rolling_summary="Muirhead reviews the December 15 logbook and west crane storm damage.",
        updated_active_props_and_setting="Cape Wren watchroom and west crane platform.",
        new_facts_or_names_introduced=["Robert Muirhead", "Keeper Angus Reid", "December 15"],
        used_imagery=["iron supply box", "twisted railing"],
    )
    qa_clean = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    fake_llm = _FakeLLM(
        [
            _resp(card),
            _resp(blueprint),
            _resp(block1),
            _resp(block2_bad),
            _resp(qa_clean),
            _resp(block2_fixed),
            _resp(qa_clean),
        ]
    )

    res = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261222_anti_rep_01",
        test_mode=False,
        runs_dir=tmp_path / "runs",
        prompts_dir=PROMPTS_DIR,
        db_path=tmp_path / "t.db",
        llm=fake_llm,
    )

    # 1 card + 1 blueprint + 2 blocks + 1 QA + 1 selective regen (ONLY block 2) + 1 final QA + 1 preflight QA = 8 calls
    assert len(fake_llm.calls) == 8

    # Verify Block 2 system prompt explicitly received covered_facts, used_imagery, and assigned_exclusive_facts
    block2_system = str(fake_llm.calls[3]["system"])
    assert "December 26, 1900" in block2_system
    assert "wooden signal box" in block2_system
    assert "seventy feet above sea level" in block2_system

    # Verify ONLY block 2 was regenerated with explicit overlap feedback
    regen_prompt = str(fake_llm.calls[5]["prompt"])
    assert "Write block 2 of 2" in regen_prompt
    assert "QA_FIX_INSTRUCTIONS" in regen_prompt
    assert "overlap" in regen_prompt.lower() or "repeated" in regen_prompt.lower()

    # Verify used_imagery persisted in incremental progress JSON
    progress = load_json_model(
        BlocksProgressDocument,
        tmp_path / "runs" / "20261222_anti_rep_01" / stage_script.BLOCKS_PROGRESS_FILENAME,
    )
    assert progress.blocks[0].used_imagery == ["wooden signal box", "landing stairs"]
    assert progress.blocks[1].used_imagery == ["iron supply box", "twisted railing"]
    assert res.qa_report_path is not None
    final_qa = load_json_model(ScriptQAReport, res.qa_report_path)
    assert final_qa.passed is True


def test_sleep_block_with_cliche_and_repeated_object_regenerates_only_offending_block(tmp_path: Path) -> None:
    channel_cfg = _channel("sleep_history")
    card = HistoricalCard(
        exact_period="1780",
        thumbnail_date_label="1780",
        specific_location="Rural Cotswold Cottage, England",
        verifiable_facts=[
            "Stone cottages in the Cotswolds used thick wool cloaks and oak pegs near the entrance.",
            "Barley tea was steeped in stoneware cups beside low wood fires.",
        ],
        period_material_vocabulary=["wool coat", "oak peg", "stoneware cup", "hearth coals"],
        anachronisms_to_avoid=["plastic", "electric kettle"],
        real_entities=[
            FactSheetEntity(name="Cotswold Cottage", type="place", verified_role_or_detail="Limestone cottage"),
            FactSheetEntity(name="Gloucestershire", type="place", verified_role_or_detail="English county"),
        ],
    )
    blueprint = ScriptBlueprint(
        working_topic="Winter Evening in a Cotswold Cottage",
        era_and_setting="Winter 1780, Cotswold Cottage, Gloucestershire",
        environment="interior_apothecary",
        core_angle="A slow indoor evening moving from doorway to tea to quiet rest.",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(
            exact_location="Cotswold Cottage, Gloucestershire",
            entities=card.real_entities,
            key_dates=[],
            confirmed_facts=card.verifiable_facts,
            disputed_or_unknown=[],
        ),
        visual_anchors=["Limestone doorway with winter dusk", "Stoneware cup beside dim hearth coals"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Stepping Inside",
                target_words=80,
                purpose="setting_scene",
                beats=["Arrive from the lane and hang the wool coat on the oak peg."],
                exclusive_facts=["Hang the damp wool coat on the oak peg inside the Cotswold Cottage."],
                do_not_reveal_yet=["Watch snow through the frosted pane as the fire dims."],
            ),
            BlueprintBlock(
                block_index=2,
                title="Warm Barley Tea",
                target_words=80,
                purpose="reflection_outro",
                beats=["Steep barley tea and watch the hearth coals dim over Gloucestershire."],
                exclusive_facts=["Pour hot barley tea into a stoneware cup and listen to the wind outside."],
                do_not_reveal_yet=[],
            ),
        ],
    )

    block1 = BlockWriterOutput(
        narration_text=(
            "You close the timber door of the Cotswold Cottage against the Gloucestershire dusk. "
            "You slip off your wool coat and hang it on the oak peg near the threshold."
        ),
        updated_rolling_summary="You step inside and hang your wool coat on the oak peg.",
        updated_active_props_and_setting="Cotswold Cottage entry, dusk, oak peg.",
        new_facts_or_names_introduced=["Cotswold Cottage", "Gloucestershire"],
        used_imagery=["wool coat", "oak peg"],
    )
    block2_bad = BlockWriterOutput(
        narration_text=(
            "This room is a comforting cocoon that exudes a homely atmosphere while warm cedar fills your nostrils. "
            "Your wool coat still dries near the oak peg as you sit in a gentle embrace."
        ),
        updated_rolling_summary="Bad draft with AI cliches and repeated coat.",
        updated_active_props_and_setting="Cotswold Cottage hearth.",
        new_facts_or_names_introduced=[],
        used_imagery=["wool coat"],
    )
    block2_fixed = BlockWriterOutput(
        narration_text=(
            "At the kitchen bench you pour hot barley tea into a heavy stoneware cup and let its warmth reach your fingers. "
            "Beyond the frosted windowpane, quiet snow drifts across Gloucestershire while the hearth coals sink to a dull red."
        ),
        updated_rolling_summary="You drink barley tea by the window as the hearth coals fade.",
        updated_active_props_and_setting="Cotswold Cottage window and dimming hearth.",
        new_facts_or_names_introduced=["barley tea"],
        used_imagery=["stoneware cup", "frosted windowpane", "hearth coals"],
    )
    qa_clean = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    fake_llm = _FakeLLM(
        [
            _resp(card),
            _resp(blueprint),
            _resp(block1),
            _resp(block2_bad),
            _resp(qa_clean),
            _resp(block2_fixed),
            _resp(qa_clean),
        ]
    )

    res = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261222_sleep_qual_01",
        test_mode=False,
        runs_dir=tmp_path / "runs",
        prompts_dir=PROMPTS_DIR,
        db_path=tmp_path / "t.db",
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 8
    regen_prompt = str(fake_llm.calls[5]["prompt"])
    assert "Write block 2 of 2" in regen_prompt
    assert "comforting cocoon" in regen_prompt.lower()
    assert "wool coat" in regen_prompt.lower()

    narration = " ".join(s.narration_text for s in res.script.scenes)
    assert "comforting cocoon" not in narration.lower()
    assert "stoneware cup" in narration
    assert res.qa_report_path is not None
    assert load_json_model(ScriptQAReport, res.qa_report_path).passed is True


def test_sleep_prompts_and_guards_environment_lock_transitions_and_adjectives() -> None:
    outline_sleep = (PROMPTS_DIR / "01a_outline_sleep.md").read_text(encoding="utf-8")
    writer_sleep = (PROMPTS_DIR / "01b_block_writer_sleep.md").read_text(encoding="utf-8")
    qa_sleep = (PROMPTS_DIR / "01c_script_qa_sleep.md").read_text(encoding="utf-8")

    assert "environment_lock" in outline_sleep
    assert "visual_mood" in outline_sleep
    assert "105" in outline_sleep
    assert "{{environment_lock_json}}" in writer_sleep
    assert "200 palabras" in writer_sleep
    assert "Next," in writer_sleep
    assert "{{environment_lock_json}}" in qa_sleep
    assert "environment_lock" in qa_sleep

    # Environment lock contradiction: overcast steady_rain + sky_visible=False -> flags stars/clear moon
    env_hits = detect_sleep_environment_contradictions(
        "Rain taps steadily on the carriage roof while bright starlight and a clear moon shine overhead.",
        sky_visible=False,
        weather="steady_rain",
    )
    assert any("starlight" in h.lower() for h in env_hits)
    assert any("clear moon" in h.lower() for h in env_hits)

    # Negated sky mention under overcast rain -> allowed
    assert (
        detect_sleep_environment_contradictions(
            "Rain taps steadily on the carriage roof beneath heavy clouds, with no stars overhead.",
            sky_visible=False,
            weather="steady_rain",
        )
        == []
    )

    # Procedural transitions flagged
    trans_hits = detect_sleep_procedural_transitions(
        "You cross the stone bridge in silence. Next, the carriage turns left. Then, the horses slow."
    )
    assert len(trans_hits) == 2

    # Sensory adjective repeated within 150 words flagged
    adj_hits = detect_sleep_sensory_adjective_overuse(
        "You rest against the soft velvet cushion as the rain hums outside. "
        "A few breaths later, a soft breeze brushes the curtain hem.",
        window_words=150,
    )
    assert adj_hits and adj_hits[0][0] == "soft"

    # Deterministic QA with EnvironmentLock flags contradiction, procedural transition, and adjective reuse
    env_lock = EnvironmentLock(
        time_of_day="night",
        weather="steady_rain",
        sky_visible=False,
        ambient_sound_profile="muffled_rain_on_carriage_roof_and_soft_wheels",
    )
    bad_block = GeneratedBlockRecord(
        block_index=1,
        title="Forest Road",
        purpose="setting_scene",
        narration_text=(
            "You settle into the leather cushion as gentle rain taps the carriage roof beneath a clear moon. "
            "Next, you listen to the gentle rhythm of iron wheels along the wet lane."
        ),
        updated_rolling_summary="Carriage rolls down the forest road.",
        updated_active_props_and_setting="Inside covered carriage, steady rain.",
        new_facts_or_names_introduced=["forest road"],
        used_imagery=["leather cushion"],
    )
    issues = stage_script.run_deterministic_qa(
        [bad_block],
        channel_mode="sleep_history",
        environment_lock=env_lock,
    )
    issue_quotes = {i.quote.lower() for i in issues}
    assert "clear moon" in issue_quotes
    assert "next," in issue_quotes
    assert "gentle" in issue_quotes

    # Visual mood propagates from BlueprintBlock.visual_mood to Scene.mood
    bp = ScriptBlueprint(
        working_topic="Rainy Carriage Ride Through the Black Forest",
        era_and_setting="Autumn 1840, Black Forest",
        environment="forest",
        environment_lock=env_lock,
        core_angle="A slow nocturnal carriage journey to a warm hearth.",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(
            exact_location="Black Forest, Baden",
            entities=[
                FactSheetEntity(name="Black Forest", type="place", verified_role_or_detail="Wooded hills"),
                FactSheetEntity(name="Freiburg", type="place", verified_role_or_detail="Market town"),
            ],
        ),
        visual_anchors=["Rain streaks across a dark carriage windowpane"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Forest Road",
                target_words=100,
                purpose="setting_scene",
                beats=["Carriage enters the wooded road under steady rain."],
                visual_mood="rain_on_carriage_window",
            )
        ],
    )
    doc = stage_script._assemble_script_document(
        job_id="20261222_env_lock_01",
        channel_cfg=_channel("sleep_history"),
        blueprint=bp,
        blocks=[bad_block],
        target_duration_sec=60,
        test_mode=True,
    )
    assert doc.scenes[0].mood == "rain_on_carriage_window"
