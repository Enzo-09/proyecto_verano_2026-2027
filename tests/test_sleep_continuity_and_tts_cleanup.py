"""Pruebas de continuidad de `world_state`, anti-monotonía, vocabulario sleep-safe y normalización pre-TTS."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from src.audio_master import segment_narration_for_pauses
from src.models import (
    BlockWriterOutput,
    BlueprintBlock,
    EnvironmentLock,
    FactSheet,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    ScriptBlueprint,
    ScriptQAReport,
    SleepSceneBible,
    SleepWorldState,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_sleep_unsafe_vocabulary,
    detect_sleep_world_state_contradictions,
    detect_sleep_you_opener_monotony,
)
from src.tts_text_normalizer import (
    clean_single_newlines,
    normalize_text_for_tts,
    normalize_tts_punctuation,
)
from src.utils import load_channel_config

script_stage = importlib.import_module("src.stages.01_script")


# ---------------------------------------------------------------------------
# 1. Persistent `world_state` across scenes
# ---------------------------------------------------------------------------


def test_world_state_detects_cabin_cloak_to_stone_corridor_wool_coat_teleport() -> None:
    prev_state = SleepWorldState(
        current_location="Wooden forest cabin hearth",
        clothing_worn="woven wool cloak over a linen tunic",
        time_of_night="late evening",
        weather="light mist",
        lighting="warm hearth embers and a single oil lamp",
        last_physical_position="Sitting beside the wooden hearth inside the forest cabin",
    )
    bad_curr_state = SleepWorldState(
        current_location="Stone torchlit corridors",
        clothing_worn="heavy wool coat",
        time_of_night="late evening",
        weather="light mist",
        lighting="flickering wall torches along the stone passage",
        last_physical_position="Standing in the stone torchlit corridor",
    )
    bad_text = (
        "Torchlight flickers across cold stone corridors as your heavy wool coat brushes the archway. "
        "Shadows lengthen down the vaulted stone passage."
    )

    issues = detect_sleep_world_state_contradictions(prev_state, bad_curr_state, bad_text)
    kinds = {kind for kind, _, _ in issues}
    quotes = " | ".join(q for _, q, _ in issues)
    assert "prop_contradiction" in kinds
    assert "continuity_reset" in kinds
    assert "clothing_worn" in quotes
    assert "location teleport" in quotes


def test_world_state_allows_smooth_physical_transition_and_consistent_clothing() -> None:
    prev_state = SleepWorldState(
        current_location="Wooden forest cabin hearth",
        clothing_worn="woven cloak over a linen tunic",
        time_of_night="late evening",
        weather="light mist",
        lighting="warm hearth embers and a single oil lamp",
        last_physical_position="Sitting beside the wooden hearth inside the forest cabin",
    )
    good_curr_state = SleepWorldState(
        current_location="Wooden forest cabin doorway and covered porch",
        clothing_worn="woven cloak over a linen tunic",
        time_of_night="late evening",
        weather="light mist",
        lighting="warm hearth embers glowing through the cabin window",
        last_physical_position="Leaning calmly against the timber porch railing",
    )
    good_text = (
        "Rising slowly from the hearth chair, you cross the timber floorboards toward the wooden latch. "
        "The woven cloak rests warmly over your shoulders as the door opens onto the sheltered porch. "
        "Cool mist settles among the pines while the lantern glow stays soft behind the glass."
    )

    issues = detect_sleep_world_state_contradictions(prev_state, good_curr_state, good_text)
    assert issues == []


# ---------------------------------------------------------------------------
# 2. Break sentence-opener monotony
# ---------------------------------------------------------------------------


def test_detect_sleep_you_opener_monotony_flags_overuse_and_consecutive_paragraphs() -> None:
    monotonous = (
        "You step onto the quiet porch. You listen to the distant wind. You feel the weight of the evening.\n\n"
        "You notice the soft lantern light. You pause beside the timber rail. You feel the weight of the cloak."
    )
    violations = detect_sleep_you_opener_monotony(monotonous, max_you_ratio=0.40)
    joined = " | ".join(violations)
    assert "exceed 40% limit" in joined
    assert "Consecutive paragraphs open with overused" in joined
    assert "You feel the weight of" in joined


def test_detect_sleep_you_opener_monotony_passes_balanced_environmental_prose() -> None:
    balanced = (
        "Cool pine air drifts across the sheltered porch while lantern light warms the timber planks. "
        "A distant owl calls once from the misty ridge, and the embers inside hum with steady heat. "
        "You settle quietly against the wooden rail.\n\n"
        "Soft rain beads along the eaves in a slow, unhurried rhythm. "
        "The scent of cedar and warm tea lingers near the doorway. "
        "Moonlight rests faintly on the mist beyond the clearing. "
        "You breathe slowly as the night grows still."
    )
    violations = detect_sleep_you_opener_monotony(balanced, max_you_ratio=0.40)
    assert violations == []


# ---------------------------------------------------------------------------
# 3. Sleep-safe vocabulary filter (including negated forms)
# ---------------------------------------------------------------------------


def test_detect_sleep_unsafe_vocabulary_catches_eerie_and_negated_oppressive() -> None:
    text = (
        "The quiet woods are not oppressive tonight, and nothing feels eerie or ominous. "
        "Even the decaying timber sheds no dread, though an eerily pale mist drifts past "
        "with a faintly haunting, creepy stillness."
    )
    found = {w.lower() for w in detect_sleep_unsafe_vocabulary(text)}
    for expected in ("oppressive", "eerie", "ominous", "decaying", "dread", "eerily", "haunting", "creepy"):
        assert expected in found


def test_detect_sleep_unsafe_vocabulary_passes_warm_calming_imagery() -> None:
    calm_text = (
        "Warm cedar embers glow softly against the stone hearth. "
        "The night air carries the clean scent of rain-washed pine needles, "
        "and a steady hush rests over the timber eaves."
    )
    assert detect_sleep_unsafe_vocabulary(calm_text) == []


# ---------------------------------------------------------------------------
# 4. Pre-TTS text normalization
# ---------------------------------------------------------------------------


def test_normalize_tts_punctuation_and_line_breaks_prevent_mid_phrase_pauses() -> None:
    raw = "You breathe in the cool ... forest air,\n\nand settle beside the warm,, quiet hearth  .\n"
    cleaned = normalize_text_for_tts(raw, language="en")
    assert "..." not in cleaned
    assert ",," not in cleaned
    assert "\n\n" not in cleaned
    assert "breathe in the cool forest air, and settle beside the warm, quiet hearth." in cleaned

    # Also test Unicode ellipsis and spaced em-dash mid-phrase
    assert normalize_tts_punctuation("breathe in the cool… forest air") == "breathe in the cool forest air"
    assert normalize_tts_punctuation("breathe in the cool . . . forest air") == "breathe in the cool forest air"
    assert normalize_tts_punctuation("the air -- cool and still.") == "the air, cool and still."

    # segment_narration_for_pauses must keep the phrase together with 0 mid-phrase pause
    segs = segment_narration_for_pauses(raw, pacing_profile="sleep_history", seed_key="sleep_norm")
    assert len(segs) == 1
    assert segs[0][1] == 0
    assert "cool forest air" in segs[0][0]


def test_clean_single_newlines_preserves_real_paragraphs_but_heals_mid_sentence_breaks() -> None:
    raw = (
        "Lantern light warms the timber wall.\n\n"
        "You breathe in the cool\n\nforest air while mist drifts over the pines."
    )
    cleaned = clean_single_newlines(raw)
    assert cleaned == (
        "Lantern light warms the timber wall.\n\n"
        "You breathe in the cool forest air while mist drifts over the pines."
    )


# ---------------------------------------------------------------------------
# 5. End-to-end sample sleep script generation (mocked LLM verifying world_state)
# ---------------------------------------------------------------------------


class _FakeSleepWorldStateLLM(LLMProvider):
    """Simula generación de 3 bloques sleep: el bloque 2 intenta teletransportarse la 1.ª vez y se corrige."""

    def __init__(self) -> None:
        self.writer_prompts: list[str] = []
        self.block2_attempts = 0

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: type[Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if json_schema is HistoricalCard:
            return LLMResponse(
                content=HistoricalCard(
                    exact_period="1784",
                    thumbnail_date_label="1784",
                    specific_location="Timber forest cabin in Vermont",
                    verifiable_facts=[
                        "Timber cabins in 1784 Vermont relied on stone hearths and woven wool cloaks.",
                        "Tallow lamps and pine embers provided gentle evening illumination.",
                    ],
                    period_material_vocabulary=["woven wool cloak", "timber hearth", "tallow lamp", "pine floorboards"],
                    anachronisms_to_avoid=["flashlight", "radiator"],
                    real_entities=[
                        FactSheetEntity(name="Vermont Timber Cabin", type="place", verified_role_or_detail="1784 hearth shelter"),
                        FactSheetEntity(name="Green Mountain Pines", type="place", verified_role_or_detail="Surrounding forest"),
                    ],
                ),
                input_tokens=50,
                output_tokens=50,
                model="fake-sleep",
                estimated_cost_usd=0.0,
            )

        if json_schema is ScriptBlueprint:
            return LLMResponse(
                content=ScriptBlueprint(
                    working_topic="A Quiet Autumn Night in a 1784 Vermont Timber Cabin",
                    era_and_setting="Timber forest cabin in Vermont, 1784",
                    environment="cabin_woods",
                    environment_lock=EnvironmentLock(
                        time_of_day="night",
                        weather="light_mist",
                        sky_visible=False,
                        ambient_sound_profile="soft_hearth_and_pine_mist",
                    ),
                    sleep_scene_bible=SleepSceneBible(
                        historical_setting="Timber forest cabin in Vermont, 1784",
                        time_of_day="night",
                        location_progression=[
                            "Timber cabin hearth room",
                            "Covered wooden porch of the cabin",
                            "Warm timber sleeping alcove inside the cabin",
                        ],
                        sensory_palette=["warm hearth embers", "woven wool cloak", "cedar floorboards", "soft pine mist"],
                        language="en",
                    ),
                    core_angle="A peaceful nocturnal evening settling into a 1784 Vermont timber cabin.",
                    tone_profile="calm_sleep",
                    fact_sheet=FactSheet(
                        exact_location="Timber forest cabin in Vermont",
                        entities=[
                            FactSheetEntity(name="Vermont Timber Cabin", type="place", verified_role_or_detail="1784 shelter"),
                            FactSheetEntity(name="Green Mountain Pines", type="place", verified_role_or_detail="Forest outside"),
                        ],
                        confirmed_facts=["Hearth fires burned through autumn nights in Vermont cabins."],
                    ),
                    visual_anchors=["Warm hearth embers inside a dark timber cabin", "Misty pine silhouettes at night"],
                    blocks=[
                        BlueprintBlock(
                            block_index=1,
                            title="Hearth Arrival",
                            target_words=80,
                            purpose="setting_scene",
                            beats=["Settle by the hearth inside the Vermont Timber Cabin"],
                            exclusive_facts=["tallow lamp", "woven wool cloak"],
                            visual_mood="hearth_ember_glow",
                        ),
                        BlueprintBlock(
                            block_index=2,
                            title="Porch Mist",
                            target_words=80,
                            purpose="rising_detail",
                            beats=["Step smoothly onto the sheltered porch overlooking the Green Mountain Pines"],
                            exclusive_facts=["porch rail", "pine mist"],
                            visual_mood="misty_forest_silhouettes",
                        ),
                        BlueprintBlock(
                            block_index=3,
                            title="Quiet Rest",
                            target_words=80,
                            purpose="reflection_outro",
                            beats=["Return inside the Vermont Timber Cabin and drift toward sleep"],
                            exclusive_facts=["wool quilt", "dying embers"],
                            visual_mood="warm_lantern_glow",
                        ),
                    ],
                ),
                input_tokens=50,
                output_tokens=50,
                model="fake-sleep",
                estimated_cost_usd=0.0,
            )

        if json_schema is BlockWriterOutput:
            self.writer_prompts.append(system)
            if "Write block 1 of" in prompt:
                return LLMResponse(
                    content=BlockWriterOutput(
                        narration_text=(
                            "Amber light from the tallow lamp rests along the timber walls of the Vermont Timber Cabin. "
                            "Pine embers settle with a soft crackle inside the stone hearth while mist gathers outside. "
                            "You sit in a carved chair, wrapped comfortably in your woven wool cloak."
                        ),
                        updated_rolling_summary="Settled beside the hearth in the Vermont Timber Cabin wearing a woven wool cloak.",
                        updated_active_props_and_setting="Timber cabin hearth room, seated, woven wool cloak, night.",
                        new_facts_or_names_introduced=["Vermont Timber Cabin"],
                        used_imagery=["tallow lamp", "stone hearth"],
                        world_state=SleepWorldState(
                            current_location="Timber cabin hearth room",
                            clothing_worn="woven wool cloak over a linen tunic",
                            time_of_night="late evening",
                            weather="light mist",
                            lighting="warm hearth embers and a single tallow lamp",
                            last_physical_position="Sitting in a carved wooden chair beside the cabin hearth",
                        ),
                    ),
                    input_tokens=50,
                    output_tokens=50,
                    model="fake-sleep",
                estimated_cost_usd=0.0,
                )

            if "Write block 2 of" in prompt:
                self.block2_attempts += 1
                if self.block2_attempts == 1:
                    # 1st attempt intentionally teleports to stone torchlit corridors + heavy wool coat!
                    return LLMResponse(
                        content=BlockWriterOutput(
                            narration_text=(
                                "Torchlight flickers down stone torchlit corridors while your heavy wool coat brushes the archway. "
                                "Cold flagstones stretch ahead in silence."
                            ),
                            updated_rolling_summary="Teleported into stone corridors.",
                            updated_active_props_and_setting="Stone corridor, heavy wool coat.",
                            new_facts_or_names_introduced=["Green Mountain Pines"],
                            used_imagery=["wall torches"],
                            world_state=SleepWorldState(
                                current_location="Stone torchlit corridors",
                                clothing_worn="heavy wool coat",
                                time_of_night="late evening",
                                weather="light mist",
                                lighting="flickering wall torches",
                                last_physical_position="Standing in a stone torchlit corridor",
                            ),
                        ),
                        input_tokens=50,
                        output_tokens=50,
                        model="fake-sleep",
                estimated_cost_usd=0.0,
                    )
                # 2nd attempt (after automatic world_state regeneration) smoothly transitions!
                return LLMResponse(
                    content=BlockWriterOutput(
                        narration_text=(
                            "Rising slowly from your seat, you cross the cedar floorboards and unlatch the cabin door. "
                            "Warmth stays tucked around your shoulders as cool air meets the sheltered porch. "
                            "Silver mist drifts quietly through the Green Mountain Pines beyond the timber eaves."
                        ),
                        updated_rolling_summary="Stepped from the hearth chair onto the covered porch still in the woven wool cloak.",
                        updated_active_props_and_setting="Covered wooden porch, woven wool cloak, night mist.",
                        new_facts_or_names_introduced=["Green Mountain Pines"],
                        used_imagery=["cedar floorboards", "timber eaves"],
                        world_state=SleepWorldState(
                            current_location="Covered wooden porch of the timber cabin",
                            clothing_worn="woven wool cloak over a linen tunic",
                            time_of_night="late evening",
                            weather="light mist",
                            lighting="soft amber light spilling through the cabin window",
                            last_physical_position="Standing calmly by the wooden porch railing",
                        ),
                    ),
                    input_tokens=50,
                    output_tokens=50,
                    model="fake-sleep",
                estimated_cost_usd=0.0,
                )

            return LLMResponse(
                content=BlockWriterOutput(
                    narration_text=(
                        "Turning back from the porch railing, you step inside the Vermont Timber Cabin and close the iron bolt. "
                        "A quiet hush fills the room as the embers fade to a low ruby glow. "
                        "Dry linen and quiet warmth settle over the sleeping alcove."
                    ),
                    updated_rolling_summary="Returned inside the cabin alcove to rest.",
                    updated_active_props_and_setting="Timber sleeping alcove, quiet rest, night.",
                    new_facts_or_names_introduced=["Vermont Timber Cabin"],
                    used_imagery=["ruby glow", "wooden latch"],
                    world_state=SleepWorldState(
                        current_location="Warm timber sleeping alcove inside the cabin",
                        clothing_worn="linen tunic with woven wool cloak folded beside the bed",
                        time_of_night="midnight",
                        weather="light mist",
                        lighting="low ruby hearth embers",
                        last_physical_position="Resting peacefully beneath the quilt in the cabin alcove",
                    ),
                ),
                input_tokens=50,
                output_tokens=50,
                model="fake-sleep",
                estimated_cost_usd=0.0,
            )

        if json_schema is ScriptQAReport:
            return LLMResponse(
                content=ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[]),
                input_tokens=20,
                output_tokens=20,
                model="fake-sleep",
                estimated_cost_usd=0.0,
            )

        # Preflight QA passthrough
        return LLMResponse(content=prompt, input_tokens=10, output_tokens=10, model="fake-sleep",
                estimated_cost_usd=0.0)


def test_sleep_pipeline_passes_world_state_and_auto_repairs_teleportation(tmp_path: Path) -> None:
    cfg, _ = load_channel_config("scifi_hfy_en")
    llm = _FakeSleepWorldStateLLM()

    result = script_stage.run_script_stage(
        cfg,
        job_id="sleep_ws_test",
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "test.db",
        llm=llm,
        test_mode=False,
        force=True,
    )
    doc = result.script

    assert len(doc.scenes) == 3
    # Block 2 was automatically regenerated once after world_state caught the stone corridor / wool coat teleport!
    assert llm.block2_attempts == 2

    # Verify world_state was passed in prompt for block 2 and block 3
    assert any("Sitting in a carved wooden chair beside the cabin hearth" in p for p in llm.writer_prompts)
    assert any("Standing calmly by the wooden porch railing" in p for p in llm.writer_prompts)

    # Verify final assembled script has 100% consistent clothing, location, and zero unsafe words
    full_text = "\n\n".join(s.narration_text for s in doc.scenes)
    assert "stone torchlit corridors" not in full_text.lower()
    assert "heavy wool coat" not in full_text.lower()
    assert "woven wool cloak" in full_text.lower()
    assert detect_sleep_unsafe_vocabulary(full_text) == []
    for scene in doc.scenes:
        assert detect_sleep_you_opener_monotony(scene.narration_text, max_you_ratio=0.40) == []

    # Verify persisted 02a_blocks_progress.json contains world_state for every block
    progress_raw = json.loads((tmp_path / "runs" / "sleep_ws_test" / "02a_blocks_progress.json").read_text(encoding="utf-8"))
    assert len(progress_raw["blocks"]) == 3
    assert progress_raw["blocks"][0]["world_state"]["clothing_worn"] == "woven wool cloak over a linen tunic"
    assert progress_raw["blocks"][1]["world_state"]["clothing_worn"] == "woven wool cloak over a linen tunic"


def test_sleep_channel_config_preserves_voice_pacing_ambience_and_dark_visuals() -> None:
    cfg, _ = load_channel_config("scifi_hfy_en")
    assert cfg.channel_mode == "sleep_history"
    assert cfg.tts.voice == "edge_like_calm"
    assert cfg.tts.speed == 0.90
    assert cfg.tts.pacing_profile == "sleep_history"
    assert cfg.tts.sentence_pause_ms_range == (850, 1200)
    assert cfg.tts.paragraph_pause_ms_range == (1800, 2500)
    assert cfg.audio.voice_postprocess_profile == "sleep_warm"
    assert cfg.audio.ambient_db == -28.0
    assert cfg.visual.mode == "atmosphere"
    assert cfg.visual.crossfade_sec == 5.0
    assert cfg.visual.sleep_dim_max_opacity == 0.55


def test_sleep_spatial_state_catches_hearth_candle_to_bed_oil_lamp_teleport() -> None:
    from src.script_guards import detect_sleep_world_state_contradictions

    prev_state = SleepWorldState(
        current_location="Timber cabin hearth room",
        current_posture="Seated in the wooden armchair facing the fireplace",
        active_light_source="single tallow candle on the hearth shelf",
        used_sensory_motifs=["dimly lit by a single candle"],
        clothing_worn="woven wool cloak over a linen tunic",
        time_of_night="late evening",
        weather="clear night",
        lighting="single tallow candle on the hearth shelf",
        last_physical_position="Seated in the wooden armchair facing the fireplace",
    )
    teleport_state = SleepWorldState(
        current_location="Timber cabin sleeping nook",
        current_posture="Sitting on the edge of the bed",
        active_light_source="single oil lamp on the bedside table",
        used_sensory_motifs=["dimly lit by a single oil lamp"],
        clothing_worn="woven wool cloak over a linen tunic",
        time_of_night="late evening",
        weather="clear night",
        lighting="single oil lamp on the bedside table",
        last_physical_position="Sitting on the edge of the bed",
    )
    teleport_text = (
        "The sleeping nook is dimly lit by a single oil lamp on the nightstand. "
        "Warm blankets rest around your knees on the bed while quiet wood creaks."
    )
    hits = detect_sleep_world_state_contradictions(prev_state, teleport_state, teleport_text)
    assert any("transition" in h[2].lower() or "teleport" in h[1].lower() for h in hits)
    assert any("active_light_source" in h[1] or "light source" in h[2].lower() for h in hits)

    smooth_text = (
        "You rise slowly from the armchair, blow out the tallow candle, and walk across the floorboards to the sleeping nook. "
        "Lighting the small oil lamp beside the quilt, you pull back the wool blanket and settle onto the mattress."
    )
    smooth_hits = detect_sleep_world_state_contradictions(prev_state, teleport_state, smooth_text)
    assert smooth_hits == []


def test_sleep_sensory_motif_repetition_and_syntactic_monotony_guards() -> None:
    from src.script_guards import (
        detect_sleep_sensory_motif_repetition,
        detect_sleep_syntactic_monotony,
        extract_sleep_sensory_motifs,
    )

    block1 = (
        "The cabin is dimly lit by a single candle resting near the hearth. "
        "Outside the timber eaves, crickets chirp in the dark grass. "
        "The night air is cool against the windowpane."
    )
    block2 = (
        "The sleeping corner is dimly lit by a single oil lamp beside the frame. "
        "Beyond the shutters, crickets chirp softly while the air is cool."
    )
    motifs_1 = extract_sleep_sensory_motifs(block1)
    assert "dimly lit by a single ..." in motifs_1
    assert "crickets chirp" in motifs_1
    assert "cool night air" in motifs_1

    rep_hits = detect_sleep_sensory_motif_repetition(
        [(1, block1, motifs_1), (2, block2, [])],
        window_blocks=2,
    )
    repeated_labels = {label for _, label, _ in rep_hits}
    assert "dimly lit by a single ..." in repeated_labels
    assert "crickets chirp" in repeated_labels
    assert "cool night air" in repeated_labels

    monotonous_gerunds = (
        "Moonlight rests on the porch, casting pale ribbons across the wood. "
        "A slow breeze moves through the pines, filling the clearing with resin. "
        "Low embers shift inside the grate, creating a hush along the walls."
    )
    syn_hits = detect_sleep_syntactic_monotony(monotonous_gerunds)
    assert syn_hits

    varied_prose = (
        "Silence settles over the timber porch. "
        "Far across the valley, a slow wind moves through the high pine needles and fades before it reaches the eaves. "
        "The boards are dry underfoot. "
        "Inside the hearth room, one low ember glows deep orange beneath a crust of soft grey ash while the kettle cools on its iron hook."
    )
    assert detect_sleep_syntactic_monotony(varied_prose) == []


def test_sleep_visual_scene_types_low_brightness_and_smooth_crossfade_planning(tmp_path: Path) -> None:
    from PIL import Image, ImageStat

    from src.models import Scene
    from src.video_render import plan_sleep_segments
    from src.visual_scenes import classify_sleep_scene_visual_type, render_sleep_atmosphere_plate

    exterior_scene = Scene(
        scene_id=1,
        chapter_title="Moonlit Garden Path",
        narration_text="You walk along the quiet forest path under pale moonlight and distant stars.",
        visual_prompt="Dark night exterior forest path under a crescent moon",
        mood="serene_night",
    )
    hearth_scene = Scene(
        scene_id=2,
        chapter_title="Beside the Hearth",
        narration_text="Warm embers settle inside the stone fireplace as a candle burns on the timber mantel.",
        visual_prompt="Warm dark cabin interior with glowing hearth embers",
        mood="warm_hearth_glow",
    )
    bedroom_scene = Scene(
        scene_id=3,
        chapter_title="Quiet Slumber",
        narration_text="You pull back the quilt on the bed, rest your head on the pillow, and drift off to sleep.",
        visual_prompt="Dimly lit bedroom with a soft bedside halo",
        mood="deep_sleep",
    )

    assert classify_sleep_scene_visual_type(scene=exterior_scene) == "exterior_moon"
    assert classify_sleep_scene_visual_type(scene=hearth_scene) == "warm_hearth_interior"
    assert classify_sleep_scene_visual_type(scene=bedroom_scene) == "dim_bedroom"

    for vtype in ("exterior_moon", "warm_hearth_interior", "dim_bedroom"):
        out = render_sleep_atmosphere_plate(
            tmp_path / f"sleep_{vtype}.png",
            theme="cabin_woods",
            scene_index=0,
            width=480,
            height=270,
            scene_visual_type=vtype,  # type: ignore[arg-type]
        )
        assert out.is_file()
        with Image.open(out) as img:
            luma = float(ImageStat.Stat(img.convert("L")).mean[0])
            assert 48.0 <= luma <= 78.0

    # Crossfade suave de 3-5 segundos respetado en videos cortos y largos
    count_short, seg_short, fade_short = plan_sleep_segments(42.0, crossfade_sec=3.5)
    assert count_short >= 2
    assert 3.0 <= fade_short <= 5.0
    assert seg_short > fade_short * 2.0

    count_long, seg_long, fade_long = plan_sleep_segments(360.0, crossfade_sec=4.0)
    assert count_long >= 2
    assert 3.0 <= fade_long <= 5.0
    assert seg_long > fade_long * 2.0
