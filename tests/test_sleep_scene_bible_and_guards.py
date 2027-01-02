"""Tests de Sleep Scene Bible, coherencia nocturna, anáfora, lógica física, idioma y Ken Burns."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.models import (
    AudioConfig,
    BlueprintBlock,
    BlockWriterOutput,
    ChannelConfig,
    EnvironmentLock,
    FactSheet,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    LLMConfig,
    PackagingConfig,
    ScriptBlueprint,
    ScriptQAReport,
    SleepSceneBible,
    SourceConfig,
    TTSConfig,
    VisualConfig,
    load_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_foreign_language_and_charset,
    detect_sleep_abrupt_scene_jump,
    detect_sleep_daytime_contradictions,
    detect_sleep_physical_illogic,
    detect_sleep_you_anaphora,
)
from src.video_render import (
    SLEEP_KEN_BURNS_ZOOM_MAX,
    _build_ken_burns_filter,
    plan_sleep_segments,
)
from src.visual_scenes import infer_environment, resolve_sleep_segment_theme

stage_script = importlib.import_module("src.stages.01_script")


def _sleep_channel() -> ChannelConfig:
    return ChannelConfig(
        channel_id="bedtime_test_en",
        name="Bedtime History",
        channel_mode="sleep_history",
        language="en",
        niche="relaxing_bedtime_history_for_sleep",
        source=SourceConfig(type="original", min_words=2500),
        llm=LLMConfig(provider="ollama", model="qwen2.5:7b", temperature=0.5),
        tts=TTSConfig(provider="kokoro", voice="edge_like_calm", speed=0.9),
        audio=AudioConfig(ambient_db=-28.0, target_lufs=-16.0),
        visual=VisualConfig(
            mode="atmosphere",
            resolution="1920x1080",
            fps=30,
            enable_subtitles=False,
            burn_subtitles=False,
            crossfade_sec=5.0,
        ),
        packaging=PackagingConfig(
            thumbnail_template="templates/thumbnails/sleep_history.html",
            brand_colors=["#0C1220", "#EAB308"],
        ),
    )


def test_sleep_scene_bible_contract_enforces_nocturnal_time_and_location_count() -> None:
    bible = SleepSceneBible(
        historical_setting="Renaissance Florence, 1482",
        time_of_day="night",
        location_progression=[
            "Quiet cobblestone lane near the Arno",
            "Covered stone portico with iron oil lamps",
            "Silent wood-paneled apothecary study",
        ],
        sensory_palette=[
            "Warm amber oil lamp glow",
            "Cool limestone walls",
            "Distant water lapping against stone piers",
        ],
        language="en",
    )
    assert bible.time_of_day == "night"
    assert len(bible.location_progression) == 3

    with pytest.raises(ValidationError):
        SleepSceneBible(
            historical_setting="Renaissance Florence, 1482",
            time_of_day="morning",  # type: ignore[arg-type]
            location_progression=["A", "B", "C"],
            sensory_palette=["Warm lamp"],
            language="en",
        )

    with pytest.raises(ValidationError):
        SleepSceneBible(
            historical_setting="Renaissance Florence, 1482",
            time_of_day="dusk",
            location_progression=["Only one", "Only two"],
            sensory_palette=["Warm lamp"],
            language="en",
        )


def test_sleep_daytime_and_sunrise_contradictions_detected() -> None:
    bad = (
        "The sunrise pours over the valley under a bright blue sky, "
        "promising a long peaceful day ahead."
    )
    hits = detect_sleep_daytime_contradictions(bad)
    assert any("sunrise" in h.lower() for h in hits)
    assert any("bright blue sky" in h.lower() for h in hits)
    assert any("long peaceful day ahead" in h.lower() for h in hits)

    safe = "Hours before sunrise, the courtyard stays hushed under dark clouds and warm oil lamps."
    assert detect_sleep_daytime_contradictions(safe) == []


def test_sleep_you_anaphora_limit_and_physical_illogic() -> None:
    ok_text = (
        "You pause beside the stone arch. You rest one hand on the cool rail. "
        "Distant river water murmurs beneath the bridge. You breathe out slowly."
    )
    assert detect_sleep_you_anaphora(ok_text, max_consecutive=2) == []

    bad_anaphora = (
        "You pause beside the stone arch. You rest one hand on the cool rail. "
        "You listen to the quiet alley. You notice the lantern flame."
    )
    assert len(detect_sleep_you_anaphora(bad_anaphora, max_consecutive=2)) == 1

    illogical = (
        "You slip on your thick leather gloves against the chill, then dip your hands into the cool stone basin."
    )
    assert detect_sleep_physical_illogic(illogical)

    logical = (
        "You slip off your leather gloves and set them on the ledge, then dip your bare hands into the cool stone basin."
    )
    assert detect_sleep_physical_illogic(logical) == []


def test_sleep_abrupt_scene_jump_detected_and_gradual_transition_accepted() -> None:
    prev_block = (
        "Pine needles cushion the narrow forest trail beneath the dark canopy. "
        "Cool resin scents the night air among the oak trees."
    )
    abrupt_next = (
        "Rows of tall bookshelves tower across the silent library. "
        "Old parchment scrolls rest neatly on cedar tables."
    )
    assert detect_sleep_abrupt_scene_jump(prev_block, abrupt_next)

    gradual_next = (
        "Following the mossy path to the low stone wall, you open the heavy oak door and step across the threshold "
        "into the quiet library, where cedar bookshelves hold rows of parchment scrolls."
    )
    assert detect_sleep_abrupt_scene_jump(prev_block, gradual_next) == []


def test_foreign_language_and_charset_detection_for_english_channels() -> None:
    leaked = "A warm farol flickers near the doorway while não shadows stir across the stone."
    hits = detect_foreign_language_and_charset(leaked, expected_language="en")
    assert "farol" in hits
    assert "não" in hits

    # Nombres propios verificados con diacríticos permitidos cuando están en allowed_proper_nouns
    proper_text = "In Niterói, the evening mist settles calmly over the quiet hillside."
    assert (
        detect_foreign_language_and_charset(
            proper_text,
            expected_language="en",
            allowed_proper_nouns=["Niterói"],
        )
        == []
    )
    # Pero un diacrítico no autorizado sí se detecta
    bad_char = "A single lámpara glows softly in the dark corridor."
    assert detect_foreign_language_and_charset(bad_char, expected_language="en")


def test_sleep_stage_persists_scene_bible_passes_last_paragraph_and_repairs_spanish_leak(
    tmp_path: Path,
) -> None:
    captured_systems: list[str] = []

    def _resp(content: object) -> LLMResponse:
        return LLMResponse(
            content=content,
            input_tokens=10,
            output_tokens=10,
            model="fake-sleep-model",
            estimated_cost_usd=0.0,
        )

    class _FakeSleepLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, system, prompt, json_schema=None, temperature=0.7, max_tokens=None):
            self.calls += 1
            captured_systems.append(system)

            if json_schema is HistoricalCard:
                return _resp(
                    HistoricalCard(
                        exact_period="1482",
                        thumbnail_date_label="1482",
                        specific_location="Florence, Tuscany",
                        verifiable_facts=[
                            "Florentine stone workshops closed at dusk.",
                            "Olive oil lamps lit narrow courtyard arcades.",
                            "The Arno river flowed calmly beside stone piers.",
                            "Wool cloaks kept night air off the shoulders.",
                            "Terracotta tiles held faint evening warmth.",
                        ],
                        period_material_vocabulary=[
                            "olive oil lamp",
                            "limestone portico",
                            "wool cloak",
                            "terracotta tile",
                            "cedar bench",
                        ],
                        anachronisms_to_avoid=["flashlight", "plastic"],
                    )
                )
            if json_schema is ScriptBlueprint:
                return _resp(
                    ScriptBlueprint(
                        working_topic="A Quiet Night Walk in Renaissance Florence",
                        era_and_setting="Renaissance Florence, 1482",
                        environment="renaissance_city",
                        environment_lock=EnvironmentLock(
                            time_of_day="night",
                            weather="light_mist",
                            sky_visible=False,
                            ambient_sound_profile="distant_river_and_soft_footsteps",
                        ),
                        sleep_scene_bible=SleepSceneBible(
                            historical_setting="Renaissance Florence, 1482",
                            time_of_day="night",
                            location_progression=[
                                "Cobblestone lane beside the Arno river",
                                "Vaulted limestone portico with oil lamps",
                                "Quiet cedar-paneled courtyard study",
                            ],
                            sensory_palette=[
                                "Dim amber oil lamp light",
                                "Cool limestone air",
                                "Soft Arno river murmur",
                            ],
                            language="en",
                        ),
                        core_angle="A calm nighttime stroll through Renaissance Florence into a sheltered study.",
                        tone_profile="calm_sleep",
                        fact_sheet=FactSheet(
                            exact_location="Florence, Tuscany",
                            entities=[
                                FactSheetEntity(name="Florence", type="place", verified_role_or_detail="Renaissance city"),
                                FactSheetEntity(name="Arno", type="place", verified_role_or_detail="River through Florence"),
                            ],
                            confirmed_facts=["Stone arcades shelter Florence at night."],
                        ),
                        visual_anchors=[
                            "Nocturnal stone lane in Renaissance Florence lit by oil lamps",
                            "Dim limestone portico in 1482 Florence under light mist",
                        ],
                        blocks=[
                            BlueprintBlock(
                                block_index=1,
                                title="Along the Arno",
                                target_words=100,
                                purpose="setting_scene",
                                beats=["Walk along the quiet lane beside the Arno in Florence."],
                                exclusive_facts=["cobblestone lane beside the Arno"],
                            ),
                            BlueprintBlock(
                                block_index=2,
                                title="Under the Portico",
                                target_words=100,
                                purpose="reflection_outro",
                                beats=["Step under the limestone portico into the study."],
                                exclusive_facts=["vaulted limestone portico"],
                            ),
                        ],
                    )
                )
            if json_schema is BlockWriterOutput:
                if "Write block 1 of" in prompt:
                    return _resp(
                        BlockWriterOutput(
                            narration_text=(
                                "Mist drifts along the quiet lane beside the Arno in Florence.\n\n"
                                "A single brass farol glows beside the stone arch as cool air settles over the river."
                            ),
                            updated_rolling_summary="Walking calmly beside the Arno in Florence at night.",
                            updated_active_props_and_setting="Cobblestone lane beside the Arno, night, light mist.",
                            new_facts_or_names_introduced=["Florence", "Arno"],
                            used_imagery=["stone arch"],
                        )
                    )
                return _resp(
                    BlockWriterOutput(
                        narration_text=(
                            "Stepping beneath the vaulted limestone portico, you open the heavy wooden door and cross the threshold.\n\n"
                            "Inside the study, warm amber oil light rests quietly across the terracotta tiles."
                        ),
                        updated_rolling_summary="Entered the quiet study under the portico in Florence.",
                        updated_active_props_and_setting="Courtyard study, night, warm oil light.",
                        new_facts_or_names_introduced=["limestone portico"],
                        used_imagery=["terracotta tiles"],
                    )
                )
            if json_schema is ScriptQAReport:
                return _resp(ScriptQAReport(passed=True, severity="none"))
            if getattr(json_schema, "__name__", "") == "SceneRegenerationOutput":
                from src.models import SceneRegenerationOutput

                return _resp(
                    SceneRegenerationOutput(
                        narration_text=(
                            "Beneath the vaulted limestone portico, the heavy wooden door opens quietly into the study.\n\n"
                            "Inside the study, warm amber oil light rests quietly across the terracotta tiles."
                        )
                    )
                )
            if "PÁRRAFO A CORREGIR" in system:
                return _resp(
                    "A single brass lantern glows beside the stone arch as cool air settles over the river."
                )
            # Preflight QA fallback (returns unchanged script JSON)
            return _resp("not-json-fallback")

    fake_llm = _FakeSleepLLM()
    result = stage_script.run_script_stage(
        _sleep_channel(),
        job_id="sleep_bible_001",
        test_mode=False,
        runs_dir=tmp_path / "runs",
        prompts_dir="prompts",
        db_path=tmp_path / "test.db",
        llm=fake_llm,
    )

    bible_path = tmp_path / "runs" / "sleep_bible_001" / "02a_sleep_scene_bible.json"
    assert bible_path.is_file()
    saved_bible = load_json_model(SleepSceneBible, bible_path)
    assert saved_bible.historical_setting == "Renaissance Florence, 1482"
    assert saved_bible.time_of_day == "night"
    assert len(saved_bible.location_progression) == 3

    # Verifica que el writer del bloque 2 recibió el escenario compacto y el resumen 1 línea del bloque 1
    writer_prompts = [s for s in captured_systems if "REGLAS COMPACTAS (`sleep_history`)" in s]
    assert len(writer_prompts) >= 2
    assert "Renaissance Florence, 1482" in writer_prompts[1]
    assert "Walking calmly beside the Arno in Florence at night." in writer_prompts[1]
    assert len(writer_prompts[1]) // 4 <= 2200

    # Verifica que el chequeo post-guion reparó 'farol' -> 'lantern' en el guion final
    full_narration = "\n".join(sc.narration_text for sc in result.script.scenes)
    assert "farol" not in full_narration.lower()
    assert "lantern" in full_narration.lower()

    # Verifica que el visual_prompt de cada escena incluye historical_setting y location_progression
    assert "Renaissance Florence, 1482" in result.script.scenes[0].visual_prompt
    assert "Cobblestone lane beside the Arno river" in result.script.scenes[0].visual_prompt


def test_sleep_visual_selection_and_ultra_slow_ken_burns() -> None:
    bible = SleepSceneBible(
        historical_setting="Ancient Alexandria, 3rd Century BC",
        time_of_day="night",
        location_progression=[
            "Quiet harbor stone quay under mist",
            "Colonnaded marble courtyard",
            "Dim parchment scroll room",
        ],
        sensory_palette=["Warm oil lamp glow", "Cool sea air", "Quiet papyrus rustle"],
        language="en",
    )
    bp = ScriptBlueprint(
        working_topic="Night in Ancient Alexandria",
        era_and_setting="Ancient Alexandria, 3rd Century BC",
        sleep_scene_bible=bible,
        core_angle="A calm night walk in Ancient Alexandria.",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(confirmed_facts=["Alexandria sat on the Mediterranean coast."]),
        visual_anchors=["Nocturnal harbor in Alexandria"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Harbor",
                target_words=100,
                purpose="setting_scene",
                beats=["Harbor at night"],
            )
        ],
    )

    assert infer_environment(blueprint=bp) == "ancient_harbor"
    assert (
        resolve_sleep_segment_theme(bp, segment_index=0, total_segments=3, fallback_theme="generic_archive")
        == "ancient_harbor"
    )

    # Ken Burns ultra lento: zoom 1.00 -> 1.04 en segmentos de 30-60s
    assert SLEEP_KEN_BURNS_ZOOM_MAX == pytest.approx(1.04)
    seg_count, seg_dur, fade_d = plan_sleep_segments(1800.0, crossfade_sec=5.0)
    assert 30.0 <= seg_dur <= 60.0
    assert seg_count >= 6
    assert 4.0 <= fade_d <= 6.0

    kb = _build_ken_burns_filter(
        scene_id=1,
        width=1920,
        height=1080,
        fps=30,
        total_frames=1350,
        fade_sec=0.0,
        zoom_max=SLEEP_KEN_BURNS_ZOOM_MAX,
        upscale_factor=2,
    )
    assert "zoompan=z='1.0+0.040000*on/" in kb


def test_sleep_intra_block_pier_to_library_teleport_and_pier_over_earth_detected() -> None:
    from src.script_guards import detect_sleep_intra_block_scene_jump

    # Bug real reportado: muelle de madera junto al mar al atardecer -> salto abrupto a biblioteca oscura
    teleported = (
        "You rest your elbows on the weathered rail of the wooden pier as slow ocean waves lap beneath the planks. "
        "Tall shelves of old books rise through the dark library around a silent reading room."
    )
    jumps = detect_sleep_intra_block_scene_jump(teleported)
    assert jumps
    assert any("outdoor_harbor -> indoor_library" in j for j in jumps)

    # Contradicción física: tierra húmeda debajo de un muelle sobre el mar
    physically_broken = "Cool damp earth settles softly beneath the wooden pier above the quiet tide."
    assert detect_sleep_physical_illogic(physically_broken)


def test_sleep_minimalist_atmosphere_plates_never_draw_vector_clipart_silhouettes(tmp_path: Path) -> None:
    from unittest.mock import patch
    from PIL import Image, ImageStat
    from src.visual_scenes import SLEEP_VARIANT_COUNT, render_sleep_atmosphere_plate

    pier_bible = SleepSceneBible(
        historical_setting="Quiet coastal wooden pier at dusk, 1890",
        time_of_day="dusk",
        location_progression=[
            "Entrance planks of the quiet wooden pier",
            "Midway railing overlooking calm dusk water",
            "Sheltered bench at the end of the same pier",
        ],
        sensory_palette=[
            "Warm amber lantern glow",
            "Deep twilight blue over calm sea",
            "Soft salt mist and gentle water ripples",
        ],
        language="en",
    )

    with (
        patch("src.visual_scenes._draw_silhouette_for_theme") as mock_sil,
        patch("src.visual_scenes._draw_organic_tree_silhouette") as mock_tree,
    ):
        for idx in range(SLEEP_VARIANT_COUNT):
            out = render_sleep_atmosphere_plate(
                tmp_path / f"pier_sleep_{idx}.png",
                theme="forest",
                scene_index=idx,
                width=480,
                height=270,
                sleep_scene_bible=pier_bible,
            )
            assert out.is_file()
            with Image.open(out) as img:
                luma = float(ImageStat.Stat(img.convert("L")).mean[0])
                assert 48.0 <= luma <= 82.0

        assert mock_sil.call_count == 0
        assert mock_tree.call_count == 0
