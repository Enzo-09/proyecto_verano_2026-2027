"""Tests unitarios para auto-reparación QA determinística en `script` (Job 20261227_003)
y anclaje/corrección de título ante `TOPIC_MISMATCH` (Job 20261227_004).
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from src.models import (
    AudioConfig,
    BlueprintBlock,
    BlockWriterOutput,
    ChannelConfig,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    JobRunConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    SceneRegenerationOutput,
    ScriptBlueprint,
    ScriptConfig,
    ScriptDocument,
    ScriptQAReport,
    SourceConfig,
    TTSConfig,
    VisualConfig,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    detect_same_starter_monotony,
    run_script_console_qa_gate,
)
from src.topic_guard import (
    anchor_script_title_to_topic,
    title_matches_requested_topic,
    validate_topic_alignment,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_channel(mode: str = "sleep_history") -> ChannelConfig:
    return ChannelConfig(
        channel_id="test_autorepair",
        name="Test AutoRepair",
        channel_mode=mode,  # type: ignore[arg-type]
        language="en",
        niche="historical mysteries",
        source=SourceConfig(type="original"),
        script=ScriptConfig(
            banned_cliches=["lullaby for the mind", "snug embrace"],
            banned_names=["Elena Vasquez"],
            max_same_starter_ratio=0.40,
        ),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(provider="kokoro", voice="am_onyx"),
        audio=AudioConfig(ambient_track=None, target_lufs=-15.0),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720", burn_subtitles=False),
        packaging=PackagingConfig(thumbnail_template="tpl.html", brand_colors=["#111111"]),
    )


# ---------------------------------------------------------------------------
# 1. Ajuste fino en `starter_monotony` (máx 40% + mínimo 4 oraciones repetidas)
# ---------------------------------------------------------------------------


def test_starter_monotony_requires_at_least_4_repeated_sentences() -> None:
    # 3 de 6 (50%) con "She ..." NO debe disparar error porque solo hay 3 repetidas (< 4)
    short_scene_3_of_6 = (
        "She opened the wooden shutter beside the narrow desk. "
        "Warm rain tapped along the slate roof overhead. "
        "She set the brass lantern near the windowpane. "
        "Outside, tall pines swayed slowly under the night wind. "
        "She folded the wool shawl across the chair. "
        "Quiet embers glowed behind the iron grate."
    )
    assert detect_same_starter_monotony(short_scene_3_of_6, max_ratio=0.40) == []

    # 5 de 8 (62%) con "The ..." SÍ debe bloquear
    scene_5_of_8 = (
        "The lantern flickers softly on the timber shelf. "
        "The floorboards creak beneath slow footsteps. "
        "The kettle hums over low birch embers. "
        "Rain drifts steadily past the northern pane. "
        "The blanket rests neatly along the oak bench. "
        "Outside, dark cedars bend in a cool breeze. "
        "The shutters rattle once against the stone sill. "
        "Warm tea steams beside an open ledger."
    )
    hits_5_8 = detect_same_starter_monotony(scene_5_of_8, max_ratio=0.40)
    assert hits_5_8
    assert "62% of sentences (5/8)" in hits_5_8[0]

    # 7 de 9 (78%) con "The ..." SÍ debe bloquear
    scene_7_of_9 = (
        "The fire crackles softly inside the hearth. "
        "The walls hold shelves of clay jars. "
        "The air feels cool near the stone door. "
        "The hearthstones radiate steady warmth. "
        "The wool blanket hangs across a bench. "
        "The night wind stirs the dry leaves. "
        "The windowpane catches pale moonlight. "
        "Quiet footsteps fade down the hall. "
        "Warm cedar smoke drifts upward."
    )
    hits_7_9 = detect_same_starter_monotony(scene_7_of_9, max_ratio=0.40)
    assert hits_7_9
    assert "78% of sentences (7/9)" in hits_7_9[0]

    # 14 de 14 (100%) con "The ..." SÍ debe bloquear (caso Job 20261227_003)
    scene_14_of_14 = " ".join(
        f"The wooden lantern {idx} glows softly across the stone chamber." for idx in range(1, 15)
    )
    hits_14_14 = detect_same_starter_monotony(scene_14_of_14, max_ratio=0.40)
    assert hits_14_14
    assert "100% of sentences (14/14)" in hits_14_14[0]


# ---------------------------------------------------------------------------
# 2. Auto-reparación dirigida por escena dentro de `script` (Job 20261227_003)
# ---------------------------------------------------------------------------


def test_script_deterministic_qa_gate_autorepairs_only_failing_scene_with_exact_reason() -> None:
    channel_cfg = _make_channel("sleep_history")

    clean_scene_1 = (
        "Rain settles gently over the slate roof as evening deepens. "
        "Inside the timber cabin, cedar embers glow low behind the iron grate. "
        "Warm steam rises from a stoneware mug resting on the oak table. "
        "Across the room, wool curtains hush the coastal wind. "
        "Slow breaths match the steady rhythm of falling water."
    )
    broken_scene_2 = (
        "The fire crackles in the quiet room. "
        "The lantern glows above the cedar desk. "
        "The wind hums past the shutters. "
        "The night offers a snug embrace around the wooden walls. "
        "The rain becomes a lullaby for the mind as hours pass. "
        "The floorboards stay cool under woven wool. "
        "The shadows soften along the plaster ceiling. "
        "The kettle cools beside the hearthstones. "
        "The doorway remains latched against the mist. "
        "The shelves hold neatly stacked linen. "
        "The windowpane reflects a single amber flame. "
        "The blanket rests evenly across the cot. "
        "The garden outside grows still beneath dark pines. "
        "The evening settles into deep quiet."
    )
    # Intento 1: arregla los inicios pero todavía deja un cliché ("snug embrace")
    partial_fix_attempt_1 = (
        "Amber firelight softens the rough plaster ceiling while rain murmurs outside. "
        "Beneath the cedar desk, woven wool keeps the floorboards warm. "
        "Slowly, evening mist drifts past the latched timber doorway. "
        "Inside this quiet cabin, warm linen offers a snug embrace through the night. "
        "Cooling iron on the hearth ticks once in the stillness. "
        "Beyond the windowpane, dark pines stand motionless under low clouds."
    )
    # Intento 2 (reparación quirúrgica): reemplaza SOLO la oración ofensora con "snug embrace"
    surgical_sentence_attempt_2 = (
        "Across the narrow cot, heavy linen holds the hearth's steady warmth."
    )
    expected_final_scene_2 = (
        "Amber firelight softens the rough plaster ceiling while rain murmurs outside. "
        "Beneath the cedar desk, woven wool keeps the floorboards warm. "
        "Slowly, evening mist drifts past the latched timber doorway. "
        "Across the narrow cot, heavy linen holds the hearth's steady warmth. "
        "Cooling iron on the hearth ticks once in the stillness. "
        "Beyond the windowpane, dark pines stand motionless under low clouds."
    )

    script = ScriptDocument(
        job_id="20261227_003_unit",
        channel_id=channel_cfg.channel_id,
        title="Rain Over the Cedar Cabin",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=1, chapter_title="Evening Rain", narration_text=clean_scene_1, visual_prompt="Cabin", mood="calm"),
            Scene(scene_id=2, chapter_title="Deep Night", narration_text=broken_scene_2, visual_prompt="Hearth", mood="calm"),
        ],
    )

    captured_systems: list[str] = []

    class _RepairMockLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            captured_systems.append(system)
            text = partial_fix_attempt_1 if self.calls == 1 else surgical_sentence_attempt_2
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=text),
                model="mock",
                input_tokens=100,
                output_tokens=120,
                estimated_cost_usd=0.0,
            )

    llm = _RepairMockLLM()
    repaired = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261227_003_unit",
        script=script,
        channel_cfg=channel_cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=llm,
        track=lambda r: r,
        temperature=0.65,
        configured_max_tokens=1024,
    )

    # Se reescribió SOLO la Escena 2 en 2 intentos (intento 2 = quirúrgico sobre 1 oración); Escena 1 intacta
    assert llm.calls == 2
    assert repaired.scenes[0].narration_text == clean_scene_1
    assert repaired.scenes[1].narration_text == expected_final_scene_2

    # El intento 1 recibió el motivo exacto: % de starter_monotony (100%, 14/14, 'The ...') y clichés exactos
    assert "ONLY Scene 2 of 2" in captured_systems[0]
    assert "100% of sentences (14/14)" in captured_systems[0]
    assert "'The ...'" in captured_systems[0]
    assert "lullaby for the mind" in captured_systems[0].lower()
    assert "snug embrace" in captured_systems[0].lower()

    # El intento 2 disparó reparación quirúrgica SOLO con la oración ofensora + 1 oración de contexto
    assert "SURGICAL SINGLE-SENTENCE REPAIR" in captured_systems[1]
    assert "snug embrace" in captured_systems[1].lower()
    assert "Slowly, evening mist drifts past the latched timber doorway." in captured_systems[1]
    assert "Amber firelight softens the rough plaster ceiling" not in captured_systems[1]
    assert "100% of sentences" not in captured_systems[1]

    # El resultado final pasa el QA gate determinístico sin errores
    final_report = run_script_console_qa_gate(repaired, channel_cfg=channel_cfg)
    assert final_report.errors == []


def test_script_deterministic_qa_gate_aborts_if_scene_still_broken_after_2_retries() -> None:
    channel_cfg = _make_channel("sleep_history")
    broken_scene = (
        "The narrator is seated beside the hearth. "
        "The fire burns softly. "
        "The room stays dark. "
        "The kettle sits still. "
        "The wind blows outside."
    )
    script = ScriptDocument(
        job_id="20261227_003_fail",
        channel_id=channel_cfg.channel_id,
        title="Broken Scene",
        language="en",
        target_duration_sec=60,
        scenes=[Scene(scene_id=1, narration_text=broken_scene, visual_prompt="Room", mood="calm")],
    )

    class _AlwaysBrokenLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=broken_scene),
                model="mock",
                input_tokens=50,
                output_tokens=50,
                estimated_cost_usd=0.0,
            )

    llm = _AlwaysBrokenLLM()
    with pytest.raises(DeterministicQAGateError, match="SCRIPT-FINAL"):
        stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="20261227_003_fail",
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=REPO_ROOT / "prompts",
            provider=llm,
            track=lambda r: r,
            temperature=0.65,
            configured_max_tokens=1024,
        )
    assert llm.calls == 2


# ---------------------------------------------------------------------------
# 3. Fix de `TOPIC_MISMATCH` en el título generado (Job 20261227_004)
# ---------------------------------------------------------------------------


def test_anchor_script_title_to_topic_fixes_hallucinated_title_and_keeps_valid_title() -> None:
    requested = "The Ourang Medan: The Distress Call That Still Haunts Maritime History"

    # Caso real Job 20261227_004: título alucinado "S.S. Aurora"
    fixed, was_fixed = anchor_script_title_to_topic(
        "The Mysterious Disappearance of the S.S. Aurora",
        requested,
    )
    assert was_fixed is True
    assert fixed == requested

    # Caso sutil: contiene "Maritime History" del subtítulo pero omite el sujeto principal "Ourang Medan"
    fixed_sub, was_fixed_sub = anchor_script_title_to_topic(
        "Maritime History: The S.S. Aurora",
        requested,
    )
    assert was_fixed_sub is True
    assert fixed_sub == requested

    # Caso válido: contiene el sujeto principal "Ourang Medan"
    kept, was_kept_fixed = anchor_script_title_to_topic(
        "The Haunting of the Ourang Medan",
        requested,
    )
    assert was_kept_fixed is False
    assert kept == "The Haunting of the Ourang Medan"
    assert title_matches_requested_topic(kept, requested) is True


def test_assemble_script_document_auto_anchors_drifted_title_when_scenes_match_topic() -> None:
    requested = "The Ourang Medan: The Distress Call That Still Haunts Maritime History"
    channel_cfg = _make_channel("archive_documentary")
    blueprint = ScriptBlueprint(
        working_topic="The Mysterious Disappearance of the S.S. Aurora",
        era_and_setting="Strait of Malacca, 1947",
        core_angle="A chilling Morse distress call from a Dutch freighter.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Ourang Medan", type="ship", verified_role_or_detail="Reported Dutch freighter"),
                FactSheetEntity(name="Silver Star", type="ship", verified_role_or_detail="American vessel that intercepted the SOS"),
                FactSheetEntity(name="Strait of Malacca", type="place", verified_role_or_detail="Maritime channel"),
            ],
            key_dates=[FactSheetDate(date="1947", event="Distress signal reportedly received in the Strait of Malacca.")],
            confirmed_facts=["Radio operators reported receiving a Morse distress call from the Ourang Medan."],
            disputed_or_unknown=["No official Dutch registry entry for the Ourang Medan has been confirmed."],
        ),
        visual_anchors=["Dark freighter silhouette in the Strait of Malacca"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Distress Call",
                target_words=100,
                purpose="hook_paradox",
                beats=["Radio operators in the Strait of Malacca receive an SOS from the Ourang Medan."],
            )
        ],
    )
    blocks = [
        GeneratedBlockRecord(
            block_index=1,
            title="The Distress Call",
            purpose="hook_paradox",
            narration_text=(
                "Radio operators monitoring the Strait of Malacca in 1947 intercepted a frantic Morse code "
                "distress call from the freighter Ourang Medan. Crewmen aboard the American vessel Silver Star "
                "triangulated the transmission and steamed toward the drifting hull."
            ),
            updated_rolling_summary="SOS intercepted from Ourang Medan by Silver Star.",
            updated_active_props_and_setting="Strait of Malacca, 1947.",
        )
    ]

    doc = stage_script._assemble_script_document(
        job_id="20261227_004_unit",
        channel_cfg=channel_cfg,
        blueprint=blueprint,
        blocks=blocks,
        target_duration_sec=40,
        test_mode=True,
        requested_topic=requested,
    )

    assert doc.title == requested
    topic_res = validate_topic_alignment(
        topic=requested,
        title=doc.title,
        narrations=[s.narration_text for s in doc.scenes],
        entities=[e.name for e in blueprint.fact_sheet.entities],
    )
    assert topic_res.ok is True, topic_res.problems


def test_topic_lock_retry_prompt_injects_exact_generated_vs_requested_error() -> None:
    note = stage_script._render_topic_lock_note(
        REPO_ROOT / "prompts",
        topic="The Ourang Medan: The Distress Call That Still Haunts Maritime History",
        protagonist_entity="Ourang Medan",
        missing_keywords=["ourang", "medan"],
        missing_entities=["Ourang Medan", "Silver Star"],
        problems=["El título 'The Mysterious Disappearance of the S.S. Aurora' no refleja el tema solicitado."],
        entities=["Ourang Medan", "Silver Star", "Strait of Malacca"],
        generated_preview="The Mysterious Disappearance of the S.S. Aurora",
    )
    assert 'Generaste "The Mysterious Disappearance of the S.S. Aurora"' in note
    assert 'debés hablar estrictamente de "The Ourang Medan: The Distress Call That Still Haunts Maritime History"' in note


def test_run_script_stage_recovers_hallucinated_blueprint_title_without_aborting(tmp_path: Path) -> None:
    """Reproduce Job 20261227_004 end-to-end en `run_script_stage`: blueprint con `working_topic`
    alucinado ('S.S. Aurora') pero escenas sobre 'Ourang Medan' -> corrige el título y completa `script`.
    """
    requested = "The Ourang Medan: The Distress Call That Still Haunts Maritime History"
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "jobs.db"
    job_id = "20261227_004_e2e"
    save_json_model(
        JobRunConfig(
            job_id=job_id,
            base_channel=channel_cfg.channel_id,
            resolved_channel_config=channel_cfg,
            source_mode="original",
            custom_topic=requested,
            test_mode=True,
        ),
        runs_dir / job_id / "00_job_config.json",
    )

    class _OurangMedanHallucinatedTitleLLM(LLMProvider):
        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            if json_schema is HistoricalCard:
                content: Any = HistoricalCard(
                    exact_period="1947",
                    thumbnail_date_label="1947",
                    specific_location="Strait of Malacca",
                    verifiable_facts=[
                        "Reports in 1947 described an SOS from the freighter Ourang Medan in the Strait of Malacca.",
                        "The American vessel Silver Star allegedly intercepted the Morse distress call.",
                    ],
                    period_material_vocabulary=["Morse radio key", "steel hull", "cargo hold"],
                    real_entities=[
                        FactSheetEntity(name="Ourang Medan", type="ship", verified_role_or_detail="Reported freighter"),
                        FactSheetEntity(name="Silver Star", type="ship", verified_role_or_detail="Rescue vessel"),
                    ],
                    key_dates=[FactSheetDate(date="1947", event="Reported distress call in the Strait of Malacca.")],
                )
            elif json_schema is ScriptBlueprint:
                content = ScriptBlueprint(
                    # Título alucinado (bug Job 20261227_004) mientras los hechos sí son de Ourang Medan
                    working_topic="The Mysterious Disappearance of the S.S. Aurora",
                    era_and_setting="Strait of Malacca, 1947",
                    core_angle="A chilling Morse distress call from the Ourang Medan in the Strait of Malacca.",
                    tone_profile="investigative_documentary",
                    fact_sheet=FactSheet(
                        entities=[
                            FactSheetEntity(name="Ourang Medan", type="ship", verified_role_or_detail="Reported freighter"),
                            FactSheetEntity(name="Silver Star", type="ship", verified_role_or_detail="American vessel"),
                            FactSheetEntity(name="Strait of Malacca", type="place", verified_role_or_detail="Shipping lane"),
                        ],
                        key_dates=[FactSheetDate(date="1947", event="Distress signal intercepted in the Strait of Malacca.")],
                        confirmed_facts=["A 1952 Coast Guard bulletin recounted the Ourang Medan distress call."],
                        disputed_or_unknown=["No verified Dutch shipping register lists the Ourang Medan."],
                    ),
                    visual_anchors=["Freighter hull drifting across dark Strait of Malacca waters"],
                    blocks=[
                        BlueprintBlock(
                            block_index=1,
                            title="The Distress Call",
                            target_words=100,
                            purpose="hook_paradox",
                            beats=["Morse SOS from Ourang Medan intercepted by Silver Star in 1947."],
                        )
                    ],
                )
            elif json_schema is BlockWriterOutput:
                content = BlockWriterOutput(
                    narration_text=(
                        "Static broke across the maritime frequency in the Strait of Malacca in 1947 as a Morse "
                        "distress call named the freighter Ourang Medan. Watch officers aboard the American vessel "
                        "Silver Star logged the fragmented signal and plotted a course toward the drifting ship. "
                        "Decades later, maritime historians still examine why no Dutch registry recorded the vessel."
                    ),
                    updated_rolling_summary="Silver Star logged the 1947 Ourang Medan SOS.",
                    updated_active_props_and_setting="Strait of Malacca, 1947.",
                    new_facts_or_names_introduced=["Ourang Medan", "Silver Star", "Strait of Malacca"],
                )
            elif json_schema is ScriptQAReport:
                content = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
            else:
                # Preflight QA fallback (no JSON) -> preserva script válido
                content = "{}"
            return LLMResponse(
                content=content,
                model="mock",
                input_tokens=100,
                output_tokens=100,
                estimated_cost_usd=0.0,
            )

    result = stage_script.run_script_stage(
        channel_cfg.channel_id,
        job_id=job_id,
        test_mode=True,
        runs_dir=runs_dir,
        db_path=db_path,
        prompts_dir=REPO_ROOT / "prompts",
        llm=_OurangMedanHallucinatedTitleLLM(),
        fact_pack_fetcher=lambda *args, **kwargs: None,
    )

    assert result.script.title == requested
    assert result.script_path.is_file()


# ---------------------------------------------------------------------------
# 4. Auto-reparación en `[QA GATE SCRIPT-FINAL]` para `SCENE_CONTINUITY_OR_RESTART_ERROR`
#    y `duplicate_sentence` (Job 20261227_005)
# ---------------------------------------------------------------------------


def test_script_final_qa_gate_autorepairs_continuity_and_duplicate_sentence_job_20261227_005() -> None:
    """Reproduce el caso real de Job 20261227_005:
    Escena 4 repite >30% de Escena 3 y duplica la oración
    `"The captain's voice broke the silence, What is the situation?"`.
    El loop dirigido reescribe SOLO la Escena 4 inyectando:
    - el texto/final de la Escena 3,
    - `FORBIDDEN_REPEATED_PHRASES` con la frase/oración duplicada exacta,
    - la instrucción de avanzar al siguiente beat narrativo sin repetir diálogo ni acción.
    """
    channel_cfg = _make_channel("archive_documentary")

    dup_line = "The captain's voice broke the silence, What is the situation?"
    scene_1 = (
        "Corroded brass gauges inside the forward wheelhouse still pointed to full astern when salvage "
        "divers boarded the drifting merchant hull off northern Borneo. "
        "Archival harbor ledgers confirmed no distress rocket was ever launched before dusk fell."
    )
    scene_2 = (
        "Wireless operators at Labuan first logged erratic Morse pulses shortly after midnight while squalls "
        "swept the narrow shipping lane. "
        "Signal transcripts noted an abrupt carrier drop mid-transmission without any closing call sign."
    )
    scene_3 = (
        f"Inside the darkened bridge, barometer needles trembled as cold spray hammered the glass portholes. "
        f"{dup_line} "
        "First officer Morales stepped beside the chart table, gripping a smudged grease pencil as the "
        "engine room telegraph clanged twice toward stop. "
        "Down below deck, steam valves hissed sharply along the starboard bulkhead while bilge pumps groaned."
    )
    # Escena 4 repite fuertemente a Escena 3 (>30% solapamiento) y duplica exactamente `dup_line`
    broken_scene_4 = (
        f"Inside the darkened bridge, barometer needles trembled while cold spray hammered the portholes. "
        f"{dup_line} "
        "First officer Morales stepped beside the chart table, gripping a smudged grease pencil as the "
        "engine room telegraph clanged twice toward stop. "
        "Steam valves hissed sharply along the starboard bulkhead while bilge pumps groaned."
    )

    repaired_scene_4 = (
        "Minutes later, deckhands unlashed the starboard lifeboat davits and lowered lanterns toward the "
        "black waterline to inspect the hull plates. "
        "Inspector Alvarez photographed torn rivets near the waterline seam where seawater poured into "
        "cargo hold three. "
        "By dawn, harbor tugboats towed the listing freighter back toward drydock for formal inquiry."
    )

    script = ScriptDocument(
        job_id="20261227_005",
        channel_id=channel_cfg.channel_id,
        title="The Vanishing of the Freighter Maru",
        language="en",
        target_duration_sec=240,
        scenes=[
            Scene(scene_id=1, chapter_title="Wheelhouse", narration_text=scene_1, visual_prompt="Wheelhouse", mood="mysterious"),
            Scene(scene_id=2, chapter_title="Morse Signal", narration_text=scene_2, visual_prompt="Radio room", mood="tense"),
            Scene(scene_id=3, chapter_title="Bridge Confrontation", narration_text=scene_3, visual_prompt="Ship bridge", mood="tense"),
            Scene(scene_id=4, chapter_title="Hull Inspection", narration_text=broken_scene_4, visual_prompt="Ship hull", mood="dramatic"),
        ],
    )

    # Confirmar que el QA gate inicial detecta AMBOS errores en Escena 4
    initial_report = run_script_console_qa_gate(script, channel_cfg=channel_cfg)
    s4_categories = {err.category for err in initial_report.errors if err.scene_id == 4}
    assert "scene_continuity_or_restart" in s4_categories
    assert "duplicate_sentence" in s4_categories

    captured_calls: list[dict[str, str]] = []

    class _ContinuityRepairLLM(LLMProvider):
        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            captured_calls.append({"system": system, "prompt": prompt})
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=repaired_scene_4),
                model="mock",
                input_tokens=150,
                output_tokens=120,
                estimated_cost_usd=0.0,
            )

    llm = _ContinuityRepairLLM()
    repaired = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261227_005",
        script=script,
        channel_cfg=channel_cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=llm,
        track=lambda r: r,
        temperature=0.5,
        configured_max_tokens=1024,
    )

    # Solo se reescribió la Escena 4 en 1 intento; Escenas 1, 2 y 3 quedaron intactas
    assert len(captured_calls) == 1
    assert repaired.scenes[0].narration_text == scene_1
    assert repaired.scenes[1].narration_text == scene_2
    assert repaired.scenes[2].narration_text == scene_3
    assert repaired.scenes[3].narration_text == repaired_scene_4

    # Verificar que el prompt inyectó FORBIDDEN_PHRASES, 0 texto crudo de Escena 3 y avance al siguiente beat
    sys_prompt = captured_calls[0]["system"]
    usr_prompt = captured_calls[0]["prompt"]
    assert "ONLY Scene 4 of 4" in sys_prompt
    assert "FORBIDDEN_PHRASES" in sys_prompt
    assert dup_line in sys_prompt
    assert '"""\n(omitted — zero raw text from previous scene)\n"""' in sys_prompt
    assert "NEXT narrative beat" in sys_prompt
    assert "FORBIDDEN_PHRASES" in usr_prompt
    assert "NEXT narrative beat" in usr_prompt

    # El resultado final pasa `[QA GATE SCRIPT-FINAL]` sin errores
    final_report = run_script_console_qa_gate(repaired, channel_cfg=channel_cfg)
    assert final_report.errors == []


def test_script_final_qa_gate_aborts_continuity_after_2_failed_repair_attempts() -> None:
    """Si tras 2 intentos de reescritura la Escena 4 sigue repitiendo a Escena 3, aborta con SceneContinuityOrRestartError."""
    from src.script_guards import SceneContinuityOrRestartError

    channel_cfg = _make_channel("archive_documentary")
    dup_line = "The captain's voice broke the silence, What is the situation?"
    scene_3 = (
        f"Inside the darkened bridge, barometer needles trembled as cold spray hammered the glass portholes. "
        f"{dup_line} "
        "First officer Morales stepped beside the chart table, gripping a smudged grease pencil as the "
        "engine room telegraph clanged twice toward stop."
    )
    broken_scene_4 = (
        f"Inside the darkened bridge, barometer needles trembled while cold spray hammered the portholes. "
        f"{dup_line} "
        "First officer Morales stepped beside the chart table, gripping a smudged grease pencil as the "
        "engine room telegraph clanged twice toward stop."
    )

    script = ScriptDocument(
        job_id="20261227_005_fail",
        channel_id=channel_cfg.channel_id,
        title="The Vanishing of the Freighter Maru",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Wheelhouse",
                narration_text=(
                    "Corroded brass gauges inside the forward wheelhouse pointed to full astern when divers "
                    "boarded the drifting merchant hull off northern Borneo."
                ),
                visual_prompt="Wheelhouse",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Morse Signal",
                narration_text=(
                    "Wireless operators at Labuan logged erratic Morse pulses after midnight while squalls "
                    "swept the narrow shipping lane."
                ),
                visual_prompt="Radio room",
                mood="tense",
            ),
            Scene(scene_id=3, chapter_title="Bridge Confrontation", narration_text=scene_3, visual_prompt="Ship bridge", mood="tense"),
            Scene(scene_id=4, chapter_title="Hull Inspection", narration_text=broken_scene_4, visual_prompt="Ship hull", mood="dramatic"),
        ],
    )

    class _StubbornContinuityLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=broken_scene_4),
                model="mock",
                input_tokens=100,
                output_tokens=100,
                estimated_cost_usd=0.0,
            )

    llm = _StubbornContinuityLLM()
    with pytest.raises(SceneContinuityOrRestartError, match="SCRIPT-FINAL"):
        stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="20261227_005_fail",
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=REPO_ROOT / "prompts",
            provider=llm,
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=1024,
        )
    assert llm.calls == 2


# ---------------------------------------------------------------------------
# 5. Nuevos tests estructurales: eco cero, partición story_bible, reparación
#    quirúrgica con logs INFO, calibración por perfil y regla de oro Escena 1
# ---------------------------------------------------------------------------


def test_context_echo_eliminated_and_story_bible_strictly_partitioned() -> None:
    """Verifica resumen comprimido <=15 palabras y partición estricta de StoryBible con ALREADY_COVERED_DO_NOT_REPEAT."""
    from src.models import StoryBible, StoryBibleSceneOutlineItem, StoryBibleTimelineEntry

    long_raw = (
        "Inside the dimly lit harbor office on a freezing Tuesday night in 1947, harbor officials "
        "examined three waterlogged notebooks recovered from the drifting vessel. "
        "Second paragraph raw detail that must never leak into the next scene prompt."
    )
    compressed = stage_script.compress_previous_scene_summary(
        long_raw,
        rolling_summary="Harbor officials recovered waterlogged notebooks from the drifting ship off Sumatra in 1947 before storm clouds rolled in.",
        max_words=15,
    )
    assert len(compressed.split()) <= 15
    assert compressed.endswith(".")
    assert "Second paragraph raw detail" not in compressed

    sb = StoryBible(
        canonical_subject="SS Ourang Medan",
        canonical_location="Strait of Malacca",
        canonical_timeframe="1947-1952",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1947", event="Distress signal intercepted in the Strait of Malacca."),
            StoryBibleTimelineEntry(date="1948", event="Dutch newspaper De Locomotief publishes the first printed account."),
            StoryBibleTimelineEntry(date="1952", event="US Coast Guard Proceedings mentions the vessel."),
        ],
        canonical_entities=["SS Ourang Medan", "Silver Star", "Strait of Malacca", "De Locomotief"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Midnight Morse Signal",
                narrative_focus="Opening distress call hook",
                primary_milestone_date="1947",
                primary_milestone="Distress signal intercepted in the Strait of Malacca.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="The Printed Report",
                narrative_focus="Dutch newspaper coverage",
                primary_milestone_date="1948",
                primary_milestone="Dutch newspaper De Locomotief publishes the first printed account.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Coast Guard Inquiry",
                narrative_focus="1952 official bulletin",
                primary_milestone_date="1952",
                primary_milestone="US Coast Guard Proceedings mentions the vessel.",
            ),
        ],
    )
    scene_fact_plan = {
        1: {"assigned_years": ["1947"], "assigned_facts": ["Distress signal intercepted in 1947."], "assigned_entities": ["SS Ourang Medan", "Silver Star"]},
        2: {"assigned_years": ["1948"], "assigned_facts": ["De Locomotief published the account in 1948."], "assigned_entities": ["SS Ourang Medan", "De Locomotief"]},
        3: {"assigned_years": ["1952"], "assigned_facts": ["US Coast Guard Proceedings cited the case in 1952."], "assigned_entities": ["SS Ourang Medan"]},
    }
    scoped_raw = stage_script.build_scoped_story_bible_json(
        sb,
        scene_index=2,
        scene_plan_entry=scene_fact_plan[2],
        scene_fact_plan=scene_fact_plan,
    )
    scoped = json.loads(scoped_raw)
    assert scoped["assigned_years_for_this_scene"] == ["1948"]
    assert scoped["current_scene_outline"]["scene_index"] == 2
    assert len(scoped["scene_timeline_milestones"]) == 1
    assert scoped["scene_timeline_milestones"][0]["date"] == "1948"
    assert "1952" not in json.dumps(scoped)
    assert any("1947" in item for item in scoped["ALREADY_COVERED_DO_NOT_REPEAT"])


def test_surgical_single_sentence_repair_for_banned_cliche_and_duplicate_sentence_logs_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifica reparación quirúrgica de 1 oración + 1 contexto con PROSE y logs INFO visibles."""
    channel_cfg = _make_channel("archive_documentary")
    dup_sentence = (
        "Archival harbor ledgers recorded three separate distress calls transmitted before midnight along the coast."
    )
    scene_1 = (
        f"Corroded brass gauges inside the forward wheelhouse pointed to full astern during the salvage survey. "
        f"{dup_sentence} "
        "Divers photographed the intact hull plates beneath calm swells near northern Borneo. "
        "Surveyors measured ballast water inside the stern compartments using weighted plumb lines. "
        "Harbor pilots later compared tide charts against the freighter's last known drift vector. "
        "Marine insurers requested copies of every telegraph transcript stored at the port registry."
    )
    # Escena 2 tiene SOLO 1 oración con banned_cliche y 1 oración duplicada de Escena 1 (sin overlap >25%)
    cliche_sentence = "Investigators noted that the vanished logbook remains a riddle wrapped in a mystery."
    scene_2 = (
        f"Morning dispatches from Singapore confirmed no lifeboats were missing from the davits. "
        f"{cliche_sentence} "
        f"Customs clerks verified the cargo manifest at dawn before sealing the registry folder. "
        f"Dockworkers inspected the mooring hawsers for signs of sudden strain or sabotage. "
        f"Shipping agents interviewed warehouse foremen who loaded crates of industrial chemicals in Penang. "
        f"{dup_sentence}"
    )
    script = ScriptDocument(
        job_id="20261227_surgical",
        channel_id=channel_cfg.channel_id,
        title="The Vanishing of the Freighter Maru",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=1, chapter_title="Wheelhouse", narration_text=scene_1, visual_prompt="Ship", mood="mysterious"),
            Scene(scene_id=2, chapter_title="Singapore Dispatch", narration_text=scene_2, visual_prompt="Harbor", mood="tense"),
        ],
    )

    captured_calls: list[dict[str, Any]] = []

    class _SurgicalMockLLM(LLMProvider):
        def generate(
            self,
            system: str,
            prompt: str,
            json_schema: Any = None,
            task_type: str | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            captured_calls.append({"system": system, "prompt": prompt, "task_type": task_type})
            if "riddle wrapped in a mystery" in system.lower():
                fixed = "Investigators noted that the missing logbook left no verifiable entry explaining the detour."
            else:
                fixed = "Coastal telegraph stations logged abrupt static bursts shortly after the vessel cleared the channel."
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=fixed),
                model="prose-mock",
                input_tokens=40,
                output_tokens=30,
                estimated_cost_usd=0.0,
            )

    llm = _SurgicalMockLLM()
    with caplog.at_level(logging.INFO):
        repaired = stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="20261227_surgical",
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=REPO_ROOT / "prompts",
            provider=llm,
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=512,
        )

    assert len(captured_calls) == 2
    for call in captured_calls:
        assert call["task_type"] == "prose"
        assert "SURGICAL SINGLE-SENTENCE REPAIR" in call["system"]
    # Oraciones no ofensoras de Escena 2 quedaron intactas
    assert "Morning dispatches from Singapore confirmed no lifeboats were missing from the davits." in repaired.scenes[1].narration_text
    assert "Customs clerks verified the cargo manifest at dawn before sealing the registry folder." in repaired.scenes[1].narration_text
    assert "riddle wrapped in a mystery" not in repaired.scenes[1].narration_text.lower()
    # Logs INFO visibles del disparo de reparación quirúrgica
    info_logs = [rec.message for rec in caplog.records if rec.levelno == logging.INFO]
    assert any("[QA GATE SCRIPT-FINAL]" in msg and "reparación quirúrgica" in msg for msg in info_logs)
    assert run_script_console_qa_gate(repaired, channel_cfg=channel_cfg).errors == []


def test_repeated_scene_opening_regenerates_with_zero_raw_prev_text_and_forbidden_phrases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifica que `repeated_scene_opening` dispare regeneración PROSE con 0 texto crudo previo, FORBIDDEN_PHRASES y log INFO."""
    channel_cfg = _make_channel("archive_documentary")
    opening = "Cold Atlantic swells struck the weathered granite lighthouse while foghorns echoed across the bay."
    scene_1 = (
        f"{opening} "
        "Keepers logged barometric readings inside the lantern watchroom before sunset. "
        "Supply boats anchored two miles south waiting for calmer tides."
    )
    scene_2 = (
        f"{opening} "
        "Inspectors later audited fuel ledgers at the coastal depot in Aberdeen. "
        "Harbor engineers replaced cracked brass valves across the lower cistern."
    )
    script = ScriptDocument(
        job_id="20261227_rep_open",
        channel_id=channel_cfg.channel_id,
        title="The Granite Lighthouse Log",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=1, chapter_title="Lantern Watch", narration_text=scene_1, visual_prompt="Lighthouse", mood="mysterious"),
            Scene(scene_id=2, chapter_title="Aberdeen Audit", narration_text=scene_2, visual_prompt="Harbor", mood="tense"),
        ],
    )

    captured: list[dict[str, Any]] = []

    class _OpeningRepairLLM(LLMProvider):
        def generate(
            self,
            system: str,
            prompt: str,
            json_schema: Any = None,
            task_type: str | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            captured.append({"system": system, "prompt": prompt, "task_type": task_type})
            fixed = (
                "Inside the Aberdeen depot, maritime auditors compared kerosene receipts against winter signal charts. "
                "Harbor engineers replaced cracked brass valves across the lower cistern before the spring inspection."
            )
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=fixed),
                model="prose-mock",
                input_tokens=60,
                output_tokens=50,
                estimated_cost_usd=0.0,
            )

    llm = _OpeningRepairLLM()
    with caplog.at_level(logging.INFO):
        repaired = stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="20261227_rep_open",
            script=script,
            channel_cfg=channel_cfg,
            prompts_root=REPO_ROOT / "prompts",
            provider=llm,
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=512,
        )

    assert len(captured) == 1
    assert captured[0]["task_type"] == "prose"
    assert "FORBIDDEN_PHRASES" in captured[0]["system"]
    assert "zero raw text from previous scene" in captured[0]["system"].lower()
    assert "Supply boats anchored two miles south waiting for calmer tides." not in captured[0]["system"]
    info_logs = [rec.message for rec in caplog.records if rec.levelno == logging.INFO]
    assert any("[QA GATE SCRIPT-FINAL]" in msg and "repeated_scene_opening" in msg for msg in info_logs)
    assert run_script_console_qa_gate(repaired, channel_cfg=channel_cfg).errors == []


def test_starter_monotony_profile_calibration_documentary_vs_sleep() -> None:
    """Documental: 0.45–0.60 es WARNING no bloqueante y >0.60 es ERROR (>=4); Sleep/Nocturno: >0.45 es ERROR (>=4)."""
    # 5 de 10 oraciones (50%) con "The ..." -> WARNING en documental, ERROR en sleep_history y relatos_nocturnos
    scene_50_pct = (
        "The survey team mapped the flooded stone gallery. "
        "The ledger recorded forty crates of bronze fittings. "
        "The captain signed each manifest page in black ink. "
        "The harbor clerk stamped the customs seal at noon. "
        "The tugboat departed before dusk settled over the pier. "
        "Divers later photographed corroded iron rings near the bow. "
        "Engineers measured timber frames along the lower hull. "
        "Archivists compared telegram logs from two coastal stations. "
        "Witnesses described thick smoke rising from cargo hold two. "
        "Officials archived the inquiry report in early autumn."
    )
    # 7 de 10 oraciones (70%) con "The ..." -> ERROR bloqueante también en documental
    scene_70_pct = (
        "The survey team mapped the flooded stone gallery. "
        "The ledger recorded forty crates of bronze fittings. "
        "The captain signed each manifest page in black ink. "
        "The harbor clerk stamped the customs seal at noon. "
        "The tugboat departed before dusk settled over the pier. "
        "The divers photographed corroded iron rings near the bow. "
        "The engineers measured timber frames along the lower hull. "
        "Archivists compared telegram logs from two coastal stations. "
        "Witnesses described thick smoke rising from cargo hold two. "
        "Officials archived the inquiry report in early autumn."
    )

    doc_cfg = _make_channel("archive_documentary")
    sleep_cfg = _make_channel("sleep_history")
    nocturno_cfg = _make_channel("relatos_nocturnos")

    doc_50 = run_script_console_qa_gate(
        ScriptDocument(
            job_id="cal_doc_50",
            channel_id=doc_cfg.channel_id,
            title="Harbor Survey",
            language="en",
            target_duration_sec=60,
            scenes=[Scene(scene_id=1, narration_text=scene_50_pct, visual_prompt="Harbor", mood="mysterious")],
        ),
        channel_cfg=doc_cfg,
    )
    assert [e for e in doc_50.errors if e.category == "starter_monotony"] == []
    assert [w for w in doc_50.warnings if w.category == "starter_monotony"]

    doc_70 = run_script_console_qa_gate(
        ScriptDocument(
            job_id="cal_doc_70",
            channel_id=doc_cfg.channel_id,
            title="Harbor Survey",
            language="en",
            target_duration_sec=60,
            scenes=[Scene(scene_id=1, narration_text=scene_70_pct, visual_prompt="Harbor", mood="mysterious")],
        ),
        channel_cfg=doc_cfg,
    )
    assert [e for e in doc_70.errors if e.category == "starter_monotony"]

    for prof_cfg in (sleep_cfg, nocturno_cfg):
        sleep_50 = run_script_console_qa_gate(
            ScriptDocument(
                job_id="cal_sleep_50",
                channel_id=prof_cfg.channel_id,
                title="Quiet Harbor",
                language="en",
                target_duration_sec=60,
                scenes=[Scene(scene_id=1, narration_text=scene_50_pct, visual_prompt="Harbor", mood="calm")],
            ),
            channel_cfg=prof_cfg,
        )
        assert [e for e in sleep_50.errors if e.category == "starter_monotony"]


def test_scene1_documentary_golden_hook_rule_in_prompt_and_validator() -> None:
    """Verifica que el prompt y el validador prohíban frases de cierre/conclusión y spoilers del desenlace en Escena 1."""
    from src.script_guards import detect_scene1_outro_patterns

    writer_prompt = (REPO_ROOT / "prompts" / "01b_block_writer_archive.md").read_text(encoding="utf-8")
    regen_prompt = (REPO_ROOT / "prompts" / "01h_regenerate_scene_archive.md").read_text(encoding="utf-8")
    assert "REGLA DE ORO — HOOK *IN MEDIA RES* DE ESCENA 1" in writer_prompt
    assert "GOLDEN RULE FOR SCENE 1 HOOK" in regen_prompt

    # Frase de cierre/conclusión en Escena 1
    closing_scene1 = (
        "Corroded brass gears surfaced off Crete inside an ancient shipwreck. "
        "In conclusion, the artifact remains a mystery for modern historians."
    )
    hits_closing = [h.lower() for h in detect_scene1_outro_patterns(closing_scene1)]
    assert any("in conclusion" in h for h in hits_closing)
    assert any("remains a mystery" in h for h in hits_closing)

    # Revelación del desenlace final de la cronología en Escena 1
    spoiler_scene1 = (
        "Radio stations across Borneo logged a garbled distress call at midnight. "
        "Investigators finally concluded that a sulfuric acid leak incapacitated the crew."
    )
    hits_spoiler = [h.lower() for h in detect_scene1_outro_patterns(spoiler_scene1)]
    assert any("investigators finally concluded that" in h for h in hits_spoiler)

