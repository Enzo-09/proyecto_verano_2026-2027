"""Tests unitarios para la auditoría y blindaje de la etapa `script` en canales documentales.

Cubre los 4 fallos críticos detectados en documentales históricos (ej. Uncharted Archive):
1. Meta-comentarios de guion dentro de `narration_text` (`this scene`, `this chapter`, `setting the stage`, `in this section`, `introduces the`).
2. Solapamiento/reinicio entre escenas consecutivas (n-gram overlap entre Escena N y Escena N+1).
3. Aperturas tipo ensayo de Wikipedia en vez de hook de retención de 15–25 segundos.
4. Reglas de precisión histórica estricta y regeneración selectiva de escenas afectadas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models import (
    GeneratedBlockRecord,
    Scene,
    SceneRegenerationOutput,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.providers.llm import LLMResponse
from src.script_guards import (
    detect_consecutive_scene_overlap,
    detect_consecutive_scenes_overlaps,
    detect_generic_documentary_opening,
    detect_script_meta_commentary,
    run_script_console_qa_gate,
    strip_script_meta_sentences,
)
import importlib

stage_script = importlib.import_module("src.stages.01_script")
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


class _FakeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        assert self._responses, "FakeLLM ran out of scripted responses"
        return self._responses.pop(0)


def _angkor_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="Angkor and the Khmer Empire",
        canonical_location="Angkor, Cambodia",
        canonical_timeframe="1100-1450",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1113", event="Construction of Angkor Wat begins"),
            StoryBibleTimelineEntry(date="1431", event="Ayutthaya forces sack Angkor"),
        ],
        canonical_entities=["Angkor", "Khmer Empire", "Angkor Wat", "Cambodia", "Ayutthaya"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Stone Canals Under Canopy",
                narrative_focus="Retention hook on lidar scans of Angkor's hydraulic grid",
                primary_milestone_date="1113",
                primary_milestone="Construction of Angkor Wat begins",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Silt and Shifting Monsoons",
                narrative_focus="How monsoon failures damaged Angkor's reservoirs and canals",
                primary_milestone_date="1431",
                primary_milestone="Ayutthaya forces sack Angkor",
            ),
        ],
    )


def test_detect_script_meta_commentary_catches_all_forbidden_patterns() -> None:
    bad_text = (
        "This scene introduces the historical context of Angkor, setting the stage for "
        "the challenges that would follow. In this chapter, we examine the reservoirs. "
        "In this section, hydraulic failure becomes clear."
    )
    hits = detect_script_meta_commentary(bad_text)
    lowered = {h.lower() for h in hits}
    assert "this scene" in lowered
    assert "introduces the" in lowered
    assert "setting the stage" in lowered
    assert "this chapter" in lowered or "in this chapter" in lowered
    assert "in this section" in lowered

    spanish_bad = "Esta escena introduce el contexto histórico, preparando el terreno para el colapso."
    es_hits = {h.lower() for h in detect_script_meta_commentary(spanish_bad)}
    assert "esta escena" in es_hits
    assert "preparando el terreno" in es_hits

    clean_text = (
        "Beneath the dense canopy of Angkor, airborne lasers mapped a grid of stone canals "
        "stretching twenty miles across the floodplain. Engineers diverted entire rivers to feed rice harvests."
    )
    assert detect_script_meta_commentary(clean_text) == []


def test_strip_script_meta_sentences_removes_only_meta_sentences() -> None:
    mixed = (
        "This scene introduces the historical context, setting the stage for the crisis. "
        "Stone spillways across Angkor cracked after decades of uneven monsoon rainfall. "
        "Workers could no longer clear the silt from the northern channels."
    )
    cleaned, removed = strip_script_meta_sentences(mixed)
    assert removed
    assert "This scene" not in cleaned
    assert "setting the stage" not in cleaned
    assert "Stone spillways across Angkor cracked" in cleaned
    assert "Workers could no longer clear the silt" in cleaned


def test_detect_consecutive_scene_overlap_catches_topic_restart_without_false_positives() -> None:
    scene_1 = (
        "Across northern Cambodia, airborne lasers revealed that Angkor once held vast stone reservoirs "
        "and temple complexes linked by straight hydraulic canals. During the early twelfth century, "
        "Khmer engineers channeled seasonal monsoon floods across miles of lowland rice paddies."
    )
    scene_2_restarted = (
        "Across northern Cambodia, Angkor once held vast stone reservoirs and temple complexes linked "
        "by straight hydraulic canals. During the early twelfth century, Khmer engineers channeled "
        "seasonal monsoon floods before prolonged droughts eventually strained the embankments."
    )
    overlap = detect_consecutive_scene_overlap(scene_1, scene_2_restarted, prev_scene_index=1, scene_index=2)
    assert overlap is not None
    assert overlap.scene_index == 2
    assert overlap.prev_scene_index == 1
    assert overlap.shared_count >= 4
    assert overlap.overlap_ratio >= 0.20

    scene_2_clean = (
        "Those embankments demanded constant repair by thousands of laborers stationed along the outer "
        "barays. Tree-ring records from highland cypress trees later revealed alternating megadroughts "
        "and torrential storms that choked the spillways with thick river sediment."
    )
    assert detect_consecutive_scene_overlap(scene_1, scene_2_clean, prev_scene_index=1, scene_index=2) is None
    assert detect_consecutive_scenes_overlaps([scene_1, scene_2_clean]) == []


def test_detect_generic_documentary_opening_catches_wikipedia_essay_intro() -> None:
    wiki_intro = (
        "The Khmer Empire, centered in Angkor, experienced a significant period of rule "
        "across Southeast Asia from the ninth to the fifteenth century."
    )
    hits = detect_generic_documentary_opening(wiki_intro)
    assert hits, "Wikipedia-style essay opening must be flagged"

    retention_hook = (
        "In 2012, laser pulses fired through Cambodia's jungle canopy exposed a buried metropolis "
        "larger than modern Los Angeles—yet by the fifteenth century, almost every stone canal stood dry."
    )
    assert detect_generic_documentary_opening(retention_hook) == []


def test_console_qa_gate_and_deterministic_qa_flag_meta_text_and_scene_overlap() -> None:
    script = ScriptDocument(
        job_id="20261225_qa1",
        channel_id="horror_nosleep_en",
        title="The Fall of Angkor",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Buried Grid",
                narration_text=(
                    "Across northern Cambodia, Angkor held vast stone reservoirs and temple complexes "
                    "linked by straight hydraulic canals built in the early twelfth century."
                ),
                visual_prompt="Aerial view of Angkor stone ruins",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Hydraulic Strain",
                narration_text=(
                    "This scene introduces the hydraulic crisis, setting the stage for collapse. "
                    "Across northern Cambodia, Angkor held vast stone reservoirs and temple complexes "
                    "linked by straight hydraulic canals built in the early twelfth century."
                ),
                visual_prompt="Dry stone spillway in jungle",
                mood="tense",
            ),
        ],
    )

    gate_report = run_script_console_qa_gate(script)
    error_categories = {f.category for f in gate_report.errors}
    warning_categories = {f.category for f in gate_report.warnings}
    assert "meta_commentary" in error_categories
    assert "consecutive_scene_overlap" in warning_categories

    blocks = [
        GeneratedBlockRecord(
            block_index=sc.scene_id,
            title=sc.chapter_title or f"Scene {sc.scene_id}",
            purpose="hook_paradox" if sc.scene_id == 1 else "setting_scene",
            narration_text=sc.narration_text,
            updated_rolling_summary="Summary",
            updated_active_props_and_setting="Angkor, Cambodia",
        )
        for sc in script.scenes
    ]
    det_issues = stage_script.run_deterministic_qa(blocks, channel_mode="archive_documentary")
    assert any(iss.block_index == 2 and "this scene" in iss.quote.lower() for iss in det_issues)
    assert any(iss.block_index == 2 and iss.type == "continuity_reset" for iss in det_issues)


def test_archive_prompts_include_meta_ban_hook_continuity_and_historical_precision() -> None:
    fact_sheet = (PROMPTS_DIR / "01_fact_sheet_archive.md").read_text(encoding="utf-8")
    outline = (PROMPTS_DIR / "01a_outline_archive.md").read_text(encoding="utf-8")
    writer = (PROMPTS_DIR / "01b_block_writer_archive.md").read_text(encoding="utf-8")
    qa = (PROMPTS_DIR / "01c_script_qa_archive.md").read_text(encoding="utf-8")
    regen = (PROMPTS_DIR / "01h_regenerate_scene_archive.md").read_text(encoding="utf-8")
    preflight = (PROMPTS_DIR / "01f_script_preflight_qa.md").read_text(encoding="utf-8")

    for text in (writer, regen, qa, preflight):
        assert "This scene" in text
        assert "Setting the stage" in text

    assert "{{last_one_sentence}}" in writer
    assert "{{covered_facts_summary}}" in writer
    assert "{{last_one_sentence}}" in regen
    assert "{{covered_facts}}" in regen

    assert "15 a 25 segundos" in writer
    assert "15 a 25 segundos" in outline
    assert "early 12th century" in fact_sheet
    assert "early 12th century" in writer
    assert "early 12th century" in regen


def test_per_scene_qa_regenerates_scene_with_meta_commentary_and_overlap() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = _angkor_story_bible()
    story_bible_json = story_bible.model_dump_json(indent=2)

    scene_1_text = (
        "Laser scans over Angkor in Cambodia revealed stone reservoirs and straight hydraulic canals "
        "built around 1113 for the Khmer Empire. Engineers channeled monsoon floods across miles of rice fields."
    )
    scene_2_bad = (
        "This scene introduces the crisis at Angkor, setting the stage for decline. "
        "Laser scans over Angkor in Cambodia revealed stone reservoirs and straight hydraulic canals "
        "built around 1113 for the Khmer Empire."
    )
    scene_2_fixed = (
        "When monsoon patterns shifted across Cambodia, thick sediment choked the northern spillways of Angkor. "
        "Repair crews struggled to reinforce the fractured embankments before Ayutthaya forces arrived in 1431."
    )

    script = ScriptDocument(
        job_id="20261225_regen1",
        channel_id=channel_cfg.channel_id,
        title="Angkor's Broken Canals",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Stone Canals Under Canopy",
                narration_text=scene_1_text,
                visual_prompt="Angkor ruins",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Silt and Shifting Monsoons",
                narration_text=scene_2_bad,
                visual_prompt="Dry canal embankment",
                mood="tense",
            ),
        ],
    )

    fake_llm = _FakeLLM(
        [
            LLMResponse(
                content=SceneRegenerationOutput(narration_text=scene_2_fixed),
                model="fake-model",
                input_tokens=100,
                output_tokens=60,
                estimated_cost_usd=0.0,
            )
        ]
    )

    repaired = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_regen1",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible_json,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=fake_llm,
        track=lambda r: r,
        temperature=0.3,
        configured_max_tokens=None,
    )

    assert len(fake_llm.calls) == 1
    regen_system = str(fake_llm.calls[0]["system"])
    assert "meta_commentary" in regen_system
    assert "consecutive_scene_overlap" in regen_system
    assert "Engineers channeled monsoon floods across miles of rice fields." not in regen_system
    assert "ALREADY_COVERED_DO_NOT_REPEAT" in regen_system
    assert repaired.scenes[0].narration_text == scene_1_text
    assert repaired.scenes[1].narration_text == scene_2_fixed
