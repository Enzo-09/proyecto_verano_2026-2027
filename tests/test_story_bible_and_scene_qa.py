"""Tests de regresión para Story Bible (Single Source of Truth), memoria por escena y QA por escena.

Cubre el bug crítico reportado en Kaspar Hauser (Uncharted Archive):
- Deriva de escenas 2 y 3 hacia París (Catacombs, Sorbonne, 1840).
- Contradicción de fechas para un mismo hito (26 de febrero, 26 de mayo y 26 de junio de 1828).
- Regeneración selectiva de SOLO la escena fallida (hasta 2 reintentos con motivo exacto) antes de abortar.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from src.models import (
    BlockWriterOutput,
    BlueprintBlock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    Scene,
    SceneRegenerationOutput,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAReport,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    load_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    SceneStoryBibleError,
    validate_scene_against_story_bible,
    validate_script_scenes_against_story_bible,
)
from src.utils import load_channel_config

stage_script = import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


class _SeqFakeLLM(LLMProvider):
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
        assert self._responses, f"No more fake responses (call #{len(self.calls)})"
        return self._responses.pop(0)


def _resp(content: Any) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=10, output_tokens=20, estimated_cost_usd=0.0, model="fake")


def _kaspar_hauser_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="Kaspar Hauser",
        canonical_location="Nuremberg / Ansbach, Bavaria, Germany",
        canonical_timeframe="1828-1833",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1828-05-26", event="Kaspar Hauser appears in Nuremberg carrying two letters."),
            StoryBibleTimelineEntry(date="1828-07-18", event="Georg Friedrich Daumer takes custody of Kaspar Hauser."),
            StoryBibleTimelineEntry(date="1829-10-17", event="Kaspar Hauser survives a cellar attack in Nuremberg."),
            StoryBibleTimelineEntry(date="1831-12-10", event="Kaspar Hauser moves to Ansbach under Johann Georg Meyer."),
            StoryBibleTimelineEntry(date="1833-12-14", event="Kaspar Hauser is stabbed in the Ansbach court garden."),
            StoryBibleTimelineEntry(date="1833-12-17", event="Kaspar Hauser dies from his chest wound in Ansbach."),
        ],
        canonical_entities=[
            "Kaspar Hauser",
            "Nuremberg",
            "Ansbach",
            "Bavaria",
            "Germany",
            "Georg Friedrich Daumer",
            "Anselm von Feuerbach",
            "Johann Georg Meyer",
            "Lord Stanhope",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival in Nuremberg",
                narrative_focus="The unexplained appearance of Kaspar Hauser in Nuremberg with two letters.",
                primary_milestone_date="1828-05-26",
                primary_milestone="Kaspar Hauser appears in Nuremberg carrying two letters.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Custody and Cellar Attack",
                narrative_focus="Life under Georg Friedrich Daumer and the 1829 cellar attack in Nuremberg.",
                primary_milestone_date="1829-10-17",
                primary_milestone="Kaspar Hauser survives a cellar attack in Nuremberg.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Fatal Wound in Ansbach",
                narrative_focus="The court garden stabbing in Ansbach and Kaspar Hauser's death three days later.",
                primary_milestone_date="1833-12-14",
                primary_milestone="Kaspar Hauser is stabbed in the Ansbach court garden.",
            ),
        ],
    )


def _kaspar_hauser_card() -> HistoricalCard:
    return HistoricalCard(
        canonical_subject="Kaspar Hauser",
        real_year="1828",
        real_location="Nuremberg / Ansbach, Bavaria, Germany",
        setting_type="urban_archive",
        exact_period="1828",
        thumbnail_date_label="1828",
        specific_location="Nuremberg / Ansbach, Bavaria, Germany",
        key_people=["Kaspar Hauser", "Georg Friedrich Daumer", "Anselm von Feuerbach"],
        real_entities=[
            FactSheetEntity(name="Kaspar Hauser", type="person", verified_role_or_detail="Foundling who appeared in Nuremberg"),
            FactSheetEntity(name="Georg Friedrich Daumer", type="person", verified_role_or_detail="Teacher and guardian in Nuremberg"),
            FactSheetEntity(name="Nuremberg", type="place", verified_role_or_detail="Bavarian city where Hauser appeared"),
            FactSheetEntity(name="Ansbach", type="place", verified_role_or_detail="Bavarian town where Hauser died"),
        ],
        verified_timeline=[
            FactSheetDate(date="1828-05-26", event="Kaspar Hauser appears in Nuremberg"),
            FactSheetDate(date="1829-10-17", event="Cellar attack in Nuremberg"),
            FactSheetDate(date="1833-12-14", event="Stabbed in Ansbach court garden"),
            FactSheetDate(date="1833-12-17", event="Dies of wounds in Ansbach"),
        ],
        key_dates=[
            FactSheetDate(date="1828-05-26", event="Kaspar Hauser appears in Nuremberg"),
            FactSheetDate(date="1833-12-17", event="Dies of wounds in Ansbach"),
        ],
        verifiable_facts=[
            "On May 26, 1828, Kaspar Hauser appeared in Nuremberg carrying two handwritten letters.",
            "Georg Friedrich Daumer supervised his education in Nuremberg starting July 18, 1828.",
            "Kaspar Hauser died in Ansbach on December 17, 1833 after a chest wound.",
        ],
        core_mysteries=[
            "Where was Kaspar Hauser kept before May 26, 1828?",
            "Who stabbed Kaspar Hauser in the Ansbach court garden on December 14, 1833?",
        ],
        forbidden_tangents=[
            "Do not drift to Paris, France, the Sorbonne, or the Paris Catacombs",
        ],
        verified_quotes=[],
        legend_or_unconfirmed=["Claims linking Kaspar Hauser to the House of Baden remain disputed."],
        period_material_vocabulary=["ink letter", "cobblestone square", "wool coat", "wax seal", "parish ledger"],
        anachronisms_to_avoid=["photograph", "telegraph", "DNA database"],
    )


def test_per_scene_validator_catches_paris_drift_and_contradictory_dates() -> None:
    story_bible = _kaspar_hauser_story_bible()

    script = ScriptDocument(
        job_id="20261223_kh01",
        channel_id="horror_nosleep_en",
        title="Kaspar Hauser: The Mystery of Nuremberg",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Arrival in Nuremberg",
                narration_text=(
                    "On May 26, 1828, Kaspar Hauser stumbled into a square in Nuremberg carrying two letters "
                    "addressed to a cavalry captain."
                ),
                visual_prompt="Nuremberg square 1828",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Paris Drift",
                narration_text=(
                    "In 1840, researchers descended into the Catacombs beneath Paris while scholars at the "
                    "Sorbonne examined unnamed bones."
                ),
                visual_prompt="Dark stone tunnels",
                mood="tense",
            ),
            Scene(
                scene_id=3,
                chapter_title="Date Contradiction",
                narration_text=(
                    "Police files claimed Kaspar Hauser appeared in Nuremberg on February 26, 1828, though "
                    "another witness insisted he arrived on June 26, 1828."
                ),
                visual_prompt="Archival ledger",
                mood="reflective",
            ),
        ],
    )

    failures = validate_script_scenes_against_story_bible(script, story_bible)
    assert 1 not in failures

    # Escena 2: sin entidad canónica + lugares ajenos (Paris, Sorbonne, Catacombs) + año 1840 fuera de 1828-1833
    assert 2 in failures
    s2_kinds = {issue.kind for issue in failures[2]}
    assert "missing_canonical_entity" in s2_kinds
    assert "foreign_location" in s2_kinds
    assert "out_of_timeframe_year" in s2_kinds

    # Escena 3: contradice 1828-05-26 con February 26, 1828 y June 26, 1828
    assert 3 in failures
    s3_date_issues = [i for i in failures[3] if i.kind == "timeline_date_contradiction"]
    assert len(s3_date_issues) == 2
    quotes = {i.quote for i in s3_date_issues}
    assert "February 26, 1828" in quotes
    assert "June 26, 1828" in quotes


def test_per_scene_validator_allows_explicit_story_bible_year() -> None:
    story_bible = _kaspar_hauser_story_bible()
    extended_bible = story_bible.model_copy(
        update={
            "verified_timeline": [
                *story_bible.verified_timeline,
                StoryBibleTimelineEntry(date="1996", event="Genetic testing examines bloodstains linked to Kaspar Hauser."),
            ]
        }
    )
    issues = validate_scene_against_story_bible(
        "In 1996, forensic specialists analyzed preserved cloth associated with Kaspar Hauser in Bavaria.",
        extended_bible,
        scene_id=4,
    )
    assert issues == []


def test_enforce_per_scene_qa_regenerates_only_failed_scene_and_passes_reasons() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = _kaspar_hauser_story_bible()
    story_bible_json = story_bible.model_dump_json(indent=2)

    script = ScriptDocument(
        job_id="20261223_kh02",
        channel_id=channel_cfg.channel_id,
        title="Kaspar Hauser",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Arrival in Nuremberg",
                narration_text=(
                    "On May 26, 1828, Kaspar Hauser appeared in Nuremberg holding two letters. "
                    "Town watchmen led the exhausted youth to the police station."
                ),
                visual_prompt="Nuremberg 1828",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Custody and Cellar Attack",
                narration_text=(
                    "In 1840, investigators walked through the Catacombs of Paris near the Sorbonne."
                ),
                visual_prompt="Nuremberg cellar",
                mood="tense",
            ),
            Scene(
                scene_id=3,
                chapter_title="Fatal Wound in Ansbach",
                narration_text=(
                    "On December 14, 1833, Kaspar Hauser returned wounded from the Ansbach court garden "
                    "and died three days later on December 17, 1833."
                ),
                visual_prompt="Ansbach 1833",
                mood="somber",
            ),
        ],
    )

    fixed_scene_2 = SceneRegenerationOutput(
        narration_text=(
            "Under the care of Georg Friedrich Daumer in Nuremberg, Kaspar Hauser learned to write "
            "before surviving a cellar attack on October 17, 1829."
        )
    )
    llm = _SeqFakeLLM([_resp(fixed_scene_2)])

    updated = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261223_kh02",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible_json,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.3,
        configured_max_tokens=1024,
    )

    # Solo se regeneró la escena 2 (1 llamada LLM); escenas 1 y 3 quedaron intactas
    assert len(llm.calls) == 1
    assert updated.scenes[0].narration_text == script.scenes[0].narration_text
    assert updated.scenes[2].narration_text == script.scenes[2].narration_text
    assert "Georg Friedrich Daumer" in updated.scenes[1].narration_text
    assert "October 17, 1829" in updated.scenes[1].narration_text

    # El prompt del reintento recibió el motivo exacto, story_bible y las últimas 2 oraciones de escena 1
    retry_system = llm.calls[0]["system"]
    assert "1840" in retry_system
    assert "Paris" in retry_system
    assert "Town watchmen led the exhausted youth to the police station." in retry_system
    assert "Kaspar Hauser" in retry_system


def test_enforce_per_scene_qa_aborts_after_two_failed_retries() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = _kaspar_hauser_story_bible()
    story_bible_json = story_bible.model_dump_json(indent=2)

    script = ScriptDocument(
        job_id="20261223_kh03",
        channel_id=channel_cfg.channel_id,
        title="Kaspar Hauser",
        language="en",
        target_duration_sec=90,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Arrival in Nuremberg",
                narration_text="On February 26, 1828, Kaspar Hauser arrived in Nuremberg.",
                visual_prompt="Nuremberg 1828",
                mood="mysterious",
            )
        ],
    )

    still_bad_1 = SceneRegenerationOutput(
        narration_text="On June 26, 1828, Kaspar Hauser arrived in Nuremberg."
    )
    still_bad_2 = SceneRegenerationOutput(
        narration_text="In 1840, an unknown youth entered Paris near the Sorbonne."
    )
    llm = _SeqFakeLLM([_resp(still_bad_1), _resp(still_bad_2)])
    cleaned_up = []

    with pytest.raises(SceneStoryBibleError, match="STORY_BIBLE_SCENE_QA_FAILED"):
        stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261223_kh03",
            script=script,
            story_bible=story_bible,
            story_bible_json=story_bible_json,
            channel_cfg=channel_cfg,
            prompts_root=PROMPTS_DIR,
            provider=llm,
            track=lambda r: r,
            temperature=0.3,
            configured_max_tokens=1024,
            on_abort_cleanup=lambda: cleaned_up.append(True),
        )

    assert len(llm.calls) == 2
    assert cleaned_up == [True]


def test_stage_script_persists_story_bible_and_injects_memory_into_each_scene_prompt(tmp_path: Path) -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"

    card = _kaspar_hauser_card()
    fs = stage_script._build_fact_sheet_from_card(card)
    sb = _kaspar_hauser_story_bible()

    blueprint = ScriptBlueprint(
        working_topic="Kaspar Hauser",
        era_and_setting="1828-1833, Nuremberg and Ansbach, Bavaria, Germany",
        environment="urban_archive",
        core_angle="The documented appearance and fatal stabbing of Kaspar Hauser in Bavaria.",
        tone_profile="investigative_documentary",
        story_bible=sb,
        fact_sheet=fs,
        visual_anchors=["Nuremberg square 1828", "Ansbach court garden 1833"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Arrival in Nuremberg",
                target_words=80,
                purpose="hook_paradox",
                beats=["Kaspar Hauser appears in Nuremberg on May 26, 1828 with two letters."],
                exclusive_facts=["Appeared on May 26, 1828 in Nuremberg."],
                do_not_reveal_yet=["Ansbach stabbing"],
            ),
            BlueprintBlock(
                block_index=2,
                title="Custody and Cellar Attack",
                target_words=80,
                purpose="turning_point",
                beats=["Georg Friedrich Daumer takes custody and Hauser survives the 1829 cellar attack."],
                exclusive_facts=["Cellar attack on October 17, 1829."],
                do_not_reveal_yet=[],
            ),
        ],
    )

    block1 = BlockWriterOutput(
        narration_text=(
            "On May 26, 1828, Kaspar Hauser stumbled into a quiet square in Nuremberg carrying two handwritten letters. "
            "Watchmen escorted the bewildered teenager directly to the municipal guardhouse."
        ),
        updated_rolling_summary="Kaspar Hauser appeared in Nuremberg on May 26, 1828 with two letters.",
        updated_active_props_and_setting="Nuremberg, May 26, 1828",
        new_facts_or_names_introduced=["Kaspar Hauser", "Nuremberg", "May 26, 1828"],
    )
    block2 = BlockWriterOutput(
        narration_text=(
            "Municipal authorities placed Kaspar Hauser under the care of Georg Friedrich Daumer on July 18, 1828. "
            "Fifteen months later, on October 17, 1829, he survived a violent cellar attack in Nuremberg."
        ),
        updated_rolling_summary="Georg Friedrich Daumer educated Kaspar Hauser before the October 17, 1829 attack.",
        updated_active_props_and_setting="Daumer house, Nuremberg, October 1829",
        new_facts_or_names_introduced=["Georg Friedrich Daumer", "October 17, 1829"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])

    # Preflight intenta corromper la escena 2 con Paris/1840 -> debe descartarse por fallback seguro
    corrupted_preflight = {
        "job_id": "20261223_kh04",
        "channel_id": channel_cfg.channel_id,
        "title": "Kaspar Hauser",
        "language": "en",
        "target_duration_sec": 900,
        "scenes": [
            {
                "scene_id": 1,
                "chapter_title": "Arrival in Nuremberg",
                "narration_text": block1.narration_text,
                "visual_prompt": "Nuremberg square 1828",
                "mood": "mysterious",
                "environment": "urban_archive",
                "pause_after_ms": 600,
            },
            {
                "scene_id": 2,
                "chapter_title": "Custody and Cellar Attack",
                "narration_text": "In 1840, investigators entered the Paris Catacombs beneath the Sorbonne.",
                "visual_prompt": "Ansbach court garden 1833",
                "mood": "tense",
                "environment": "urban_archive",
                "pause_after_ms": 600,
            },
        ],
    }

    llm = _SeqFakeLLM(
        [
            _resp(card),
            _resp(blueprint),
            _resp(block1),
            _resp(block2),
            _resp(qa_pass),
            _resp(corrupted_preflight),
        ]
    )

    result = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261223_kh04",
        test_mode=False,
        force=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=llm,
    )

    # 1. Story Bible bloqueada fue persistida en disco
    sb_path = runs_dir / "20261223_kh04" / "02a_story_bible.json"
    assert sb_path.is_file()
    persisted_sb = load_json_model(StoryBible, sb_path)
    assert persisted_sb.canonical_subject == "Kaspar Hauser"
    assert persisted_sb.canonical_timeframe == "1828-1833"

    # 2. El prompt del bloque 2 recibió story_bible, el ítem 2 de scene_outline, las últimas 2 oraciones y reglas en inglés
    block2_system_prompt = llm.calls[3]["system"]
    assert "MANDATORY ENGLISH CONTINUITY & ANTI-DRIFT RULE" in block2_system_prompt
    assert "ENGLISH TTS PRONUNCIATION RULE" in block2_system_prompt
    assert '"canonical_subject": "Kaspar Hauser"' in block2_system_prompt
    assert '"scene_title": "Custody and Cellar Attack"' in block2_system_prompt
    assert "Watchmen escorted the bewildered teenager directly to the municipal guardhouse." in block2_system_prompt

    # 3. Preflight corrupto fue rechazado y se conservó el guion válido
    assert "Paris" not in result.script.scenes[1].narration_text
    assert "Georg Friedrich Daumer" in result.script.scenes[1].narration_text
