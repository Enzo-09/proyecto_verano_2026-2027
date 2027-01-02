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
    FactPack,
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
    collect_overlap_excluded_entities,
    detect_consecutive_scene_overlap,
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
        frequency_penalty: float | None = None,
        repeat_penalty: float | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "prompt": prompt,
                "json_schema": json_schema,
                "temperature": temperature,
                "frequency_penalty": frequency_penalty,
                "repeat_penalty": repeat_penalty,
            }
        )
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

    # El prompt del reintento recibió el motivo exacto, story_bible particionado y resumen comprimido (0 texto crudo previo)
    retry_system = llm.calls[0]["system"]
    assert "1840" in retry_system
    assert "Paris" in retry_system
    assert "Town watchmen led the exhausted youth to the police station." not in retry_system
    assert "ALREADY_COVERED_DO_NOT_REPEAT" in retry_system
    assert "Kaspar Hauser" in retry_system


def test_enforce_per_scene_qa_aborts_after_three_failed_retries() -> None:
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
    still_bad_3 = SceneRegenerationOutput(
        narration_text="In 1841, scholars in Paris debated the mysterious youth."
    )
    llm = _SeqFakeLLM([_resp(still_bad_1), _resp(still_bad_2), _resp(still_bad_3)])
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

    assert len(llm.calls) == 3
    assert cleaned_up == [True]
    # Verifica incremento progresivo de temperature (+0.12 por intento hasta 0.85) y penalties
    assert llm.calls[0]["temperature"] == pytest.approx(0.42)
    assert llm.calls[1]["temperature"] == pytest.approx(0.54)
    assert llm.calls[2]["temperature"] == pytest.approx(0.66)
    assert llm.calls[0]["repeat_penalty"] is not None
    assert llm.calls[0]["frequency_penalty"] is not None


def _franklin_fact_pack() -> FactPack:
    """Artículo de otro caso, como el que devuelve Wikipedia al buscar el nicho del canal."""
    return FactPack(
        topic="real mysteries and lost expeditions",
        source_title="Franklin's lost expedition",
        verified_summary="Franklin's lost expedition left England in 1845 aboard HMS Erebus and HMS Terror.",
        verified_timeline=[FactSheetDate(date="2014", event="Parks Canada located the wreck of Erebus.")],
        verified_entities=["John Franklin", "HMS Erebus", "HMS Terror"],
        key_facts=["Both ships were abandoned in April 1848."],
    )


def _blueprint_about(subject: str) -> ScriptBlueprint:
    return ScriptBlueprint(
        working_topic=subject,
        era_and_setting="19th century",
        core_angle="A documented case.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            canonical_subject=subject,
            entities=[FactSheetEntity(name=subject, type="event", verified_role_or_detail="Case")],
            confirmed_facts=["The case is documented."],
        ),
        visual_anchors=["Archive"],
        blocks=[
            BlueprintBlock(
                block_index=1, title="The Case", target_words=100, purpose="hook_paradox", beats=["Opening"]
            )
        ],
    )


def test_fact_pack_covers_blueprint_only_when_article_is_about_the_story() -> None:
    fact_pack = _franklin_fact_pack()
    assert stage_script._fact_pack_covers_blueprint(fact_pack, _blueprint_about("Franklin Expedition")) is True
    assert stage_script._fact_pack_covers_blueprint(fact_pack, _blueprint_about("Kaspar Hauser")) is False

    # Sin sujeto canónico se usa el título de trabajo
    untitled = _blueprint_about("Kaspar Hauser: The Boy from Nowhere")
    untitled = untitled.model_copy(
        update={"fact_sheet": untitled.fact_sheet.model_copy(update={"canonical_subject": None})}
    )
    assert stage_script._fact_pack_covers_blueprint(fact_pack, untitled) is False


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
        fact_pack_fetcher=lambda topic: _franklin_fact_pack(),
    )

    # 0. Sin tema pedido, el artículo de otro caso se descarta: no amplía la cronología ni queda en el run
    assert not (runs_dir / "20261223_kh04" / "02a_fact_pack.json").exists()

    # 1. Story Bible bloqueada fue persistida en disco
    sb_path = runs_dir / "20261223_kh04" / "02a_story_bible.json"
    assert sb_path.is_file()
    persisted_sb = load_json_model(StoryBible, sb_path)
    assert persisted_sb.canonical_subject == "Kaspar Hauser"
    assert persisted_sb.canonical_timeframe == "1828-1833"

    # 2. El prompt compacto del bloque 2 recibió anclaje del caso, beat/entidades de esta escena y resumen 1 línea (sin volcado completo de story_bible JSON)
    block2_system_prompt = llm.calls[3]["system"]
    assert "Kaspar Hauser" in block2_system_prompt
    assert "Arrival in Nuremberg" in block2_system_prompt
    assert "verified_timeline" not in block2_system_prompt
    assert "Watchmen escorted the bewildered teenager directly to the municipal guardhouse." not in block2_system_prompt
    assert len(block2_system_prompt) // 4 <= 2200

    # 3. Preflight corrupto fue rechazado y se conservó el guion válido
    assert "Paris" not in result.script.scenes[1].narration_text
    assert "Georg Friedrich Daumer" in result.script.scenes[1].narration_text


def test_consecutive_scene_overlap_masks_canonical_entities_without_false_positive() -> None:
    """Compartir solo entidades canónicas (Antikythera Mechanism, National Archaeological Museum) NO debe disparar overlap."""
    scene_3 = (
        "In 1902, Valerios Stais inspected corroded bronze lumps from the Antikythera Mechanism inside the "
        "National Archaeological Museum in Athens and noticed a gear wheel embedded in calcified stone."
    )
    scene_4 = (
        "Decades later, gamma radiography at the National Archaeological Museum in Athens revealed thirty "
        "meshing gears concealed within the Antikythera Mechanism, transforming how scholars read Greek astronomy."
    )
    excluded = collect_overlap_excluded_entities(
        topic="The Antikythera Mechanism: The Ancient Greek Computer",
        extra_entities=["Antikythera Mechanism", "National Archaeological Museum", "Athens"],
    )
    overlap = detect_consecutive_scene_overlap(
        scene_3,
        scene_4,
        prev_scene_index=3,
        scene_index=4,
        excluded_entities=excluded,
    )
    assert overlap is None


def test_consecutive_scene_overlap_blocks_recycled_narrative_phrases_above_0_22() -> None:
    """Compartir frases narrativas recicladas con overlap >= 0.22 SÍ dispara blocker."""
    scene_2 = (
        "Interlocking bronze gears and dials provided astronomical predictions that reflected the "
        "engineering precision and intellectual achievements of Hellenistic workshops across the Aegean."
    )
    scene_3 = (
        "Those interlocking bronze gears and dials provided eclipse forecasts while showcasing the "
        "engineering precision and intellectual achievements of ancient astronomers."
    )
    excluded = collect_overlap_excluded_entities(
        topic="The Antikythera Mechanism",
        extra_entities=["Antikythera Mechanism", "National Archaeological Museum"],
    )
    overlap = detect_consecutive_scene_overlap(
        scene_2,
        scene_3,
        prev_scene_index=2,
        scene_index=3,
        excluded_entities=excluded,
    )
    assert overlap is not None
    assert overlap.severity == "blocker"
    assert overlap.overlap_ratio >= 0.22
    joined_shared = " | ".join(overlap.shared_ngrams)
    assert "dials provided" in joined_shared or "intellectual achievements" in joined_shared


def test_retry_prompt_includes_forbidden_ngrams_correction_required_and_increases_temperature() -> None:
    """El prompt de reintento debe inyectar CORRECTION_REQUIRED con n-grams prohibidos y subir temperature."""
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = StoryBible(
        canonical_subject="Antikythera Mechanism",
        canonical_location="Antikythera / Athens, Greece",
        canonical_timeframe="150 BC-2021",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1901", event="Sponge divers recover bronze fragments off Antikythera."),
            StoryBibleTimelineEntry(date="1974", event="Derek de Solla Price publishes X-ray study of the gears."),
            StoryBibleTimelineEntry(date="2006", event="CT scans uncover hidden inscriptions on the rear dial."),
        ],
        canonical_entities=[
            "Antikythera Mechanism",
            "National Archaeological Museum",
            "Athens",
            "Greece",
            "Valerios Stais",
            "Derek de Solla Price",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Sunken Bronze",
                narrative_focus="Recovery of the Antikythera Mechanism fragments.",
                primary_milestone_date="1901",
                primary_milestone="Sponge divers recover bronze fragments off Antikythera.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Hidden Dials",
                narrative_focus="X-ray imaging reveals internal gearing.",
                primary_milestone_date="1974",
                primary_milestone="Derek de Solla Price publishes X-ray study of the gears.",
            ),
        ],
    )
    story_bible_json = story_bible.model_dump_json(indent=2)

    script = ScriptDocument(
        job_id="20261225_ak01",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Sunken Bronze",
                narration_text=(
                    "Off the coast of Antikythera in 1901, divers recovered the Antikythera Mechanism whose interlocking bronze gears and dials "
                    "provided eclipse tables reflecting the engineering precision and intellectual achievements of antiquity."
                ),
                visual_prompt="Antikythera bronze fragment",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Hidden Dials",
                narration_text=(
                    "The Antikythera Mechanism used interlocking bronze gears and dials provided for calendars "
                    "reflecting the engineering precision and intellectual achievements of ancient artisans."
                ),
                visual_prompt="X-ray gear scan",
                mood="tense",
            ),
        ],
    )

    # Intento 1 sigue repitiendo; intento 2 repara completamente
    still_overlapping = SceneRegenerationOutput(
        narration_text=(
            "The Antikythera Mechanism featured interlocking bronze gears and dials provided for sky cycles "
            "reflecting the engineering precision and intellectual achievements of Hellenistic Greece."
        )
    )
    clean_fix = SceneRegenerationOutput(
        narration_text=(
            "In 1974, physicist Derek de Solla Price published radiographic images from Athens showing how "
            "the Antikythera Mechanism tracked lunar phases using a pin-and-slot epicyclic train."
        )
    )
    llm = _SeqFakeLLM([_resp(still_overlapping), _resp(clean_fix)])

    updated = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_ak01",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible_json,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.40,
        configured_max_tokens=1024,
    )

    assert len(llm.calls) == 2
    assert "CORRECTION_REQUIRED" in llm.calls[0]["system"]
    assert "FORBIDDEN RECYCLED N-GRAMS" in llm.calls[0]["system"]
    assert "dials provided" in llm.calls[0]["system"] or "intellectual achievements" in llm.calls[0]["system"]
    assert llm.calls[0]["temperature"] == pytest.approx(0.52)
    assert llm.calls[1]["temperature"] == pytest.approx(0.64)
    assert llm.calls[1]["temperature"] > llm.calls[0]["temperature"]
    assert llm.calls[0]["repeat_penalty"] == pytest.approx(stage_script.SCENE_QA_REPEAT_PENALTY)
    assert "Derek de Solla Price" in updated.scenes[1].narration_text


def test_canonical_timeframe_derives_all_fact_pack_years_bc_and_modern() -> None:
    """`canonical_timeframe` debe abarcar años BC y fechas modernas válidas (2012, 2021) del fact_pack."""
    fact_pack = FactPack(
        topic="The Antikythera Mechanism",
        source_title="Antikythera mechanism",
        verified_summary=(
            "The Antikythera mechanism is an ancient Greek hand-powered orrery dated to between 205 BC and 60 BC. "
            "Recovered in 1901, it was studied again in 2012 and reconstructed digitally in 2021."
        ),
        verified_timeline=[
            FactSheetDate(date="205 BC", event="Earliest proposed calibration epoch of the device."),
            FactSheetDate(date="1901", event="Recovered from the Antikythera shipwreck."),
            FactSheetDate(date="2006", event="Microfocus X-ray tomography reveals hidden text."),
            FactSheetDate(date="2012", event="Underwater survey returns to the Antikythera wreck site."),
            FactSheetDate(date="2021", event="UCL researchers publish a new model of the front cosmos display."),
        ],
        verified_entities=["Antikythera Mechanism", "National Archaeological Museum", "Athens", "Greece"],
        key_facts=[
            "Dated to between 205 BC and 60 BC.",
            "In 2012, marine archaeologists resumed excavations at the Antikythera wreck.",
            "In 2021, researchers modeled the concentric planetary rings.",
        ],
    )
    clipped_sb = StoryBible(
        canonical_subject="Antikythera Mechanism",
        canonical_location="Antikythera / Athens, Greece",
        canonical_timeframe="1901-2006",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1901", event="Recovered from the Antikythera shipwreck."),
            StoryBibleTimelineEntry(date="2006", event="X-ray tomography reveals inscriptions."),
        ],
        canonical_entities=["Antikythera Mechanism", "Athens", "Greece"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Discovery",
                narrative_focus="1901 recovery",
                primary_milestone_date="1901",
                primary_milestone="Recovered from the Antikythera shipwreck.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Duplicate Milestone",
                narrative_focus="Later study",
                primary_milestone_date="1901",
                primary_milestone="Recovered from the Antikythera shipwreck.",
            ),
        ],
    )
    blueprint = ScriptBlueprint(
        working_topic="The Antikythera Mechanism",
        era_and_setting="Ancient Greece and 20th-21st century Athens",
        core_angle="The ancient geared computer recovered off Antikythera.",
        tone_profile="investigative_documentary",
        story_bible=clipped_sb,
        fact_sheet=FactSheet(
            canonical_subject="Antikythera Mechanism",
            real_year="1901",
            real_location="Antikythera, Greece",
            entities=[FactSheetEntity(name="Antikythera Mechanism", type="event", verified_role_or_detail="Artifact")],
            confirmed_facts=["Recovered in 1901."],
        ),
        visual_anchors=["Bronze gears"],
        blocks=[
            BlueprintBlock(block_index=1, title="Discovery", target_words=100, purpose="hook_paradox", beats=["1901 wreck"]),
            BlueprintBlock(block_index=2, title="Modern Scans", target_words=100, purpose="turning_point", beats=["2012 survey"]),
        ],
    )

    built_sb = stage_script.build_story_bible_from_blueprint(blueprint, fact_pack=fact_pack)
    assert built_sb.canonical_timeframe == "205 BC-2021"
    # La escena 2 no debe heredar el hito duplicado de la escena 1
    assert built_sb.scene_outline[0].primary_milestone_date == "1901"
    assert built_sb.scene_outline[1].primary_milestone_date is None

    # Mencionar 2012 y 205 BC no debe disparar out_of_timeframe_year
    issues = validate_scene_against_story_bible(
        "In 2012, marine researchers revisited the Antikythera Mechanism wreck first calibrated around 205 BC.",
        built_sb,
        scene_id=2,
        fact_pack=fact_pack,
    )
    assert issues == []


def test_disjoint_scene_fact_plan_assigns_unique_events_per_scene() -> None:
    """Dos escenas distintas nunca deben recibir el mismo evento o año principal del fact_pack."""
    fact_pack = FactPack(
        topic="The Antikythera Mechanism",
        verified_summary="Recovered in 1901 and studied across the 20th and 21st centuries.",
        verified_timeline=[
            FactSheetDate(date="1901", event="Sponge divers find corroded bronze off Antikythera."),
            FactSheetDate(date="1951", event="Derek de Solla Price begins studying the mechanism."),
            FactSheetDate(date="1974", event="Radiographs expose internal differential gear trains."),
            FactSheetDate(date="2006", event="Tomography decodes Greek inscriptions on the plates."),
        ],
        verified_entities=["Antikythera Mechanism", "Derek de Solla Price"],
        key_facts=[
            "At least 30 bronze gears survived inside the calcified fragments.",
            "The device tracked the 19-year Metonic cycle and Saros eclipse cycle.",
        ],
    )
    blocks = [
        BlueprintBlock(block_index=i, title=f"Scene {i}", target_words=100, purpose="turning_point", beats=[f"Beat {i}"])
        for i in range(1, 5)
    ]
    fs = FactSheet(canonical_subject="Antikythera Mechanism", confirmed_facts=[])
    plan = stage_script.build_disjoint_scene_fact_plan(blocks, fact_pack, fs)

    all_assigned = [fact for entry in plan.values() for fact in entry["assigned_facts"]]
    # Todos los hechos asignados entre escenas son únicos (sin duplicados)
    assert len(all_assigned) == len(set(all_assigned))
    # El evento de 1974 aparece en exactamente UNA escena
    scenes_with_1974 = [sid for sid, entry in plan.items() if "1974" in entry["assigned_years"]]
    assert len(scenes_with_1974) == 1

    openings_text = stage_script.build_previous_openings_memory(
        [
            (1, "First scene opening about sponge divers. More detail."),
            (2, "Second scene opening about Valerios Stais. More detail."),
            (3, "In 1974, new radiographs exposed the gears. More detail."),
        ]
    )
    assert "Scene 1 opening" in openings_text
    assert "Scene 2 opening" in openings_text
    assert "Scene 3 opening" in openings_text
    assert "In 1974, new radiographs exposed the gears." in openings_text


def test_timeline_date_contradiction_deterministic_fallback_job_20261227_004(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reproduce exactamente el log de Job 20261227_004:
    Scene 5 menciona 'December 24, 1930' contradiciendo verified_timeline canonical milestone
    1930-12-25 (December 25, 1930). Tras agotar los 3 reintentos del LLM, el fallback determinístico
    reemplaza 'December 24, 1930' por 'December 25, 1930' (formato humano, NO ISO), loguea WARNING
    y re-valida la escena sin abortar el job.
    """
    import logging

    from src.script_guards import format_date_matching_style

    # Verificar preservación de formato textual en todos los estilos soportados
    assert format_date_matching_style("December 24, 1930", 1930, 12, 25) == "December 25, 1930"
    assert format_date_matching_style("December 24th, 1930", 1930, 12, 25) == "December 25th, 1930"
    assert format_date_matching_style("24 December 1930", 1930, 12, 25) == "25 December 1930"
    assert format_date_matching_style("24 de diciembre de 1930", 1930, 12, 25) == "25 de diciembre de 1930"
    assert format_date_matching_style("1930-12-24", 1930, 12, 25) == "1930-12-25"

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = StoryBible(
        canonical_subject="SS Baychimo",
        canonical_location="Beaufort Sea, Alaska",
        canonical_timeframe="1930-1931",
        verified_timeline=[
            StoryBibleTimelineEntry(
                date="1930-12-25",
                event="Wireless stations logged the final winter anchorage sighting of the SS Baychimo.",
            ),
            StoryBibleTimelineEntry(
                date="1931-10-01",
                event="Pack ice trapped the SS Baychimo near Barrow, Alaska.",
            ),
        ],
        canonical_entities=["SS Baychimo", "Beaufort Sea", "Alaska", "Barrow"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=i,
                scene_title=f"Chapter {i}",
                narrative_focus=f"Verified event {i} of SS Baychimo in Alaska.",
                primary_milestone_date="1930-12-25" if i == 5 else None,
                primary_milestone=(
                    "Wireless stations logged the final winter anchorage sighting of the SS Baychimo."
                    if i == 5
                    else None
                ),
            )
            for i in range(1, 6)
        ],
    )
    story_bible_json = story_bible.model_dump_json(indent=2)

    bad_scene_5_text = (
        "Archival wireless logs from Alaska recorded that the SS Baychimo held its winter anchorage "
        "on December 24, 1930 before drifting north across the Beaufort Sea."
    )

    # Verificar que el validador emite exactamente el mensaje del log de Job 20261227_004
    initial_issues = validate_scene_against_story_bible(bad_scene_5_text, story_bible, scene_id=5)
    assert len(initial_issues) == 1
    assert initial_issues[0].kind == "timeline_date_contradiction"
    assert initial_issues[0].quote == "December 24, 1930"
    assert (
        "Scene 5 mentions date 'December 24, 1930', which contradicts verified_timeline "
        "canonical milestone 1930-12-25 (December 25, 1930)"
    ) in initial_issues[0].reason

    script = ScriptDocument(
        job_id="20261227_004",
        channel_id=channel_cfg.channel_id,
        title="The Ghost Ship SS Baychimo",
        language="en",
        target_duration_sec=300,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Frozen Hull",
                narration_text=(
                    "Steel rivets groaned across the Beaufort Sea as the SS Baychimo vanished into Arctic fog "
                    "off the coast of Alaska, leaving coastal observers staring at empty pack ice."
                ),
                visual_prompt="Arctic freighter",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Cargo Route",
                narration_text=(
                    "Built for harsh fur trading runs, the SS Baychimo carried pelts along remote settlements "
                    "bordering the Beaufort Sea while crews tracked shifting autumn currents near Barrow."
                ),
                visual_prompt="Cargo ship",
                mood="serious",
            ),
            Scene(
                scene_id=3,
                chapter_title="Trapped in Pack Ice",
                narration_text=(
                    "Heavy floes closed around the rudder near Barrow on October 1, 1931, forcing the crew "
                    "of the SS Baychimo to haul supplies onto shore."
                ),
                visual_prompt="Pack ice",
                mood="tense",
            ),
            Scene(
                scene_id=4,
                chapter_title="Vanished Overnight",
                narration_text=(
                    "Blizzard winds tore away the mooring lines in Alaska, and daylight revealed only broken "
                    "pressure ridges where the SS Baychimo had rested hours earlier."
                ),
                visual_prompt="Snowstorm",
                mood="eerie",
            ),
            Scene(
                scene_id=5,
                chapter_title="Winter Anchorage Log",
                narration_text=bad_scene_5_text,
                visual_prompt="Radio logbook",
                mood="reflective",
            ),
        ],
    )

    # El LLM falla los 3 reintentos devolviendo exactamente la misma fecha contradictoria
    llm = _SeqFakeLLM(
        [
            _resp(SceneRegenerationOutput(narration_text=bad_scene_5_text)),
            _resp(SceneRegenerationOutput(narration_text=bad_scene_5_text)),
            _resp(SceneRegenerationOutput(narration_text=bad_scene_5_text)),
        ]
    )

    with caplog.at_level(logging.WARNING):
        updated = stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261227_004",
            script=script,
            story_bible=story_bible,
            story_bible_json=story_bible_json,
            channel_cfg=channel_cfg,
            prompts_root=PROMPTS_DIR,
            provider=llm,
            track=lambda r: r,
            temperature=0.3,
            configured_max_tokens=512,
        )

    # Se agotaron exactamente los 3 reintentos y luego el fallback determinístico reparó la Escena 5
    assert len(llm.calls) == stage_script.MAX_SCENE_QA_RETRIES
    repaired_s5 = updated.scenes[4].narration_text
    assert "December 25, 1930" in repaired_s5
    assert "December 24, 1930" not in repaired_s5
    assert "1930-12-25" not in repaired_s5  # Debe usar formato humano, no ISO

    # Debe haber logueado un WARNING con el reemplazo aplicado
    assert any(
        rec.levelno == logging.WARNING
        and "timeline_date_contradiction" in rec.getMessage()
        and "December 24, 1930" in rec.getMessage()
        and "December 25, 1930" in rec.getMessage()
        for rec in caplog.records
    )

    # La escena reparada pasa la re-validación sin errores
    assert validate_scene_against_story_bible(repaired_s5, story_bible, scene_id=5) == []


def test_story_bible_closed_time_window_verified_facts_and_arithmetic_guard() -> None:
    """Valida time_window cerrado, verified_facts por expedición y sanidad aritmética (+1 año)."""
    import json

    from src.models import StoryBibleVerifiedFactGroup

    sb = StoryBible(
        canonical_subject="Shackleton's Endurance Expedition",
        canonical_location="Weddell Sea, Antarctica",
        canonical_timeframe="1898-1916",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1898", event="Ernest Shackleton qualifies as a master mariner."),
            StoryBibleTimelineEntry(date="1900", event="Ernest Shackleton joins the Union-Castle Line."),
            StoryBibleTimelineEntry(date="1915-11-21", event="Endurance sinks in the Weddell Sea pack ice."),
        ],
        canonical_entities=["Ernest Shackleton", "Endurance", "Weddell Sea", "Union-Castle Line"],
        verified_facts=[
            StoryBibleVerifiedFactGroup(
                event_or_expedition="Merchant Marine Career (1898–1900)",
                date_range="1898–1900",
                people=["Ernest Shackleton"],
                places_and_ships=["Union-Castle Line", "Britain", "South Africa"],
                confirmed_facts=["Certified as master mariner in 1898.", "Joined Union-Castle Line in 1900."],
            ),
            StoryBibleVerifiedFactGroup(
                event_or_expedition="Endurance Expedition (1914–1917)",
                date_range="1914–1917",
                people=["Ernest Shackleton", "Frank Wild", "Tom Crean"],
                places_and_ships=["Endurance", "Weddell Sea", "Elephant Island", "South Georgia"],
                confirmed_facts=["Endurance sank on 21 November 1915."],
            ),
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Master Mariner Certification, 1898",
                narrative_focus="Shackleton qualifies as master mariner and joins Union-Castle Line.",
                time_window="1898–1900",
                events_covered=["Master mariner certification in 1898", "Joining Union-Castle Line in 1900"],
                do_not_cover_yet=["Sinking of Endurance in 1915", "Rescue from Elephant Island in 1916"],
                primary_milestone_date="1898",
                primary_milestone="Ernest Shackleton qualifies as a master mariner.",
            ),
        ],
    )

    # 1) Salto futuro a 1915 dentro de una escena cerrada 1898–1900 -> time_window_violation
    leaked_text = (
        "In 1898, Ernest Shackleton earned his master mariner certificate, years before the Endurance "
        "sank in 1915 in the Weddell Sea."
    )
    issues_leak = validate_scene_against_story_bible(leaked_text, sb, scene_id=1)
    assert any(i.kind == "time_window_violation" and "1915" in i.quote for i in issues_leak)

    # 2) Error aritmético: 'the subsequent year' entre 1898 y 1900 (+2, no +1)
    bad_math_text = (
        "In 1898, Ernest Shackleton earned his master mariner certificate. "
        "In the subsequent year, 1900, he joined the Union-Castle Line."
    )
    issues_math = validate_scene_against_story_bible(bad_math_text, sb, scene_id=1)
    assert any(i.kind == "chronological_arithmetic_error" for i in issues_math)

    # 3) Escena limpia dentro de 1898–1900 sin saltos ni errores aritméticos -> pasa
    clean_text = (
        "In 1898, Ernest Shackleton earned his master mariner certificate. "
        "Two years later, in 1900, he joined the Union-Castle Line sailing between Britain and South Africa."
    )
    assert validate_scene_against_story_bible(clean_text, sb, scene_id=1) == []

    # 4) build_scoped_story_bible_json expone time_window, events_covered, do_not_cover_yet y verified_facts
    scoped = json.loads(
        stage_script.build_scoped_story_bible_json(
            sb,
            scene_index=1,
            scene_plan_entry={"assigned_years": ["1898", "1900"], "assigned_facts": [], "assigned_entities": []},
        )
    )
    assert scoped["time_window"] == "1898–1900"
    assert scoped["events_covered"] == ["Master mariner certification in 1898", "Joining Union-Castle Line in 1900"]
    assert scoped["do_not_cover_yet"] == ["Sinking of Endurance in 1915", "Rescue from Elephant Island in 1916"]
    assert len(scoped["verified_facts"]) == 1
    assert scoped["verified_facts"][0]["event_or_expedition"] == "Merchant Marine Career (1898–1900)"


def test_scene_regeneration_prompt_stays_compact_under_12k_chars_with_large_story_bible() -> None:
    """`SceneRegenerationOutput` debe mantener `prompt_chars < 12000` y `max_tokens <= 2048` incluso con
    guiones largos (10 escenas), Story Bible extensa y FactPack crudo gigante, sin acumular errores previos."""
    import json
    from src.models import StoryBibleVerifiedFactGroup

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")

    scenes: list[Scene] = []
    outline_items: list[StoryBibleSceneOutlineItem] = []
    timeline_items: list[StoryBibleTimelineEntry] = []
    verified_fact_groups: list[StoryBibleVerifiedFactGroup] = []
    scene_bodies = {
        1: "Sailing south in 1901, Ernest Shackleton inspected the timber hull of Endurance near South Georgia while fog rolled across the anchorage.",
        2: "During 1902, Frank Wild organized coal bunkers and dog rations along the rocky whaling docks of South Georgia.",
        3: "By 1903, Frank Worsley calibrated magnetic compasses on deck as Endurance departed into the frigid Weddell Sea.",
        4: "Throughout 1904, heavy pack floes compressed the rudder of Endurance across the eastern Weddell Sea shelf. Carpenters braced oak ribs below decks.",
        5: "An anonymous traveler walked through Paris in 1999 examining a mysterious brass compass without any connection to the polar archive.",
        6: "Across 1906, Ernest Shackleton directed sledging teams over ridged pressure ice in the Weddell Sea. Cartographers sketched drifting leads.",
        7: "Throughout 1907, Frank Wild supervised canvas tents pitched atop thick floes drifting northward through the Weddell Sea.",
        8: "During 1908, Frank Worsley plotted sextant altitudes under pale twilight to guide Endurance lifeboats toward South Georgia.",
        9: "By 1909, frostbitten sailors hauled wooden boats across slush channels bordering the outer Weddell Sea.",
        10: "In 1910, Ernest Shackleton reached the mountain ridge above South Georgia whaling stations and arranged relief vessels for his crew.",
    }
    for idx in range(1, 11):
        yr = 1900 + idx
        narration = scene_bodies[idx]
        scenes.append(
            Scene(
                scene_id=idx,
                chapter_title=f"Polar Beat {idx}",
                narration_text=narration,
                visual_prompt=f"Archival polar photograph for beat {idx} in {yr}",
                mood="investigative",
            )
        )
        outline_items.append(
            StoryBibleSceneOutlineItem(
                scene_index=idx,
                scene_title=f"Polar Beat {idx}",
                narrative_focus=f"Document polar expedition beat {idx} in {yr} with archival precision.",
                time_window=str(yr),
                events_covered=[f"Expedition logbook entry {idx} recorded in {yr} in the Weddell Sea."],
                do_not_cover_yet=[f"Later expedition beat {j} in {1900 + j}" for j in range(idx + 1, 11)],
                primary_milestone_date=str(yr),
                primary_milestone=f"Shackleton records polar milestone {idx} in {yr}.",
            )
        )
        timeline_items.append(
            StoryBibleTimelineEntry(
                date=str(yr),
                event=f"Ernest Shackleton records expedition milestone {idx} in the Weddell Sea archive.",
            )
        )
        verified_fact_groups.append(
            StoryBibleVerifiedFactGroup(
                event_or_expedition=f"Expedition Phase {idx} ({yr})",
                date_range=str(yr),
                people=["Ernest Shackleton", "Frank Wild", "Frank Worsley"],
                places_and_ships=["Weddell Sea", "Endurance", "South Georgia"],
                confirmed_facts=[
                    f"Confirmed archival fact {idx}.{k} from {yr} describing navigation and provisions."
                    for k in range(1, 6)
                ],
            )
        )

    huge_story_bible = StoryBible(
        canonical_subject="Ernest Shackleton",
        canonical_location="Weddell Sea / South Georgia, Antarctica",
        canonical_timeframe="1901-1910",
        verified_timeline=timeline_items,
        canonical_entities=["Ernest Shackleton", "Frank Wild", "Frank Worsley", "Endurance", "Weddell Sea", "South Georgia"],
        verified_facts=verified_fact_groups,
        scene_outline=outline_items,
    )
    huge_fact_pack = FactPack(
        topic="Ernest Shackleton",
        source_title="Ernest Shackleton",
        verified_summary="RAW_WIKIPEDIA_DUMP_SHOULD_NOT_BE_INJECTED " * 400,
        verified_timeline=[FactSheetDate(date=str(1900 + i), event=f"Fact pack event {i}") for i in range(1, 11)],
        verified_entities=["Ernest Shackleton", "Endurance", "Weddell Sea", "South Georgia"],
        key_facts=[f"Fact pack key detail {i} for year {1900 + i}" for i in range(1, 11)],
    )
    script = ScriptDocument(
        job_id="20261229_compact01",
        channel_id=channel_cfg.channel_id,
        title="Ernest Shackleton Archive",
        language="en",
        target_duration_sec=810,
        scenes=scenes,
    )

    # Intento 1 sigue fallando con un error diferente (Tokyo 1998); intento 2 corrige limpiamente
    bad_retry_1 = SceneRegenerationOutput(
        narration_text=(
            "Ernest Shackleton sailed near Tokyo in 1998 while inspecting unrelated harbor charts in the Weddell Sea."
        )
    )
    good_retry_2 = SceneRegenerationOutput(
        narration_text=(
            "During 1905, Ernest Shackleton and Frank Wild reviewed navigation logs aboard Endurance in the Weddell Sea, "
            "recording ice pressure readings and coastal bearings near South Georgia."
        )
    )
    class _TrackingFakeLLM(_SeqFakeLLM):
        def generate(self, **kwargs):
            kwargs.pop("task_type", None)
            kwargs.pop("seed", None)
            kwargs.pop("operation", None)
            resp = super().generate(**kwargs)
            self.calls[-1]["max_tokens"] = kwargs.get("max_tokens")
            return resp

    llm = _TrackingFakeLLM([_resp(bad_retry_1), _resp(good_retry_2)])

    updated = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261229_compact01",
        script=script,
        story_bible=huge_story_bible,
        story_bible_json=huge_story_bible.model_dump_json(indent=2),
        fact_pack=huge_fact_pack,
        fact_pack_json=huge_fact_pack.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.50,
        configured_max_tokens=4096,
    )

    assert len(llm.calls) == 2
    schema_overhead = len(
        json.dumps(SceneRegenerationOutput.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    ) + len("\n\nJSON_SCHEMA:\n")
    for call in llm.calls:
        total_prompt_chars = len(call["system"]) + len(call["prompt"]) + schema_overhead
        assert total_prompt_chars < 12000, f"Prompt demasiado largo: {total_prompt_chars} chars"
        assert call["max_tokens"] is not None and call["max_tokens"] <= 2048
        assert "RAW_WIKIPEDIA_DUMP_SHOULD_NOT_BE_INJECTED" not in call["system"]
        assert "Carpenters braced oak ribs below decks." not in call["system"]
        assert "Cartographers sketched drifting leads." not in call["system"]

    # El segundo intento no debe acumular el error antiguo ("Paris" / "1999") del primer intento
    assert "Paris" not in llm.calls[1]["system"]
    assert "1999" not in llm.calls[1]["system"]
    assert "1905" in updated.scenes[4].narration_text
