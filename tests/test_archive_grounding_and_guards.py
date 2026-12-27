"""Tests de grounding FactPack, anti-looping de aperturas, guard de entidades y PERSPECTIVE_VIOLATION en script."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from src.fact_pack import fetch_wikipedia_fact_pack
from src.models import (
    FactPack,
    FactSheetDate,
    Scene,
    SceneRegenerationOutput,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    SceneStoryBibleError,
    detect_fact_pack_contradictions,
    detect_pulp_fictionalization,
    detect_repeated_scene_opening,
    detect_repeated_scene_openings,
    detect_second_person_perspective,
    detect_unverified_person_entities,
    detect_unverified_quotes_against_fact_pack,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


class _SequencedLLM(LLMProvider):
    """Proveedor LLM determinista para verificar reintentos selectivos en QA de script."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append({"system": system, "prompt": prompt, "json_schema": json_schema})
        if not self._responses:
            raise AssertionError(f"Se agotaron las respuestas mock en llamada #{len(self.calls)}")
        payload = self._responses.pop(0)
        return LLMResponse(
            content=payload,
            model="mock-model",
            input_tokens=100,
            output_tokens=80,
            estimated_cost_usd=0.0,
        )


def _antikythera_fact_pack() -> FactPack:
    return FactPack(
        topic="The Antikythera Mechanism",
        source_title="Antikythera mechanism",
        source_url="https://en.wikipedia.org/wiki/Antikythera_mechanism",
        verified_summary=(
            "The Antikythera mechanism is an ancient Greek hand-powered orrery discovered in 1901 "
            "in a shipwreck off the Greek island of Antikythera. On 17 May 1902, archaeologist "
            "Valerios Stais noticed a gear embedded in a corroded bronze fragment at the National "
            "Archaeological Museum in Athens."
        ),
        verified_timeline=[
            FactSheetDate(date="1901", event="Greek sponge divers recover fragments from the Antikythera wreck"),
            FactSheetDate(date="1902", event="Valerios Stais identifies a gear wheel in the Athens museum"),
            FactSheetDate(date="1959", event="Derek de Solla Price publishes analysis of the bronze gear train"),
            FactSheetDate(date="2006", event="Tony Freeth and Mike Edmunds publish X-ray tomography findings"),
        ],
        verified_entities=[
            "Antikythera mechanism",
            "Antikythera",
            "Valerios Stais",
            "Derek de Solla Price",
            "Tony Freeth",
            "Mike Edmunds",
            "National Archaeological Museum",
            "Athens",
            "Greece",
            "Mediterranean Sea",
            "Archimedes",
            "Hipparchus",
        ],
        key_facts=[
            "The mechanism contains at least 30 meshing bronze gears used to predict astronomical positions and eclipses.",
            "The surviving artifact consists of 82 fragments housed in the National Archaeological Museum in Athens.",
            "Modern X-ray tomography by Tony Freeth and Mike Edmunds revealed inscriptions and the 19-year Metonic cycle.",
        ],
        verified_quotes=[
            "The instrument was a hand-powered astronomical calculator.",
        ],
    )


def _antikythera_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="Antikythera mechanism",
        canonical_location="Antikythera / Athens, Greece",
        canonical_timeframe="1901-2006",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1901", event="Sponge divers recover bronze fragments off Antikythera"),
            StoryBibleTimelineEntry(date="1902", event="Valerios Stais identifies a gear wheel in Athens"),
            StoryBibleTimelineEntry(date="1959", event="Derek de Solla Price analyzes the gear train"),
            StoryBibleTimelineEntry(date="2006", event="Tony Freeth and Mike Edmunds publish X-ray tomography results"),
        ],
        canonical_entities=[
            "Antikythera mechanism",
            "Antikythera",
            "Athens",
            "Greece",
            "Valerios Stais",
            "Derek de Solla Price",
            "Tony Freeth",
            "Mike Edmunds",
            "National Archaeological Museum",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The 1901 Shipwreck Recovery",
                narrative_focus="Discovery off Antikythera in 1901.",
                primary_milestone_date="1901",
                primary_milestone="Sponge divers recover bronze fragments off Antikythera",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Valerios Stais and the Bronze Gear",
                narrative_focus="Identification at the National Archaeological Museum in 1902.",
                primary_milestone_date="1902",
                primary_milestone="Valerios Stais identifies a gear wheel in Athens",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# 1. Auditoría de contaminación en prompts
# ---------------------------------------------------------------------------


def test_archive_prompts_have_no_pulp_or_catacombs_contamination() -> None:
    archive_prompts = [
        "01_fact_sheet_archive.md",
        "01a_outline_archive.md",
        "01b_block_writer_archive.md",
        "01c_script_qa_archive.md",
        "01f_script_preflight_qa.md",
        "01h_regenerate_scene_archive.md",
    ]
    forbidden_terms = ("catacomb", "crypt", "tattered", "flashlight", "scent of decay")
    for filename in archive_prompts:
        content = (PROMPTS_DIR / filename).read_text(encoding="utf-8").lower()
        for term in forbidden_terms:
            assert term not in content, f"Contaminación '{term}' encontrada en prompts/{filename}"


# ---------------------------------------------------------------------------
# 2. Detección de aperturas repetidas entre escenas consecutivas y no consecutivas
# ---------------------------------------------------------------------------


def test_detect_repeated_scene_openings_flags_consecutive_and_non_consecutive_loops() -> None:
    s1 = (
        "In the depths of the Mediterranean Sea, sponge divers stumbled upon a shipwreck near Antikythera. "
        "Corroded bronze fragments rested under marine sediment for two millennia."
    )
    s2 = (
        "In the depths of the Mediterranean Sea, sponge divers stumbled upon a shipwreck near Antikythera. "
        "The team recovered eighty-two fragments and transported them to Athens."
    )
    s3 = (
        "At the National Archaeological Museum in Athens, Valerios Stais inspected a corroded lump of bronze. "
        "Inside the crusted matrix he spotted a precision-cut gear wheel."
    )
    s4 = (
        "In the depths of the Mediterranean Sea, sponge divers stumbled upon a shipwreck near the island. "
        "Later tomography revealed inscriptions describing eclipse cycles."
    )

    hit_12 = detect_repeated_scene_opening(s1, s2, prev_scene_index=1, scene_index=2, threshold=0.60)
    assert hit_12 is not None
    assert hit_12.similarity_ratio > 0.60

    all_hits = detect_repeated_scene_openings([s1, s2, s3, s4], threshold=0.60)
    flagged_indices = [h.scene_index for h in all_hits]
    assert 2 in flagged_indices
    assert 4 in flagged_indices
    assert 3 not in flagged_indices


def test_detect_repeated_scene_openings_allows_distinct_openings() -> None:
    scenes = [
        "In 1901, Greek sponge divers recovered corroded bronze fragments off the island of Antikythera.",
        "One year later, archaeologist Valerios Stais noticed a gear wheel inside a split fragment in Athens.",
        "By 1959, physicist Derek de Solla Price reconstructed how thirty meshing gears tracked lunar cycles.",
    ]
    assert detect_repeated_scene_openings(scenes, threshold=0.60) == []


# ---------------------------------------------------------------------------
# 3. Bloqueo de entidad/persona inventada no presente en verified_entities
# ---------------------------------------------------------------------------


def test_detect_unverified_person_entities_blocks_invented_names_and_allows_verified() -> None:
    fact_pack = _antikythera_fact_pack()
    narration = (
        "In 1902, Valerios Stais examined the bronze fragments at the National Archaeological Museum in Athens. "
        "Later, curator Marie Thymara Rãe explained the gears, while diver Kostas Manikas reported finding "
        "metallic objects. Derek de Solla Price published a landmark study in 1959."
    )
    findings = detect_unverified_person_entities(
        narration,
        fact_pack.verified_entities,
        chapter_title="Detailed Analysis by Marie Thymara Rãe",
        extra_allowed=[fact_pack.topic, fact_pack.source_title or ""],
    )
    found_names = {f.entity for f in findings}
    found_locations = {(f.entity, f.location) for f in findings}

    assert "Marie Thymara Rãe" in found_names
    assert ("Marie Thymara Rãe", "chapter_title") in found_locations
    assert ("Marie Thymara Rãe", "narration_text") in found_locations
    assert "Kostas Manikas" in found_names
    # Entidades verificadas NO deben disparar falsos positivos
    assert "Valerios Stais" not in found_names
    assert "Derek de Solla Price" not in found_names
    assert "National Archaeological Museum" not in found_names


def test_per_scene_qa_blocks_invented_entity_and_regenerates_only_affected_scene() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()

    script = ScriptDocument(
        job_id="20261225_ent01",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The 1901 Shipwreck Recovery",
                narration_text=(
                    "Off the coast of Antikythera in 1901, sponge divers recovered corroded bronze fragments from a sunken "
                    "merchant vessel and delivered them to Athens."
                ),
                visual_prompt="Antikythera bronze fragments",
                mood="investigative",
            ),
            Scene(
                scene_id=2,
                chapter_title="Valerios Stais and the Bronze Gear",
                narration_text=(
                    "At the National Archaeological Museum in Athens in 1902, curator Marie Thymara Rãe studied "
                    "the Antikythera mechanism and noted its gears."
                ),
                visual_prompt="Athens museum bronze gear",
                mood="investigative",
            ),
        ],
    )

    repaired_scene_2 = SceneRegenerationOutput(
        narration_text=(
            "At the National Archaeological Museum in Athens in 1902, archaeologist Valerios Stais examined "
            "a split bronze fragment of the Antikythera mechanism and identified a precision-cut gear wheel."
        )
    )
    llm = _SequencedLLM([repaired_scene_2])

    fixed = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_ent01",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda resp: resp,
        temperature=0.3,
        configured_max_tokens=1024,
        fact_pack=fact_pack,
        fact_pack_json=fact_pack.model_dump_json(),
        verified_quotes=fact_pack.verified_quotes,
    )

    assert len(llm.calls) == 1
    assert "Marie Thymara Rãe" in llm.calls[0]["system"]
    assert "Marie Thymara" not in fixed.scenes[1].narration_text
    assert "Valerios Stais" in fixed.scenes[1].narration_text
    # Escena 1 intacta
    assert fixed.scenes[0].narration_text == script.scenes[0].narration_text


# ---------------------------------------------------------------------------
# 4. Auto-reparación de PERSPECTIVE_VIOLATION en script sin falsos positivos en young/beyond
# ---------------------------------------------------------------------------


def test_second_person_perspective_respects_word_boundaries_and_verified_quotes() -> None:
    clean_text = (
        "A young researcher looked beyond conventional explanations and studied the layout of the gears. "
        'One historical record stated: "If you turn the crank, the pointer advances." '
        "Beyond doubt, the Antikythera mechanism amazed Greek scholars."
    )
    verified_quotes = ["If you turn the crank, the pointer advances."]

    # Sin falsos positivos en 'young', 'beyond', 'layout' ni en la cita verificada
    assert detect_second_person_perspective(clean_text, verified_quotes=verified_quotes) == []

    # Sí detecta 2.ª persona fuera de citas verificadas
    violating_text = (
        "Within the Antikythera mechanism's gears, you can almost hear ancient astronomers while your eyes scan the dial."
    )
    hits = detect_second_person_perspective(violating_text, verified_quotes=verified_quotes)
    assert "you" in [h.lower() for h in hits]
    assert "your" in [h.lower() for h in hits]

    # Una cita INVENTADA (no verificada) que contiene 'you' NO debe quedar exenta cuando verified_quotes=[]
    unverified_quote_text = 'A curator allegedly said, "You can see the heavens inside this box."'
    assert detect_second_person_perspective(unverified_quote_text, verified_quotes=[]) != []


def test_perspective_violation_auto_repairs_only_affected_scene_up_to_two_retries() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()

    script = ScriptDocument(
        job_id="20261225_persp01",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The 1901 Shipwreck Recovery",
                narration_text=(
                    "Off the coast of Antikythera in 1901, young sponge divers looked beyond the marble statues and recovered "
                    "corroded bronze fragments from the Mediterranean seabed."
                ),
                visual_prompt="Antikythera shipwreck",
                mood="investigative",
            ),
            Scene(
                scene_id=2,
                chapter_title="Valerios Stais and the Bronze Gear",
                narration_text=(
                    "At the National Archaeological Museum in Athens in 1902, you can see why Valerios Stais "
                    "recognized the Antikythera mechanism as an astronomical instrument."
                ),
                visual_prompt="Athens museum gear",
                mood="investigative",
            ),
        ],
    )

    # Intento 1 todavía deja "your", intento 2 lo corrige por completo (hasta 2 reescrituras acotadas)
    attempt_1 = SceneRegenerationOutput(
        narration_text=(
            "At the National Archaeological Museum in Athens in 1902, your attention would be drawn to how "
            "Valerios Stais identified the bronze gear of the Antikythera mechanism."
        )
    )
    attempt_2 = SceneRegenerationOutput(
        narration_text=(
            "At the National Archaeological Museum in Athens in 1902, Valerios Stais inspected the corroded "
            "bronze fragments of the Antikythera mechanism and identified an embedded gear wheel."
        )
    )
    llm = _SequencedLLM([attempt_1, attempt_2])

    repaired = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_persp01",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda resp: resp,
        temperature=0.3,
        configured_max_tokens=1024,
        fact_pack=fact_pack,
        fact_pack_json=fact_pack.model_dump_json(),
        verified_quotes=fact_pack.verified_quotes,
    )

    assert len(llm.calls) == 2
    assert "PERSPECTIVE_VIOLATION" in llm.calls[0]["system"]
    assert "PERSPECTIVE_VIOLATION" in llm.calls[1]["system"]
    # Escena 1 con 'young' y 'beyond' NO fue reescrita
    assert repaired.scenes[0].narration_text == script.scenes[0].narration_text
    # Escena 2 quedó libre de 2.ª persona
    assert detect_second_person_perspective(repaired.scenes[1].narration_text, verified_quotes=[]) == []


def test_perspective_violation_aborts_after_exhausting_two_retries() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()

    script = ScriptDocument(
        job_id="20261225_persp02",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The 1901 Shipwreck Recovery",
                narration_text=(
                    "In 1901, you can trace how Greek sponge divers recovered the Antikythera mechanism off Antikythera."
                ),
                visual_prompt="Antikythera shipwreck",
                mood="investigative",
            ),
        ],
    )
    still_bad = SceneRegenerationOutput(
        narration_text="In 1901, you're looking at the Antikythera mechanism recovered off Antikythera."
    )
    llm = _SequencedLLM([still_bad, still_bad, still_bad])

    with pytest.raises(SceneStoryBibleError, match="PERSPECTIVE_VIOLATION"):
        stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261225_persp02",
            script=script,
            story_bible=story_bible,
            story_bible_json=story_bible.model_dump_json(),
            channel_cfg=channel_cfg,
            prompts_root=PROMPTS_DIR,
            provider=llm,
            track=lambda resp: resp,
            temperature=0.3,
            configured_max_tokens=1024,
            fact_pack=fact_pack,
            fact_pack_json=fact_pack.model_dump_json(),
            verified_quotes=[],
        )
    assert len(llm.calls) == 3


# ---------------------------------------------------------------------------
# 5. FactPack Wikipedia fetcher (mockeado) + citas/contradicciones/pulp
# ---------------------------------------------------------------------------


def test_fetch_wikipedia_fact_pack_parses_structured_grounding_data() -> None:
    sample_extract = (
        "The Antikythera mechanism is an ancient Greek hand-powered orrery, described as the oldest known "
        "example of an analogue computer used to predict astronomical positions and eclipses decades in advance. "
        "The artefact was among wreckage retrieved from a shipwreck off the coast of the Greek island Antikythera "
        "in 1901. On 17 May 1902, archaeologist Valerios Stais identified a gear wheel embedded in a corroded lump "
        "at the National Archaeological Museum in Athens.\n\n"
        "The instrument contains at least 30 meshing bronze gears and survives in 82 separate fragments. "
        "In 1959, physicist Derek de Solla Price published a detailed study of the mechanism. "
        "In 2006, researchers Tony Freeth and Mike Edmunds used X-ray tomography to read hidden Greek inscriptions "
        "referencing the 19-year Metonic cycle and the Saros eclipse cycle."
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("list") == "search":
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": "Antikythera mechanism"}]}},
            )
        if params.get("prop") == "extracts|info":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "12345": {
                                "title": "Antikythera mechanism",
                                "fullurl": "https://en.wikipedia.org/wiki/Antikythera_mechanism",
                                "extract": sample_extract,
                            }
                        }
                    }
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        fp = fetch_wikipedia_fact_pack(
            "The Antikythera Mechanism: The Ancient Greek Computer Found Underwater",
            http_client=client,
        )

    assert fp is not None
    assert fp.source_title == "Antikythera mechanism"
    assert fp.source_url == "https://en.wikipedia.org/wiki/Antikythera_mechanism"
    assert "Valerios Stais" in fp.verified_entities
    assert "Derek de Solla Price" in fp.verified_entities
    assert "Tony Freeth" in fp.verified_entities
    assert "Mike Edmunds" in fp.verified_entities
    assert any("1901" in item.date or "1902" in item.date for item in fp.verified_timeline)
    assert any("30 meshing bronze gears" in fact for fact in fp.key_facts)


def test_detect_unverified_quotes_contradictions_and_pulp_fictionalization() -> None:
    fp = _antikythera_fact_pack()
    bad_scene = (
        "In the crypt, the air was thick with the scent of decay. "
        "Wearing a flashlight and a tattered coat, the curator's eyes sparkled. "
        "'The computer contains over 2,000 interlocking parts, including gears, levers, and a system of waterwheels.' "
        "She felt a sense of awe examining the ancient catacombs."
    )
    assert detect_unverified_quotes_against_fact_pack(bad_scene, fp)
    contradictions = detect_fact_pack_contradictions(bad_scene, fp)
    assert any("2,000 interlocking parts" in c for c in contradictions)
    assert any("waterwheels" in c.lower() for c in contradictions)
    assert any("catacombs" in c.lower() for c in contradictions)
    pulp_hits = detect_pulp_fictionalization(bad_scene)
    assert len(pulp_hits) >= 4


# ---------------------------------------------------------------------------
# 6. Regresiones 20261225_002: Title Case en chapter_title, retry de chapter_title,
#    parser determinista de fechas en FactPack y timeline_date_contradiction vs FactPack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title",
    [
        "Key Discoveries",
        "Early Findings",
        "Modern Research",
        "Historical Context",
        "Scientific Analysis",
        "Ancient Origins",
        "Hidden Evidence",
    ],
)
def test_unverified_person_entity_ignores_title_case_documentary_chapter_titles(title: str) -> None:
    fact_pack = _antikythera_fact_pack()
    narration = (
        "In 1902, Valerios Stais inspected the Antikythera mechanism at the National Archaeological Museum in Athens."
    )
    findings = detect_unverified_person_entities(
        narration,
        fact_pack.verified_entities,
        chapter_title=title,
        extra_allowed=[fact_pack.topic, fact_pack.source_title or ""],
    )
    assert findings == []


def test_unverified_person_entity_flags_authored_chapter_title_and_role_narration_only() -> None:
    fact_pack = _antikythera_fact_pack()
    findings = detect_unverified_person_entities(
        "Curator Marie Thymara Rãe claimed the bronze fragments originated in Egypt.",
        fact_pack.verified_entities,
        chapter_title="Detailed Analysis by Marie Thymara Rãe",
        extra_allowed=[fact_pack.topic, fact_pack.source_title or ""],
    )
    found_locations = {(f.entity, f.location) for f in findings}
    assert ("Marie Thymara Rãe", "chapter_title") in found_locations
    assert ("Marie Thymara Rãe", "narration_text") in found_locations

    # En narration_text sin rol ni verbo de acción humana, un par capitalizado no debe disparar falso positivo
    non_person_narration = (
        "The Antikythera mechanism featured Solar Epicycles and Lunar Nodes. "
        "These Solar Epicycles remained corroded inside the bronze casing."
    )
    assert (
        detect_unverified_person_entities(
            non_person_narration,
            fact_pack.verified_entities,
            chapter_title="Key Discoveries",
            extra_allowed=[fact_pack.topic, fact_pack.source_title or ""],
        )
        == []
    )


def test_per_scene_qa_regenerates_and_updates_chapter_title_when_flagged() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()

    script = ScriptDocument(
        job_id="20261225_titlefix",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Detailed Analysis by Marie Thymara Rãe",
                narration_text=(
                    "On 17 May 1902, Valerios Stais examined the Antikythera mechanism "
                    "at the National Archaeological Museum in Athens."
                ),
                visual_prompt="Athens museum gear",
                mood="investigative",
            ),
        ],
    )

    repaired = SceneRegenerationOutput(
        narration_text=(
            "On 17 May 1902, Valerios Stais examined the corroded fragments of the Antikythera mechanism "
            "at the National Archaeological Museum in Athens."
        ),
        chapter_title="Key Discoveries",
    )
    llm = _SequencedLLM([repaired])

    fixed = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_titlefix",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda resp: resp,
        temperature=0.3,
        configured_max_tokens=1024,
        fact_pack=fact_pack,
        fact_pack_json=fact_pack.model_dump_json(),
        verified_quotes=fact_pack.verified_quotes,
    )

    assert len(llm.calls) == 1
    assert "chapter_title" in llm.calls[0]["prompt"]
    assert fixed.scenes[0].chapter_title == "Key Discoveries"


def test_fact_pack_date_parser_extracts_exact_iso_dates_without_inheriting_prior_sentence_year() -> None:
    from src.fact_pack import build_fact_pack_from_wikipedia_extract

    extract = (
        "The artefact was recovered from a shipwreck off Antikythera in 1901. "
        "On 17 May 1902, archaeologist Valerios Stais noticed a gear wheel embedded in a bronze fragment. "
        "Further cataloguing continued on 20 May without a stated year in that sentence. "
        "On June 4, 1959, Derek de Solla Price published an influential article on the device."
    )
    fp = build_fact_pack_from_wikipedia_extract(
        "The Antikythera Mechanism",
        title="Antikythera mechanism",
        extract=extract,
    )
    dates = [item.date for item in fp.verified_timeline]
    assert "1901" in dates
    assert "1902-05-17" in dates
    assert "1959-06-04" in dates
    assert "1901-05-17" not in dates
    assert "1902-05-20" not in dates


def test_timeline_date_contradiction_allows_date_present_in_fact_pack_source_text() -> None:
    from src.script_guards import validate_scene_against_story_bible

    fact_pack = _antikythera_fact_pack()
    # Simula un verified_timeline corrupto en StoryBible con 1901-05-17
    corrupted_bible = _antikythera_story_bible().model_copy(
        update={
            "verified_timeline": [
                StoryBibleTimelineEntry(
                    date="1901-05-17",
                    event="Valerios Stais identifies a bronze gear wheel in Athens",
                ),
            ]
        }
    )
    scene_text = (
        "On 17 May 1902, archaeologist Valerios Stais examined the corroded fragments of the Antikythera mechanism "
        "at the National Archaeological Museum in Athens."
    )
    issues = validate_scene_against_story_bible(
        scene_text,
        corrupted_bible,
        scene_id=2,
        fact_pack=fact_pack,
    )
    assert not any(i.kind == "timeline_date_contradiction" for i in issues)


# ---------------------------------------------------------------------------
# 7. Hard Fact Partitioning (`scope_leak`), `duplicate_sentence` y aperturas
# ---------------------------------------------------------------------------


def test_duplicate_sentence_detects_same_scene_and_cross_scene_repetition_and_retries() -> None:
    from src.script_guards import (
        detect_duplicate_sentences_across_scenes,
        detect_duplicate_sentences_in_scene,
    )

    repeated_clause = (
        "Careful X-ray imaging ensures that its secrets and mysteries will be uncovered for generations to come."
    )
    s1 = (
        "Corroded bronze fragments rested beneath Mediterranean silt near Antikythera. "
        f"{repeated_clause} "
        "Divers hauled the calcified lump onto their deck without recognizing its toothed wheels."
    )
    # Repetición dentro de la MISMA escena (Escena 2)
    s2 = (
        "Valerios Stais inspected the cracked bronze matrix inside the Athens museum storeroom. "
        "Precision bronze gear teeth revealed an unexpected astronomical calculator inside the corroded stone crust. "
        "Precision bronze gear teeth revealed an unexpected astronomical calculator inside the corroded stone crust!"
    )
    # Repetición entre Escena 1 y Escena 3 (con leve variación >= 0.70)
    s3 = (
        "Derek de Solla Price studied the surviving gear trains with gamma radiographs. "
        "Modern X-ray imaging ensures that its secrets and mysteries will be uncovered for generations to come."
    )

    same_scene_hits = detect_duplicate_sentences_in_scene(s2, scene_index=2, previous_scenes=[(1, s1)])
    assert len(same_scene_hits) == 1
    assert same_scene_hits[0].within_same_scene is True
    assert same_scene_hits[0].origin_scene_index == 2
    assert same_scene_hits[0].similarity >= 0.70

    cross_hits = detect_duplicate_sentences_across_scenes([s1, s2, s3])
    assert any(h.scene_index == 2 and h.within_same_scene for h in cross_hits)
    assert any(h.scene_index == 3 and h.origin_scene_index == 1 and not h.within_same_scene for h in cross_hits)

    # Verifica que el QA gate por escena reintenta y pasa la oración duplicada en CORRECTION_REQUIRED
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()
    dup_sentence = (
        "X-ray tomography revealed dozens of interlocking bronze gears hidden inside the calcified fragments."
    )
    script = ScriptDocument(
        job_id="20261225_dup01",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Sunken Bronze",
                narration_text=(
                    "Off Antikythera, divers lifted corroded bronze from a wreck. "
                    f"{dup_sentence}"
                ),
                visual_prompt="Antikythera bronze",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Museum Bench",
                narration_text=(
                    "Valerios Stais examined the Antikythera mechanism in Athens during 1902 and noted inscribed dials."
                ),
                visual_prompt="Athens museum",
                mood="investigative",
            ),
            Scene(
                scene_id=3,
                chapter_title="Modern Scans",
                narration_text=(
                    "Researchers led by Mike Edmunds scanned the Antikythera mechanism at Cardiff University. "
                    f"{dup_sentence}"
                ),
                visual_prompt="CT scan",
                mood="analytical",
            ),
        ],
    )
    clean_scene3 = SceneRegenerationOutput(
        narration_text=(
            "Researchers led by Mike Edmunds scanned the Antikythera mechanism at Cardiff University in 2006 "
            "and read faint Greek inscriptions along the back cover plates."
        )
    )
    llm = _SequencedLLM([clean_scene3])
    fixed = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_dup01",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda resp: resp,
        temperature=0.3,
        configured_max_tokens=1024,
        fact_pack=fact_pack,
        fact_pack_json=fact_pack.model_dump_json(),
        verified_quotes=fact_pack.verified_quotes,
    )
    assert len(llm.calls) == 1
    assert "CORRECTION_REQUIRED" in llm.calls[0]["system"]
    assert "FORBIDDEN DUPLICATE SENTENCE" in llm.calls[0]["system"]
    assert dup_sentence in llm.calls[0]["system"]
    assert dup_sentence not in fixed.scenes[2].narration_text


def test_scope_leak_blocks_scene1_mentioning_year_assigned_to_scene3() -> None:
    from src.script_guards import detect_scene_scope_leak

    assigned_years = {
        1: ["1901"],
        2: ["1902"],
        3: ["1959", "2006"],
    }
    scene1_leaky = (
        "Off Antikythera in 1901, divers pulled corroded bronze from a wreck that Derek de Solla Price "
        "would later analyze in 1959 and Cardiff researchers would scan in 2006."
    )
    leaks = detect_scene_scope_leak(
        scene1_leaky,
        scene_index=1,
        scene_assigned_years=assigned_years,
    )
    leaked_years = {leak.leaked_year for leak in leaks}
    assert "1959" in leaked_years
    assert "2006" in leaked_years
    assert all(leak.owner_scene_index == 3 for leak in leaks)

    # Escena 3 puede mencionar 1959 y 2006 sin fuga
    scene3_clean = "Derek de Solla Price published his analysis in 1959, paving the way for 2006 tomography."
    assert detect_scene_scope_leak(scene3_clean, scene_index=3, scene_assigned_years=assigned_years) == []

    # Verifica que _enforce_per_scene_story_bible_qa bloquea y regenera Escena 1 por scope_leak
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()
    scene_fact_plan = {
        1: {"assigned_facts": ["Recovered off Antikythera in 1901."], "assigned_years": ["1901"], "assigned_entities": ["Antikythera mechanism"]},
        2: {"assigned_facts": ["Valerios Stais spotted a gear in 1902."], "assigned_years": ["1902"], "assigned_entities": ["Antikythera mechanism", "Valerios Stais"]},
        3: {"assigned_facts": ["Cardiff team scanned it in 2006."], "assigned_years": ["2006"], "assigned_entities": ["Antikythera mechanism", "Mike Edmunds"]},
    }
    script = ScriptDocument(
        job_id="20261225_leak01",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Sunken Bronze",
                narration_text=(
                    "Sponge divers off Antikythera lifted corroded bronze fragments of the Antikythera mechanism "
                    "in 1901, long before the 2006 Cardiff scan."
                ),
                visual_prompt="Shipwreck bronze",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Museum Bench",
                narration_text=(
                    "Valerios Stais examined the Antikythera mechanism in Athens during 1902 and spotted a toothed gear."
                ),
                visual_prompt="Athens museum",
                mood="investigative",
            ),
            Scene(
                scene_id=3,
                chapter_title="Modern Scans",
                narration_text=(
                    "Mike Edmunds led a team scanning the Antikythera mechanism in 2006 to decode Greek inscriptions."
                ),
                visual_prompt="Tomography scan",
                mood="analytical",
            ),
        ],
    )
    repaired_s1 = SceneRegenerationOutput(
        narration_text=(
            "Sponge divers off Antikythera lifted corroded bronze fragments of the Antikythera mechanism "
            "from the Mediterranean seabed in 1901, leaving curators puzzled by the encrusted lump."
        )
    )
    llm = _SequencedLLM([repaired_s1])
    fixed = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_leak01",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda resp: resp,
        temperature=0.3,
        configured_max_tokens=1024,
        fact_pack=fact_pack,
        fact_pack_json=fact_pack.model_dump_json(),
        verified_quotes=fact_pack.verified_quotes,
        scene_fact_plan=scene_fact_plan,
    )
    assert len(llm.calls) == 1
    assert "scope_leak" in llm.calls[0]["system"]
    assert "2006" in llm.calls[0]["system"]
    assert "2006" not in fixed.scenes[0].narration_text


def test_blocks_scene1_year_opening_and_multiple_in_period_openings() -> None:
    from src.script_guards import (
        detect_excessive_in_period_scene_openings,
        detect_scene1_weak_opening,
    )

    # Escena 1 abriendo con año o siglo -> bloqueado
    assert detect_scene1_weak_opening("In 1901, divers recovered corroded bronze fragments off Antikythera.")
    assert detect_scene1_weak_opening("In the 1st century BC, Greek craftsmen assembled bronze gears.")
    # Escena 1 abriendo con definición enciclopédica -> bloqueado
    assert detect_scene1_weak_opening(
        "The Antikythera Mechanism is an ancient Greek hand-powered model of the Solar System."
    )
    # Escena 1 abriendo con hook concreto -> válido
    assert (
        detect_scene1_weak_opening(
            "A corroded lump of bronze pulled from the Aegean seabed concealed thirty precision-cut gears."
        )
        == []
    )

    # Múltiples escenas arrancando con `^In (the )?(\d{1,4}|early|late)` -> bloquea a partir de la 2.ª
    scenes = [
        "A corroded lump of bronze pulled from the Aegean seabed concealed thirty precision-cut gears.",
        "In 1902, Valerios Stais spotted a gear wheel embedded inside the fractured crust.",
        "In 1959, Derek de Solla Price published a detailed diagram of the gear train.",
        "In the late 20th century, X-ray imaging exposed hidden Greek inscriptions.",
    ]
    excessive = detect_excessive_in_period_scene_openings(scenes, max_allowed=1)
    assert [idx for idx, _ in excessive] == [3, 4]

    # Con solo 1 escena usando `In <año>,` -> permitido
    ok_scenes = [
        "A corroded lump of bronze pulled from the Aegean seabed concealed thirty precision-cut gears.",
        "In 1902, Valerios Stais spotted a gear wheel embedded inside the fractured crust.",
        "Derek de Solla Price later used gamma radiographs to map the internal epicyclic gearing.",
    ]
    assert detect_excessive_in_period_scene_openings(ok_scenes, max_allowed=1) == []


def test_scoped_scene_fact_pack_excludes_global_summary_and_splits_origin_vs_discovery() -> None:
    fact_pack = FactPack(
        topic="The Antikythera Mechanism",
        source_title="Antikythera mechanism",
        verified_summary=(
            "The Antikythera mechanism dates to the early 1st century BC (205 BC to 60 BC) and was "
            "discovered in 1901 off Antikythera. Later in 2006 Mike Edmunds scanned it at Cardiff."
        ),
        verified_timeline=[
            FactSheetDate(date="1901", event="Recovered from shipwreck off Antikythera."),
            FactSheetDate(date="2006", event="Cardiff team scanned inscriptions."),
        ],
        verified_entities=["Antikythera mechanism", "Valerios Stais", "Mike Edmunds"],
        key_facts=["Contains at least 30 meshing bronze gears."],
    )
    scoped_s1 = stage_script.build_scoped_scene_fact_pack_json(
        scene_index=1,
        scene_plan_entry={
            "assigned_facts": ["Recovered from shipwreck off Antikythera in 1901."],
            "assigned_years": ["1901"],
            "assigned_entities": ["Antikythera mechanism"],
        },
        story_bible=_antikythera_story_bible(),
        fact_pack=fact_pack,
    )
    assert "verified_summary" not in scoped_s1
    assert "2006" not in scoped_s1
    assert "Mike Edmunds" not in scoped_s1
    assert '"origin_period"' in scoped_s1
    assert '"discovery_date": "1901"' in scoped_s1


# ---------------------------------------------------------------------------
# 10. Correcciones de estabilidad (20261225_002): chapter_title, anti-clonado,
#     particionado alineado con títulos y separación HARD blockers vs SOFT warnings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "clean_title",
    [
        "Advanced Imaging Techniques",
        "The Mechanism's Functionality",
        "Bronze Gear Precision",
        "The Shipwreck's Legacy",
    ],
)
def test_chapter_title_no_false_positive_on_title_case_or_inanimate_possessive(clean_title: str) -> None:
    fact_pack = _antikythera_fact_pack()
    narration = (
        "Valerios Stais examined the Antikythera mechanism at the National Archaeological Museum in Athens."
    )
    findings = detect_unverified_person_entities(
        narration,
        fact_pack.verified_entities,
        chapter_title=clean_title,
        extra_allowed=[fact_pack.topic, fact_pack.source_title or ""],
    )
    assert findings == []


@pytest.mark.parametrize(
    ("bad_title", "expected_person"),
    [
        ("Detailed Analysis by Marie Thymara Rãe", "Marie Thymara Rãe"),
        ("Dr. Elena Vance's Findings", "Elena Vance"),
        ("Professor Marcus Bell and the Gears", "Marcus Bell"),
        ("Archaeologist Kostas Manikas", "Kostas Manikas"),
    ],
)
def test_chapter_title_flags_unambiguous_author_or_person_title(bad_title: str, expected_person: str) -> None:
    fact_pack = _antikythera_fact_pack()
    narration = (
        "Valerios Stais examined the Antikythera mechanism at the National Archaeological Museum in Athens."
    )
    findings = detect_unverified_person_entities(
        narration,
        fact_pack.verified_entities,
        chapter_title=bad_title,
        extra_allowed=[fact_pack.topic, fact_pack.source_title or ""],
    )
    assert any(f.location == "chapter_title" and f.entity == expected_person for f in findings)


def test_soft_warnings_never_abort_script_stage() -> None:
    """`excessive_in_period_opening` (>2 escenas en 2..N) y `scope_leak` aislado degradan a WARNING y no abortan."""
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = _antikythera_story_bible()
    fact_pack = _antikythera_fact_pack()

    # Escena 1: hook válido. Escenas 2, 3, 4: todas abren con `In <año>,` (3 > límite 2)
    # y Escena 2 menciona aisladamente `2006` (asignado a Escena 4) sin duplicar hechos ni oraciones.
    script = ScriptDocument(
        job_id="20261225_softwarn",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Seabed Anomaly",
                narration_text=(
                    "A corroded lump of bronze pulled from the Aegean seabed off Antikythera concealed "
                    "interlocking gears that challenged every assumption about ancient Greek technology."
                ),
                visual_prompt="v1",
                mood="investigative",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=2,
                chapter_title="Initial Inspection",
                narration_text=(
                    "In 1902, Valerios Stais noticed a toothed bronze wheel inside the Antikythera mechanism "
                    "at the National Archaeological Museum in Athens, foreshadowing later work in 2006."
                ),
                visual_prompt="v2",
                mood="investigative",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=3,
                chapter_title="Radiographic Studies",
                narration_text=(
                    "In 1974, Derek de Solla Price mapped thirty meshing gears inside the Antikythera mechanism "
                    "using gamma radiography in Athens."
                ),
                visual_prompt="v3",
                mood="investigative",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=4,
                chapter_title="Modern Imaging",
                narration_text=(
                    "In 2006, high-resolution tomography revealed Greek astronomical inscriptions engraved across "
                    "the rear dials of the Antikythera mechanism."
                ),
                visual_prompt="v4",
                mood="investigative",
                pause_after_ms=600,
            ),
        ],
    )
    scene_fact_plan = {
        1: {"assigned_facts": ["Recovered off Antikythera in 1901."], "assigned_years": ["1901"], "assigned_entities": ["Antikythera mechanism"]},
        2: {"assigned_facts": ["Valerios Stais noticed a gear wheel in 1902."], "assigned_years": ["1902"], "assigned_entities": ["Antikythera mechanism", "Valerios Stais"]},
        3: {"assigned_facts": ["Derek de Solla Price published X-ray study in 1974."], "assigned_years": ["1974"], "assigned_entities": ["Antikythera mechanism", "Derek de Solla Price"]},
        4: {"assigned_facts": ["Tomography exposed rear inscriptions in 2006."], "assigned_years": ["2006"], "assigned_entities": ["Antikythera mechanism"]},
    }

    # Incluso si el reintento ligero por SOFT warning devuelve el mismo texto con el warning persistente,
    # el pipeline NUNCA debe abortar con SceneStoryBibleError.
    llm = _SequencedLLM(
        [
            SceneRegenerationOutput(narration_text=script.scenes[1].narration_text),
            SceneRegenerationOutput(narration_text=script.scenes[3].narration_text),
        ]
    )

    result = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_softwarn",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.4,
        configured_max_tokens=None,
        fact_pack=fact_pack,
        scene_fact_plan=scene_fact_plan,
    )
    assert len(result.scenes) == 4
    # Como máximo 1 reintento ligero por cada escena con soft warning (Escenas 2 y 4)
    assert len(llm.calls) == 2


def test_scene2_literal_clone_triggers_seed_temp_bump_and_first_fact_forcing() -> None:
    """Si Escena 2 clona literalmente Escena 1 (similarity >= 0.85), sube temp/seed, omite texto clonado y fuerza assigned_facts[0]."""
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    story_bible = _antikythera_story_bible()
    fact_pack = _antikythera_fact_pack()

    scene_1_text = (
        "A corroded bronze lump pulled from the Aegean seabed off Antikythera concealed thirty interlocking "
        "gears. Sponge divers had recovered the wreckage from deep Mediterranean waters without realizing "
        "its astronomical purpose."
    )
    # Escena 2 es literalmente idéntica a Escena 1
    script = ScriptDocument(
        job_id="20261225_clone",
        channel_id=channel_cfg.channel_id,
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Seabed Anomaly",
                narration_text=scene_1_text,
                visual_prompt="v1",
                mood="investigative",
                pause_after_ms=600,
            ),
            Scene(
                scene_id=2,
                chapter_title="Museum Inspection",
                narration_text=scene_1_text,
                visual_prompt="v2",
                mood="investigative",
                pause_after_ms=600,
            ),
        ],
    )
    first_fact_s2 = "Valerios Stais spotted a bronze gear wheel inside the fractured crust in 1902."
    scene_fact_plan = {
        1: {"assigned_facts": ["Recovered off Antikythera in 1901."], "assigned_years": ["1901"], "assigned_entities": ["Antikythera mechanism"]},
        2: {"assigned_facts": [first_fact_s2], "assigned_years": ["1902"], "assigned_entities": ["Antikythera mechanism", "Valerios Stais"]},
    }

    class _SeedCapturingLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def generate(
            self,
            system: str,
            prompt: str,
            json_schema=None,
            temperature: float = 0.7,
            max_tokens=None,
            frequency_penalty=None,
            repeat_penalty=None,
            seed=None,
        ) -> LLMResponse:
            self.calls.append(
                {
                    "system": system,
                    "prompt": prompt,
                    "temperature": temperature,
                    "seed": seed,
                }
            )
            return LLMResponse(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "Valerios Stais spotted a bronze gear wheel inside the fractured crust at the "
                        "National Archaeological Museum in Athens in 1902, revealing the Antikythera mechanism's "
                        "mechanical interior."
                    )
                ),
                model="mock-model",
                input_tokens=100,
                output_tokens=80,
                estimated_cost_usd=0.0,
            )

    llm = _SeedCapturingLLM()
    fixed = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_clone",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.4,
        configured_max_tokens=None,
        fact_pack=fact_pack,
        scene_fact_plan=scene_fact_plan,
    )
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["seed"] is not None
    assert float(call["temperature"]) > 0.55
    assert first_fact_s2 in str(call["prompt"])
    # No se pasa el texto clonado de vuelta en REJECTED SCENE TEXT
    assert "omitted because the previous attempt cloned the prior scene" in str(call["system"])
    assert "Valerios Stais spotted a bronze gear wheel" in fixed.scenes[1].narration_text


def test_align_blueprint_titles_replaces_modern_imaging_title_on_1901_block() -> None:
    """Evita que un bloque con año 1901 conserve un título desconectado como 'Advanced Imaging Techniques'."""
    from src.models import BlueprintBlock, FactSheet, ScriptBlueprint

    bp = ScriptBlueprint(
        working_topic="The Antikythera Mechanism",
        era_and_setting="Antikythera, Greece, 1900-2016",
        core_angle="Chronological investigation",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            canonical_subject="Antikythera Mechanism",
            real_year="1901",
            real_location="Antikythera, Greece",
            confirmed_facts=["Sponge divers recovered bronze fragments off Antikythera in 1901."],
        ),
        visual_anchors=["Shipwreck bronze fragment"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Seabed Mystery",
                target_words=200,
                purpose="hook_paradox",
                beats=["Hook about the corroded bronze lump"],
            ),
            BlueprintBlock(
                block_index=2,
                title="Advanced Imaging Techniques",
                target_words=200,
                purpose="rising_detail",
                beats=["Sponge divers recover fragments off Antikythera"],
            ),
        ],
    )
    plan = {
        1: {"assigned_facts": ["Ancient bronze gear fragment."], "assigned_years": [], "assigned_entities": ["Antikythera Mechanism"]},
        2: {"assigned_facts": ["1901: Sponge divers recovered bronze fragments from the Antikythera shipwreck."], "assigned_years": ["1901"], "assigned_entities": ["Antikythera Mechanism"]},
    }
    aligned = stage_script.align_blueprint_titles_with_fact_plan(bp, plan)
    assert aligned.blocks[1].title != "Advanced Imaging Techniques"
    assert "1901" in aligned.blocks[1].title or "Shipwreck" in aligned.blocks[1].title


# ---------------------------------------------------------------------------
# 11. Regresiones 20261225_002: apertura 100% idéntica en QA gate,
#     reescritura dedicada tras 3 reintentos, anti-monotonía "In <año>,"
#     y chapter_title alineado al narration_text real (<= 5 palabras)
# ---------------------------------------------------------------------------


def test_consecutive_identical_scene_openings_cannot_pass_console_qa_gate() -> None:
    """Dos escenas consecutivas con apertura 100% idéntica NO pueden pasar el QA gate."""
    from src.script_guards import run_script_console_qa_gate

    dup_opening = (
        "In 1974, Derek de Solla Price published a detailed paper on the Antikythera mechanism's findings, "
        "which significantly advanced our understanding of ancient Greek technology and astronomical knowledge."
    )
    script = ScriptDocument(
        job_id="20261225_dup_gate",
        channel_id="horror_nosleep_en",
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="1974 Gear Analysis",
                narration_text=(
                    f"{dup_opening} Price identified a complex epicyclic gear train used to track planetary "
                    "motion and solar eclipses."
                ),
                visual_prompt="Bronze gear diagram",
                mood="investigative",
            ),
            Scene(
                scene_id=2,
                chapter_title="Cardiff Imaging Study",
                narration_text=(
                    f"{dup_opening} Decades later, Mike Edmunds and the Cardiff team scanned the corroded "
                    "fragments with X-ray tomography."
                ),
                visual_prompt="X-ray tomography scan",
                mood="investigative",
            ),
        ],
    )

    report = run_script_console_qa_gate(script)
    assert report.has_errors is True
    rep_errors = [
        f for f in report.findings if f.category == "repeated_scene_opening" and f.severity == "error"
    ]
    assert len(rep_errors) == 1
    assert rep_errors[0].scene_id == 2


def test_consecutive_identical_openings_blocked_and_rewritten_after_three_retries() -> None:
    """Si tras 3 reintentos persiste apertura idéntica, dispara reescritura corta de apertura (nunca deja pasar duplicado)."""
    fact_pack = _antikythera_fact_pack()
    story_bible = _antikythera_story_bible()
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")

    dup_opening = (
        "In 1974, Derek de Solla Price published a detailed paper on the Antikythera mechanism's findings, "
        "which significantly advanced our understanding of ancient Greek technology and astronomical knowledge."
    )
    scene1_text = (
        "A corroded bronze gear train lay hidden off Antikythera for two millennia before anyone understood "
        "its purpose. Valerios Stais noticed the toothed wheel at the National Archaeological Museum in Athens."
    )
    scene2_text = (
        f"{dup_opening} Price's work mapped the bronze epicyclic gears inside the Antikythera mechanism "
        "to predict celestial cycles."
    )
    scene3_colliding = (
        f"{dup_opening} By 2006, Mike Edmunds at Cardiff University produced a detailed imaging model "
        "of the Antikythera mechanism's hidden inscriptions."
    )
    script = ScriptDocument(
        job_id="20261225_open_retry",
        channel_id="horror_nosleep_en",
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=240,
        scenes=[
            Scene(scene_id=1, chapter_title="Sunken Bronze", narration_text=scene1_text, visual_prompt="Wreck", mood="investigative"),
            Scene(scene_id=2, chapter_title="Price Gear Paper", narration_text=scene2_text, visual_prompt="Gears", mood="investigative"),
            Scene(scene_id=3, chapter_title="Cardiff Imaging", narration_text=scene3_colliding, visual_prompt="Scans", mood="investigative"),
        ],
    )

    class _StubbornThenOpeningRewriteLLM:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def generate(self, **kwargs):  # type: ignore[no-untyped-def]
            self.calls.append(kwargs)
            # Los primeros 3 intentos siguen devolviendo la apertura duplicada;
            # la 4.ª llamada es la reescritura corta dedicada de apertura.
            if len(self.calls) <= 3:
                return LLMResponse(
                    content=SceneRegenerationOutput(narration_text=scene3_colliding),
                    model="mock-model",
                    input_tokens=100,
                    output_tokens=80,
                    estimated_cost_usd=0.0,
                )
            return LLMResponse(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "Cardiff University researchers led by Mike Edmunds turned high-resolution X-ray "
                        "tomography onto the Antikythera mechanism fragments."
                    )
                ),
                model="mock-model",
                input_tokens=60,
                output_tokens=30,
                estimated_cost_usd=0.0,
            )

    llm = _StubbornThenOpeningRewriteLLM()
    fixed = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261225_open_retry",
        script=script,
        story_bible=story_bible,
        story_bible_json=story_bible.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.4,
        configured_max_tokens=None,
        fact_pack=fact_pack,
    )

    # 3 reintentos completos + 1 llamada corta dedicada de reescritura de apertura
    assert len(llm.calls) == 4
    # Cada reintento recibió explícitamente la primera oración prohibida exacta de Escena 2
    for retry_call in llm.calls[:3]:
        assert dup_opening in str(retry_call["prompt"])
    # La 4.ª llamada es la plantilla dedicada de apertura y recibió la oración prohibida
    assert "FORBIDDEN OPENING SENTENCES" in str(llm.calls[3]["system"])
    assert dup_opening in str(llm.calls[3]["system"])
    # La escena 3 final ya NO repite la apertura de la escena 2
    assert detect_repeated_scene_opening(
        fixed.scenes[1].narration_text,
        fixed.scenes[2].narration_text,
        prev_scene_index=2,
        scene_index=3,
        threshold=0.70,
    ) is None
    assert fixed.scenes[2].narration_text.startswith("Cardiff University researchers led by Mike Edmunds")


def test_word_count_gate_blocks_duplicate_opening_introduced_during_expansion(tmp_path: Path) -> None:
    """`_enforce_script_word_count_gate` no puede dejar pasar una apertura duplicada introducida al expandir."""
    story_bible = _antikythera_story_bible()
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    dup_opening = (
        "In 1974, Derek de Solla Price published a detailed paper on the Antikythera mechanism's findings, "
        "which significantly advanced our understanding of ancient Greek technology and astronomical knowledge."
    )
    scene1_text = (
        "A corroded bronze gear train lay hidden off Antikythera for two millennia. "
        + " ".join(["Bronze gears inside the Antikythera mechanism tracked lunar and planetary cycles."] * 18)
    )
    scene2_text = (
        f"{dup_opening} "
        + " ".join(["Price analyzed the bronze epicyclic gearwork at the museum in Athens."] * 18)
    )
    scene3_short = (
        "Mike Edmunds and his Cardiff University team scanned the Antikythera mechanism fragments with "
        "high-resolution X-ray tomography."
    )
    script = ScriptDocument(
        job_id="20261225_wc_dup",
        channel_id="horror_nosleep_en",
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=300,
        scenes=[
            Scene(scene_id=1, chapter_title="Sunken Bronze", narration_text=scene1_text, visual_prompt="Wreck", mood="investigative"),
            Scene(scene_id=2, chapter_title="1974 Gear Paper", narration_text=scene2_text, visual_prompt="Gears", mood="investigative"),
            Scene(scene_id=3, chapter_title="Cardiff Imaging", narration_text=scene3_short, visual_prompt="Scans", mood="investigative"),
        ],
    )
    script_path = tmp_path / "02_script.json"

    class _DupExpandingLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            if "FORBIDDEN OPENING SENTENCES" in str(kwargs.get("system", "")):
                return LLMResponse(
                    content=SceneRegenerationOutput(
                        narration_text=(
                            "High-resolution tomography in Cardiff revealed microscopic Greek inscriptions "
                            "inside the Antikythera mechanism."
                        )
                    ),
                    model="mock-model",
                    input_tokens=50,
                    output_tokens=30,
                    estimated_cost_usd=0.0,
                )
            return LLMResponse(
                content=SceneRegenerationOutput(
                    narration_text=(
                        f"{dup_opening} "
                        + " ".join(
                            ["Mike Edmunds and the Cardiff team reconstructed the Antikythera mechanism gears."] * 18
                        )
                    )
                ),
                model="mock-model",
                input_tokens=100,
                output_tokens=120,
                estimated_cost_usd=0.0,
            )

    llm = _DupExpandingLLM()
    result = stage_script._enforce_script_word_count_gate(
        resolved_job_id="20261225_wc_dup",
        script=script,
        script_path=script_path,
        channel_cfg=channel_cfg,
        target_words=600,
        blueprint=None,
        historical_card=None,
        story_bible=story_bible,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.4,
        configured_max_tokens=None,
    )
    assert detect_repeated_scene_opening(
        result.scenes[1].narration_text,
        result.scenes[2].narration_text,
        prev_scene_index=2,
        scene_index=3,
        threshold=0.70,
    ) is None


def test_opening_variety_instruction_injected_when_prev_scene_starts_with_in_year() -> None:
    """Inyecta la instrucción explícita anti-'In <year>' cuando la escena anterior empezó con fecha."""
    hint_year = stage_script._resolve_opening_variety_instruction(
        PROMPTS_DIR,
        "In 1900, sponge divers from Symi discovered a shipwreck off Antikythera.",
    )
    assert "DO NOT start this scene with 'In <year>' or a date" in hint_year

    hint_season = stage_script._resolve_opening_variety_instruction(
        PROMPTS_DIR,
        "In the summer of 2016, researchers deciphered inscriptions linked to Venus and Saturn.",
    )
    assert "DO NOT start this scene with 'In <year>' or a date" in hint_season

    no_hint = stage_script._resolve_opening_variety_instruction(
        PROMPTS_DIR,
        "Valerios Stais noticed a corroded bronze gear wheel inside the museum crate.",
    )
    assert "DO NOT start this scene" not in no_hint


def test_align_scene_chapter_titles_to_narration_fixes_1902_modern_research_and_caps_5_words() -> None:
    """Re-deriva chapter_title desde narration_text (<= 5 palabras) para que 1902 nunca se titule 'Modern Research and Advances'."""
    script = ScriptDocument(
        job_id="20261225_titles",
        channel_id="horror_nosleep_en",
        title="The Antikythera Mechanism",
        language="en",
        target_duration_sec=240,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Modern Research and Advances",
                narration_text=(
                    "In 1902, during a visit to the National Archaeological Museum in Athens, "
                    "Greek politician Spyridon Stais noticed a gear embedded in one of the pieces. "
                    "This prompted the first formal study of the Antikythera mechanism."
                ),
                visual_prompt="Athens museum bench",
                mood="investigative",
            ),
            Scene(
                scene_id=2,
                chapter_title="Conclusion: The Antikythera Mechanism's Enduring Mystery",
                narration_text=(
                    "Researchers made a significant breakthrough in deciphering the inscriptions on "
                    "the Antikythera mechanism in 2016, revealing numbers linked to the synodic cycles "
                    "of Venus and Saturn."
                ),
                visual_prompt="Bronze inscriptions close-up",
                mood="investigative",
            ),
        ],
    )

    aligned = stage_script.align_scene_chapter_titles_to_narration(script)
    t1 = aligned.scenes[0].chapter_title or ""
    t2 = aligned.scenes[1].chapter_title or ""

    assert "Modern Research" not in t1
    assert "1902" in t1
    assert len(t1.split()) <= 5

    assert not t2.startswith("Conclusion:")
    assert "2016" in t2 or "Inscriptions" in t2
    assert len(t2.split()) <= 5
    assert t1.casefold() != t2.casefold()


# ---------------------------------------------------------------------------
# 12. Regresiones 20261226_001 & 20261226_002:
#     - Normalización de posesivos/honoríficos + verificación contra texto crudo de FactPack
#     - `scene1_weak_opening` micro-reescritura y degradación a WARNING no bloqueante
#     - Validación + auto-reparación de `PERSPECTIVE_VIOLATION` en `sleep_history`
# ---------------------------------------------------------------------------


def test_unverified_person_entity_normalizes_possessives_honorifics_and_checks_fact_pack_corpus() -> None:
    """'Sir Walter Raleigh's vision' NO debe disparar `unverified_person_entity` cuando
    'Sir Walter Raleigh' o 'Walter Raleigh' está en verified_entities o en el texto fuente del fact_pack.
    """
    roanoke_text = (
        "Sir Walter Raleigh's vision for an English foothold in North America drove the 1587 expedition. "
        "Later, Walter Raleigh’s charter empowered John White to govern Roanoke Island."
    )

    # 1) Coincidencia con honorífico en verified_entities
    assert (
        detect_unverified_person_entities(
            roanoke_text,
            verified_entities=["Sir Walter Raleigh", "John White", "Roanoke Island"],
        )
        == []
    )

    # 2) Coincidencia parcial sin honorífico en verified_entities
    assert (
        detect_unverified_person_entities(
            roanoke_text,
            verified_entities=["Walter Raleigh", "John White", "Roanoke Island"],
        )
        == []
    )

    # 3) Coincidencia contra texto fuente crudo del fact_pack cuando verified_entities omitió la figura
    fact_pack = FactPack(
        topic="Roanoke Colony",
        source_title="Roanoke Colony",
        source_url="https://en.wikipedia.org/wiki/Roanoke_Colony",
        verified_summary=(
            "The Roanoke Colony was an attempt by Sir Walter Raleigh to establish a permanent English settlement "
            "in North America in 1587 under Governor John White."
        ),
        verified_entities=["Roanoke Colony", "John White"],
        verified_timeline=[FactSheetDate(date="1587", event="Settlers arrived on Roanoke Island.")],
        key_facts=["The 1587 settlers vanished before John White returned in 1590."],
    )
    assert (
        detect_unverified_person_entities(
            roanoke_text,
            fact_pack.verified_entities,
            fact_pack=fact_pack,
        )
        == []
    )

    # 4) Un nombre inventado real (con posesivo) SÍ sigue siendo detectado
    invented_hits = detect_unverified_person_entities(
        "Captain Marcus Vance's expedition landed on Roanoke Island in 1587.",
        fact_pack.verified_entities,
        fact_pack=fact_pack,
    )
    assert any(h.entity == "Marcus Vance" for h in invented_hits)


def test_scene1_weak_opening_persistent_logs_warning_and_does_not_abort(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`scene1_weak_opening` persistente tras micro-reescritura se degrada a WARNING y NO aborta `script`."""
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    roanoke_fp = FactPack(
        topic="Roanoke Colony",
        source_title="Roanoke Colony",
        source_url="https://en.wikipedia.org/wiki/Roanoke_Colony",
        verified_summary=(
            "Sir Walter Raleigh sponsored the 1587 Roanoke Colony led by John White on Roanoke Island."
        ),
        verified_entities=["Roanoke Colony", "Roanoke Island", "Sir Walter Raleigh", "John White"],
        verified_timeline=[FactSheetDate(date="1587", event="John White led settlers to Roanoke Island.")],
        key_facts=["Settlers landed on Roanoke Island in 1587."],
    )
    roanoke_sb = StoryBible(
        canonical_subject="Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1587-1590",
        verified_timeline=[StoryBibleTimelineEntry(date="1587", event="John White led settlers to Roanoke Island.")],
        canonical_entities=["Roanoke Colony", "Roanoke Island", "Sir Walter Raleigh", "John White"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival at Roanoke Island",
                narrative_focus="The 1587 landing on Roanoke Island.",
                primary_milestone_date="1587",
                primary_milestone="John White led settlers to Roanoke Island.",
            ),
        ],
    )
    script = ScriptDocument(
        job_id="20261226_002",
        channel_id=channel_cfg.channel_id,
        title="Roanoke Colony",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Arrival at Roanoke Island",
                narration_text=(
                    "In 1587, on the windswept shores of Roanoke Island, Sir Walter Raleigh's settlers "
                    "came ashore under Governor John White. Their wooden palisade stood exposed to Atlantic storms."
                ),
                visual_prompt="Windswept Roanoke Island shore",
                mood="investigative",
            ),
        ],
    )
    # El LLM devuelve una primera oración que todavía empieza con "In 1587,"
    still_weak = SceneRegenerationOutput(
        narration_text="In 1587, English colonists stepped onto Roanoke Island under John White."
    )
    llm = _SequencedLLM([still_weak])

    with caplog.at_level("WARNING"):
        result = stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261226_002",
            script=script,
            story_bible=roanoke_sb,
            story_bible_json=roanoke_sb.model_dump_json(),
            channel_cfg=channel_cfg,
            prompts_root=PROMPTS_DIR,
            provider=llm,
            track=lambda r: r,
            temperature=0.3,
            configured_max_tokens=1024,
            fact_pack=roanoke_fp,
            fact_pack_json=roanoke_fp.model_dump_json(),
            verified_quotes=[],
        )

    assert len(result.scenes) == 1
    assert len(llm.calls) == 1
    assert "micro-rewrite" in str(llm.calls[0]["system"]).lower()
    assert any("scene1_weak_opening" in rec.message and rec.levelname == "WARNING" for rec in caplog.records)


def test_sleep_history_perspective_violation_is_detected_and_auto_repaired_in_script() -> None:
    """En `sleep_history`, una escena que salta de 3.ª persona a 'You step through the doorway...'
    es detectada y auto-reparada dentro de `script` antes de llegar a `audio`.
    """
    from src.script_guards import infer_sleep_narrative_perspective, validate_script_for_audio

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")
    script = ScriptDocument(
        job_id="20261226_001",
        channel_id=channel_cfg.channel_id,
        title="Evening on the Canal Boat",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Dusk on the Canal",
                narration_text=(
                    "At dusk, the scholar rests a hand on the painted timber rail of the canal boat. "
                    "Lantern light trembles softly over the dark water as evening settles across the towpath."
                ),
                visual_prompt="Quiet canal boat at dusk",
                mood="calm_sleep",
            ),
            Scene(
                scene_id=2,
                chapter_title="Inside the Cabin",
                narration_text=(
                    "You step through the doorway into the narrow cabin and listen to the kettle hum. "
                    "You pull the folded wool blanket over your shoulders as the lantern glows beside the bunk."
                ),
                visual_prompt="Warm wooden canal boat cabin",
                mood="calm_sleep",
            ),
        ],
    )

    assert infer_sleep_narrative_perspective(script.scenes[0].narration_text) == "third_person"
    assert validate_script_for_audio(
        [s.narration_text for s in script.scenes],
        channel_mode=channel_cfg.channel_mode,
    )

    repaired_scene_2 = SceneRegenerationOutput(
        narration_text=(
            "The scholar steps through the narrow doorway into the warm cabin and listens to the kettle hum. "
            "A folded wool blanket rests across the bunk beside the steady amber glow of the brass lantern."
        )
    )
    llm = _SequencedLLM([repaired_scene_2])

    fixed = stage_script.enforce_script_perspective_gate(
        resolved_job_id="20261226_001",
        script=script,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=llm,
        track=lambda r: r,
        temperature=0.3,
        configured_max_tokens=1024,
    )

    assert len(llm.calls) == 1
    assert "third_person" in str(llm.calls[0]["system"])
    assert "The scholar steps through the narrow doorway" in fixed.scenes[1].narration_text
    assert (
        validate_script_for_audio(
            [s.narration_text for s in fixed.scenes],
            channel_mode=channel_cfg.channel_mode,
        )
        == []
    )
