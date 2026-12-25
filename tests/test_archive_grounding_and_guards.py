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
                    "In 1901, sponge divers near Antikythera recovered corroded bronze fragments from a sunken "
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
                    "In 1901, young sponge divers near Antikythera looked beyond the marble statues and recovered "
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
