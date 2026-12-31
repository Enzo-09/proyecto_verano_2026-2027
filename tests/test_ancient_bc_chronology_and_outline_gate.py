"""Tests unitarios para fechas BC/BCE con signo, validación previa del outline y disciplina cronológica antigua."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models import (
    BlueprintBlock,
    FactPack,
    FactSheet,
    FactSheetDate,
    Scene,
    SceneRegenerationOutput,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    StoryBibleVerifiedFactGroup,
)
from src.script_guards import (
    SceneContinuityIssue,
    SceneStoryBibleError,
    build_forbidden_repeated_facts_block,
    detect_consecutive_chronological_progression_issues,
    detect_intra_scene_chronological_chaos,
    detect_simultaneity_across_different_years,
    extract_forbidden_entities_and_years_from_continuity_issues,
    format_signed_year,
    normalize_story_bible_outline,
    parse_time_window,
    parse_year_mentions,
    validate_scene_against_story_bible,
    validate_story_bible_outline,
)
from src.utils import load_channel_config
from src.visual_scenes import validate_scenes_visual_payload

_stage_script = importlib.import_module("src.stages.01_script")
build_reserved_for_later_scenes_block = _stage_script.build_reserved_for_later_scenes_block
build_scoped_story_bible_json = _stage_script.build_scoped_story_bible_json
partition_fact_pack_into_chronological_blocks = _stage_script.partition_fact_pack_into_chronological_blocks
build_disjoint_scene_fact_plan = _stage_script.build_disjoint_scene_fact_plan

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROMPTS_DIR = _REPO_ROOT / "prompts"


def _make_bronze_age_bible(outline_items: list[StoryBibleSceneOutlineItem]) -> StoryBible:
    return StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location="Eastern Mediterranean, Cyprus, Ugarit, Egypt",
        canonical_timeframe="1250 BC–1180 BC",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 BC", event="Mycenaean and Hittite palaces reach peak trade."),
            StoryBibleTimelineEntry(date="1237 BC", event="First maritime raids strike Cyprus."),
            StoryBibleTimelineEntry(date="1209 BC", event="Further coastal raids hit Cyprus."),
            StoryBibleTimelineEntry(date="1200 BC", event="Ugarit sends urgent distress clay tablets."),
            StoryBibleTimelineEntry(date="1180 BC", event="Ramses III records battle at Medinet Habu."),
        ],
        canonical_entities=[
            "Late Bronze Age Collapse",
            "Ugarit",
            "Cyprus",
            "Hittite Empire",
            "Ramses III",
            "Medinet Habu",
            "Sea Peoples",
        ],
        scene_outline=outline_items,
    )


def test_parse_year_mentions_bc_propagation_and_default_era() -> None:
    """Propagación BC/BCE/a.C. en rangos y listas + inferencia de era antigua sin contaminar años modernos."""
    assert parse_year_mentions("1200 BC") == [-1200]
    assert parse_time_window("1200 BC") == (-1200, -1200)

    assert parse_year_mentions("between 1237 and 1209 BC") == [-1237, -1209]
    assert parse_year_mentions("1237–1209 BC") == [-1237, -1209]
    assert parse_year_mentions("from 1250 to 1200 BCE") == [-1250, -1200]
    assert parse_year_mentions("entre 1237 y 1209 a. C.") == [-1237, -1209]
    assert parse_time_window("1237 BC–1209 BC") == (-1237, -1209)

    # Inferencia de era antigua cuando el año antiguo aparece sin sufijo explícito
    assert parse_year_mentions("Trade collapsed around 1200 across Ugarit.", default_era="BC") == [-1200]
    # Años modernos sin sufijo BC permanecen positivos incluso si default_era="BC"
    assert parse_year_mentions("In 1817, archaeologists studied the reliefs of 1180 BC.", default_era="BC") == [
        1817,
        -1180,
    ]
    assert format_signed_year(-1200) == "1200 BC"
    assert format_signed_year(1817) == "1817"


def test_1200_bc_inside_1200_bc_time_window_passes() -> None:
    """`1200 BC` dentro de `time_window: '1200 BC'` -> PASS (0 violaciones)."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Ugarit Distress Tablets",
                narrative_focus="Clay tablets baked in fire at Ugarit around 1200 BC",
                time_window="1200 BC",
                events_covered=["Ugarit distress tablets in 1200 BC"],
            )
        ]
    )
    text = (
        "Around 1200 BC, scribes at Ugarit pressed urgent messages into wet clay as coastal cities burned. "
        "By 1200, the palace archive recorded enemy ships approaching the harbor."
    )
    issues = validate_scene_against_story_bible(text, bible, scene_id=1)
    assert issues == []


def test_between_1237_and_1209_bc_inside_time_window_passes() -> None:
    """`'between 1237 and 1209 BC'` dentro de `time_window: '1237 BC–1209 BC'` -> ambos negativos -> PASS."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Raids on Cyprus",
                narrative_focus="Coastal instability across Cyprus",
                time_window="1237 BC–1209 BC",
                events_covered=["Cyprus coastal raids between 1237 and 1209 BC"],
            )
        ]
    )
    text = (
        "Between 1237 and 1209 BC, Cyprus experienced repeated maritime raids that disrupted copper shipments "
        "across the Eastern Mediterranean."
    )
    assert parse_year_mentions(text, default_era="BC") == [-1237, -1209]
    issues = validate_scene_against_story_bible(text, bible, scene_id=4)
    assert issues == []


def test_bc_chronological_progression_forward_passes() -> None:
    """Progresión `Scene 2 (1250 BC) -> Scene 3 (1200 BC) -> Scene 4 (1180 BC)` -> PASS (avance cronológico)."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Collapse Hook",
                narrative_focus="Opening mystery of Bronze Age palaces",
                time_window="1250 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Height of Bronze Trade",
                narrative_focus="Palace networks in 1250 BC",
                time_window="1250 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Fall of Ugarit",
                narrative_focus="Destruction of Ugarit around 1200 BC",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Battle of the Delta",
                narrative_focus="Ramses III defends Egypt in 1180 BC",
                time_window="1180 BC",
            ),
        ]
    )
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="Palaces in Ash",
            narration_text="Across the Eastern Mediterranean, thriving Bronze Age kingdoms fell within a single lifetime.",
            visual_prompt="Ancient Mediterranean ruins at dusk",
            mood="mysterious",
        ),
        Scene(
            scene_id=2,
            chapter_title="Bronze Trade Peak",
            narration_text="In 1250 BC, the Hittite Empire and Mycenaean palaces coordinated vast copper shipments.",
            visual_prompt="Bronze Age harbor in 1250 BC",
            mood="tense",
            primary_year="1250 BC",
            date_label="1250 BC",
        ),
        Scene(
            scene_id=3,
            chapter_title="Fall of Ugarit",
            narration_text="By 1200 BC, clay tablets from Ugarit warned that raiders had already burned nearby towns.",
            visual_prompt="Clay tablet archive at Ugarit in 1200 BC",
            mood="tense",
            primary_year="1200 BC",
            date_label="1200 BC",
        ),
        Scene(
            scene_id=4,
            chapter_title="Battle of the Delta",
            narration_text="In 1180 BC, Ramses III inscribed the defense of Egypt against the Sea Peoples at Medinet Habu.",
            visual_prompt="Temple relief at Medinet Habu in 1180 BC",
            mood="dramatic",
            primary_year="1180 BC",
            date_label="1180 BC",
        ),
    ]
    prog_issues = detect_consecutive_chronological_progression_issues(scenes, story_bible=bible)
    assert prog_issues == []


def test_bc_real_backward_jump_fails_with_bc_formatting() -> None:
    """Retroceso real `Scene 2 (1200 BC) -> Scene 3 (1250 BC)` sin `is_flashback` -> FAIL con formato BC."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Opening Hook",
                narrative_focus="Hook",
                time_window="1250 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Fall of Ugarit",
                narrative_focus="Destruction in 1200 BC",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Aftermath in Egypt",
                narrative_focus="Battle of the Delta in 1180 BC",
                time_window="1180 BC",
                is_flashback=False,
            ),
        ]
    )
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="Opening Hook",
            narration_text="Great kingdoms of the Eastern Mediterranean vanished in fire.",
            visual_prompt="Ruined Bronze Age city",
            mood="mysterious",
        ),
        Scene(
            scene_id=2,
            chapter_title="Fall of Ugarit",
            narration_text="In 1200 BC, Ugarit fell to coastal attackers.",
            visual_prompt="Burning harbor at Ugarit in 1200 BC",
            mood="tense",
            primary_year="1200 BC",
            date_label="1200 BC",
        ),
        Scene(
            scene_id=3,
            chapter_title="Earlier Palace Peak",
            narration_text="In 1250 BC, the Hittite Empire stood at the height of its power.",
            visual_prompt="Hittite palace in 1250 BC",
            mood="calm",
            primary_year="1250 BC",
            date_label="1250 BC",
        ),
    ]
    prog_issues = detect_consecutive_chronological_progression_issues(scenes, story_bible=bible)
    assert len(prog_issues) == 1
    assert prog_issues[0].kind == "backward_year_jump"
    assert prog_issues[0].scene_index == 3
    assert "1250 BC" in prog_issues[0].reason
    assert "1200 BC" in prog_issues[0].reason
    assert "-1250" not in prog_issues[0].reason
    assert "-1200" not in prog_issues[0].reason


def test_disordered_outline_rejected_before_scene_expansion() -> None:
    """Outline desordenado (`1200 BC`, `1250 BC`, `1200 BC`, `1817`, `1180 BC`) -> rechazado antes de expandir."""
    disordered_bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse of Ugarit",
                narrative_focus="Ugarit falls",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Peak Trade Networks",
                narrative_focus="Palaces thrive",
                time_window="1250 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Tablets in the Kiln",
                narrative_focus="Distress letters",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Modern Excavations at Medinet Habu",
                narrative_focus="1817 archaeological study",
                time_window="1817",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Ramses III at the Delta",
                narrative_focus="Battle in 1180 BC",
                time_window="1180 BC",
            ),
        ]
    )
    issues = validate_story_bible_outline(disordered_bible)
    kinds = {iss.kind for iss in issues}
    assert "non_monotonic_time_window" in kinds
    assert "duplicate_or_overlapping_window" in kinds
    assert "modern_archaeology_not_at_end" in kinds
    # Verificar formateo BC sin signos negativos crudos
    for iss in issues:
        assert "-1200" not in iss.reason
        assert "-1250" not in iss.reason
        assert "-1180" not in iss.reason

    # Outline corregido con orden monotónico BC y arqueología moderna al final -> PASS
    ordered_bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Peak Trade Networks",
                narrative_focus="Palaces thrive",
                time_window="1250 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Raids on Cyprus",
                narrative_focus="Coastal attacks",
                time_window="1237 BC–1209 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Fall of Ugarit",
                narrative_focus="Distress letters",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Ramses III at the Delta",
                narrative_focus="Battle in 1180 BC",
                time_window="1180 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Modern Excavations",
                narrative_focus="Archaeological rediscovery in 1817",
                time_window="1817",
            ),
        ]
    )
    assert validate_story_bible_outline(ordered_bible) == []


def test_anachronistic_modern_reference_and_simultaneity_tolerance() -> None:
    """Detecta `anachronistic_modern_reference` en escenas antiguas intermedias y tolera `circa`/misma ventana en simultaneidad."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Peak Trade Networks",
                narrative_focus="Palaces thrive",
                time_window="1250 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Fall of Ugarit",
                narrative_focus="Ugarit falls",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Modern Excavations",
                narrative_focus="Legacy",
                time_window="1817",
            ),
        ]
    )
    # Escena 2 (intermedia, 1200 BC) mete referencia moderna a 1817 -> anachronistic_modern_reference
    text_with_modern = (
        "In 1200 BC, Ugarit burned as raiders struck the coast. "
        "Later excavations in 1817 uncovered similar reliefs in Egypt."
    )
    issues = validate_scene_against_story_bible(text_with_modern, bible, scene_id=2)
    assert any(iss.kind == "anachronistic_modern_reference" and "1817" in iss.quote for iss in issues)

    # Simultaneidad en oraciones separadas NO dispara
    separate_sents = "In 1200 BC, Ugarit fell to invaders. Meanwhile, trade routes in 1180 BC shifted south."
    assert detect_simultaneity_across_different_years(separate_sents, default_era="BC") == []

    # Simultaneidad en la misma oración dentro de períodos aproximados antiguos con circa -> tolerado
    approx_ancient = "Circa 1200 BC, Ugarit burned while simultaneously around 1190 BC nearby ports emptied."
    assert detect_simultaneity_across_different_years(approx_ancient, default_era="BC") == []

    # Simultaneidad en la misma oración uniendo dos años distintos dentro del time_window -> tolerado
    in_window = "In 1237 BC, raiders hit Cyprus, and at the same time in 1209 BC coastal towns fortified."
    assert (
        detect_simultaneity_across_different_years(in_window, default_era="BC", time_window="1237 BC–1209 BC")
        == []
    )

    # Simultaneidad directa en la misma oración entre años modernos distintos -> SÍ dispara
    bad_modern = "In 1915 the ship sank, and simultaneously in 1922 the archive opened."
    hits = detect_simultaneity_across_different_years(bad_modern)
    assert len(hits) == 1
    assert "1915" in hits[0] and "1922" in hits[0]


def test_reserved_for_later_scenes_and_visual_payload_bc_consistency() -> None:
    """`reserved_for_later_scenes` expone hechos futuros a Escena 1 y `validate_scenes_visual_payload` pasa con BC."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Peak Trade Networks",
                narrative_focus="Hittite and Mycenaean trade",
                time_window="1250 BC",
                events_covered=["Palace trade networks in 1250 BC"],
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Raids on Cyprus",
                narrative_focus="Cyprus coastal raids",
                time_window="1237 BC–1209 BC",
                events_covered=["Between 1237 and 1209 BC Cyprus experienced coastal raids"],
            ),
        ]
    )
    reserved = build_reserved_for_later_scenes_block(current_scene_index=1, story_bible=bible)
    assert "Scene 2" in reserved
    assert "1237 BC–1209 BC" in reserved
    assert "Cyprus" in reserved

    script = ScriptDocument(
        job_id="test_bc_job",
        channel_id="horror_nosleep_en",
        title="The Late Bronze Age Collapse",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Peak Trade Networks",
                narration_text="In 1250 BC, Hittite and Mycenaean palaces traded copper across the sea.",
                visual_prompt="Bronze Age merchant harbor in 1250 BC",
                mood="mysterious",
                primary_year="1250 BC",
                date_label="1250 BC",
                evidence_bullets=["Palace trade routes connected Mycenae and Hattusa in 1250 BC."],
            ),
            Scene(
                scene_id=2,
                chapter_title="Raids on Cyprus",
                narration_text="Between 1237 and 1209 BC, Cyprus faced repeated maritime raids along its coast.",
                visual_prompt="Ancient stone harbor in Cyprus between 1237 and 1209 BC",
                mood="tense",
                primary_year="1237 BC–1209 BC",
                date_label="1237 BC–1209 BC",
                evidence_bullets=["Coastal settlements on Cyprus recorded raids between 1237 and 1209 BC."],
            ),
        ],
    )
    errors = validate_scenes_visual_payload(
        script,
        channel_mode="archive_documentary",
        story_bible=bible,
        requested_topic="Late Bronze Age Collapse",
    )
    assert errors == []


def test_scene5_1817_fails_on_scene5_and_does_not_poison_scene6_max_year() -> None:
    """Escena 5 (antigua, no final) mencionando `1817` -> falla en Escena 5 (`anachronistic_modern_reference`)
    y NO envenena `max_year_seen` / `high_water_year` de Escena 6."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse Overview",
                narrative_focus="Hook",
                time_window="1300 BC–1200 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Mycenaean Palaces",
                narrative_focus="Palaces in Greece",
                time_window="1250 BC–1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Levantine Ports",
                narrative_focus="Ugarit and Cyprus",
                time_window="1250 BC–1200 BC",
                parallel_era=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Hittite Collapse",
                narrative_focus="Anatolian crisis",
                time_window="1210 BC–1190 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Sea Peoples Inscriptions",
                narrative_focus="Ramses III battle at Medinet Habu",
                time_window="1200 BC–1180 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=6,
                scene_title="Aftermath in the Aegean",
                narrative_focus="Immediate post-collapse fragmentation",
                time_window="1180 BC–1150 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=7,
                scene_title="Modern Excavations",
                narrative_focus="19th-century archaeological legacy",
                time_window="1817–1929",
            ),
        ]
    )
    scene5_text = (
        "In 1817, European explorers documented the reliefs at Medinet Habu depicting the Sea Peoples "
        "and Ramses III during the Late Bronze Age Collapse."
    )
    # Falla directamente en Escena 5 como `anachronistic_modern_reference`
    scene5_issues = validate_scene_against_story_bible(scene5_text, bible, scene_id=5)
    assert any(iss.kind == "anachronistic_modern_reference" and "1817" in iss.quote for iss in scene5_issues)

    # Incluso si Escena 5 contiene SOLO 1817, no debe envenenar `max_year_seen` para Escena 6
    scenes = [
        Scene(scene_id=1, chapter_title="Overview", narration_text="Across 1300 BC to 1200 BC palaces fell.", visual_prompt="Ruins", mood="mysterious"),
        Scene(scene_id=2, chapter_title="Mycenae", narration_text="Between 1250 BC and 1200 BC Mycenaean palaces burned.", visual_prompt="Mycenae", mood="tense"),
        Scene(scene_id=3, chapter_title="Ugarit", narration_text="Between 1250 BC and 1200 BC Ugarit faced coastal raids.", visual_prompt="Ugarit", mood="tense"),
        Scene(scene_id=4, chapter_title="Hattusa", narration_text="By 1190 BC the Hittite Empire fractured.", visual_prompt="Hattusa", mood="tense"),
        Scene(scene_id=5, chapter_title="Medinet Habu", narration_text=scene5_text, visual_prompt="Reliefs", mood="tense"),
        Scene(
            scene_id=6,
            chapter_title="Aftermath",
            narration_text="Between 1180 BC and 1150 BC trade networks around Ugarit and Cyprus stayed fractured.",
            visual_prompt="Ruined harbor",
            mood="somber",
            primary_year="1180 BC–1150 BC",
            date_label="1180 BC–1150 BC",
        ),
        Scene(scene_id=7, chapter_title="Legacy", narration_text="In 1817 scholars began translating the reliefs.", visual_prompt="Excavation", mood="calm"),
    ]
    prog_issues = detect_consecutive_chronological_progression_issues(scenes, story_bible=bible)
    assert not any(iss.scene_index == 6 for iss in prog_issues)


def test_scene1_intro_century_framing_passes_chaotic_jump_rule() -> None:
    """Escena 1 (intro) mencionando `1300 BC`, `1250 BC`, `1200 BC` (incluso no monotónico) -> PASS."""
    scene1_text = (
        "Around 1200 BC, thriving cities collapsed across the Eastern Mediterranean. "
        "Just decades earlier in 1250 BC and back in 1300 BC, kings exchanged copper and gold, "
        "yet by 1200 BC those palace networks were gone."
    )
    assert (
        detect_intra_scene_chronological_chaos(
            scene1_text,
            is_first_scene=True,
            is_final_scene=False,
            scene_index=1,
            default_era="BC",
        )
        == []
    )
    # También verificar que pasar solo `scene_index=1` exime a Escena 1
    assert (
        detect_intra_scene_chronological_chaos(
            scene1_text,
            scene_index=1,
            default_era="BC",
        )
        == []
    )


def test_parallel_regional_scenes_same_crisis_window_pass_without_false_regression() -> None:
    """Escena 2 (`1250 BC–1200 BC`, Micenas) -> Escena 3 (`1250 BC–1200 BC`, Egipto/Levante paralela) -> PASS sin falso retroceso."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse Overview",
                narrative_focus="Hook",
                time_window="1300 BC–1200 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Mycenaean Crisis",
                narrative_focus="Palace destruction in Greece",
                time_window="1250 BC–1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Egypt and the Levant",
                narrative_focus="Parallel upheaval in Ugarit and Egypt",
                time_window="1250 BC–1200 BC",
                parallel_era=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Battle of the Delta",
                narrative_focus="Ramses III in 1180 BC",
                time_window="1180 BC–1150 BC",
            ),
        ]
    )
    # Outline con `parallel_era=True` en Escena 3 pasa el gate pre-expansión
    assert validate_story_bible_outline(bible) == []

    scenes = [
        Scene(
            scene_id=1,
            chapter_title="Collapse Overview",
            narration_text="Between 1300 BC and 1200 BC, the Late Bronze Age Collapse reshaped the Eastern Mediterranean.",
            visual_prompt="Ancient Mediterranean",
            mood="mysterious",
        ),
        Scene(
            scene_id=2,
            chapter_title="Mycenaean Crisis",
            narration_text="Between 1250 BC and 1200 BC, Mycenaean citadels fortified their walls before burning.",
            visual_prompt="Mycenaean walls",
            mood="tense",
            primary_year="1250 BC–1200 BC",
            date_label="1250 BC–1200 BC",
        ),
        Scene(
            scene_id=3,
            chapter_title="Egypt and the Levant",
            narration_text="Between 1250 BC and 1200 BC, Ugarit and Levantine ports reported raids along the coast.",
            visual_prompt="Ugarit tablets",
            mood="tense",
            primary_year="1250 BC–1200 BC",
            date_label="1250 BC–1200 BC",
        ),
        Scene(
            scene_id=4,
            chapter_title="Battle of the Delta",
            narration_text="In 1180 BC, Ramses III repelled the Sea Peoples at Medinet Habu.",
            visual_prompt="Medinet Habu",
            mood="dramatic",
            primary_year="1180 BC–1150 BC",
            date_label="1180 BC–1150 BC",
        ),
    ]
    assert detect_consecutive_chronological_progression_issues(scenes, story_bible=bible) == []


def test_scene6_800_bc_in_1200_1150_bc_window_fails_and_single_year_1200_bc_tolerates_1180_bc() -> None:
    """Escena 6 (`1200 BC–1150 BC`) mencionando `800 BC` (400 años después, epílogo) -> FAIL en Escena 6;
    mientras `1180 BC` dentro de ventana antigua de un solo año `'1200 BC'` -> PASS por tolerancia antigua."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse Overview",
                narrative_focus="Hook",
                time_window="1250 BC–1200 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Crisis of 1200 BC",
                narrative_focus="Ugarit collapse",
                time_window="1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=6,
                scene_title="Final Bronze Crisis",
                narrative_focus="Immediate aftermath",
                time_window="1200 BC–1150 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=7,
                scene_title="Greek Dark Ages Legacy",
                narrative_focus="Centuries later recovery",
                time_window="1100 BC–800 BC",
            ),
        ]
    )
    # 1180 BC dentro de ventana antigua single-year '1200 BC' -> PASS (tolerancia ±35 años)
    text_1180 = (
        "Around 1200 BC, Ugarit burned, and by approximately 1180 BC Ramses III fought the Sea Peoples "
        "near the Nile Delta."
    )
    assert validate_scene_against_story_bible(text_1180, bible, scene_id=2) == []

    # 800 BC dentro de Escena 6 ('1200 BC–1150 BC') -> FAIL (`time_window_violation`) + chaos si hace ping-pong
    text_scene6_with_800 = (
        "In 1180 BC, Ramses III defended Egypt after the crisis of 1200 BC, and literacy did not recover "
        "until 800 BC during the Late Bronze Age Collapse aftermath."
    )
    scene6_issues = validate_scene_against_story_bible(text_scene6_with_800, bible, scene_id=6)
    assert any(iss.kind == "time_window_violation" and "800 BC" in iss.quote for iss in scene6_issues)
    chaos_hits = detect_intra_scene_chronological_chaos(
        text_scene6_with_800,
        is_first_scene=False,
        is_final_scene=False,
        scene_index=6,
        default_era="BC",
        time_window="1200 BC–1150 BC",
    )
    assert len(chaos_hits) == 1
    assert "800 BC" in chaos_hits[0]


def test_modern_archaeology_routed_to_final_scene_and_forbidden_entities_extracted() -> None:
    """Datos modernos (`1817`) se enrutan al bloque final en temas antiguos, y el retry extrae entidades/años prohibidos."""
    fp = FactPack(
        topic="Late Bronze Age Collapse",
        verified_summary="Bronze Age kingdoms collapsed between 1250 BC and 1150 BC; reliefs studied in 1817.",
        verified_timeline=[
            FactSheetDate(date="1250 BC", event="Mycenaean palace trade peaks."),
            FactSheetDate(date="1200 BC", event="Ugarit sends distress clay tablets."),
            FactSheetDate(date="1180 BC", event="Ramses III records Sea Peoples battle."),
            FactSheetDate(date="1817", event="Modern scholars document Medinet Habu reliefs."),
        ],
        verified_entities=["Ugarit", "Ramses III", "Medinet Habu", "Thebes"],
        key_facts=[
            "In 1817, archaeologists studied the inscriptions at Medinet Habu.",
            "Around 1200 BC, Ugarit was destroyed by coastal raiders.",
        ],
    )
    partitions = partition_fact_pack_into_chronological_blocks(fp, None, num_blocks=5)
    # Bloques 1..4 NO deben contener 1817; solo el bloque final (5)
    for part in partitions[:-1]:
        assert "1817" not in part["assigned_years"]
        assert all("1817" not in f for f in part["assigned_facts"])
    assert "1817" in partitions[-1]["assigned_years"]

    # Verificar también build_disjoint_scene_fact_plan
    blocks = [
        BlueprintBlock(block_index=i, title=f"Block {i}", target_words=200, purpose="rising_detail", beats=[f"Beat {i}"])
        for i in range(1, 6)
    ]
    fs = FactSheet(canonical_subject="Late Bronze Age Collapse", real_year="1250 BC–1150 BC")
    plan = build_disjoint_scene_fact_plan(blocks, fp, fs)
    for idx in range(1, 5):
        assert "1817" not in plan[idx]["assigned_years"]
    assert "1817" in plan[5]["assigned_years"]

    # Extracción explícita de entidades y años prohibidos para retry de SCENE_CONTINUITY_OR_RESTART_ERROR
    ci = SceneContinuityIssue(
        scene_index=3,
        compared_scene_index=1,
        kind="scene_restart_duplication",
        overlap_ratio=0.40,
        trigram_ratio=0.0,
        fourgram_ratio=0.0,
        fact_overlap_ratio=0.40,
        repeated_facts=(
            "approximately 1250 bc",
            "1200",
            "1250",
            "Thebes, in Upper Egypt, exemplifies this widespread upheaval; its palace endured repeated sackings between approximately 1250 BC and 1209 BC",
        ),
        reason="Scene 3 repeats 40% (> 25%) of Scene 1's data/phrases",
    )
    ents, yrs, srcs = extract_forbidden_entities_and_years_from_continuity_issues([ci], scene_index=3, default_era="BC")
    assert "Thebes" in ents
    assert "1250 BC" in yrs
    assert "1209 BC" in yrs
    assert srcs == [1]

    forb_block = build_forbidden_repeated_facts_block([ci], scene_index=3, default_era="BC")
    assert "STRICTLY FORBIDDEN IN THIS RETRY" in forb_block
    assert "Thebes" in forb_block
    assert "1250 BC" in forb_block
    assert "1209 BC" in forb_block
    assert "Scene 1" in forb_block


def test_outline_normalizes_final_scene_1200_bc_after_1180_bc_to_open_epilogue() -> None:
    """Outline donde la última escena tiene `'1200 BC'` después de una escena en `'1180 BC'` ->
    normalizado/corregido automáticamente con `is_epilogue=True`, `open_end=True` y ventana abierta `'1180 BC+'`."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse Overview",
                narrative_focus="Hook",
                time_window="1300 BC–1250 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=7,
                scene_title="Battle of the Delta",
                narrative_focus="Ramses III battle at Medinet Habu",
                time_window="1200 BC–1180 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=8,
                scene_title="Long-Term Legacy of the Collapse",
                narrative_focus="Aftermath and Iron Age transition",
                time_window="1200 BC",
            ),
        ]
    )
    normalized, changed = normalize_story_bible_outline(bible)
    assert changed is True
    last_item = normalized.scene_outline[-1]
    assert last_item.is_epilogue is True
    assert last_item.open_end is True
    assert last_item.time_window == "1180 BC+"
    # Una vez normalizado, el outline pasa el gate pre-expansión sin errores
    assert validate_story_bible_outline(normalized) == []


def test_final_epilogue_scene_mentioning_1200_720_586_bc_after_1180_bc_passes() -> None:
    """Última escena (`is_epilogue: true`) mencionando `1200 BC`, `720 BC` y `586 BC` después de Escena 7 (`1180 BC`) -> PASS."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse Overview",
                narrative_focus="Hook",
                time_window="1300 BC–1250 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Battle of the Delta",
                narrative_focus="Ramses III at Medinet Habu",
                time_window="1200 BC–1180 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Iron Age Legacy",
                narrative_focus="Long-term aftermath across centuries",
                time_window="1180 BC+",
                is_epilogue=True,
                open_end=True,
            ),
        ]
    )
    # Incluir 720 BC y 586 BC en el canonical_timeframe del epílogo
    bible = bible.model_copy(update={"canonical_timeframe": "1300 BC–586 BC"})
    epilogue_text = (
        "Centuries after the 1200 BC upheaval of the Late Bronze Age Collapse, successor kingdoms reshaped the region. "
        "By 720 BC Assyria dominated the Levant, and in 586 BC Babylon's campaigns marked a vastly altered Mediterranean world."
    )
    # 0 violaciones de `time_window_violation` en el epílogo
    assert validate_scene_against_story_bible(epilogue_text, bible, scene_id=3) == []

    # 0 falsos `backward_year_jump` en `detect_consecutive_chronological_progression_issues`
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="Collapse Overview",
            narration_text="Between 1300 BC and 1250 BC, Bronze Age palaces traded across the sea.",
            visual_prompt="Bronze Age harbor",
            mood="mysterious",
        ),
        Scene(
            scene_id=2,
            chapter_title="Battle of the Delta",
            narration_text="In 1180 BC, Ramses III recorded the defense of Egypt at Medinet Habu.",
            visual_prompt="Medinet Habu relief",
            mood="tense",
            primary_year="1180 BC",
            date_label="1180 BC",
        ),
        Scene(
            scene_id=3,
            chapter_title="Iron Age Legacy",
            narration_text=epilogue_text,
            visual_prompt="Ancient Mediterranean legacy",
            mood="reflective",
            primary_year="1180 BC+",
            date_label="1180 BC+",
        ),
    ]
    assert detect_consecutive_chronological_progression_issues(scenes, story_bible=bible) == []


def test_scene1_scoped_facts_filter_out_1209_bc_and_retry_injects_banned_years_and_degrades_minor_border() -> None:
    """Escena 1 (`1300 BC–1250 BC`) filtra hechos de `1209 BC` en Story Bible acotado; si menciona `1209 BC`,
    el retry inyecta `BANNED_YEARS_IN_THIS_RETRY: [1209 BC]`, y si persiste tras 3 reintentos se degrada a WARNING."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Palace Trade Networks",
                narrative_focus="Peak Mycenaean and Hittite trade",
                time_window="1300 BC–1250 BC",
                allow_overview=False,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Coastal Raids on Cyprus",
                narrative_focus="Attacks around 1209 BC",
                time_window="1237 BC–1200 BC",
            ),
        ]
    ).model_copy(
        update={
            "verified_facts": [
                StoryBibleVerifiedFactGroup(
                    event_or_expedition="Late Bronze Age Mediterranean",
                    date_range="1300 BC–1200 BC",
                    people=["Ramses III"],
                    places_and_ships=["Cyprus", "Ugarit"],
                    confirmed_facts=[
                        "Around 1250 BC, palace trade networks linked Mycenae and the Hittite Empire.",
                        "In 1209 BC, maritime raiders struck the coast of Cyprus.",
                    ],
                )
            ]
        }
    )

    # 1) `build_scoped_story_bible_json` NO debe inyectar hechos de 1209 BC en Escena 1 (1300 BC–1250 BC)
    scoped_json = build_scoped_story_bible_json(
        bible,
        scene_index=1,
        scene_plan_entry={
            "assigned_years": ["1300 BC", "1250 BC"],
            "assigned_facts": [
                "Around 1250 BC, palace trade networks linked Mycenae and the Hittite Empire.",
                "In 1209 BC, maritime raiders struck the coast of Cyprus.",
            ],
            "assigned_entities": ["Late Bronze Age Collapse", "Hittite Empire", "Cyprus"],
        },
    )
    assert "1250 BC" in scoped_json
    assert "1209 BC" not in scoped_json

    # 2) En `_enforce_per_scene_story_bible_qa`, si Escena 1 menciona `1209 BC`, el prompt de retry
    #    inyecta explícitamente `BANNED_YEARS_IN_THIS_RETRY: [1209 BC]`, y si tras 3 reintentos solo
    #    queda ese borde menor (±50 años en misma era BC), degrada a WARNING en vez de abortar el job.
    channel_cfg, _ = load_channel_config(_REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    script = ScriptDocument(
        job_id="20261229_s1retry",
        channel_id=channel_cfg.channel_id,
        title="The Late Bronze Age Collapse",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Palace Trade Networks",
                narration_text=(
                    "Across the Eastern Mediterranean between 1300 BC and 1250 BC, the Hittite Empire thrived, "
                    "though warnings of raids in 1209 BC foreshadowed the Late Bronze Age Collapse."
                ),
                visual_prompt="Bronze Age palace harbor 1250 BC",
                mood="mysterious",
                primary_year="1300 BC–1250 BC",
                date_label="1300 BC–1250 BC",
            ),
            Scene(
                scene_id=2,
                chapter_title="Coastal Raids on Cyprus",
                narration_text=(
                    "By 1200 BC, clay tablets from Ugarit and Cyprus documented coastal raids disrupting copper trade."
                ),
                visual_prompt="Clay tablet archive 1200 BC",
                mood="tense",
                primary_year="1237 BC–1200 BC",
                date_label="1237 BC–1200 BC",
            ),
        ],
    )

    class _FakeRetryLLM:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def generate(self, **kwargs: object) -> SimpleNamespace:
            self.calls.append(dict(kwargs))
            # Sigue mencionando 1209 BC en los 3 reintentos para probar también la degradación final a WARNING
            return SimpleNamespace(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "Palaces of the Hittite Empire coordinated trade from 1300 BC to 1250 BC, "
                        "before coastal disturbances by 1209 BC signaled the Late Bronze Age Collapse."
                    )
                ),
                input_tokens=10,
                output_tokens=20,
                cost_usd=0.0,
            )

    fake_llm = _FakeRetryLLM()
    result_script = _stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261229_s1retry",
        script=script,
        story_bible=bible,
        story_bible_json=bible.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=_PROMPTS_DIR,
        provider=fake_llm,
        track=lambda r: r,
        temperature=0.4,
        configured_max_tokens=1024,
    )
    assert len(fake_llm.calls) == 3
    assert "BANNED_YEARS_IN_THIS_RETRY: [1209 BC]" in str(fake_llm.calls[0]["system"])
    assert "BANNED_YEARS_IN_THIS_RETRY: [1209 BC]" in str(fake_llm.calls[0]["prompt"])
    assert len(result_script.scenes) == 2


def test_scene4_1250_1190_bc_to_scene5_1237_1209_bc_parallel_thread_never_hard_fails() -> None:
    """Escena 4 (`1250 BC–1190 BC`) -> Escena 5 (`1237 BC–1209 BC`, región paralela en historia antigua):
    - `normalize_story_bible_outline` marca automáticamente `is_parallel_thread=True` y pasa el gate de outline.
    - Sin normalizar, `detect_consecutive_chronological_progression_issues` emite solo `warning` (nunca `error`/HARD FAIL).
    - `_enforce_per_scene_story_bible_qa` NO aborta el job y deja avanzar a `02_script.json`."""
    raw_bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse Overview",
                narrative_focus="Hook",
                time_window="1300 BC–1250 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Mycenaean Palaces",
                narrative_focus="Greece",
                time_window="1250 BC–1200 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Hittite Heartland",
                narrative_focus="Anatolia",
                time_window="1250 BC–1200 BC",
                parallel_era=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Fall of Ugarit",
                narrative_focus="Ugarit collapse",
                time_window="1250 BC–1190 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Maritime Raids on Cyprus",
                narrative_focus="Parallel regional crisis in Cyprus",
                time_window="1237 BC–1209 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=6,
                scene_title="Iron Age Legacy",
                narrative_focus="Aftermath",
                time_window="1180 BC+",
                is_epilogue=True,
                open_end=True,
            ),
        ]
    )

    scenes = [
        Scene(scene_id=1, chapter_title="Overview", narration_text="Between 1300 BC and 1250 BC, Mediterranean kingdoms traded copper across the Late Bronze Age Collapse frontier.", visual_prompt="Harbor", mood="mysterious"),
        Scene(scene_id=2, chapter_title="Mycenae", narration_text="Between 1250 BC and 1200 BC, Mycenaean citadels and the Hittite Empire fortified their borders across the sea.", visual_prompt="Mycenae", mood="tense"),
        Scene(scene_id=3, chapter_title="Hattusa", narration_text="Across Anatolia from 1250 BC to 1200 BC, royal granaries in the Hittite Empire faced severe drought.", visual_prompt="Hattusa", mood="tense"),
        Scene(scene_id=4, chapter_title="Ugarit", narration_text="By 1190 BC, clay tablets from Ugarit warned that enemy vessels had burned coastal towns.", visual_prompt="Ugarit", mood="tense", primary_year="1250 BC–1190 BC", date_label="1250 BC–1190 BC"),
        Scene(scene_id=5, chapter_title="Cyprus Raids", narration_text="Between 1237 BC and 1209 BC, Cyprus endured repeated maritime raids disrupting copper exports across the sea.", visual_prompt="Cyprus", mood="tense", primary_year="1237 BC–1209 BC", date_label="1237 BC–1209 BC"),
        Scene(scene_id=6, chapter_title="Legacy", narration_text="After 1180 BC, Ramses III inscribed the defense of Egypt at Medinet Habu while the Late Bronze Age Collapse reshaped the Levant.", visual_prompt="Medinet Habu", mood="calm", primary_year="1180 BC+", date_label="1180 BC+"),
    ]

    # 1) Sin normalizar: nunca HARD FAIL (`severity == "warning"` como máximo)
    raw_issues = detect_consecutive_chronological_progression_issues(scenes, story_bible=raw_bible)
    scene5_raw = [iss for iss in raw_issues if iss.scene_index == 5]
    assert all(iss.severity == "warning" for iss in scene5_raw)
    assert not any(iss.severity == "error" for iss in scene5_raw)

    # 2) Con normalización de outline: marca `is_parallel_thread=True`, pasa outline gate y pasa progresión con 0 issues
    norm_bible, changed = normalize_story_bible_outline(raw_bible)
    assert changed is True
    assert norm_bible.scene_outline[4].is_parallel_thread is True
    assert validate_story_bible_outline(norm_bible) == []
    assert detect_consecutive_chronological_progression_issues(scenes, story_bible=norm_bible) == []

    # 3) Verificar que Story Bible QA deja avanzar sin abortar cuando solo hay WARNING (sin llamadas LLM de retry)
    channel_cfg, _ = load_channel_config(_REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    script = ScriptDocument(
        job_id="20261229_parallel_ok",
        channel_id=channel_cfg.channel_id,
        title="The Late Bronze Age Collapse",
        language="en",
        target_duration_sec=180,
        scenes=scenes,
    )

    class _NoCallLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, **kwargs: object) -> SimpleNamespace:
            self.calls += 1
            return SimpleNamespace(
                content=SceneRegenerationOutput(narration_text="Fallback"),
                input_tokens=5,
                output_tokens=5,
                cost_usd=0.0,
            )

    no_call_llm = _NoCallLLM()
    checked_script = _stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261229_parallel_ok",
        script=script,
        story_bible=raw_bible,
        story_bible_json=raw_bible.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=_PROMPTS_DIR,
        provider=no_call_llm,
        track=lambda r: r,
        temperature=0.4,
        configured_max_tokens=1024,
    )
    assert len(checked_script.scenes) == 6
    # Escena 5 se conserva intacta y el QA avanza sin abortar (solo WARNING no bloqueante)
    assert "Cyprus endured repeated maritime raids" in checked_script.scenes[4].narration_text


def test_modern_backward_jump_1915_1916_to_1901_1907_is_hard_fail() -> None:
    """Escena 4 (`1915–1916`) -> Escena 5 (`1874–1880`, retroceso > 25 años fuera del Story Bible sin `is_flashback`) -> HARD FAIL (`severity='error'`)."""
    bible = StoryBible(
        canonical_subject="Ernest Shackleton Endurance Expedition",
        canonical_location="Weddell Sea, Antarctica",
        canonical_timeframe="1901–1916",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1901", event="Discovery expedition departs."),
            StoryBibleTimelineEntry(date="1907", event="Nimrod expedition sails south."),
            StoryBibleTimelineEntry(date="1915", event="Endurance trapped in Weddell Sea ice."),
            StoryBibleTimelineEntry(date="1916", event="Rescue from Elephant Island."),
        ],
        canonical_entities=["Ernest Shackleton", "Endurance", "Weddell Sea", "Elephant Island"],
        scene_outline=[
            StoryBibleSceneOutlineItem(scene_index=1, scene_title="Polar Hook", narrative_focus="Hook", time_window="1914", allow_overview=True),
            StoryBibleSceneOutlineItem(scene_index=2, scene_title="Departure", narrative_focus="Voyage", time_window="1914"),
            StoryBibleSceneOutlineItem(scene_index=3, scene_title="Pack Ice", narrative_focus="Ice", time_window="1915"),
            StoryBibleSceneOutlineItem(scene_index=4, scene_title="Rescue Voyage", narrative_focus="Rescue", time_window="1915–1916"),
            StoryBibleSceneOutlineItem(scene_index=5, scene_title="Rescue Arrival", narrative_focus="Yelcho rescue", time_window="1916", is_flashback=False),
            StoryBibleSceneOutlineItem(scene_index=6, scene_title="Legacy", narrative_focus="Aftermath", time_window="1916+", is_epilogue=True, open_end=True),
        ],
    )
    scenes = [
        Scene(scene_id=1, chapter_title="Hook", narration_text="In 1914, Endurance sailed into the Weddell Sea.", visual_prompt="Ship", mood="mysterious"),
        Scene(scene_id=2, chapter_title="Departure", narration_text="In 1914, Ernest Shackleton departed South Georgia.", visual_prompt="Harbor", mood="tense"),
        Scene(scene_id=3, chapter_title="Pack Ice", narration_text="In 1915, pack ice crushed Endurance in the Weddell Sea.", visual_prompt="Ice", mood="tense"),
        Scene(scene_id=4, chapter_title="Rescue", narration_text="Between 1915 and 1916, Shackleton led the rescue from Elephant Island.", visual_prompt="Boat", mood="dramatic", primary_year="1915–1916", date_label="1915–1916"),
        Scene(scene_id=5, chapter_title="Early Childhood", narration_text="Between 1874 and 1880, Ernest Shackleton grew up in Kildare before moving to Dublin.", visual_prompt="Dublin", mood="calm", primary_year="1874–1880", date_label="1874–1880"),
        Scene(scene_id=6, chapter_title="Legacy", narration_text="After 1916, the survival of the Endurance crew became legendary.", visual_prompt="Memorial", mood="calm"),
    ]
    issues = detect_consecutive_chronological_progression_issues(scenes, story_bible=bible)
    scene5_errors = [iss for iss in issues if iss.scene_index == 5 and iss.severity == "error"]
    assert len(scene5_errors) == 1
    assert scene5_errors[0].kind == "backward_year_jump"


def test_era_change_1817_ad_to_1180_bc_is_hard_fail() -> None:
    """Escena 5 (`1817 AD`) -> Escena 6 (`1180 BC`) -> cambio de era `AD -> BC` -> HARD FAIL (`severity='error'`)."""
    bible = _make_bronze_age_bible(
        [
            StoryBibleSceneOutlineItem(scene_index=1, scene_title="Overview", narrative_focus="Hook", time_window="1250 BC", allow_overview=True),
            StoryBibleSceneOutlineItem(scene_index=2, scene_title="Mycenae", narrative_focus="Greece", time_window="1250 BC"),
            StoryBibleSceneOutlineItem(scene_index=3, scene_title="Ugarit", narrative_focus="Levant", time_window="1200 BC"),
            StoryBibleSceneOutlineItem(scene_index=4, scene_title="Cyprus", narrative_focus="Raids", time_window="1200 BC–1190 BC"),
            StoryBibleSceneOutlineItem(scene_index=5, scene_title="Modern Excavations", narrative_focus="1817 study", time_window="1817"),
            StoryBibleSceneOutlineItem(scene_index=6, scene_title="Battle of the Delta", narrative_focus="Ramses III", time_window="1180 BC"),
        ]
    )
    scenes = [
        Scene(scene_id=1, chapter_title="Overview", narration_text="In 1250 BC, Bronze Age palaces thrived.", visual_prompt="Palace", mood="mysterious"),
        Scene(scene_id=2, chapter_title="Mycenae", narration_text="In 1250 BC, Mycenaean walls stood tall.", visual_prompt="Walls", mood="tense"),
        Scene(scene_id=3, chapter_title="Ugarit", narration_text="In 1200 BC, Ugarit sent urgent tablets.", visual_prompt="Tablets", mood="tense"),
        Scene(scene_id=4, chapter_title="Cyprus", narration_text="By 1190 BC, coastal raids shook Cyprus.", visual_prompt="Coast", mood="tense"),
        Scene(scene_id=5, chapter_title="Excavations", narration_text="In 1817 AD, European scholars documented Medinet Habu reliefs.", visual_prompt="Excavation", mood="calm", primary_year="1817", date_label="1817"),
        Scene(scene_id=6, chapter_title="Battle of the Delta", narration_text="In 1180 BC, Ramses III fought the Sea Peoples at Medinet Habu.", visual_prompt="Relief", mood="dramatic", primary_year="1180 BC", date_label="1180 BC"),
    ]
    issues = detect_consecutive_chronological_progression_issues(scenes, story_bible=bible)
    scene6_errors = [iss for iss in issues if iss.scene_index == 6 and iss.severity == "error"]
    assert len(scene6_errors) == 1
    assert scene6_errors[0].kind == "backward_year_jump"
    assert "1817" in scene6_errors[0].reason
    assert "1180 BC" in scene6_errors[0].reason


def test_scene6_closed_time_window_filters_out_1180_and_800_bc_context_and_normalizes_outline() -> None:
    """Cambio 1: una escena con `time_window: '1237 BC–1209 BC'` NO recibe hechos de `1180 BC` ni `800 BC`
    en su plan disjunto, `build_scoped_story_bible_json`, `build_scoped_scene_fact_pack_json` ni en su beat normalizado.
    """
    raw_bible = StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location="Eastern Mediterranean, Egypt, Anatolia",
        canonical_timeframe="1250 BC–800 BC",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 BC", event="Mycenaean citadels fortify their stone walls."),
            StoryBibleTimelineEntry(date="1237 BC", event="Early Sea Peoples raids disrupt Levantine ports."),
            StoryBibleTimelineEntry(date="1209 BC", event="Merenptah repels invaders along the Nile Delta."),
            StoryBibleTimelineEntry(date="1180 BC", event="Ramses III records the Battle of the Delta at Medinet Habu."),
            StoryBibleTimelineEntry(date="800 BC", event="Iron Age literacy and new Greek polities re-emerge."),
        ],
        canonical_entities=[
            "Late Bronze Age Collapse",
            "Sea Peoples",
            "Merenptah",
            "Ramses III",
            "Ugarit",
            "Medinet Habu",
        ],
        verified_facts=[
            StoryBibleVerifiedFactGroup(
                event_or_expedition="Sea Peoples Invasions",
                date_range="1237 BC–1209 BC",
                people=["Merenptah"],
                places_and_ships=["Nile Delta", "Ugarit"],
                confirmed_facts=[
                    "Between 1237 BC and 1209 BC, coastal raids strained Egyptian and Levantine defenses.",
                    "In 1180 BC, Ramses III repelled a later coalition at the Battle of the Delta.",
                    "By 800 BC, Iron Age networks replaced the old palace economies.",
                ],
            )
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Sudden Ruin",
                narrative_focus="Opening paradox of palace collapse.",
                time_window="1250 BC",
                allow_overview=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Mycenaean Fortifications",
                narrative_focus="Defensive construction in Greece around 1250 BC.",
                time_window="1250 BC–1240 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Hittite Pressures",
                narrative_focus="Grain shortages in Anatolia around 1235 BC.",
                time_window="1240 BC–1230 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Levantine Trade Strain",
                narrative_focus="Copper routes falter around 1225 BC.",
                time_window="1230 BC–1220 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Ugarit Warnings",
                narrative_focus="Urgent clay tablets dispatched around 1215 BC.",
                time_window="1220 BC–1210 BC",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=6,
                scene_title="Sea Peoples' Invasion Timeline",
                narrative_focus="Maritime raids from 1237 BC to 1209 BC, later echoing in 1180 BC and 800 BC.",
                time_window="1237 BC–1209 BC",
                primary_milestone_date="1180 BC",
                primary_milestone="Merenptah repels coastal raiders by 1209 BC before 1180 BC battles.",
                events_covered=[
                    "1237 BC: Early Sea Peoples raids disrupt Levantine ports.",
                    "1209 BC: Merenptah repels invaders along the Nile Delta.",
                    "1180 BC: Ramses III records the Battle of the Delta at Medinet Habu.",
                    "800 BC: Iron Age literacy and new Greek polities re-emerge.",
                ],
                is_parallel_thread=True,
                parallel_era=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=7,
                scene_title="Legacy of the Collapse",
                narrative_focus="Aftermath and recovery in the Iron Age.",
                time_window="1180 BC+",
                is_epilogue=True,
                open_end=True,
            ),
        ],
    )

    # 1) Normalizador de outline limpia 1180 BC y 800 BC del beat/events_covered de Escena 6 y los mueve al epílogo
    norm_bible, changed = normalize_story_bible_outline(raw_bible)
    assert changed is True
    s6_outline = norm_bible.scene_outline[5]
    s7_outline = norm_bible.scene_outline[6]
    assert "1180" not in s6_outline.narrative_focus
    assert "800" not in s6_outline.narrative_focus
    assert "1180" not in (s6_outline.primary_milestone or "")
    assert "1180" not in (s6_outline.primary_milestone_date or "")
    assert all("1180" not in ev and "800" not in ev for ev in s6_outline.events_covered)
    assert any("1180 BC" in ev for ev in s7_outline.events_covered)
    assert any("800 BC" in ev for ev in s7_outline.events_covered)

    # 2) `build_disjoint_scene_fact_plan(..., story_bible=norm_bible)` no asigna 1180 BC ni 800 BC a Escena 6
    blocks = [
        BlueprintBlock(
            block_index=i,
            title=norm_bible.scene_outline[i - 1].scene_title,
            target_words=240,
            purpose="hook_paradox" if i == 1 else ("reflection_outro" if i == 7 else "rising_detail"),
            beats=[norm_bible.scene_outline[i - 1].narrative_focus],
        )
        for i in range(1, 8)
    ]
    fp = FactPack(
        topic="The Late Bronze Age Collapse",
        source_title="Late Bronze Age collapse",
        verified_summary="Summary of the Late Bronze Age collapse.",
        verified_timeline=[
            FactSheetDate(date="1250 BC", event="Mycenaean citadels fortify their walls."),
            FactSheetDate(date="1237 BC", event="Early Sea Peoples raids strike Levantine coasts."),
            FactSheetDate(date="1209 BC", event="Merenptah repels invaders at the Nile Delta."),
            FactSheetDate(date="1180 BC", event="Ramses III defeats the Sea Peoples at the Battle of the Delta."),
            FactSheetDate(date="800 BC", event="Greek Dark Ages end as Iron Age trade expands."),
        ],
        verified_entities=list(norm_bible.canonical_entities),
        key_facts=[
            "In 1180 BC, Medinet Habu inscriptions recorded a massive naval battle.",
            "By 800 BC, the Phoenician alphabet spread across the Mediterranean.",
        ],
        verified_quotes=[
            "In 1180 BC, Ramses III declared the foreign ships were overturned in the river mouths.",
        ],
    )
    fs = FactSheet(
        canonical_subject="Late Bronze Age Collapse",
        real_year="1250 BC–800 BC",
        real_location="Eastern Mediterranean",
        confirmed_facts=list(fp.key_facts),
        verified_timeline=list(fp.verified_timeline),
    )

    plan = build_disjoint_scene_fact_plan(blocks, fp, fs, story_bible=norm_bible)
    s6_plan = plan[6]
    s7_plan = plan[7]
    assert all("1180" not in f and "800" not in f for f in s6_plan["assigned_facts"])
    assert all("1180" not in y and "800" not in y for y in s6_plan["assigned_years"])
    assert any("1180" in f for f in s7_plan["assigned_facts"])
    assert any("800" in f for f in s7_plan["assigned_facts"])

    # 3) `build_scoped_story_bible_json` y `build_scoped_scene_fact_pack_json` excluyen 1180 BC y 800 BC de Escena 6
    poisoned_entry = {
        "assigned_facts": [
            "1209 BC: Merenptah repels invaders at the Nile Delta.",
            "1180 BC: Ramses III defeats the Sea Peoples at the Battle of the Delta.",
            "800 BC: Greek Dark Ages end as Iron Age trade expands.",
        ],
        "assigned_years": ["1237 BC", "1209 BC", "1180 BC", "800 BC"],
        "assigned_entities": ["Sea Peoples", "Merenptah"],
    }
    scoped_sb_json = build_scoped_story_bible_json(
        norm_bible,
        scene_index=6,
        scene_plan_entry=poisoned_entry,
        scene_fact_plan=plan,
    )
    assert "1180 BC" not in scoped_sb_json
    assert "800 BC" not in scoped_sb_json
    assert "1209 BC" in scoped_sb_json

    scoped_fp_json = _stage_script.build_scoped_scene_fact_pack_json(
        scene_index=6,
        scene_plan_entry=poisoned_entry,
        story_bible=norm_bible,
        fact_pack=fp,
    )
    assert "1180 BC" not in scoped_fp_json
    assert "800 BC" not in scoped_fp_json
    assert "1209 BC" in scoped_fp_json


def _build_scene6_drift_fixture(
    *,
    scene6_date_label: str = "1237 BC–1209 BC",
    scene6_primary_year: str = "1237 BC–1209 BC",
    scene6_visual_prompt: str = "Bronze Age coastal vessels approaching the Nile Delta between 1237 BC and 1209 BC.",
    scene6_evidence_bullets: list[str] | None = None,
    scene6_narration: str | None = None,
) -> tuple[StoryBible, ScriptDocument, Any]:
    """Fixture compartido estilo `20261229_002` con Escena 6 (`1237 BC–1209 BC`) fallando por 1180 BC / 800 BC."""
    bible = StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location="Eastern Mediterranean, Egypt, Anatolia",
        canonical_timeframe="1250 BC–800 BC",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 BC", event="Mycenaean citadels fortify their walls."),
            StoryBibleTimelineEntry(date="1237 BC", event="Early Sea Peoples raids disrupt Levantine ports."),
            StoryBibleTimelineEntry(date="1209 BC", event="Merenptah repels invaders along the Nile Delta."),
            StoryBibleTimelineEntry(date="1180 BC", event="Ramses III records the Battle of the Delta."),
            StoryBibleTimelineEntry(date="800 BC", event="Iron Age literacy re-emerges across Greece."),
        ],
        canonical_entities=[
            "Late Bronze Age Collapse",
            "Sea Peoples",
            "Merenptah",
            "Ramses III",
            "Ugarit",
            "Mycenae",
            "Hattusa",
        ],
        verified_facts=[
            StoryBibleVerifiedFactGroup(
                event_or_expedition="Later Iron Age Recovery",
                date_range="1180 BC–800 BC",
                people=["Ramses III"],
                places_and_ships=["Medinet Habu"],
                confirmed_facts=[
                    "SENTINEL_FORBIDDEN_FACT_1180_800: In 1180 BC Ramses III fought at Medinet Habu and by 800 BC new cities rose."
                ],
            )
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(scene_index=1, scene_title="The Sudden Ruin", narrative_focus="Opening paradox.", time_window="1250 BC", allow_overview=True),
            StoryBibleSceneOutlineItem(scene_index=2, scene_title="Mycenaean Walls", narrative_focus="Greece.", time_window="1250 BC–1240 BC"),
            StoryBibleSceneOutlineItem(scene_index=3, scene_title="Hittite Grain Crisis", narrative_focus="Anatolia.", time_window="1240 BC–1230 BC"),
            StoryBibleSceneOutlineItem(scene_index=4, scene_title="Cyprus Copper Trade", narrative_focus="Cyprus.", time_window="1230 BC–1220 BC"),
            StoryBibleSceneOutlineItem(scene_index=5, scene_title="Ugarit Tablets", narrative_focus="Ugarit.", time_window="1220 BC–1210 BC"),
            StoryBibleSceneOutlineItem(
                scene_index=6,
                scene_title="Sea Peoples' Invasion Timeline",
                narrative_focus="Coastal raids from 1237 BC to 1209 BC.",
                time_window="1237 BC–1209 BC",
                is_parallel_thread=True,
                parallel_era=True,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=7,
                scene_title="Legacy of the Collapse",
                narrative_focus="Aftermath.",
                time_window="1180 BC+",
                is_epilogue=True,
                open_end=True,
            ),
        ],
    )
    default_s6_narration = (
        "Coastal garrisons across the Eastern Mediterranean braced for Sea Peoples fleets between 1237 BC and 1209 BC. "
        "Merenptah deployed Egyptian infantry along the Nile Delta to hold the western approaches. "
        "Later inscriptions from 1180 BC described renewed battles, and recovery only arrived by 800 BC."
    )
    default_bullets = [
        "Merenptah repelled coastal raiders along the Nile Delta by 1209 BC.",
        "Levantine harbors recorded maritime raids starting around 1237 BC.",
    ]
    scenes = [
        Scene(scene_id=1, chapter_title="The Sudden Ruin", narration_text="Why did interconnected Bronze Age palaces vanish within a single lifetime across the Eastern Mediterranean? Around 1250 BC, royal treasuries still exchanged copper and tin across secure sea lanes.", visual_prompt="Bronze Age palace overlooking the Mediterranean around 1250 BC.", mood="mysterious", primary_year="1250 BC", date_label="1250 BC"),
        Scene(scene_id=2, chapter_title="Mycenaean Walls", narration_text="Stone masons in Mycenae reinforced cyclopean fortifications between 1250 BC and 1240 BC as trade anxiety spread across the Aegean.", visual_prompt="Mycenaean stone fortifications between 1250 BC and 1240 BC.", mood="tense", primary_year="1250 BC–1240 BC", date_label="1250 BC–1240 BC"),
        Scene(scene_id=3, chapter_title="Hittite Grain Crisis", narration_text="Hattusa scribes requested emergency grain shipments from allied vassals between 1240 BC and 1230 BC while droughts reduced Anatolian harvests.", visual_prompt="Clay tablets in Hattusa between 1240 BC and 1230 BC.", mood="tense", primary_year="1240 BC–1230 BC", date_label="1240 BC–1230 BC"),
        Scene(scene_id=4, chapter_title="Cyprus Copper Trade", narration_text="Smelting workshops on Cyprus struggled to ship bronze ingots between 1230 BC and 1220 BC as pirate vessels harassed merchant convoys.", visual_prompt="Ancient copper ingots in Cyprus between 1230 BC and 1220 BC.", mood="tense", primary_year="1230 BC–1220 BC", date_label="1230 BC–1220 BC"),
        Scene(scene_id=5, chapter_title="Ugarit Tablets", narration_text="Kiln-baked clay letters discovered at Ugarit warned of enemy ships sighted offshore between 1220 BC and 1210 BC before the port fell silent.", visual_prompt="Clay dispatch tablets from Ugarit between 1220 BC and 1210 BC.", mood="dramatic", primary_year="1220 BC–1210 BC", date_label="1220 BC–1210 BC"),
        Scene(
            scene_id=6,
            chapter_title="Sea Peoples' Invasion Timeline",
            narration_text=scene6_narration if scene6_narration is not None else default_s6_narration,
            visual_prompt=scene6_visual_prompt,
            mood="dramatic",
            primary_year=scene6_primary_year,
            date_label=scene6_date_label,
            evidence_bullets=scene6_evidence_bullets if scene6_evidence_bullets is not None else default_bullets,
        ),
        Scene(scene_id=7, chapter_title="Legacy of the Collapse", narration_text="After 1180 BC, Ramses III documented the aftermath of the Late Bronze Age Collapse as centralized palace bureaucracies gave way to Iron Age kingdoms that rebuilt literacy by 800 BC.", visual_prompt="Ancient ruins transitioning into Iron Age settlements.", mood="calm", primary_year="1180 BC+", date_label="1180 BC+"),
    ]
    channel_cfg, _ = load_channel_config(_REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    script = ScriptDocument(
        job_id="20261229_002_test",
        channel_id=channel_cfg.channel_id,
        title="The Late Bronze Age Collapse",
        language="en",
        target_duration_sec=240,
        scenes=scenes,
    )
    return bible, script, channel_cfg


def test_surgical_temporal_edit_mode_on_retry_excludes_poisoned_story_bible_facts() -> None:
    """Cambio 2: en el reintento 2 por `time_window_violation` + `chronological_discipline`,
    el LLM recibe el prompt quirúrgico con el borrador actual y los años exactos (`1180 BC`, `800 BC`)
    SIN reinyectar el Story Bible completo ni los hechos prohibidos de otras escenas.
    """
    bible, script, channel_cfg = _build_scene6_drift_fixture()
    captured_calls: list[dict[str, Any]] = []

    class _SurgicalMockLLM:
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            captured_calls.append(kwargs)
            call_num = len(captured_calls)
            if call_num == 1:
                # Intento 1: vuelve a emitir 1180 BC y 800 BC para disparar intento 2 (edición quirúrgica)
                return SimpleNamespace(
                    content=SceneRegenerationOutput(
                        narration_text=(
                            "Coastal garrisons braced for Sea Peoples fleets between 1237 BC and 1209 BC. "
                            "Merenptah held the Nile Delta against maritime raiders. "
                            "Later battles in 1180 BC and Iron Age shifts in 800 BC echoed across the sea."
                        )
                    ),
                    input_tokens=10,
                    output_tokens=10,
                    cost_usd=0.0,
                )
            # Intento 2 (edición quirúrgica): elimina 1180 BC y 800 BC conservando el resto
            return SimpleNamespace(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "Coastal garrisons braced for Sea Peoples fleets between 1237 BC and 1209 BC. "
                        "Merenptah held the Nile Delta against maritime raiders while coastal ports fortified their harbors."
                    )
                ),
                input_tokens=10,
                output_tokens=10,
                cost_usd=0.0,
            )

    result = _stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261229_002_surgical",
        script=script,
        story_bible=bible,
        story_bible_json=bible.model_dump_json(indent=2),
        channel_cfg=channel_cfg,
        prompts_root=_PROMPTS_DIR,
        provider=_SurgicalMockLLM(),
        track=lambda r: r,
        temperature=0.65,
        configured_max_tokens=1024,
    )

    assert len(captured_calls) == 2
    attempt2_system = str(captured_calls[1]["system"])
    attempt2_prompt = str(captured_calls[1]["prompt"])

    # El intento 2 usa modo edición quirúrgica: incluye borrador, ventana y años exactos a remover
    assert "SURGICAL TEMPORAL EDIT" in attempt2_system
    assert "1237 BC–1209 BC" in attempt2_system
    assert "1180 BC" in attempt2_system
    assert "800 BC" in attempt2_system
    assert "Merenptah held the Nile Delta against maritime raiders." in attempt2_system
    assert "1180 BC" in attempt2_prompt
    assert "800 BC" in attempt2_prompt

    # NO reinyecta el Story Bible completo ni hechos prohibidos de otras escenas
    assert "SENTINEL_FORBIDDEN_FACT_1180_800" not in attempt2_system
    assert "ALREADY_COVERED_DO_NOT_REPEAT" not in attempt2_system
    assert "RESERVED FOR LATER SCENES" not in attempt2_system

    # La escena reparada quedó limpia y aprobada
    assert "1180 BC" not in result.scenes[5].narration_text
    assert "800 BC" not in result.scenes[5].narration_text


def test_circuit_breaker_degrades_narrative_temporal_drift_to_warning_with_clean_visual_metadata(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cambio 3: si tras 3 reintentos (incluyendo edición quirúrgica) solo queda `time_window_violation`
    y `chaotic decade jumps` en `narration_text` con metadatos visuales limpios y coherentes,
    `_enforce_per_scene_story_bible_qa` NO aborta con `STORY_BIBLE_SCENE_QA_FAILED` y registra `WARNING`.
    """
    bible, script, channel_cfg = _build_scene6_drift_fixture()
    calls: list[dict[str, Any]] = []

    class _StubbornDriftLLM:
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "Coastal garrisons braced for Sea Peoples fleets between 1237 BC and 1209 BC. "
                        "Merenptah defended the Nile Delta while later battles in 1180 BC and recovery in 800 BC followed."
                    )
                ),
                input_tokens=10,
                output_tokens=10,
                cost_usd=0.0,
            )

    with caplog.at_level("WARNING"):
        result = _stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261229_002_cb_ok",
            script=script,
            story_bible=bible,
            story_bible_json=bible.model_dump_json(indent=2),
            channel_cfg=channel_cfg,
            prompts_root=_PROMPTS_DIR,
            provider=_StubbornDriftLLM(),
            track=lambda r: r,
            temperature=0.65,
            configured_max_tokens=1024,
        )

    assert len(calls) == 3
    # Intentos 2 y 3 usaron edición quirúrgica
    assert "SURGICAL TEMPORAL EDIT" in str(calls[1]["system"])
    assert "SURGICAL TEMPORAL EDIT" in str(calls[2]["system"])
    # Terminó sin excepción (exit code 0) y registró WARNING de circuit breaker
    assert len(result.scenes) == 7
    assert any(
        "circuit breaker activado" in rec.getMessage() and rec.levelname == "WARNING"
        for rec in caplog.records
    )


def test_circuit_breaker_keeps_hard_fail_when_visual_metadata_conflicts_or_perspective_fails() -> None:
    """Cambio 3 (caso negativo): si los metadatos visuales contradicen la ventana (ej. `evidence_bullets`
    con `800 BC`) o existe `PERSPECTIVE_VIOLATION`, sigue siendo HARD FAIL (`STORY_BIBLE_SCENE_QA_FAILED`).
    """
    bible, script_bad_meta, channel_cfg = _build_scene6_drift_fixture(
        scene6_evidence_bullets=[
            "Merenptah repelled coastal raiders along the Nile Delta by 1209 BC.",
            "Iron Age Greek cities rebuilt Mediterranean trade networks by 800 BC.",
        ]
    )

    class _StubbornDriftLLM:
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "Coastal garrisons braced for Sea Peoples fleets between 1237 BC and 1209 BC. "
                        "Later battles in 1180 BC and recovery in 800 BC echoed across the region."
                    )
                ),
                input_tokens=10,
                output_tokens=10,
                cost_usd=0.0,
            )

    with pytest.raises(SceneStoryBibleError, match="STORY_BIBLE_SCENE_QA_FAILED"):
        _stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261229_002_cb_bad_meta",
            script=script_bad_meta,
            story_bible=bible,
            story_bible_json=bible.model_dump_json(indent=2),
            channel_cfg=channel_cfg,
            prompts_root=_PROMPTS_DIR,
            provider=_StubbornDriftLLM(),
            track=lambda r: r,
            temperature=0.65,
            configured_max_tokens=1024,
        )

    # También mantiene HARD FAIL si hay PERSPECTIVE_VIOLATION aunque metadatos visuales estén limpios
    bible2, script_bad_persp, _ = _build_scene6_drift_fixture(
        scene6_narration=(
            "You can imagine Sea Peoples fleets striking between 1237 BC and 1209 BC, "
            "before 1180 BC battles and 800 BC recovery."
        )
    )

    class _StubbornPerspLLM:
        def generate(self, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                content=SceneRegenerationOutput(
                    narration_text=(
                        "You can see Sea Peoples fleets between 1237 BC and 1209 BC, "
                        "echoing through 1180 BC and 800 BC."
                    )
                ),
                input_tokens=10,
                output_tokens=10,
                cost_usd=0.0,
            )

    with pytest.raises(SceneStoryBibleError, match="PERSPECTIVE_VIOLATION"):
        _stage_script._enforce_per_scene_story_bible_qa(
            resolved_job_id="20261229_002_cb_bad_persp",
            script=script_bad_persp,
            story_bible=bible2,
            story_bible_json=bible2.model_dump_json(indent=2),
            channel_cfg=channel_cfg,
            prompts_root=_PROMPTS_DIR,
            provider=_StubbornPerspLLM(),
            track=lambda r: r,
            temperature=0.65,
            configured_max_tokens=1024,
        )
