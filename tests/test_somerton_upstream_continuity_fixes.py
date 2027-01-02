"""Tests para las correcciones upstream del caso Somerton Man (`20261227_007`).

Cubre:
1. Particionamiento exclusivo de hechos en Story Bible / Outline y fusión de escenas
   consecutivas con mismo año eje + subtema principal.
2. Validación gramatical de `chapter_title` (bloqueo de artefactos como `"1978: Passed Record"`).
3. Bloques separados `THIS SCENE ONLY (must cover)` y `ALREADY COVERED IN SCENES 1..N-1`
   + verificación de prompts actualizados.
4. Disciplina cronológica intra-escena (bloqueo de `"Simultaneously"` entre años distintos
   y saltos caóticos multi-década en escenas no finales, eximiendo la escena final).
5. Integridad intacta de `SCENE_CONTINUITY_OR_RESTART_ERROR` + reintento localizado de escena N.
6. Ajuste menor de `mixed_language` para títulos literarios/préstamos propios con diacríticos
   como `Rubáiyát` sin relajar detección real de español/portugués.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from src.models import (
    AudioConfig,
    BlueprintBlock,
    ChannelConfig,
    FactPack,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    LLMConfig,
    PackagingConfig,
    Scene,
    SceneRegenerationOutput,
    ScriptBlueprint,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    VisualConfig,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_intra_scene_chronological_chaos,
    detect_mixed_language,
    detect_scene_continuity_or_restart,
    detect_simultaneity_across_different_years,
    detect_unbalanced_quotes,
    detect_unverified_quotes_against_fact_pack,
    extract_chronological_years,
    is_unnatural_or_ungrammatical_chapter_title,
    run_script_console_qa_gate,
)

stage_script = importlib.import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_archive_channel() -> ChannelConfig:
    return ChannelConfig(
        channel_id="horror_nosleep_en",
        name="Uncharted Files",
        channel_mode="archive_documentary",
        language="en",
        niche="historical mysteries",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="mock", model="mock"),
        tts=TTSConfig(voice="af_heart"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1920x1080", image_provider="none"),
        packaging=PackagingConfig(thumbnail_template="dark_mystery", brand_colors=["#111111"]),
    )


def _make_somerton_fact_sheet() -> FactSheet:
    return FactSheet(
        canonical_subject="The Somerton Man",
        real_year="1948",
        real_location="Somerton Park, Adelaide, South Australia",
        key_people=["Detective Don O'Doherty", "Thomas Erskine Cleland", "Derek Abbott"],
        entities=[
            FactSheetEntity(name="Somerton Park", type="place", verified_role_or_detail="Beach"),
            FactSheetEntity(name="Department of Defence", type="institution", verified_role_or_detail="Cryptographers"),
        ],
        verified_timeline=[
            FactSheetDate(date="1948-12-01", event="Body of Somerton Man discovered on beach"),
            FactSheetDate(date="1949-01-14", event="Adelaide railway station suitcase found with removed label"),
            FactSheetDate(date="1959", event="Witnesses report seeing a man carrying another on beach"),
            FactSheetDate(date="1978", event="Department of Defence cryptographers analysed the handwritten text"),
            FactSheetDate(date="2022-07-26", event="University of Adelaide professor Derek Abbott investigates DNA"),
        ],
        confirmed_facts=[
            "A scrap of paper with 'Tamám Shud' was found in the fob pocket of the man's trousers.",
            "In 1978, Department of Defence cryptographers analysed the handwritten text.",
        ],
    )


def test_disjoint_fact_plan_blocks_reworded_duplicate_tamam_shud_across_scenes() -> None:
    fs = _make_somerton_fact_sheet()
    blocks = [
        BlueprintBlock(
            block_index=1,
            title="The Mysterious Body on the Beach",
            target_words=220,
            purpose="hook_paradox",
            beats=["On 1 December 1948, a body was discovered on Somerton Park beach."],
            exclusive_facts=["The Somerton Man was found on 1 December 1948 on Somerton Park beach."],
        ),
        BlueprintBlock(
            block_index=2,
            title="A Scrap of Paper with Tamam Shud",
            target_words=220,
            purpose="turning_point",
            beats=["A scrap of paper with Tamám Shud was found in the fob pocket."],
            exclusive_facts=[
                "A scrap of paper with 'Tamám Shud' was found in the fob pocket of the man's trousers."
            ],
        ),
        BlueprintBlock(
            block_index=3,
            title="1978 Cryptographic Analysis",
            target_words=220,
            purpose="aftermath",
            beats=["In 1978, Department of Defence cryptographers analyzed the handwriting."],
            exclusive_facts=[
                "Around the same time as the inquest, a tiny piece of rolled-up paper with the words 'Tamám Shud' printed on it was found in a fob pocket sewn within the dead man's trouser pocket."
            ],
        ),
    ]

    plan = stage_script.build_disjoint_scene_fact_plan(blocks, None, fs)
    tamam_owners = [
        idx
        for idx, entry in plan.items()
        if any("tamám shud" in f.lower() for f in entry["assigned_facts"])
    ]
    assert len(tamam_owners) == 1


def test_sanitize_blueprint_blocks_merges_consecutive_same_year_and_subtopic() -> None:
    fs = _make_somerton_fact_sheet()
    bp = ScriptBlueprint(
        working_topic="The Somerton Man",
        era_and_setting="1948, Adelaide, South Australia",
        core_angle="Investigate the unidentified body found on Somerton Park beach.",
        tone_profile="investigative_documentary",
        fact_sheet=fs,
        visual_anchors=["Somerton Park beach in 1948"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="1948 Beach Discovery",
                target_words=220,
                purpose="hook_paradox",
                beats=["Body discovered on Somerton Park beach in December 1948."],
                exclusive_facts=["Body found on December 1, 1948."],
            ),
            BlueprintBlock(
                block_index=2,
                title="1978 Cryptographic Analysis",
                target_words=220,
                purpose="aftermath",
                beats=["In 1978, Department of Defence cryptographers analyzed the handwritten code."],
                exclusive_facts=["In 1978, cryptographers examined the handwritten text."],
            ),
            BlueprintBlock(
                block_index=3,
                title="1978: Passed Record",
                target_words=220,
                purpose="aftermath",
                beats=["In 1978, Department of Defence cryptographers studied the handwritten cipher sequence."],
                exclusive_facts=["In 1978, Stuart Littlemore asked cryptographers to inspect the code."],
            ),
            BlueprintBlock(
                block_index=4,
                title="2022 DNA Genealogy",
                target_words=220,
                purpose="reflection_outro",
                beats=["In 2022, Derek Abbott used genetic genealogy on hair DNA."],
                exclusive_facts=["Derek Abbott investigated hair DNA in 2022."],
            ),
        ],
    )

    sanitized = stage_script.sanitize_blueprint_blocks(bp)
    assert len(sanitized.blocks) == 3
    assert [b.block_index for b in sanitized.blocks] == [1, 2, 3]
    # El título gramatical de la escena 2 se conserva frente al artefacto "1978: Passed Record"
    assert sanitized.blocks[1].title == "1978 Cryptographic Analysis"
    assert any("Stuart Littlemore" in f for f in sanitized.blocks[1].exclusive_facts)


def test_story_bible_matches_milestones_by_content_and_filters_truncated_entries() -> None:
    fs = _make_somerton_fact_sheet()
    fp = FactPack(
        topic="The Somerton Man",
        verified_summary="The Somerton Man was found on Somerton Park beach in 1948.",
        verified_timeline=[
            FactSheetDate(
                date="2022-07-26",
                event="On 26 July 2022, University of Adelaide professor Derek Abbott, in association with genealogist Colleen M.",
            ),
            FactSheetDate(date="1948-12-01", event="Body of Somerton Man discovered on beach"),
            FactSheetDate(date="1978", event="Department of Defence cryptographers analysed the handwritten text"),
        ],
        verified_entities=["The Somerton Man", "Derek Abbott"],
        key_facts=["Body discovered on December 1, 1948."],
    )
    bp = ScriptBlueprint(
        working_topic="The Somerton Man",
        era_and_setting="1948, Adelaide, South Australia",
        core_angle="Investigate the unidentified body found on Somerton Park beach.",
        tone_profile="investigative_documentary",
        fact_sheet=fs,
        visual_anchors=["Somerton Park beach in 1948"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="1948 Beach Discovery",
                target_words=220,
                purpose="hook_paradox",
                beats=["Body discovered on Somerton Park beach on December 1, 1948."],
            ),
            BlueprintBlock(
                block_index=2,
                title="1978 Cryptographic Analysis",
                target_words=220,
                purpose="aftermath",
                beats=["In 1978, Department of Defence cryptographers analysed the handwritten text."],
            ),
        ],
    )

    sb = stage_script.build_story_bible_from_blueprint(bp, fact_pack=fp)
    # Ningún hito truncado tipo "Colleen M." debe colarse
    assert all("Colleen M." not in tl.event for tl in sb.verified_timeline)
    # Scene 2 (1978) debe emparejarse con el hito de 1978, no con 1949 por zip ciego
    assert sb.scene_outline[1].primary_milestone_date == "1978"


def test_chapter_title_validation_blocks_passed_record_artifact() -> None:
    assert is_unnatural_or_ungrammatical_chapter_title("1978: Passed Record") is not None
    assert is_unnatural_or_ungrammatical_chapter_title("1978 Passed Record") is not None
    assert is_unnatural_or_ungrammatical_chapter_title("Passed Record") is not None
    assert is_unnatural_or_ungrammatical_chapter_title("1978 Cryptographic Analysis") is None
    assert is_unnatural_or_ungrammatical_chapter_title("The Coroner Inquest") is None

    derived = stage_script.derive_chapter_title_from_narration(
        "Years passed, and the case remained open with no resolution in 1978.",
        scene_id=8,
        total_scenes=9,
        existing_title="1978: Passed Record",
        used_titles={"Events of 1978"},
    )
    assert "Passed Record" not in derived
    assert is_unnatural_or_ungrammatical_chapter_title(derived) is None


def test_simultaneity_across_different_years_and_intra_scene_chronological_chaos() -> None:
    somerton_scene_8_like = (
        "In 1978, following a request from ABC Television journalist Stuart Littlemore, "
        "Department of Defence cryptographers analyzed the handwritten text. "
        "The phrase was believed by some to be a coded message. "
        "Simultaneously, around the time Thomas Erskine Cleland conducted his initial inquest in December 1948, "
        "meticulous examination revealed a tiny piece of paper bearing Tamám Shud."
    )
    sim_hits = detect_simultaneity_across_different_years(somerton_scene_8_like)
    assert sim_hits
    assert "1978" in sim_hits[0] and "1948" in sim_hits[0]

    # Mismo año con "Simultaneously" sí es válido
    same_year_ok = (
        "In December 1948, detectives canvassed Adelaide hotels. "
        "Simultaneously, in December 1948, Cleland examined the clothing labels."
    )
    assert detect_simultaneity_across_different_years(same_year_ok) == []

    # Saltos caóticos 1978 -> 1948 -> 2022 -> 1959 en escena no final -> bloqueado
    chaotic_scene = (
        "In 1978, cryptographers examined the code from December 1948. "
        "Later in 2022, Derek Abbott ran genetic genealogy tests. "
        "A separate witness report from 1959 described a man carried on Somerton Park beach."
    )
    chaos_hits = detect_intra_scene_chronological_chaos(chaotic_scene, is_final_scene=False)
    assert chaos_hits
    # La escena final de cierre/legado sí puede sintetizar el arco histórico
    assert detect_intra_scene_chronological_chaos(chaotic_scene, is_final_scene=True) == []


def test_mixed_language_ignores_isolated_literary_diacritics_like_rubaiyat() -> None:
    text = (
        "A member of the public brought forward a 1941 edition of Edward FitzGerald's "
        "translation of The Rubáiyát, quoting Tamám Shud from Omar Khayyám."
    )
    assert detect_mixed_language(text, expected_language="en") == []
    # Palabras reales en español siguen detectándose
    assert "farol" in detect_mixed_language("Under the farol light in the fog.", expected_language="en")
    assert any(tok.lower() == "mañana" for tok in detect_mixed_language("Mañana they returned to the station.", expected_language="en"))


def test_continuity_gate_remains_strict_and_localized_retry_injects_scope_and_covered_facts() -> None:
    channel_cfg = _make_archive_channel()
    scene_7 = (
        "In 1978, Department of Defence cryptographers analyzed handwriting samples from the Somerton Man case. "
        "They examined the Tamám Shud scrap found in December 1948 and noted the analysis yielded no definitive breakthrough. "
        "A separate witness account from 1959 described a man being carried along Somerton Park beach."
    )
    scene_8_loop = (
        "In 1978, Department of Defence cryptographers were brought in to analyze the handwritten text on the Tamám Shud scrap. "
        "The cryptographers' analysis yielded no definitive decryption of the December 1948 fragment. "
        "In 1959, witness accounts described a man carrying another person near Somerton Park beach."
    )
    # El QA gate SCENE_CONTINUITY_OR_RESTART_ERROR sigue intacto y detecta el bucle
    issues = detect_scene_continuity_or_restart([scene_7, scene_8_loop], threshold=0.25)
    assert any(ci.scene_index == 2 for ci in issues)

    repaired_scene_8 = (
        "Decades after the inquest closed, retired detective Gerry Feltus compiled surviving police dossiers in 2004 "
        "and examined whether the letter sequence represented initials of English words rather than a military cipher. "
        "Archivists cross-checked post-war railway ledgers and shipping manifests without finding any matching passenger."
    )
    script = ScriptDocument(
        job_id="20261227_007_test",
        channel_id=channel_cfg.channel_id,
        title="The Somerton Man",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(scene_id=1, chapter_title="1978 Cryptographic Analysis", narration_text=scene_7, visual_prompt="Archive", mood="somber"),
            Scene(scene_id=2, chapter_title="2004 Archival Reassessment", narration_text=scene_8_loop, visual_prompt="Dossier", mood="reflective"),
        ],
    )
    # El gate solo admite personas declaradas en la ficha; figurar en los beats del blueprint no alcanza
    fact_sheet = _make_somerton_fact_sheet()
    fact_sheet = fact_sheet.model_copy(update={"key_people": [*fact_sheet.key_people, "Gerry Feltus"]})
    bp = ScriptBlueprint(
        working_topic="The Somerton Man",
        era_and_setting="1948, Adelaide, South Australia",
        core_angle="Investigate the Somerton Man.",
        tone_profile="investigative_documentary",
        fact_sheet=fact_sheet,
        visual_anchors=["Archive"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="1978 Cryptographic Analysis",
                target_words=180,
                purpose="aftermath",
                beats=["1978 Department of Defence cryptographic analysis."],
                exclusive_facts=["In 1978, Department of Defence cryptographers analyzed the text."],
            ),
            BlueprintBlock(
                block_index=2,
                title="2004 Archival Reassessment",
                target_words=180,
                purpose="reflection_outro",
                beats=["In 2004, retired detective Gerry Feltus reviewed surviving police dossiers."],
                exclusive_facts=["Gerry Feltus examined whether the sequence represented English word initials."],
            ),
        ],
    )

    captured: list[str] = []

    class _MockRepairLLM(LLMProvider):
        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            captured.append(system)
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=repaired_scene_8),
                model="mock",
                input_tokens=100,
                output_tokens=100,
                estimated_cost_usd=0.0,
            )

    repaired = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261227_007_test",
        script=script,
        channel_cfg=channel_cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=_MockRepairLLM(),
        track=lambda r: r,
        temperature=0.5,
        configured_max_tokens=1024,
        blueprint=bp,
    )
    assert len(captured) == 1
    assert "THIS SCENE ONLY (must cover):" in captured[0]
    assert "ALREADY COVERED IN SCENES 1..1 (DO NOT RE-INTRODUCE OR RE-EXPLAIN):" in captured[0]
    assert "SCENE_CONTINUITY_OR_RESTART_ERROR" in captured[0]
    assert repaired.scenes[1].narration_text == repaired_scene_8

    final_report = run_script_console_qa_gate(repaired, channel_cfg=channel_cfg)
    assert not any(e.category == "scene_continuity_or_restart" for e in final_report.errors)


def test_chronological_discipline_ignores_laundry_codes_identifiers_and_biographical_context() -> None:
    # Caso exacto de 20261227_007 (Somerton Man): 1948 + marca 1171/7 + born in 1905 + edición de libro
    somerton_scene_1_para = (
        "On December 1, 1948, an unidentified man was found on Somerton Park beach in Adelaide. "
        "Inside his suitcase, detectives logged the dry-cleaning mark 1171/7 alongside tags 4393/7 and 3053/7, "
        "plus a 1941 edition of The Rubáiyát, originally published in 1859. "
        "Decades later, genetic research linked the case to Carl Webb, born in 1905."
    )
    assert detect_intra_scene_chronological_chaos(somerton_scene_1_para, is_final_scene=False) == []
    assert extract_chronological_years(somerton_scene_1_para, exclude_contextual_mentions=True) == [1948]

    # Códigos, horarios, identificadores y números < 1500 sin contexto temporal no son años
    non_year_codes = (
        "Detectives checked ticket 1948, room 1905, flight 1492, code #1171, "
        "time 19:05, mark 1171, label 1234-5, and $1850 on 1905 King Street."
    )
    assert extract_chronological_years(non_year_codes, exclude_contextual_mentions=True) == []

    # Números < 1500 CON contexto temporal explícito sí se reconocen como años
    medieval_text = "In 1171, chroniclers recorded the charter, and by 1181 AD construction resumed."
    assert extract_chronological_years(medieval_text, exclude_contextual_mentions=False) == [1171, 1181]


def test_unverified_quote_handles_apostrophes_multiple_short_labels_typographic_and_unbalanced_quotes() -> None:
    fp = FactPack(
        topic="Somerton Man",
        source_title="Somerton Man",
        verified_summary=(
            "The Somerton Man was an unidentified man found dead on 1 December 1948 on Somerton Park beach "
            "in Adelaide. Investigators found a suitcase with T. Keane and Kean on a tie and laundry bag, "
            "dry-cleaning marks 1171/7, and a scrap reading Tamám Shud."
        ),
        verified_entities=["Somerton Man", "T. Keane", "Kean", "Adelaide", "Somerton Park"],
        key_facts=[
            "Suitcase contained items marked T. Keane, Kean, and laundry mark 1171/7.",
            "A scrap of paper reading Tamám Shud was found in a hidden trousers pocket.",
        ],
        verified_quotes=[],
    )

    # Caso exacto de 20261227_007: apóstrofes posesivos + múltiples etiquetas cortas entrecomilladas
    # (sin exigir comillas literales en fact_pack y sin emparejar el texto del medio como cita)
    valid_sentence = (
        'In December 1948, the man\'s suitcase had "T. Keane" printed on a tie and laundry bag, '
        'along with "1171/7" and "Kean", while the trousers\' pocket held "Tamám Shud".'
    )
    assert detect_unverified_quotes_against_fact_pack(valid_sentence, fp) == []

    # Comillas tipográficas (“ ”) y apóstrofes tipográficos (’) normalizados antes de parsear
    typographic_sentence = (
        "The man’s suitcase had “T. Keane” printed on a tie and laundry bag, along with “1171/7”."
    )
    assert detect_unverified_quotes_against_fact_pack(typographic_sentence, fp) == []

    # Comillas dobles impares: reporta `unbalanced_quote` específico en vez de acusar el texto del medio
    unbalanced_sentence = (
        'The suitcase had "T. Keane printed on a tie and laundry bag, along with "1171/7".'
    )
    unbalanced_hits = detect_unverified_quotes_against_fact_pack(unbalanced_sentence, fp)
    assert len(unbalanced_hits) == 1
    assert unbalanced_hits[0].startswith("unbalanced_quote:")
    assert "printed on a tie and laundry bag" not in unbalanced_hits[0]
    assert detect_unbalanced_quotes(unbalanced_sentence)

    # Citas directas largas realmente inventadas y códigos/etiquetas inventados siguen bloqueándose
    invented_quote = (
        'A witness allegedly declared, "He arrived on the midnight train carrying a secret briefcase from Moscow."'
    )
    assert detect_unverified_quotes_against_fact_pack(invented_quote, fp)

    invented_code = 'The suitcase had the laundry mark "9999/9" printed on a tie.'
    assert detect_unverified_quotes_against_fact_pack(invented_code, fp) == ["9999/9"]
