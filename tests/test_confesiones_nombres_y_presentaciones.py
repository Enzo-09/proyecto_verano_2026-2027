"""Nombres prohibidos y presentación de personajes de `confesiones_venganza`, con los textos reales de `20270102_002`."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from src.confession_coherence import find_introduction_issues, find_unintroduced_characters, introduction_phrase
from src.confession_names import SUGGESTED_NAMES, BannedNameReplacer, confession_name_genders
from src.models import BlueprintBlock, CastBible, FactSheet, Scene, ScriptBlueprint, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import detect_configurable_banned_names
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "prompts"
CFG = load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]
BANNED = CFG.script.banned_names
stage_script = importlib.import_module("src.stages.01_script")

CAST = CastBible(
    protagonist_name="Carlos",
    protagonist_gender="M",
    narrator_gender="male",
    narrator_role="35 años, abogado y padre de un niño de 7 años",
    antagonist_name="María",
    antagonist_gender="F",
    antagonist_relation="esposa y madre del niño",
    supporting_characters=["Juan (hijo común, 7 años)"],
    core_asset_or_conflict="Infidelidad y prueba de ADN",
    scene_beats=["Bloque 2: Carlos cuida a Juan después del trabajo."],
)
UNINTRODUCED = (
    "¿Soy el malo por lo que hice con la verdad? María juró hasta el cielo que nuestro hijo era mío. Esa noche la enfrenté."
)
CV = "La rutina me agotaba. Trabajo en un bufete y vivo del papeleo. Me llamo Carlos y tengo treinta y cinco años. Nadie dormía bien."


def _names(**kwargs: str) -> BannedNameReplacer:
    return BannedNameReplacer(BANNED, **{"seed": "20270102_002", **kwargs})


# --- Nombres prohibidos -------------------------------------------------------------------------------


def test_cast_bible_gets_a_free_name_of_the_same_gender_everywhere() -> None:
    names = _names()
    cast = names.replace_in_model(CAST, genders=confession_name_genders(CAST))
    alias = names.aliases["juan"]
    assert alias in SUGGESTED_NAMES["M"]
    assert cast.supporting_characters == [f"{alias} (hijo común, 7 años)"]
    assert cast.scene_beats == [f"Bloque 2: Carlos cuida a {alias} después del trabajo."]
    assert (cast.protagonist_name, cast.antagonist_name) == ("Carlos", "María")
    assert detect_configurable_banned_names(cast.model_dump_json(), extra_names=BANNED) == []
    assert names.replace_in_model(cast) is cast, "Sin nombres prohibidos no cambia nada"


def test_scenes_reuse_the_cast_name_with_word_boundaries() -> None:
    names = _names()
    names.replace_in_model(CAST)
    alias = names.aliases["juan"]
    first, second = names.replace(['Mi hijo Juan, de 7 años, lloró. "Juan, ven", dijo ella.', "Juan Carlos y Juan Pérez son JUAN. Juanita no."])
    assert first == f'Mi hijo {alias}, de 7 años, lloró. "{alias}, ven", dijo ella.'
    assert second == f"{alias} y {alias} son {alias}. Juanita no."


def test_replacement_never_collides_with_another_character() -> None:
    pool = _names().suggestions()["M"]
    text = f"Mi hijo Juan conoce a {pool[0]} y a {pool[1]}."
    assert _names().replace([text]) == [f"Mi hijo {pool[2]} conoce a {pool[0]} y a {pool[1]}."]
    assert _names().replace(["Mi hijo Juan."], known_text=pool[0]) == [f"Mi hijo {pool[1]}."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mi amiga Elena Vásquez llamó.", "Mi amiga Elena llamó."),  # solo sobra el apellido
        ("Mi jefe Mateo Vance mintió.", "Mi jefe Mateo mintió."),
        ("Viajé a San Juan.", "Viajé a San Juan."),
        ("Trabajo en Consultoría JR.", "Trabajo en Consultoría JR."),  # una empresa la reescribe el LLM
    ],
)
def test_partial_and_non_person_matches(text: str, expected: str) -> None:
    assert _names().replace([text]) == [expected]


def test_declared_gender_wins_and_requested_names_are_kept() -> None:
    names = _names()
    names.replace(["Vance me mintió."], genders={"vance": "F"})
    assert names.aliases["vance"] in SUGGESTED_NAMES["F"]
    asked = _names(protected_text="Mi hermano Juan me robó la casa")
    assert asked.protected == ["Juan"] and asked.replace(["Mi hermano Juan."]) == ["Mi hermano Juan."]


def test_suggested_names_pass_the_channel_gate() -> None:
    pool = [name for names in SUGGESTED_NAMES.values() for name in names]
    assert detect_configurable_banned_names(", ".join(pool), extra_names=BANNED) == []
    variables = _names().prompt_variables()
    assert '"Juan"' in variables["banned_names"] and "Tomás" in variables["suggested_names"]


# --- Detección ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Ganaba bien para pagar la escuela de nuestro hijo, Mateo.",  # falsos positivos del job real
        "Ahorraba para el futuro de nuestro hijo, Mateo.",
        "Mi esposa María llegó tarde. Maria nunca fue derrochadora.",
    ],
)
def test_introduced_characters_are_not_reported(text: str) -> None:
    assert find_unintroduced_characters([text]) == []


def test_issues_point_to_the_exact_sentence() -> None:
    (missing,) = find_introduction_issues(UNINTRODUCED, cast_bible=CAST)
    assert UNINTRODUCED[missing.start : missing.end] == "María juró hasta el cielo que nuestro hijo era mío."
    assert missing.names == ("María",)
    (cv,) = find_introduction_issues(CV, cast_bible=CAST, prior_texts=["Mi esposa María mintió."])
    assert CV[cv.start : cv.end] == "Trabajo en un bufete y vivo del papeleo. Me llamo Carlos y tengo treinta y cinco años."


@pytest.mark.parametrize(
    ("relation", "phrase"),
    [
        ("esposa y madre del niño", "mi esposa María"),
        ("ex esposa", "mi ex esposa María"),
        ("hermana mayor, abogada", "mi hermana María"),
        ("hermana de mi esposa", None),
        ("amante de Valeria", None),
    ],
)
def test_introduction_phrase(relation: str, phrase: str | None) -> None:
    assert introduction_phrase("María", CAST.model_copy(update={"antagonist_relation": relation})) == phrase


# --- Reparación focalizada ----------------------------------------------------------------------------


class _LLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, system: str, operation: str = "", **_kw: object) -> LLMResponse:
        self.calls.append((operation, system))
        return LLMResponse(
            content=self.replies.pop(0), input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0
        )


def _repair(text: str, llm: _LLM, prior_texts: tuple[str, ...] = ()) -> str:
    return stage_script._repair_confession_introductions(
        text, job_id="j", scene_id=1, prior_texts=prior_texts, cast_bible=CAST, names=_names(), channel_cfg=CFG,
        prompts_root=PROMPTS, provider=llm, track=lambda r: r, temperature=0.7,
    )  # fmt: skip


def test_repair_rewrites_only_the_sentence_with_the_exact_error() -> None:
    llm = _LLM("Mi esposa María juró hasta el cielo que nuestro hijo era mío.")
    assert _repair(UNINTRODUCED, llm) == UNINTRODUCED.replace("María juró", "Mi esposa María juró")
    ((operation, system),) = llm.calls
    assert operation == "repair_introduction_scene_1"
    assert "personaje nombrado sin decir quién es: María" in system
    assert 'En vez de "María" escribe "mi esposa María".' in system
    assert "Esa noche la enfrenté" not in system and "{{" not in system and "[[" not in system


def test_cv_repair_gets_its_own_instructions() -> None:
    fixed = "En el bufete vivía del papeleo para pagar esa casa. A los 35 años no tenía otra cosa."
    llm = _LLM(fixed)
    assert _repair(CV, llm, ("Mi esposa María mintió.",)) == f"La rutina me agotaba. {fixed} Nadie dormía bien."
    assert "presentación de currículum" in llm.calls[0][1] and "Di quién es ese personaje" not in llm.calls[0][1]


@pytest.mark.parametrize(
    "bad",
    [
        "María juró hasta el cielo que nuestro hijo era mío.",
        "Mi [esposa] María juró hasta el cielo que nuestro hijo era mío.",
        "Mi esposa María y mi vecina Romina juraron hasta el cielo que nuestro hijo era mío.",
        'Mi esposa María juró: "nuestro hijo es tuyo", hasta el cielo.',
        "Mi esposa María.",
    ],
)
def test_bad_rewrites_are_discarded_after_two_attempts(bad: str) -> None:
    llm = _LLM(bad, bad)
    assert _repair(UNINTRODUCED, llm) == UNINTRODUCED
    assert len(llm.calls) == stage_script.MAX_CONFESSION_INTRODUCTION_REPAIR_ATTEMPTS == 2


def _script(*texts: str) -> ScriptDocument:
    return ScriptDocument(
        job_id="j", channel_id="confesiones_venganza_es", title="Una prueba lo cambió todo", language="es",
        target_duration_sec=600,
        scenes=[Scene(scene_id=i, narration_text=t, visual_prompt="casa", mood="tenso") for i, t in enumerate(texts, 1)],
    )  # fmt: skip


def _run_gate(monkeypatch: pytest.MonkeyPatch, llm: _LLM, *texts: str) -> ScriptDocument:
    """Gate real, aislando las categorías bajo prueba de las demás reglas de prosa."""
    real_gate = stage_script.run_script_console_qa_gate
    watched = {"banned_llm_name", *stage_script.INTRODUCTION_CATEGORIES}

    def _filtered(script: ScriptDocument, **kwargs: object):
        report = real_gate(script, **kwargs)
        report.findings[:] = [f for f in report.findings if f.category in watched]
        return report

    monkeypatch.setattr(stage_script, "run_script_console_qa_gate", _filtered)
    cast = _names().replace_in_model(CAST)
    blueprint = ScriptBlueprint(
        working_topic="t", era_and_setting="casa", core_angle="c", tone_profile="investigative_documentary",
        fact_sheet=FactSheet(entities=[], key_dates=[], confirmed_facts=[], disputed_or_unknown=[]), visual_anchors=["casa"],
        blocks=[BlueprintBlock(block_index=1, title="B", target_words=100, purpose="hook_paradox", beats=["La prueba"])],
        cast_bible=cast,
    )  # fmt: skip
    return stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="j", script=_script(*texts), channel_cfg=CFG, prompts_root=PROMPTS, provider=llm,
        track=lambda r: r, temperature=0.7, configured_max_tokens=2000, blueprint=blueprint, test_mode=True,
    )  # fmt: skip


def test_final_gate_survives_the_three_failures_of_the_real_job(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _LLM(
        "Mi esposa María juró hasta el cielo que nuestro hijo era mío.",
        "En el bufete vivía del papeleo para pagar esa casa. A los 35 años no tenía otra cosa.",
    )
    fixed = _run_gate(monkeypatch, llm, UNINTRODUCED, f"{CV} Mi hijo Juan me esperaba.")
    first, second = (scene.narration_text for scene in fixed.scenes)
    assert "Mi esposa María juró" in first and "Me llamo" not in second and not re.search(r"\bJuan\b", second)
    assert [operation for operation, _ in llm.calls] == ["repair_introduction_scene_1", "repair_introduction_scene_2"]


def test_final_gate_still_aborts_when_the_repair_never_works(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _LLM(*["María juró hasta el cielo que nuestro hijo era mío."] * 9)
    with pytest.raises(RuntimeError, match="confession_unintroduced_character"):
        _run_gate(monkeypatch, llm, UNINTRODUCED, "Esa noche no dormí.")
    assert {operation for operation, _ in llm.calls} == {"repair_introduction_scene_1"}


# --- Prompts ------------------------------------------------------------------------------------------


def test_prompts_prevent_the_three_failures() -> None:
    def _read(name: str) -> str:
        return (PROMPTS / name).read_text(encoding="utf-8")

    writer = _read("01b_block_writer_confesiones_venganza.md")
    for name in ("01a_outline_confesiones_venganza.md", "01_cast_bible_confesiones_venganza.md"):
        assert "{{banned_names}}" in _read(name) and "{{suggested_names}}" in _read(name)
    assert "incluye su relación en la misma oración" in writer and "nombre + edad + profesión" in writer
    for text in (writer, _read("es/oral_style_directive_confesiones_venganza.md"), _read("01f_script_preflight_qa_confesiones_venganza.md")):
        assert all(example in text for example in ("`35 años`", "`3:00 a.m.`", "`$250,000`"))


@pytest.fixture
def _stop() -> type[BaseException]:
    return type("_Stop", (BaseException,), {})


def test_block_is_repaired_right_after_being_written(tmp_path: Path, _stop: type[BaseException]) -> None:
    """Paso 2 real, con un blueprint reanudado que todavía trae "Juan": corrige antes de escribir la Escena 2."""
    from src.models import save_json_model

    blocks = [
        BlueprintBlock(block_index=i, title=f"Parte {i}", target_words=60, purpose="setting_scene", beats=[f"Hecho {i}"])
        for i in range(1, 7)
    ]
    blueprint = ScriptBlueprint(
        working_topic="Una prueba lo cambió todo", era_and_setting="casa", core_angle="c", tone_profile="investigative_documentary",
        fact_sheet=FactSheet(entities=[], key_dates=[], confirmed_facts=["Hay una prueba"], disputed_or_unknown=[]),
        visual_anchors=["casa"], blocks=blocks, cast_bible=CAST,
    )  # fmt: skip
    save_json_model(blueprint, tmp_path / "02a_blueprint.json")
    operations: list[str] = []
    writer_prompts: list[str] = []
    replies: dict[str, Callable[[], str]] = {
        "repair_introduction_scene_1": lambda: "Mi esposa María juró hasta el cielo que nuestro hijo era mío."
    }

    class _Writer:
        def generate(self, *, system: str, operation: str = "", json_schema: type | None = None, **_kw: object) -> LLMResponse:
            operations.append(operation)
            if operation == "generate_scene_2":
                raise _stop
            if operation in replies:
                content: object = replies[operation]()
            else:
                writer_prompts.append(system)
                assert json_schema is not None
                content = json_schema(
                    narration_text=UNINTRODUCED + ' "No voy a mentir por Juan", le dije.',
                    updated_rolling_summary="María jura que Juan es mi hijo.",
                    updated_active_props_and_setting="La casa.",
                )
            return LLMResponse(content=content, input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0)

    with pytest.raises(_stop):
        stage_script._run_original_three_step_pipeline(
            resolved_job_id="20270102_002", channel_cfg=CFG, job_run_cfg=None, test_mode=False, force=False,
            source_path=tmp_path / "01_source.json", historical_card_path=tmp_path / "02a_historical_card.json",
            blueprint_path=tmp_path / "02a_blueprint.json", blocks_progress_path=tmp_path / "02a_blocks_progress.json",
            qa_report_path=tmp_path / "02b_script_qa.json", prompts_root=PROMPTS, db_path=tmp_path / "t.db",
            provider=_Writer(), track=lambda r: r, temperature=0.7, configured_max_tokens=6000,
        )  # fmt: skip
    assert operations[-2:] == ["repair_introduction_scene_1", "generate_scene_2"]
    saved = (tmp_path / "02a_blocks_progress.json").read_text(encoding="utf-8")
    assert "Mi esposa María juró" in saved and not re.search(r"\bJuan\b", saved)
    for name in ("02a_cast_bible.json", "02a_blueprint.json"):
        assert not re.search(r"\bJuan\b", (tmp_path / name).read_text(encoding="utf-8"))
    assert "Juan (hijo" not in writer_prompts[0]
