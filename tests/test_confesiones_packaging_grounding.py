"""Packaging de `confesiones_venganza` anclado a `02_script.json`: títulos completos, sin temas ajenos al guion.

El caso de referencia es real: un guion sobre un estudio contable terminó con títulos de divorcio y la miniatura
"VENDÍ LA CASA SIN AVISARLE A NADIE", copiados de los ejemplos del prompt.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from src.db import init_db
from src.metadata_gen import (
    CONFESIONES_MAX_VALIDATION_RETRIES,
    PackageMetadataLLMOutput,
    generate_metadata,
    normalize_thumbnail_hooks,
    validate_confesiones_description,
    validate_thumbnail_hook,
    validate_titles_individually,
)
from src.models import AudioManifest, Scene, SceneTiming, ScriptDocument, save_json_model
from src.packaging_grounding import (
    ScriptFacts,
    detect_incomplete_phrase,
    extract_script_facts,
    find_ungrounded_themes,
    grounding_errors,
    script_facts_prompt_vars,
    script_hook_candidates,
    script_title_candidates,
)
from src.providers.llm import LLMResponse
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
MODE = "confesiones_venganza"
CHANNEL = "confesiones_venganza_es"
PROMPTS = REPO_ROOT / "prompts" / "es"

OFFICE_TITLE = (
    "Mi jefe me humilló en la reunión anual: «Eres completamente reemplazable». "
    "Renuncié esa misma tarde y los tres clientes principales se fueron conmigo"
)
# Como el guion real, menciona al pasar "casa", "esposa", "vender" y el despido del jefe: ninguno es el conflicto.
OFFICE_SCENES = (
    "¿Soy el malo por renunciar después de que mi jefe me llamó reemplazable frente a todo el equipo? "
    "Carlos Sánchez golpeó la mesa y dijo: «Eres completamente reemplazable». Esa misma tarde renuncié.",
    "Trabajé en el estudio contable casi diez años. Vivo en un barrio de casas antiguas. "
    "Mi casa también es antigua; mi abuelo la construyó. Yo llevaba las cuentas de los tres clientes principales.",
    "Carlos me gritó durante el almuerzo de empleados. Guardé los balances y los contratos firmados.",
    "Programé un mensaje para los tres clientes principales y les avisé que abría mi propia consultoría.",
    "Primera actualización, una semana después: los tres clientes se fueron conmigo y el estudio perdió el 60% de sus "
    "ingresos. Varios inversionistas tuvieron que vender sus participaciones. Terminó con el despido formal de Carlos.",
    "«¡Qué suerte tienes!», me dijo mi esposa al verme llegar a casa. Mi trabajo valía más que su desprecio.",
)

GOOD_TITLES = [
    "MI JEFE ME LLAMÓ REEMPLAZABLE FRENTE AL EQUIPO… RENUNCIÉ Y TRES CLIENTES SE FUERON CONMIGO",
    "Mi jefe me llamó reemplazable frente a todo el equipo. Esa tarde renuncié y perdió tres clientes.",
    "MI JEFE ME GRITÓ FRENTE A LOS EMPLEADOS… SUS TRES CLIENTES PRINCIPALES SE FUERON CONMIGO",
    "Mi jefe dijo que yo era reemplazable. El estudio contable perdió el 60% de sus ingresos.",
    "¿Soy el malo por renunciar y llevarme a los clientes después de que mi jefe me humilló?",
]
GOOD_HOOKS = ["ME LLAMÓ REEMPLAZABLE Y PERDIÓ CLIENTES", "RENUNCIÉ ESA MISMA TARDE", "SUS CLIENTES SE FUERON CONMIGO"]
GOOD_DESCRIPTION = (
    "Durante casi diez años llevé las cuentas más importantes de un estudio contable, hasta que mi jefe me humilló.\n\n"
    "No discutí: guardé los contratos, hablé con los clientes y tomé una decisión.\n\n"
    "¿Crees que exageré o hice lo correcto? Te leo en los comentarios.\n\n"
    "Aviso: historia de ficción inspirada en relatos estilo Reddit.\n\n"
    "#HistoriasDeReddit #Karma #Jefes"
)
# Salida real del job afectado
HALLUCINATED_TITLES = [
    "ME DIVORCIÉ EN SECRETO Y VENDÍ TODO… CUANDO ME DESPIDIERON, ME ECHARON DE LA CASA QUE YO PAGABA",
    "Mi jefe me humilló y me echó de mi casa... ¿Exageré o hice lo correcto?",
    "MI ESPOSA CREYÓ QUE ESTABA DE VIAJE Y METIÓ A OTRO A MI CASA… LO QUE NO SABÍA ES QUE YO YA HABÍA",
    "ME HUMILLÓ Y ME ECHÓ DE LA CASA QUE ME COSTÉ TODO UN VIEJO ESTUDIO CONTABLE... ¿EXAGERÉ O AGUANTARÉ?",
    "Heredé una fortuna el día de mi boda. Mi esposo pidió el divorcio y vendí la casa sin avisar.",
]


def _script(title: str = OFFICE_TITLE, scenes: tuple[str, ...] = OFFICE_SCENES) -> ScriptDocument:
    return ScriptDocument(
        job_id="job_pkg",
        channel_id=CHANNEL,
        title=title,
        language="es",
        target_duration_sec=600,
        scenes=[
            Scene(scene_id=i, chapter_title=f"Parte {i}", narration_text=text, visual_prompt="oficina", mood="tenso")
            for i, text in enumerate(scenes, start=1)
        ],
    )


@pytest.fixture(scope="module")
def facts() -> ScriptFacts:
    return extract_script_facts(_script())


@pytest.fixture(scope="module")
def cfg() -> Any:
    return load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0]


# --- 1. Títulos truncados -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "MI JEFE ME HUMILLÓ… LO QUE NO SABÍA ES QUE YO YA HABÍA",
        "Mi jefe me humilló frente a todos y entonces decidí que",
        "MI JEFE ME HUMILLÓ EN LA REUNIÓN Y",
        "Renuncié esa misma tarde por culpa de",
        "TODO EMPEZÓ EL DÍA QUE CONOCÍ A LA…",
        "Mi jefe se rió cuando",
        "Mi jefe me humilló: «Eres completamente",
        "¿Soy el malo por renunciar después de la reunión",
        "Mi jefe me humilló,",
    ],
)
def test_truncated_titles_are_rejected(text: str, cfg: Any) -> None:
    assert detect_incomplete_phrase(text)
    errors = validate_titles_individually(["", "", text], cfg)
    assert any("incompleto" in e for e in errors[2])


@pytest.mark.parametrize("text", [*GOOD_TITLES, "Yo ya sabía por qué", "NUNCA PENSÓ EN MÍ", "ME ENTREGÓ EL SOBRE"])
def test_complete_phrases_are_accepted(text: str) -> None:
    assert detect_incomplete_phrase(text) is None


@pytest.mark.parametrize(
    "title",
    [
        "ERES REEMPLAZABLE Y TE HUMILLARON… ¿Crees que hice lo correcto al salirse con la suya?",
        "El jefe humilló a un empleado frente a todo el equipo. Los clientes se fueron esa tarde.",
        "ME HUMILLÓ EN EL ESTUDIO QUE ME COSTÉ… RENUNCIÉ Y LOS CLIENTES SE FUERON CONMIGO",
    ],
)
def test_broken_or_impersonal_titles_are_rejected(title: str, facts: ScriptFacts, cfg: Any) -> None:
    assert validate_titles_individually(["", "", title], cfg, script_facts=facts)


def test_title_over_the_limit_is_rejected_instead_of_cut(cfg: Any) -> None:
    long_title = "MI JEFE ME HUMILLÓ FRENTE A TODOS… " + "RENUNCIÉ Y SUS CLIENTES SE FUERON CONMIGO " * 2
    assert len(long_title) > 100
    assert any("excede el máximo" in e for e in validate_titles_individually([long_title], cfg)[0])


# --- 2. Temas fuera del guion -------------------------------------------------------------------------


@pytest.mark.parametrize("title", HALLUCINATED_TITLES)
def test_hallucinated_titles_are_rejected_for_the_office_script(title: str, facts: ScriptFacts, cfg: Any) -> None:
    errors = validate_titles_individually(["", "", title], cfg, script_facts=facts)
    assert any("no existen en el guion" in e for e in errors[2])


def test_titles_about_the_real_conflict_pass(facts: ScriptFacts, cfg: Any) -> None:
    assert validate_titles_individually(GOOD_TITLES, cfg, script_facts=facts) == {}


@pytest.mark.parametrize(
    "text",
    [
        "VENDÍ LA CASA SIN AVISARLE A NADIE",
        "ME DIVORCIÉ EN SECRETO",
        "MI ESPOSA ME TRAICIONÓ",
        "ME DESPIDIERON ESA MISMA TARDE",
        "ME ECHARON DE MI CASA",
        "#Infidelidad",
        "#MiBoda",
    ],
)
def test_passing_mentions_in_the_script_do_not_justify_a_theme(text: str, facts: ScriptFacts) -> None:
    assert find_ungrounded_themes(text, facts)


@pytest.mark.parametrize(
    "text", ["MI JEFE ME HUMILLÓ EN LA REUNIÓN", "Casi diez años en el estudio", "El despido de mi jefe", "Me despedí"]
)
def test_real_facts_and_lookalike_words_are_not_flagged(text: str, facts: ScriptFacts) -> None:
    assert find_ungrounded_themes(text, facts) == []


def test_the_same_themes_are_allowed_when_the_script_is_about_them() -> None:
    script = _script(
        "Mi esposa me engañó, así que tramité el divorcio y vendí la casa",
        (
            "Mi esposa creía que yo estaba de viaje. Le pedí el divorcio esa noche.",
            "Compré la casa antes del matrimonio. Mi esposa nunca pagó una cuota.",
            "Encontré los mensajes de su amante. Mi esposa lo negó todo.",
            "Firmé el divorcio y vendí la casa.",
            "Primera actualización: mi esposa volvió a buscarme.",
        ),
    )
    own = extract_script_facts(script)
    for text in ("ME DIVORCIÉ Y VENDÍ LA CASA", "MI ESPOSA TENÍA UN AMANTE"):
        assert find_ungrounded_themes(text, own) == []
    assert find_ungrounded_themes("CANCELÉ LA BODA POR LA HERENCIA", own) == ["boda", "herencia"]


def test_description_is_rejected_when_it_leaves_the_script(facts: ScriptFacts) -> None:
    assert validate_confesiones_description(GOOD_DESCRIPTION, script_facts=facts) == []
    for bad in (
        GOOD_DESCRIPTION.replace("#Jefes", "#Infidelidad"),
        GOOD_DESCRIPTION.replace("tomé una decisión", "vendí la casa sin avisar"),
        GOOD_DESCRIPTION.replace("Durante casi", "[PÁRRAFO 1] Durante casi"),
    ):
        assert validate_confesiones_description(bad, script_facts=facts)


def test_unfilled_template_slots_are_rejected(facts: ScriptFacts) -> None:
    assert grounding_errors("MI JEFE ME [HUMILLACIÓN] FRENTE AL EQUIPO", facts, field="título")


# --- 3. Hook anclado al guion -------------------------------------------------------------------------


def _hook_errors(hook: str, facts: ScriptFacts, title: str = GOOD_TITLES[4]) -> list[str]:
    return validate_thumbnail_hook(hook, title=title, language="es", channel_mode=MODE, script_facts=facts)


def test_hook_must_be_anchored_to_script_facts(facts: ScriptFacts) -> None:
    for hook in GOOD_HOOKS:
        assert _hook_errors(hook, facts) == []
    # Antes bastaba con que las entidades ancla aparecieran en el título que había escrito el propio LLM
    assert _hook_errors("VENDÍ LA CASA SIN AVISARLE A NADIE", facts, title="VENDÍ LA CASA Y ME FUI")
    assert _hook_errors("LA NIEVE CUBRIÓ TODO EL PUERTO", facts)
    assert _hook_errors("LO QUE NO SABÍA ES QUE", facts)


def test_missing_hooks_come_from_the_script_and_never_from_llm_titles(facts: ScriptFacts) -> None:
    for kwargs in ({"script_facts": facts}, {}):
        hooks = normalize_thumbnail_hooks(
            ["SOLTÓ LA COPA"],
            title_options=HALLUCINATED_TITLES,
            story_title=OFFICE_TITLE,
            language="es",
            channel_mode=MODE,
            **kwargs,
        )
        assert len(hooks) == 3
        assert "RENUNCIÉ ESA MISMA TARDE" in hooks
        assert not any("CASA" in h or "DIVORCI" in h for h in hooks)


def test_script_fallbacks_pass_their_own_gate(facts: ScriptFacts, cfg: Any) -> None:
    hooks = script_hook_candidates(facts, min_words=4, max_words=7)
    titles = script_title_candidates(facts, max_chars=100)
    assert hooks and titles
    assert all(4 <= len(h.split()) <= 7 and not grounding_errors(h, facts, field="hook") for h in hooks)
    assert all(len(t) <= 100 and detect_incomplete_phrase(t) is None for t in titles)
    assert not any("Carlos" in t for t in titles)


# --- 4. Prompts ---------------------------------------------------------------------------------------


def test_fact_sheet_describes_the_real_story(facts: ScriptFacts) -> None:
    values = script_facts_prompt_vars(facts)
    assert values["fact_antagonist"] == "Carlos"
    assert values["fact_relationship"] == "mi jefe"
    assert "estudio contable" in values["fact_protagonist"]
    assert "Eres completamente reemplazable" in values["fact_key_quotes"]
    assert "los tres clientes se fueron conmigo" in values["fact_twist"]
    assert "divorcio" in values["fact_absent_themes"] and "boda" in values["fact_absent_themes"]


@pytest.mark.parametrize("path", sorted(PROMPTS.glob("04_package_*confesiones_venganza.md")), ids=lambda p: p.stem)
def test_prompts_have_no_story_examples(path: Path, facts: ScriptFacts) -> None:
    text = path.read_text(encoding="utf-8")
    assert find_ungrounded_themes(text, facts) == []
    assert not re.search(r"hijastr|universidad|hermano|suegra|préstamo|llaves", text, re.IGNORECASE)
    assert "{{fact_premise}}" in text
    used = set(re.findall(r"\{\{(fact_\w+)\}\}", text))
    assert used <= set(script_facts_prompt_vars(facts))


# --- 5. Etapa completa --------------------------------------------------------------------------------


def _output(**overrides: Any) -> PackageMetadataLLMOutput:
    data: dict[str, Any] = {
        "title": GOOD_TITLES[0],
        "title_variants": GOOD_TITLES[1:],
        "thumbnail_eyebrow": "HISTORIA DE REDDIT",
        "thumbnail_hook": GOOD_HOOKS[0],
        "thumbnail_highlight_span": "PERDIÓ CLIENTES",
        "thumbnail_hooks": GOOD_HOOKS,
        "thumbnail_anchor_entities": ["mi jefe", "reunión anual"],
        "thumbnail_bg_prompt": "Photorealistic office at night, man holding a signed contract, no text",
        "description": GOOD_DESCRIPTION,
        "tags": ["jefe abusivo", "renuncia"],
        "chapter_titles": [],
    }
    return PackageMetadataLLMOutput.model_validate({**data, **overrides})


HALLUCINATED = _output(
    title=HALLUCINATED_TITLES[0],
    title_variants=HALLUCINATED_TITLES[1:],
    thumbnail_hook="VENDÍ LA CASA SIN AVISARLE A NADIE",
    thumbnail_highlight_span="VENDÍ LA CASA",
    thumbnail_hooks=["VENDÍ LA CASA SIN AVISARLE A NADIE", "ME DIVORCIÉ EN SECRETO"],
    thumbnail_anchor_entities=["casa", "esposa infiel"],
    thumbnail_bg_prompt="Man holding house keys, his wife behind him, no text",
    description=GOOD_DESCRIPTION.replace("No discutí", "Mi esposa me fue infiel y vendí la casa"),
    tags=["infidelidad", "jefe abusivo"],
    chapter_titles=["El divorcio"],
)


class _FakeLLM:
    def __init__(self, *outputs: PackageMetadataLLMOutput) -> None:
        self.outputs = outputs
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str, **_: Any) -> LLMResponse:
        self.calls.append((system, prompt))
        content = self.outputs[min(len(self.calls), len(self.outputs)) - 1]
        return LLMResponse(content=content, input_tokens=1, output_tokens=1, model="fake", estimated_cost_usd=0.0)


def _run(tmp_path: Path, cfg: Any, llm: _FakeLLM) -> Any:
    script = _script()
    run_dir = tmp_path / "runs" / script.job_id
    run_dir.mkdir(parents=True)
    save_json_model(script, run_dir / "02_script.json")
    manifest = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=600.0,
        lufs_measured=-16.0,
        scene_timings=[
            SceneTiming(scene_id=i + 1, start_ms=i * 100_000, end_ms=(i + 1) * 100_000) for i in range(6)
        ],
    )
    save_json_model(manifest, run_dir / "03_audio_manifest.json")
    db = tmp_path / "jobs.db"
    init_db(db)
    return generate_metadata(
        script.job_id,
        channel_cfg=cfg,
        runs_dir=tmp_path / "runs",
        prompts_dir=REPO_ROOT / "prompts",
        db_path=db,
        llm=llm,
    ).metadata


def test_hallucinated_package_is_regenerated(tmp_path: Path, cfg: Any) -> None:
    llm = _FakeLLM(HALLUCINATED, _output())
    meta = _run(tmp_path, cfg, llm)
    assert len(llm.calls) == 2
    system, retry = llm.calls[0][0], llm.calls[1][1]
    for prompt in (system, retry):
        assert OFFICE_TITLE in prompt and "{{" not in prompt
    assert "no existen en el guion" in retry
    assert meta.title_options == GOOD_TITLES
    assert meta.thumbnail_hooks == GOOD_HOOKS
    assert meta.thumbnail_highlight_span == "PERDIÓ CLIENTES"
    assert meta.description.startswith(GOOD_DESCRIPTION.split("\n")[0])


def test_persistent_hallucination_never_reaches_the_metadata(tmp_path: Path, cfg: Any, facts: ScriptFacts) -> None:
    llm = _FakeLLM(HALLUCINATED)
    meta = _run(tmp_path, cfg, llm)
    assert len(llm.calls) == CONFESIONES_MAX_VALIDATION_RETRIES + 1
    texts = [*meta.title_options, *meta.thumbnail_hooks, meta.description, *(c.title for c in meta.chapters)]
    for text in (*texts, *meta.tags, *meta.thumbnail_anchor_entities):
        assert find_ungrounded_themes(text, facts) == [], text
    for title in meta.title_options:
        assert len(title) <= 100 and detect_incomplete_phrase(title) is None
    assert all(4 <= len(hook.split()) <= 7 for hook in meta.thumbnail_hooks)
    assert len(set(meta.thumbnail_hooks)) == 3
    assert OFFICE_TITLE in meta.description
    assert meta.thumbnail_highlight_span is None and meta.thumbnail_bg_prompt is None


def test_valid_fields_survive_a_bad_retry(tmp_path: Path, cfg: Any) -> None:
    """Si el reintento arregla los títulos pero arruina la descripción, se conserva la descripción ya aprobada."""
    first = _output(title=HALLUCINATED_TITLES[2])
    second = _output(description=HALLUCINATED.description)
    llm = _FakeLLM(first, second)
    meta = _run(tmp_path, cfg, llm)
    assert len(llm.calls) == 2
    assert meta.title_options == GOOD_TITLES
    assert "infiel" not in meta.description
