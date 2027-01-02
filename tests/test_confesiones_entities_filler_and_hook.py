"""Roles de entidades, relleno ambiental y citas dentro de la pregunta de apertura en `confesiones_venganza`.

Los textos problemáticos salen de la corrida real `20270101_003`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path

import pytest

from src.utils import load_channel_config
from src.models import CastBible, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    _BLOCKING_QA_GATE_CATEGORIES,
    clean_cast_entities,
    detect_confession_entity_collisions,
    find_cast_entity_conflicts,
    find_client_list_collisions,
    find_confession_employers,
    find_confession_filler,
    find_hook_quote_in_question,
    find_placeholder_entity_names,
    format_cast_bible_prompt_block,
    move_hook_quote_out_of_question,
    run_script_console_qa_gate,
    same_story_entity,
    trim_confession_filler,
)

stage_script = importlib.import_module("src.stages.01_script")

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "prompts"
CFG = load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]

HOOK = (
    "¿Soy el malo por lo que hice cuando descubrí que mi jefe me había estado buscando un reemplazo durante meses y, en la "
    'reunión anual frente a todo el equipo, me dijo: "Eres completamente reemplazable"?'
)
SAFE_HOOK = (
    "¿Soy el malo por lo que hice cuando descubrí que mi jefe me había estado buscando un reemplazo durante meses? En la "
    'reunión anual frente a todo el equipo, me dijo: "Eres completamente reemplazable".'
)
CLIENT_LIST = (
    "Saqué el contrato firmado por los tres clientes principales – Valdés & Asociados, Industrias Valderrama y "
    "Agropecuaria Los Robles– del archivador digital."
)
EMPLOYER = "Trabajé en Valdés & Asociados casi diez años."
HOUSE = (
    "Mi casa también es antigua; mi abuelo la construyó después de volver del frente y siempre huele a canela y madera vieja."
)
WEATHER = "Era viernes por la mañana, hacía sol y el aire estaba fresco."
POSTCARD = "Era un estudio contable familiar, a las afueras de la ciudad, con calles empedradas, como sacadas de postal."


def _cast(*entities: tuple[str, str], **overrides: object) -> CastBible:
    fields: dict[str, object] = {
        "narrator_gender": "male",
        "narrator_role": "gerente financiero de 35 años",
        "antagonist_name": "Carlos Sánchez",
        "antagonist_relation": "mi jefe",
        "core_asset_or_conflict": "la cartera de clientes",
        "entities": [{"name": name, "role": role} for name, role in entities],
    }
    return CastBible.model_validate(fields | overrides)


def _script(*texts: str, channel_id: str = "confesiones_venganza_es") -> ScriptDocument:
    return ScriptDocument.model_validate(
        {
            "job_id": "j",
            "channel_id": channel_id,
            "title": "Mi jefe me humilló y renuncié",
            "language": "es",
            "target_duration_sec": 1320,
            "scenes": [
                {"scene_id": i, "narration_text": text, "visual_prompt": "oficina", "mood": "tenso"}
                for i, text in enumerate(texts, start=1)
            ],
        }
    )


def _categories(script: ScriptDocument, **kwargs: object) -> set[str]:
    return {f.category for f in run_script_console_qa_gate(script, channel_cfg=CFG, test_mode=True, **kwargs).errors}


# --- Entidades ----------------------------------------------------------------------------------------


def test_employer_listed_as_client_is_detected_without_entity_table() -> None:
    """Caso real: la lista está en la Escena 1 y el empleo se declara recién en la 2."""
    issues = detect_confession_entity_collisions(_script(CLIENT_LIST, EMPLOYER).scenes)
    assert [(i.category, i.scene_id) for i in issues] == [("confession_entity_collision", 1)]
    assert "Valdés & Asociados es empleador" in issues[0].message


def test_gate_blocks_entity_collision() -> None:
    assert "confession_entity_collision" in _categories(_script(CLIENT_LIST, EMPLOYER))
    assert "confession_entity_collision" in _BLOCKING_QA_GATE_CATEGORIES


def test_entity_table_provides_the_employer() -> None:
    cast = _cast(("Valdés y Asociados", "empleador"))
    assert find_confession_employers([], cast) == ["Valdés y Asociados"]
    assert detect_confession_entity_collisions(_script(CLIENT_LIST).scenes, cast)
    assert not detect_confession_entity_collisions(_script(CLIENT_LIST).scenes)


@pytest.mark.parametrize(
    "text",
    [
        "Mis clientes eran Textiles Vega y Grupo Norte.",
        "Firmaron los tres clientes, Textiles Vega, Grupo Norte y Los Robles.",
        "Grupo Norte era nuestro cliente más grande. Grupo Norte, uno de mis mejores clientes, firmó.",
        "Llamé a mi cliente Grupo Norte.",
        "Mis clientes eran Textiles Vega y Carlos Sánchez.",
    ],
)
def test_client_phrasings_that_collide(text: str) -> None:
    assert find_client_list_collisions(text, employers=["Grupo Norte"], cast_bible=_cast())


@pytest.mark.parametrize(
    "text",
    [
        "Los clientes de Grupo Norte me siguieron.",
        "Los clientes, Textiles Vega y Los Robles, dejaron Grupo Norte.",
        "Llamé a los clientes. Grupo Norte se quedó sin nada.",
        '"Mi cliente Carlos Sánchez no va a responder", dijo el abogado.',
        "Mis clientes eran Carlos Méndez y Textiles Norte.",
    ],
)
def test_client_phrasings_that_do_not_collide(text: str) -> None:
    assert not find_client_list_collisions(text, employers=["Grupo Norte"], cast_bible=_cast())


def test_employer_is_only_the_company_of_the_narrator() -> None:
    assert find_confession_employers([EMPLOYER]) == ["Valdés & Asociados"]
    assert not find_confession_employers(
        ["Trabajé en Buenos Aires.", "Mi hermana trabajaba en Grupo Norte.", '"Trabajo en Grupo Norte", me dijo.']
    )


def test_new_job_after_the_outcome_is_not_the_employer() -> None:
    quiet = "Seguí con mi trabajo."
    scenes = _script(EMPLOYER, "Mi cliente Grupo Norte firmó.", quiet, quiet, "Hoy trabajo en Grupo Norte.", quiet).scenes
    assert not detect_confession_entity_collisions(scenes)


def test_same_company_with_other_wording() -> None:
    assert same_story_entity("Estudio Valdés", "Valdés & Asociados")
    assert same_story_entity("Valdés y Asociados", "VALDÉS & ASOCIADOS")
    assert not same_story_entity("Carlos Sánchez", "Valdés & Asociados")
    assert not same_story_entity("Industrias Vega", "Textiles Vega")


def test_entity_table_keeps_one_role_per_name() -> None:
    cast = _cast(
        ("Estudio Valdés", "cliente"),
        ("Valdés & Asociados", "empleador"),
        ("Carlos Sánchez", "cliente"),
        ("Textiles Vega", "cliente"),
    )
    assert {(kept, role) for _name, kept, role in find_cast_entity_conflicts(cast)} == {
        ("empleador", "cliente"),
        ("antagonista", "cliente"),
    }
    cleaned = clean_cast_entities(cast)
    assert [(e.name, e.role) for e in cleaned.entities] == [
        ("Valdés & Asociados", "empleador"),
        ("Textiles Vega", "cliente"),
    ]
    assert not find_cast_entity_conflicts(cleaned)


def test_placeholder_companies_are_dropped() -> None:
    """Caso real: `qwen2.5:7b` llenó la tabla con "Cliente1" y el redactor lo narró."""
    cast = _cast(
        ("Empresa Contable", "empleador"),
        ("Cliente1", "cliente"),
        ("Cliente B", "cliente"),
        ("Cliente Feliz S.A.", "cliente"),
        ("Textiles Vega", "cliente"),
        ("Mi esposa", "tercero"),
    )
    assert find_placeholder_entity_names(cast) == ["Empresa Contable", "Cliente1", "Cliente B", "Cliente Feliz S.A."]
    assert [e.name for e in clean_cast_entities(cast).entities] == ["Textiles Vega", "Mi esposa"]


def test_client_antagonist_is_a_valid_story() -> None:
    cast = _cast(("Carlos Sánchez", "cliente"), antagonist_relation="mi cliente más antiguo")
    assert not find_cast_entity_conflicts(cast)


def test_entity_table_reaches_the_writer() -> None:
    block = format_cast_bible_prompt_block(_cast(("Valdés & Asociados", "empleador"), ("Textiles Vega", "cliente")))
    assert "TABLA DE ENTIDADES" in block
    assert "empleador: Valdés & Asociados" in block and "cliente: Textiles Vega" in block
    assert "TABLA DE ENTIDADES" not in format_cast_bible_prompt_block(_cast())


def test_block_is_retried_when_it_lists_the_employer_as_client() -> None:
    def _issues(**kwargs: object) -> list[str]:
        found = stage_script._confession_block_issues(
            CLIENT_LIST, role="apertura", min_dialogue_ratio=0.0, **({"cast_bible": None} | kwargs)
        )
        return [category for category, _fix in found]

    assert _issues() == []
    assert _issues(prior_texts=[EMPLOYER]) == ["confession_entity_collision"]
    assert _issues(cast_bible=_cast(("Valdés & Asociados", "empleador"))) == ["confession_entity_collision"]


# --- Relleno ambiental --------------------------------------------------------------------------------


@pytest.mark.parametrize("sentence", [HOUSE, WEATHER, POSTCARD, "Hacía calor en la oficina.", "Mi casa familiar es una propiedad antigua que heredé de mis abuelos."])
def test_ambient_filler_is_reported(sentence: str) -> None:
    assert find_confession_filler(sentence)
    assert "confession_filler_prose" in _categories(_script(f"{EMPLOYER} {sentence}"))


@pytest.mark.parametrize(
    "sentence",
    [
        "Necesitaba aire fresco y a alguien que me escuchara.",
        "Me habló con un aire de falsa seriedad.",
        "Llovía cuando me echó a la calle.",
        "Hacía frío y me fui.",
        "La noche estaba tranquila hasta que llegó Carlos.",
        '"Hacía sol", me dijo.',
    ],
)
def test_sentences_that_tell_something_are_kept(sentence: str) -> None:
    assert not find_confession_filler(sentence)


def test_family_house_is_plot_when_it_is_the_asset() -> None:
    sentence = "Mi abuelo la construyó con sus manos."
    assert find_confession_filler(sentence, plot_text="la cartera de clientes")
    assert not find_confession_filler(sentence, plot_text="la casa heredada")


def test_trim_keeps_the_time_anchor_and_the_facts() -> None:
    text = f"{EMPLOYER} {HOUSE} Ahí guardaba los contratos.\n\n{WEATHER} Carlos me llamó."
    assert trim_confession_filler(text) == (
        f"{EMPLOYER} Ahí guardaba los contratos.\n\nEra viernes por la mañana. Carlos me llamó."
    )
    assert trim_confession_filler(POSTCARD) == POSTCARD
    assert trim_confession_filler(f"{EMPLOYER} {POSTCARD}", drop_mixed=True) == EMPLOYER
    named = "Entré con Laura por las calles empedradas hasta el banco."
    assert trim_confession_filler(named, drop_mixed=True) == named


# --- Cita dentro de la pregunta de apertura -----------------------------------------------------------


@pytest.mark.parametrize(
    ("opening", "expected"),
    [
        (HOOK, SAFE_HOOK),
        (
            "¿Soy el malo por renunciar cuando mi jefe me dijo: 'Eres reemplazable'?",
            '¿Soy el malo por renunciar? Mi jefe me dijo: "Eres reemplazable".',
        ),
        (
            "¿Soy el malo por renunciar después de que mi jefe me dijera «Eres reemplazable»?",
            '¿Soy el malo por renunciar? Fue después de que mi jefe me dijera: "Eres reemplazable".',
        ),
        (
            '¿Soy el malo por irme cuando mi jefa me gritó: [VOZ_FEMENINA]"¡No vales nada!"?',
            '¿Soy el malo por irme? Mi jefa me gritó: [VOZ_FEMENINA]"¡No vales nada!"',
        ),
    ],
)
def test_hook_question_closes_before_the_quote(opening: str, expected: str) -> None:
    fixed = move_hook_quote_out_of_question(f"{opening} Me levanté de la mesa.")
    assert fixed == f"{expected} Me levanté de la mesa."
    assert find_hook_quote_in_question(fixed) is None
    assert move_hook_quote_out_of_question(fixed) == fixed


@pytest.mark.parametrize(
    "opening",
    [
        SAFE_HOOK,
        '¿Soy el malo por llamarlo "ladrón"? Sigo.',
        '¿Soy el malo por irme cuando me preguntó "¿y tú quién eres?"? Sigo.',
        '"¿Así que, después de siete años, me echas?" La frase salió sola.',
        "¿Soy el malo por renunciar? Me levanté.",
    ],
)
def test_safe_openings_are_untouched(opening: str) -> None:
    assert find_hook_quote_in_question(opening) is None
    assert move_hook_quote_out_of_question(opening) == opening


def test_gate_blocks_hook_quote_only_in_the_opening() -> None:
    assert "confession_hook_quote_in_question" in _categories(_script(HOOK, EMPLOYER))
    assert "confession_hook_quote_in_question" not in _categories(_script(SAFE_HOOK, HOOK))
    assert "confession_hook_quote_in_question" in _BLOCKING_QA_GATE_CATEGORIES


def test_stage_fixes_the_hook_without_the_model() -> None:
    fixed = stage_script.enforce_single_confession_hook(_script(f"{HOOK} Me levanté."), "confesiones_venganza")
    assert fixed.scenes[0].narration_text == f"{SAFE_HOOK} Me levanté."
    assert stage_script.enforce_single_confession_hook(fixed, "confesiones_venganza") == fixed
    other = _script(HOOK)
    assert stage_script.enforce_single_confession_hook(other, "relatos_nocturnos") == other


# --- Gate completo ------------------------------------------------------------------------------------


class _Provider:
    def __init__(self, reply: Callable[[dict[str, object]], str]) -> None:
        self.calls: list[dict[str, object]] = []
        self._reply = reply

    def generate(self, **kwargs: object) -> LLMResponse:
        self.calls.append(kwargs)
        model = kwargs["json_schema"]
        content = model(narration_text=self._reply(kwargs))  # type: ignore[operator]
        return LLMResponse(content=content, model="fake", input_tokens=0, output_tokens=0, estimated_cost_usd=0.0)


def _run_gate(script: ScriptDocument, provider: _Provider) -> ScriptDocument:
    return stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="j",
        script=script,
        channel_cfg=CFG,
        prompts_root=PROMPTS,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=6000,
        blueprint=None,
        test_mode=True,
    )


def test_stage_repairs_the_three_real_failures() -> None:
    clean_list = "Saqué el contrato firmado por los tres clientes principales del archivador digital."
    provider = _Provider(lambda _kwargs: f"{SAFE_HOOK} {clean_list}")
    result = _run_gate(_script(f"{HOOK} {CLIENT_LIST}", f"{EMPLOYER} {HOUSE} {WEATHER} Carlos, mi jefe, me llamó."), provider)
    assert [sc.narration_text for sc in result.scenes] == [
        f"{SAFE_HOOK} {clean_list}",
        f"{EMPLOYER} Era viernes por la mañana. Carlos, mi jefe, me llamó.",
    ]
    assert [call["operation"] for call in provider.calls if "operation" in call] in ([], ["repair_scene_1"])
    assert len(provider.calls) == 1, "La cita y el relleno puro se corrigen sin llamar al modelo"
    assert "TABLA DE ENTIDADES" in str(provider.calls[0]["system"])


def test_filler_the_model_keeps_is_cut_instead_of_aborting() -> None:
    provider = _Provider(lambda _kwargs: POSTCARD)
    result = _run_gate(_script("¿Soy el malo por renunciar? Me levanté.", f"{EMPLOYER} {POSTCARD}"), provider)
    assert result.scenes[1].narration_text == EMPLOYER
    assert provider.calls and all("confession_filler_prose" in str(call["system"]) for call in provider.calls)


# --- Prompts ------------------------------------------------------------------------------------------


def test_prompts_ask_for_the_three_rules() -> None:
    def _read(name: str) -> str:
        return (PROMPTS / name).read_text(encoding="utf-8")

    cast, writer = _read("01_cast_bible_confesiones_venganza.md"), _read("01b_block_writer_confesiones_venganza.md")
    assert '"entities"' in cast and "EXCLUYENTES" in cast and "NUNCA aparece como `cliente`" in cast
    assert "el empleador nunca es cliente" in writer
    assert "CITA FUERA DE LA PREGUNTA" in writer
    for text in (writer, _read("es/oral_style_directive_confesiones_venganza.md")):
        assert "Cada párrafo avanza el conflicto, la evidencia o la consecuencia" in text
        assert "PROHIBIDO describir" in text


@pytest.mark.parametrize("channel_id", ["relatos_nocturnos_es", "horror_nosleep_en"])
def test_other_channels_are_not_affected(channel_id: str) -> None:
    cfg = load_channel_config(channel_id, channels_dir=REPO_ROOT / "channels")[0]
    script = _script(f"{HOOK} {CLIENT_LIST}", f"{EMPLOYER} {HOUSE} {WEATHER}", channel_id=channel_id)
    report = run_script_console_qa_gate(script, channel_cfg=cfg, test_mode=True)
    assert not [f for f in report.findings if f.category.startswith("confession_")]
