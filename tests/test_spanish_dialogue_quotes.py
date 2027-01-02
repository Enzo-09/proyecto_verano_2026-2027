"""Citas en español unificadas en comillas dobles antes de los QA guards."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.models import Scene, ScriptDocument
from src.providers.llm import LLMProvider
from src.script_guards import (
    compute_direct_dialogue_ratio,
    normalize_spanish_dialogue_quotes,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"

# Fragmento real de `gemma3:12b` (bloque 5 de `20270101_001`), que medía 0% de diálogo.
REAL_SCENE = (
    "'¿Cómo explicas esto, Sebastián?', le pregunté con calma mientras señalaba una transferencia.\n\n"
    "Valeria intentó manipularme. 'Por favor Martín', dijo por teléfono, su voz temblorosa, 'no hagas esto. "
    "No reveles nada a Sebastián.' La ignoré. ‘Cometí un error terrible’, escribió él. "
    "Le respondí: «No hay nada que arreglar»."
)


def _script(text: str, language: str) -> ScriptDocument:
    return ScriptDocument(
        job_id="j",
        channel_id="c",
        title="Title",
        language=language,
        target_duration_sec=1320,
        scenes=[Scene(scene_id=1, narration_text=text, visual_prompt="sala", mood="tenso")],
    )


def test_single_quoted_scene_counts_its_real_dialogue_ratio() -> None:
    single_only = REAL_SCENE.replace("«", "'").replace("»", "'")
    fixed = normalize_spanish_dialogue_quotes(single_only)
    ratio, words, quotes = compute_direct_dialogue_ratio(fixed)
    # 4 + 3 + 8 + 4 + 5 palabras habladas
    assert (words, quotes) == (24, 5)
    assert ratio > 0.40
    # El conteo es el mismo sin normalizar antes
    assert compute_direct_dialogue_ratio(single_only) == (ratio, words, quotes)
    assert normalize_spanish_dialogue_quotes(REAL_SCENE) == fixed
    assert normalize_spanish_dialogue_quotes(fixed) == fixed


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("‘Ven a cenar esta noche', le dije.", '"Ven a cenar esta noche", le dije.'),
        ("Dijo: « No pienso irme ».", 'Dijo: "No pienso irme".'),
        ("“Me dijo ‘no vuelvas más’ y colgó”, conté.", '"Me dijo ‘no vuelvas más’ y colgó", conté.'),
        ("«Te dije “no” mil veces», grité.", '"Te dije \'no\' mil veces", grité.'),
        ('"Te voy a extrañar”. Ella dijo: "No te vayas”.', '"Te voy a extrañar". Ella dijo: "No te vayas".'),
        ("“Hola, Ana\", dijo. “Chau, Luis”", '"Hola, Ana", dijo. "Chau, Luis"'),
        ("'I don't care, it's over', me escribió.", '"I don\'t care, it\'s over", me escribió.'),
        ("'Vamos pa' la casa ya', dijo.", '"Vamos pa\' la casa ya", dijo.'),
        ("En los '90 me dijo 'nunca te voy a fallar'.", "En los '90 me dijo \"nunca te voy a fallar\"."),
    ],
)
def test_converts_quotes_keeping_apostrophes_inside(raw: str, expected: str) -> None:
    assert normalize_spanish_dialogue_quotes(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I don't think it's over, and they're late.",
        "Cantaba l'amour y comía en McDonald’s con O'Brien.",
        "Escuchaba rock 'n' roll pa' olvidar.",
        "\"Me dijo 'no vuelvas más' y colgó\", conté.",
        "'Una cita sin cerrar que sigue de largo.",
        "Sin comillas.",
        "",
    ],
)
def test_leaves_apostrophes_nested_and_unclosed_quotes_untouched(text: str) -> None:
    assert normalize_spanish_dialogue_quotes(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("—No voy a pagar —dijo María—. Ya te lo dije.", '"No voy a pagar", dijo María. "Ya te lo dije."'),
        ("—¿Qué haces? —preguntó—. Vete.", '"¿Qué haces?", preguntó. "Vete."'),
        ("—No voy a pagar, me dijo María. Me fui.", '"No voy a pagar", me dijo María. Me fui.'),
        ("—No. —María bajó la mirada—. No puedo.", '"No." María bajó la mirada. "No puedo."'),
        ("Me dijo: —No voy a firmar—. Me callé.", 'Me dijo: "No voy a firmar". Me callé.'),
        ("Me miró. —Estás loco —me gritó. Salí.", 'Me miró. "Estás loco", me gritó. Salí.'),
        ("—Mi casa —la de mi abuela— no se vende —dijo él.", '"Mi casa, la de mi abuela, no se vende", dijo él.'),
    ],
)
def test_dash_dialogue_becomes_quoted(raw: str, expected: str) -> None:
    assert normalize_spanish_dialogue_quotes(raw) == expected
    assert normalize_spanish_dialogue_quotes(expected) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Mi hermana —que siempre fue egoísta— me miró.",
        "Solo quedaba una cosa: —la casa— y nada más.",
        "Actualización — 3 semanas después: me llamó.",
        "Cobraba 10–12 mil pesos.",
    ],
)
def test_narrative_dashes_are_not_dialogue(text: str) -> None:
    assert normalize_spanish_dialogue_quotes(text) == text


def test_script_sanitizer_converts_only_spanish_scripts() -> None:
    """`sanitize_display_text` borra las comillas simples: la conversión tiene que ocurrir antes."""
    english = "I don't know, she said. The sailors' boat wasn't there, and it's gone."
    assert stage_script.sanitize_script_document(_script(english, "en")).scenes[0].narration_text == english
    quoted = stage_script.sanitize_script_document(_script(f"'Go home now,' he said. {english}", "en"))
    assert '"' not in quoted.scenes[0].narration_text
    spanish = stage_script.sanitize_script_document(_script(REAL_SCENE, "es")).scenes[0].narration_text
    assert compute_direct_dialogue_ratio(spanish)[1:] == (24, 5)


def test_llm_rewrites_keep_single_quoted_dialogue_only_in_spanish() -> None:
    """Limpieza que usan reparaciones y expansiones: antes perdía todo el diálogo escrito con `'...'`."""
    spanish = stage_script._clean_llm_narration(REAL_SCENE, language="es")
    assert compute_direct_dialogue_ratio(spanish)[1:] == (24, 5)
    english = "'I don't know,' she said. It's gone."
    assert stage_script._clean_llm_narration(english, language="en") == "I don't know, she said. It's gone."


class _NoLLM(LLMProvider):
    def generate(self, **_kwargs: object):  # type: ignore[override]
        raise AssertionError("Con diálogo suficiente no debe pedirse ninguna reparación")


def test_qa_gate_measures_dialogue_after_normalizing(monkeypatch: pytest.MonkeyPatch) -> None:
    """El gate real recibe las escenas ya convertidas y no gasta reparaciones por diálogo."""
    cfg = load_channel_config("confesiones_venganza_es")[0]
    script = _script(REAL_SCENE, "es")
    script = script.model_copy(
        update={"scenes": [script.scenes[0].model_copy(update={"scene_id": i}) for i in range(1, 7)]}
    )

    def _dialogue_findings(doc: ScriptDocument, **kwargs: object):
        report = run_script_console_qa_gate(doc, **kwargs)  # type: ignore[arg-type]
        report.findings[:] = [f for f in report.findings if "low_dialogue" in f.category]
        return report

    before = _dialogue_findings(
        script.model_copy(
            update={
                "scenes": [
                    sc.model_copy(update={"narration_text": sc.narration_text.replace("«", "'").replace("»", "'")})
                    for sc in script.scenes
                ]
            }
        ),
        channel_cfg=cfg,
    )
    assert not before.findings, "El diálogo en comillas simples también cuenta antes de convertirlo"

    monkeypatch.setattr(stage_script, "run_script_console_qa_gate", _dialogue_findings)
    result = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="j",
        script=script,
        channel_cfg=cfg,
        prompts_root=PROMPTS,
        provider=_NoLLM(),
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=2000,
    )
    assert all(compute_direct_dialogue_ratio(sc.narration_text)[2] == 5 for sc in result.scenes)
