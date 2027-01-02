"""Acto 4 con una única fuente de verdad y auto-reparación de Actualizaciones y diálogo (caso `20270101_001`)."""

from __future__ import annotations

import importlib
import re
import types
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from src.models import ContemporarySceneRegenerationOutput, Scene, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    ScriptQAFinding,
    detect_confession_misplaced_updates,
    detect_confession_missing_updates,
    evaluate_confession_global_dialogue,
    resolve_confession_act4_index,
    resolve_confession_scene_role,
    run_script_console_qa_gate,
    select_confession_dialogue_repair_positions,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "prompts"
CFG = load_channel_config("confesiones_venganza_es")[0]
MIN_RATIO = CFG.script.min_dialogue_ratio

UPDATES = (
    "Firmé los papeles ese lunes.\n\n"
    "Actualización: tres semanas después Sofía perdió el crédito y me llamó llorando a la oficina.\n\n"
    "Segunda actualización, tres meses después: recuperé mi dinero y corté todo contacto con ella."
)
DIALOGUE = '"No voy a firmar nada de eso", me dijo. "Entonces hablamos con la abogada", le contesté con calma.'
# Réplicas distintas por escena: la reparación descarta un candidato que copia frases de una escena vecina.
OTHER_DIALOGUES = {
    2: '"Devuélveme las llaves del auto", le pedí. "Nunca fueron tuyas", contestó mi cuñada.',
    3: '"¿Dónde guardaste los recibos?", pregunté. "Los tiré a la basura ayer", respondió sin mirarme.',
    4: '"Mañana presento la demanda", avisé. "No tienes ninguna prueba contra mí", gritó ella.',
}
SILENT = "Me dijo que no pensaba firmar y le respondí que hablaríamos con la abogada esa misma semana."
OPENING = f"¿Soy el malo por cortar todo contacto con mi cuñada? {SILENT}"


def _scenes(*texts: str) -> list[Scene]:
    return [
        Scene(
            scene_id=i,
            chapter_title=f"Parte {i}",
            narration_text=t,
            visual_prompt="departamento actual de noche",
            mood="tenso",
        )
        for i, t in enumerate(texts, start=1)
    ]


def _script(scenes: list[Scene]) -> ScriptDocument:
    return ScriptDocument(
        job_id="j",
        channel_id="confesiones_venganza_es",
        title="Mi cuñada",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )


def _response(text: str, *, plain: bool) -> LLMResponse:
    return LLMResponse(
        content=text
        if plain
        else ContemporarySceneRegenerationOutput(narration_text=text, chapter_title=None, visual_prompt=None),
        input_tokens=1,
        output_tokens=1,
        model="m",
        estimated_cost_usd=0.0,
    )


class _Provider:
    """LLM falso: registra `(escena, system)` y responde con `reply(escena, nro_de_llamada_en_esa_escena)`."""

    def __init__(self, reply: Callable[[int, int], str]) -> None:
        self.reply = reply
        self.calls: list[tuple[int, str]] = []

    @property
    def scene_ids(self) -> list[int]:
        return [sid for sid, _system in self.calls]

    def generate(self, *, system: str, prompt: str, **kw: object) -> LLMResponse:
        sid = int(re.search(r"ÚNICAMENTE (?:en )?la Escena (\d+)", system).group(1))  # type: ignore[union-attr]
        self.calls.append((sid, system))
        return _response(self.reply(sid, self.scene_ids.count(sid)), plain=kw.get("json_schema") is None)


def _run_gate(
    scenes: list[Scene],
    provider: _Provider,
    *,
    categories: tuple[str, ...] = ("_updates", "_low_dialogue"),
    extra_finding: Callable[[list[Scene]], object | None] = lambda _scenes: None,
) -> ScriptDocument:
    """Corre el gate real aislando las categorías bajo prueba de las demás reglas de prosa."""
    real_gate = stage_script.run_script_console_qa_gate
    cfg = CFG
    if "_low_dialogue" not in categories:
        cfg = CFG.model_copy(update={"script": CFG.script.model_copy(update={"min_dialogue_ratio": None})})

    def _filtered(script: ScriptDocument, **kwargs: object):
        report = real_gate(script, **{**kwargs, "blueprint": types.SimpleNamespace()})
        report.findings[:] = [f for f in report.findings if any(c in f.category for c in categories)]
        extra = extra_finding(list(script.scenes))
        if extra is not None:
            report.findings.append(extra)
        return report

    with patch.object(stage_script, "run_script_console_qa_gate", _filtered):
        return stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="j",
            script=_script(scenes),
            channel_cfg=cfg,
            prompts_root=PROMPTS,
            provider=provider,
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=2000,
            blueprint=None,
            test_mode=False,
        )


# --- Acto 4: una sola fuente de verdad -----------------------------------------------------------------


def test_six_scene_roles_match_outline_structure() -> None:
    assert [resolve_confession_scene_role(i, 6) for i in range(6)] == [
        "apertura",
        "acto_1",
        "acto_2",
        "acto_3",
        "acto_4",
        "narrator_outro",
    ]


@pytest.mark.parametrize("total", [5, 6, 7])
def test_act4_is_the_same_scene_for_prompts_and_validator(total: int) -> None:
    """El bloque que recibe la orden de escribir las 2 actualizaciones es el que exige el validador."""
    for template in (
        "01b_block_writer_confesiones_venganza.md",
        "01i_expand_short_scene_confesiones_venganza.md",
        "01m_repair_scene_qa_confesiones_venganza.md",
    ):
        raw = (PROMPTS / template).read_text(encoding="utf-8")
        asked = []
        for pos in range(total):
            prompt = stage_script._select_confession_prompt_sections(
                raw, role=resolve_confession_scene_role(pos, total), total_scenes=total
            )
            assert "[[" not in prompt, f"{template}: sección sin resolver"
            if "`Segunda actualización, tres meses después:`" in prompt:
                asked.append(pos + 1)
        reported = detect_confession_missing_updates(_scenes(*[SILENT] * total))
        assert reported is not None
        assert asked == [reported[0]] == [resolve_confession_act4_index(total) + 1]


def test_updates_written_in_outro_do_not_satisfy_act4() -> None:
    """Causa raíz: con las actualizaciones en la Escena 6 el validador aprobaba y la expansión las borraba."""
    scenes = _scenes(OPENING, SILENT, DIALOGUE, DIALOGUE, DIALOGUE, UPDATES)
    missing = detect_confession_missing_updates(scenes)
    assert missing is not None and missing[0] == 5 and "0/2" in missing[1]
    assert [item[0] for item in detect_confession_misplaced_updates(scenes)] == [6]


def test_block_writer_receives_only_its_own_function() -> None:
    raw = (PROMPTS / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    by_scene = {
        pos + 1: stage_script._select_confession_prompt_sections(
            raw, role=resolve_confession_scene_role(pos, 6), total_scenes=6
        )
        for pos in range(6)
    }
    for sid in (3, 4):
        assert "AL MENOS 3 intervenciones de diálogo directo" in by_scene[sid]
        assert '"me dijo que..."' in by_scene[sid]
    for sid in (1, 2, 5, 6):
        assert "AL MENOS 3 intervenciones de diálogo directo" not in by_scene[sid]
    assert "SIN ACTUALIZACIONES EN ESTE BLOQUE" in by_scene[6]
    assert "SIN ACTUALIZACIONES EN ESTE BLOQUE" not in by_scene[5]


# --- Auto-reparación de Actualizaciones ----------------------------------------------------------------


def test_missing_updates_repairs_act4_before_failing_gate() -> None:
    long_scene = " ".join(f"Ese día número {i} junté otro recibo y lo guardé en la carpeta." for i in range(60))
    act4 = f"{DIALOGUE} {long_scene} Cerré la carpeta al final."
    provider = _Provider(lambda _sid, call: act4 if call == 1 else f"{act4}\n\n{UPDATES}")
    repaired = _run_gate(
        _scenes(OPENING, SILENT, DIALOGUE, DIALOGUE, act4, SILENT), provider, categories=("_updates",)
    )
    assert provider.scene_ids == [5, 5]
    system = provider.calls[0][1]
    assert act4 in system, "El texto actual del Acto 4 debe llegar completo, sin compactar"
    assert "context compacted" not in system
    assert "`Actualización:`" in system and "`Segunda actualización, tres meses después:`" in system
    assert detect_confession_missing_updates(repaired.scenes) is None


def test_missing_updates_aborts_only_after_two_attempts() -> None:
    provider = _Provider(lambda _sid, _call: DIALOGUE)
    with pytest.raises(DeterministicQAGateError, match="confession_missing_updates"):
        _run_gate(_scenes(OPENING, SILENT, DIALOGUE, DIALOGUE, DIALOGUE, SILENT), provider, categories=("_updates",))
    assert provider.scene_ids == [5, 5]


WRONG_DAY_UPDATES = UPDATES.replace("ese lunes", "ese sábado")


def _wrong_day_finding(scenes: list[Scene]) -> object | None:
    if "sábado" not in scenes[4].narration_text:
        return None
    return ScriptQAFinding(
        severity="error", category="scene_continuity_or_restart", scene_id=5, message="Escena 5 cambia el día."
    )


def test_later_repair_cannot_erase_repaired_updates() -> None:
    """Secuencia de la corrida: el intento 1 agregó las actualizaciones y el 2, por continuidad, las borró."""
    replies = {1: WRONG_DAY_UPDATES, 2: DIALOGUE, 3: DIALOGUE, 4: UPDATES}  # 1 y 2: Actualizaciones; 3 y 4: continuidad
    provider = _Provider(lambda _sid, call: replies[call])
    repaired = _run_gate(
        _scenes(OPENING, SILENT, DIALOGUE, DIALOGUE, DIALOGUE, SILENT),
        provider,
        categories=("_updates",),
        extra_finding=_wrong_day_finding,
    )
    assert provider.scene_ids == [5, 5, 5, 5]
    assert repaired.scenes[4].narration_text == UPDATES


def test_word_expansion_that_drops_updates_is_discarded(tmp_path: Path) -> None:
    scenes = _scenes(OPENING, SILENT, DIALOGUE, DIALOGUE, UPDATES, SILENT)
    expanded = " ".join([DIALOGUE] * 12)
    provider = _Provider(lambda _sid, _call: expanded)
    result = stage_script._enforce_script_word_count_gate(
        resolved_job_id="j",
        script=_script(scenes),
        script_path=tmp_path / "02_script.json",
        channel_cfg=CFG,
        target_words=3200,
        blueprint=None,
        historical_card=None,
        story_bible=None,
        prompts_root=PROMPTS,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=2000,
    )
    assert 5 in provider.scene_ids
    assert result.scenes[4].narration_text == UPDATES
    assert result.scenes[2].narration_text == expanded


# --- Diálogo global ------------------------------------------------------------------------------------


def _global_dialogue_message(scenes: list[Scene]) -> str:
    report = run_script_console_qa_gate(_script(scenes), channel_cfg=CFG, blueprint=types.SimpleNamespace())
    hits = [f for f in report.errors if f.category == "confession_low_dialogue_global"]
    assert len(hits) == 1
    return hits[0].message


def _assert_no_contradiction(message: str) -> None:
    for left, right in re.findall(r"(\d+(?:\.\d+)?)% < (\d+(?:\.\d+)?)%", message):
        assert float(left) < float(right), message


def test_global_dialogue_message_when_only_scene_count_fails() -> None:
    rich = " ".join([DIALOGUE] * 3)
    message = _global_dialogue_message(_scenes(OPENING, SILENT, rich, rich, UPDATES, SILENT))
    assert "pocas escenas con diálogo directo (2/5; mínimo 3)" in message
    assert " < " not in message
    assert "sí cumple el piso de 19%" in message


def test_global_dialogue_message_when_only_ratio_fails() -> None:
    filler = " ".join([SILENT] * 30)
    texts = [f"{DIALOGUE} {filler}"] * 6
    message = _global_dialogue_message(_scenes(*texts))
    assert "proporción global por debajo del piso" in message
    assert "objetivo del canal: 22%" in message
    assert "pocas escenas" not in message
    _assert_no_contradiction(message)


def test_global_dialogue_message_truncates_instead_of_rounding() -> None:
    """633 de 3.333 palabras es 18.99%: no puede mostrarse como "19.0% < 19%"."""
    quoted = " ".join(["palabra"] * 633)
    silent = " ".join(["relato"] * (3333 - 633))
    status = evaluate_confession_global_dialogue(
        _scenes(*[f'"{quoted}" {silent}.'] * 3), min_dialogue_ratio=MIN_RATIO
    )
    assert 0.1895 < status.ratio < 0.19
    assert "18.9% < 19%" in status.describe_failure()
    _assert_no_contradiction(status.describe_failure())


def test_dialogue_targets_prioritize_silent_central_scenes() -> None:
    def pick(*texts: str) -> list[int]:
        return [
            pos + 1
            for pos in select_confession_dialogue_repair_positions(_scenes(*texts), min_dialogue_ratio=MIN_RATIO)
        ]

    assert pick(OPENING, SILENT, SILENT, SILENT, UPDATES, SILENT) == [3, 4, 2, 5]
    rich = " ".join([DIALOGUE] * 3)
    assert pick(OPENING, rich, rich, SILENT, UPDATES, SILENT) == [4, 5]
    # Caso real: 3 y 4 ya tenían diálogo; reescribir la 3 nunca llegaba a 3 escenas dialogadas.
    assert pick(OPENING, SILENT, rich, rich, UPDATES, SILENT) == [2, 5]


def test_low_dialogue_global_repairs_silent_central_scenes_before_failing_gate() -> None:
    provider = _Provider(lambda sid, _call: OTHER_DIALOGUES[sid])
    scenes = _scenes(OPENING, DIALOGUE, SILENT, SILENT, UPDATES, SILENT)
    repaired = _run_gate(scenes, provider)
    assert provider.scene_ids == [3, 4]
    for _sid, system in provider.calls:
        assert SILENT in system
        assert "AHORA el 0% de las palabras es diálogo. META: al menos el 35%" in system
    assert evaluate_confession_global_dialogue(repaired.scenes, min_dialogue_ratio=MIN_RATIO).hard_ok
    assert [s.narration_text for i, s in enumerate(repaired.scenes) if i not in (2, 3)] == [
        s.narration_text for i, s in enumerate(scenes) if i not in (2, 3)
    ]


def test_low_dialogue_global_tries_three_scenes_once_each() -> None:
    provider = _Provider(lambda _sid, _call: SILENT)
    with pytest.raises(DeterministicQAGateError, match="confession_low_dialogue_global"):
        _run_gate(_scenes(OPENING, SILENT, SILENT, SILENT, UPDATES, SILENT), provider)
    assert provider.scene_ids == [3, 4, 2]


def test_continuity_attempts_do_not_consume_dialogue_repairs() -> None:
    """La continuidad del Acto 4 se repara primero y la reparación de diálogo conserva su cupo propio."""
    rich = " ".join([DIALOGUE] * 3)
    replies = {1: WRONG_DAY_UPDATES, 2: UPDATES}
    provider = _Provider(lambda sid, call: replies[call] if sid == 5 else OTHER_DIALOGUES[sid])
    repaired = _run_gate(
        _scenes(OPENING, SILENT, rich, rich, WRONG_DAY_UPDATES, SILENT),
        provider,
        extra_finding=_wrong_day_finding,
    )
    assert provider.scene_ids == [5, 5, 2]
    assert repaired.scenes[4].narration_text == UPDATES
    assert repaired.scenes[1].narration_text == OTHER_DIALOGUES[2]
