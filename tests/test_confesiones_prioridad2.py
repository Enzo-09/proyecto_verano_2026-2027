"""Prioridad 2 de `confesiones`: diálogo mínimo real, presupuesto por acto y control de trama.

Los textos reproducen los fallos de la corrida `20261231_005`: 9.4% de diálogo con 22% configurado, las dos
actualizaciones en la Escena 1, la renuncia contada en 4 escenas y Sebastián presentado con dos vínculos distintos.
"""

from __future__ import annotations

import importlib
import re
import types
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from src.models import BlueprintBlock, CastBible, ContemporarySceneRegenerationOutput, Scene, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    compute_direct_dialogue_ratio,
    compute_script_global_dialogue_stats,
    detect_confession_premature_resolution,
    detect_confession_repeated_outcomes,
    detect_confession_rewrite_regressions,
    detect_confession_role_contradictions,
    evaluate_confession_global_dialogue,
    find_cast_role_contradictions,
    find_confession_premature_resolution,
    resolve_confession_dialogue_floor,
    resolve_confession_scene_dialogue_target,
    resolve_confession_scene_role,
    resolve_confession_scene_word_budgets,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "prompts"
CFG = load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]
MIN_RATIO = float(CFG.script.min_dialogue_ratio or 0)

QUESTION = "¿Soy el malo por lo que hice cuando descubrí que mi novia me engañaba?"
TALK = '"Explícame esto ahora mismo", le dije. "No sé a qué te refieres, Martín", me contestó.'
NARRATED = "Revisé los recibos del departamento y guardé cada transferencia en una carpeta del estudio contable."
ACT4 = (
    f"Esa tarde la esperé con la abogada. {TALK}\n\n"
    'Actualización: dos semanas después me llamó llorando. "Perdóname, fue un error", me dijo.\n\n'
    "Segunda actualización, tres meses después: Valeria renunció a sus derechos sobre el departamento. "
    '"Ya no hay nada que hablar entre nosotros", le contesté.'
)
OUTRO = "El karma a veces usa carpeta y sello. ¿Ustedes qué habrían hecho? Suscríbanse para más confesiones."

CAST = CastBible(
    narrator_gender="male",
    narrator_role="contable independiente de 35 años",
    antagonist_name="Valeria",
    antagonist_relation="novia",
    supporting_characters=["Sebastián (amante de Valeria)", "Dra. Carolina Méndez (abogada de familia)"],
    core_asset_or_conflict="departamento compartido",
)


def _scenes(*texts: str) -> list[Scene]:
    return [
        Scene(
            scene_id=i,
            chapter_title=f"Parte {i}",
            narration_text=text,
            visual_prompt="departamento actual de noche",
            mood="tenso",
        )
        for i, text in enumerate(texts, start=1)
    ]


def _good_scenes(**overrides: str) -> list[Scene]:
    texts = {
        "s1": f"{QUESTION} Todo se rompió un miércoles.",
        "s2": f"{NARRATED} {TALK}",
        "s3": f"{TALK} {NARRATED}",
        "s4": f"{NARRATED} {TALK}",
        "s5": ACT4,
        "s6": OUTRO,
    }
    return _scenes(*{**texts, **overrides}.values())


def _script(scenes: list[Scene], channel_id: str = "confesiones_venganza_es") -> ScriptDocument:
    return ScriptDocument(
        job_id="j",
        channel_id=channel_id,
        title="Mi novia me engañó en su viaje",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )


def _blocks() -> list[BlueprintBlock]:
    beats = [
        ["Martín recibe un archivo con capturas"],
        ["Martín y Valeria pagan el departamento a medias"],
        ["Valeria niega el engaño en el estudio"],
        ["Martín revisa el contrato con la Dra. Méndez"],
        ["Martín envía las pruebas a los padres de Valeria", "Valeria renuncia al departamento"],
        ["Comentario final"],
    ]
    purposes = ["hook_paradox", "setting_scene", "rising_detail", "turning_point", "aftermath", "reflection_outro"]
    return [
        BlueprintBlock(block_index=i, title=f"Bloque {i}", target_words=533, purpose=purpose, beats=beat)  # type: ignore[arg-type]
        for i, (beat, purpose) in enumerate(zip(beats, purposes, strict=True), start=1)
    ]


class _Provider:
    """LLM falso: registra `(escena, system)` y responde con `reply(escena)`."""

    def __init__(self, reply: Callable[[int], str]) -> None:
        self.reply = reply
        self.calls: list[tuple[int, str]] = []

    def generate(self, *, system: str, prompt: str, **kw: object) -> LLMResponse:
        sid = int(re.search(r"ÚNICAMENTE (?:en )?la Escena (\d+)", system).group(1))  # type: ignore[union-attr]
        self.calls.append((sid, system))
        text = self.reply(sid)
        return LLMResponse(
            content=text
            if kw.get("json_schema") is None
            else ContemporarySceneRegenerationOutput(narration_text=text, chapter_title=None, visual_prompt=None),
            input_tokens=1,
            output_tokens=1,
            model="m",
            estimated_cost_usd=0.0,
        )


_NEW_CATEGORIES = (
    "low_dialogue",
    "premature_resolution",
    "repeated_outcome",
    "role_contradiction",
    "_updates",
)


def _run_gate(scenes: list[Scene], provider: _Provider) -> ScriptDocument:
    """Gate y auto-reparación reales; solo se filtran las reglas de prosa ajenas a estas categorías."""
    blueprint = types.SimpleNamespace(cast_bible=CAST, blocks=_blocks())
    real_gate = stage_script.run_script_console_qa_gate

    def _filtered(script: ScriptDocument, **kwargs: object):
        report = real_gate(script, **{**kwargs, "blueprint": types.SimpleNamespace(cast_bible=CAST)})
        report.findings[:] = [f for f in report.findings if any(c in f.category for c in _NEW_CATEGORIES)]
        return report

    with patch.object(stage_script, "run_script_console_qa_gate", _filtered):
        return stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="j",
            script=_script(scenes),
            channel_cfg=CFG,
            prompts_root=PROMPTS,
            provider=provider,
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=2000,
            blueprint=blueprint,
            test_mode=False,
        )


# --- (a) Diálogo mínimo -------------------------------------------------------------------------------


def _nine_percent_scenes() -> list[Scene]:
    """Mismo reparto que la corrida real: ~10% sin contar el cierre, con diálogo en todas las escenas centrales."""
    filler = " ".join([NARRATED] * 5)
    act4 = ACT4.replace("Esa tarde", f"{filler} Esa tarde")
    scenes = _good_scenes(
        s2=" ".join([NARRATED] * 7), s3=f"{filler} {TALK}", s4=f"{filler} {TALK}", s5=act4, s6=f"{NARRATED} {OUTRO}"
    )
    assert 0.09 <= compute_script_global_dialogue_stats(scenes)[0] <= 0.11
    return scenes


def test_nine_percent_dialogue_fails_with_22_configured() -> None:
    report = run_script_console_qa_gate(_script(_nine_percent_scenes()), channel_cfg=CFG, blueprint=None)
    (finding,) = [f for f in report.errors if f.category == "confession_low_dialogue_global"]
    assert "< 19%; objetivo del canal: 22%" in finding.message


def test_nine_percent_dialogue_is_repaired_before_blocking() -> None:
    # Réplicas distintas por escena: se descarta un candidato que copia frases de una escena vecina.
    talks = {
        2: '"¿Cuándo me devuelves el dinero?", le pregunté. "Apenas consiga trabajo, te lo juro", prometió Valeria.',
        3: '"Anoche llamé y nadie atendió", reclamé. "Mi teléfono estaba sin batería, no exageres", dijo ella.',
        4: '"Tengo copia de cada contrato", anuncié. "Estás inventando todo para lastimarme", gritó Valeria.',
        5: '"Firma y terminemos con esto", pedí. "Jamás pensé que llegarías tan lejos", murmuró ella.',
    }
    scenes = _nine_percent_scenes()
    provider = _Provider(lambda sid: f"{scenes[sid - 1].narration_text} {talks[sid]} {talks[sid]} {talks[sid]}")
    repaired = _run_gate(_nine_percent_scenes(), provider)
    assert {sid for sid, _system in provider.calls} <= {2, 3, 4, 5}
    assert all("Único objetivo: más diálogo directo" in system for _sid, system in provider.calls)
    assert compute_script_global_dialogue_stats(repaired.scenes)[0] >= MIN_RATIO


def test_nine_percent_dialogue_blocks_when_repair_does_not_help() -> None:
    scenes = _nine_percent_scenes()
    provider = _Provider(lambda sid: scenes[sid - 1].narration_text)
    with pytest.raises(DeterministicQAGateError, match="confession_low_dialogue_global"):
        _run_gate(scenes, provider)
    assert len({sid for sid, _system in provider.calls}) == stage_script.MAX_CONFESSION_DIALOGUE_SCENE_REPAIRS


@pytest.mark.parametrize(
    ("configured", "floor"), [(0.08, 0.08), (0.12, 0.12), (0.18, 0.18), (0.20, 0.18), (0.22, 0.19), (0.30, 0.27)]
)
def test_dialogue_floor_follows_channel_config(configured: float, floor: float) -> None:
    def _status(ratio: float):
        quoted = round(ratio * 1000)
        text = f'"{" ".join(["voz"] * quoted)}" {" ".join(["relato"] * (1000 - quoted))}.'
        return evaluate_confession_global_dialogue(_scenes(*[text] * 3), min_dialogue_ratio=configured)

    assert resolve_confession_dialogue_floor(configured) == pytest.approx(floor)
    assert _status(floor + 0.001).hard_ok
    assert not _status(floor - 0.001).hard_ok


def test_low_dialogue_is_not_enforced_in_test_mode() -> None:
    report = run_script_console_qa_gate(_script(_nine_percent_scenes()), channel_cfg=CFG, test_mode=True)
    assert not [f for f in report.findings if "low_dialogue" in f.category]


@pytest.mark.parametrize("reply", [TALK, f"{NARRATED} " * 5 + f'{TALK} {TALK} "María", le repliqué, sintiend'])
def test_dialogue_repair_cannot_shorten_or_cut_the_scene(reply: str) -> None:
    """Caso real: una reparación subió el porcentaje dejando una escena de 500 palabras en 89."""
    scenes = _nine_percent_scenes()
    provider = _Provider(lambda _sid: reply)
    with pytest.raises(DeterministicQAGateError, match="confession_low_dialogue_global"):
        _run_gate(scenes, provider)


# --- Presupuesto por acto -----------------------------------------------------------------------------


@pytest.mark.parametrize("total", [5, 6, 7])
def test_budgets_and_dialogue_targets_add_up_to_channel_minimum(total: int) -> None:
    budgets = resolve_confession_scene_word_budgets(total, 3200)
    roles = [resolve_confession_scene_role(pos, total) for pos in range(total)]
    assert sum(budgets) == pytest.approx(3200, abs=total)
    dialogue_words = sum(
        words * resolve_confession_scene_dialogue_target(role, MIN_RATIO)
        for words, role in zip(budgets, roles, strict=True)
    )
    assert dialogue_words / sum(budgets) >= MIN_RATIO, "Cumplir cada escena debe alcanzar para el guion completo"


def test_blueprint_budget_replaces_flat_split_only_in_confesiones() -> None:
    blueprint = types.SimpleNamespace(blocks=_blocks())
    blueprint.model_copy = lambda update: types.SimpleNamespace(**update)
    rebalanced = stage_script._rebalance_blueprint_target_words(
        blueprint, target_words=3200, channel_mode="confesiones_venganza"
    )
    assert [b.target_words for b in rebalanced.blocks] == [200, 500, 900, 700, 700, 200]
    untouched = stage_script._rebalance_blueprint_target_words(
        blueprint, target_words=3200, channel_mode="relatos_nocturnos"
    )
    assert untouched is blueprint


def test_word_gate_does_not_inflate_opening_and_outro() -> None:
    def _words(n: int) -> str:
        return " ".join(["palabra"] * n) + "."

    script = _script(_scenes(*(_words(n) for n in (200, 500, 600, 700, 700, 200))))
    budgets = resolve_confession_scene_word_budgets(6, 3200)
    gate = stage_script.evaluate_script_word_count_gate(script, target_words=3200, scene_word_budgets=budgets)
    assert gate.short_scene_ids == [3]
    assert (gate.target_for(3), gate.min_for(3)) == (900, 720)
    # Sin presupuesto (los demás canales) todas se miden contra el promedio, como antes.
    flat = stage_script.evaluate_script_word_count_gate(script, target_words=3200)
    assert flat.short_scene_ids == [1, 6]
    assert flat.target_for(1) == flat.per_scene_target and flat.min_for(1) == flat.per_scene_min


@pytest.mark.parametrize(
    ("template", "max_words"),
    [
        ("01a_outline_confesiones_venganza.md", 900),
        ("01b_block_writer_confesiones_venganza.md", 600),
        ("01i_expand_short_scene_confesiones_venganza.md", 320),
        ("01m_repair_scene_qa_confesiones_venganza.md", 420),
        ("01q_repair_scene_dialogue_confesiones_venganza.md", 320),
    ],
)
def test_scene_prompts_stay_short_for_every_act(template: str, max_words: int) -> None:
    raw = (PROMPTS / template).read_text(encoding="utf-8")
    for pos in range(6):
        prompt = stage_script._select_confession_prompt_sections(
            raw, role=resolve_confession_scene_role(pos, 6), total_scenes=6
        )
        assert len(prompt.split()) <= max_words, f"{template}, escena {pos + 1}: {len(prompt.split())} palabras"


# --- (b) Roles de la Cast Bible -----------------------------------------------------------------------


def test_lover_called_my_brother_fails_role_consistency() -> None:
    scenes = _good_scenes(s4=f"Recuerdo el mensaje que le envié a mi hermano Sebastián esa noche. {TALK}")
    (issue,) = detect_confession_role_contradictions(scenes, CAST)
    assert (issue.scene_id, issue.severity) == (4, "error")
    assert "mi hermano Sebastián" in issue.message and "amante de Valeria" in issue.message
    report = run_script_console_qa_gate(
        _script(scenes), channel_cfg=CFG, blueprint=types.SimpleNamespace(cast_bible=CAST)
    )
    assert [f.scene_id for f in report.errors if f.category == "confession_role_contradiction"] == [4]


def test_role_contradiction_is_repaired_in_its_scene() -> None:
    fixed = f"Recuerdo el mensaje que encontré de Sebastián esa noche. {TALK}"
    provider = _Provider(lambda _sid: fixed)
    repaired = _run_gate(_good_scenes(s4=fixed.replace("que encontré de", "que le envié a mi hermano")), provider)
    ((scene_id, system),) = provider.calls
    assert scene_id == 4 and "pero Sebastián es 'amante de Valeria'" in system
    assert repaired.scenes[3].narration_text == fixed


def test_declared_brother_introduced_as_stranger_is_a_contradiction() -> None:
    """Caso literal de la corrida: la ficha decía "hermano menor" y la Escena 1, "un tal Sebastián"."""
    cast = CAST.model_copy(update={"supporting_characters": ["Sebastián (hermano menor)"]})
    text = "Eran capturas de pantalla de WhatsApp con un tal Sebastián."
    assert [hit[2] for hit in find_cast_role_contradictions(text, cast)] == ["un tal Sebastián"]
    assert find_cast_role_contradictions(text, CAST) == [], "Para el amante declarado, sí es un desconocido"


@pytest.mark.parametrize(
    ("declared", "text", "contradicts"),
    [
        ("Diego (compañero de trabajo)", "Hablé con mi primo Diego.", True),
        ("Diego (compañero de trabajo)", "Diego, mi hermano, me llamó.", True),
        ("Diego (compañero de trabajo)", "Mi amigo Diego me avisó.", False),
        ("Diego (compañero de trabajo)", "Diego era como mi hermano.", False),
        ("Diego (compañero de trabajo)", "Llamé a Diego, mi hermana y mi mamá.", False),
        ("Diego (compañero de trabajo)", '"Mi hermano Diego no hizo nada", dijo ella.', False),
        ("Diego (hermano menor)", "Mi hermano Diego me avisó.", False),
        ("Diego (hermano de Valeria)", "Mi cuñado Diego me avisó.", False),
        ("Diego (hermano de Valeria)", "Mi hermano Diego me avisó.", True),
        ("Diego", "Mi hermano Diego me avisó.", False),
    ],
)
def test_role_consistency_matrix(declared: str, text: str, contradicts: bool) -> None:
    cast = CAST.model_copy(update={"supporting_characters": [declared]})
    assert bool(find_cast_role_contradictions(text, cast)) is contradicts


def test_partner_evolution_is_not_a_contradiction() -> None:
    cast = CAST.model_copy(update={"antagonist_relation": "esposa"})
    assert find_cast_role_contradictions("Cuando Valeria era mi novia todo iba bien. Mi exesposa Valeria.", cast) == []
    assert find_cast_role_contradictions("Mi hermana Valeria me llamó.", cast)


# --- (c) Desenlace adelantado o repetido --------------------------------------------------------------

LEAKED_OPENING = (
    f"{QUESTION} Eran capturas de Valeria con otro hombre. Envié la carpeta a sus padres por impulso.\n\n"
    "Tres meses después, Valeria renunció a sus derechos sobre el departamento familiar. "
    "Simplemente me alegré de haber terminado con esa relación."
)


def test_outcome_leaked_in_scene_one_fails() -> None:
    (issue,) = detect_confession_premature_resolution(_good_scenes(s1=LEAKED_OPENING))
    assert (issue.scene_id, issue.severity) == (1, "error")
    for expected in ("entrega las pruebas a terceros", "renuncia a la propiedad", "cierre definitivo", "Escena 5"):
        assert expected in issue.message
    report = run_script_console_qa_gate(_script(_good_scenes(s1=LEAKED_OPENING)), channel_cfg=CFG, blueprint=None)
    assert [f.scene_id for f in report.errors if f.category == "confession_premature_resolution"] == [1]


def test_update_block_in_scene_one_fails() -> None:
    leaked = f"{QUESTION}\n\nActualización: al día siguiente recibí una carta documento de su abogado."
    report = run_script_console_qa_gate(_script(_good_scenes(s1=leaked)), channel_cfg=CFG, blueprint=None)
    assert [f.scene_id for f in report.errors if f.category == "confession_misplaced_updates"] == [1]


def test_leaked_opening_is_repaired_back_to_its_budget() -> None:
    fixed = f"{QUESTION} Todo se rompió un miércoles."
    long_leak = f"{LEAKED_OPENING} {' '.join([NARRATED] * 30)}"
    provider = _Provider(lambda _sid: fixed)
    scenes = _good_scenes(s1=long_leak, s3=" ".join([TALK] * 12), s4=" ".join([TALK] * 12))
    repaired = _run_gate(scenes, provider)
    ((scene_id, system),) = provider.calls
    assert scene_id == 1
    assert "~200 palabras" in system, "La reparación no debe conservar el largo de la escena desbordada"
    assert "- Martín envía las pruebas a los padres de Valeria" in system
    assert repaired.scenes[0].narration_text == fixed


@pytest.mark.parametrize(
    ("role", "text"),
    [
        ("apertura", f"{QUESTION} Le mandé un mensaje a mi mamá y me fui a dormir."),
        ("apertura", "¿Soy el malo por cancelar la boda después de descubrir que me robaba?"),
        ("acto_1", "Cuando ella perdió su trabajo, yo pagué todo durante dos años."),
        ("acto_1", "Dos años después de casarnos perdió su trabajo y me hice cargo."),
        ("acto_2", '"Al final te vas a quedar en la calle", me gritó.'),
        ("acto_2", "Quería que yo renunciara a mi parte del departamento."),
        ("acto_2", "No volví a hablar del tema esa semana."),
        ("acto_3", "Cancelé las tarjetas esa misma noche."),
        ("acto_3", "No he tenido noticias tuyas."),
        ("acto_4", "Tres meses después perdió su trabajo y no la volví a ver."),
    ],
)
def test_backstory_threats_and_act4_are_not_spoilers(role: str, text: str) -> None:
    assert find_confession_premature_resolution(text, role) == []  # type: ignore[arg-type]


def test_same_outcome_retold_across_scenes_is_flagged_outside_act4() -> None:
    told = "Tres meses después, Valeria renunció formalmente a la propiedad del departamento."
    scenes = _good_scenes(s3=f"{TALK} {told}", s6=f"Al final, Valeria renunció a su parte en el departamento. {OUTRO}")
    assert [i.scene_id for i in detect_confession_premature_resolution(scenes)] == [3]
    repeated = detect_confession_repeated_outcomes(scenes)
    assert [(i.scene_id, i.severity) for i in repeated] == [(6, "error")]
    assert "corresponde a la Escena 5" in repeated[0].message
    # Con el desenlace solo en el Acto 4, el cierre puede comentarlo una vez.
    assert detect_confession_repeated_outcomes(_good_scenes(s6=scenes[5].narration_text)) == []


def test_healthy_confession_has_no_plot_findings() -> None:
    scenes = _good_scenes()
    assert detect_confession_premature_resolution(scenes) == []
    assert detect_confession_repeated_outcomes(scenes) == []
    assert detect_confession_role_contradictions(scenes, CAST) == []


def test_rewrites_that_break_plot_or_dilute_dialogue_are_regressions() -> None:
    scenes = _good_scenes()

    def _regressions(pos: int, text: str) -> list[str]:
        return detect_confession_rewrite_regressions(
            scenes, pos, text, min_dialogue_ratio=MIN_RATIO, cast_bible=CAST
        )

    assert _regressions(0, LEAKED_OPENING) == ["confession_premature_resolution"]
    assert _regressions(3, f"Mi hermano Sebastián vino. {TALK}") == ["confession_role_contradiction"]
    assert _regressions(2, f"{TALK} {' '.join([NARRATED] * 10)}") == ["confession_low_dialogue"]
    assert _regressions(2, f"{TALK} {NARRATED} {TALK}") == []


# --- Contexto de continuidad del redactor -------------------------------------------------------------


def test_forbidden_reveals_name_the_revenge_until_act4() -> None:
    blocks = _blocks()
    for pos in range(4):
        text = stage_script.build_confession_forbidden_reveals(blocks, pos)
        assert "envía las pruebas a los padres" in text and "renuncia al departamento" in text
        assert len(text.splitlines()) <= 5 and len(text) <= 600
    assert stage_script.build_confession_forbidden_reveals(blocks, 4) == "(nada pendiente)"


def test_forbidden_reveals_never_forbid_what_the_block_must_write() -> None:
    blocks = _blocks()
    blocks[2] = blocks[2].model_copy(update={"do_not_reveal_yet": [blocks[2].beats[0], "La cuenta secreta"]})
    text = stage_script.build_confession_forbidden_reveals(blocks, 2)
    assert "La cuenta secreta" in text and blocks[2].beats[0] not in text


def test_block_is_checked_before_writing_the_next_one() -> None:
    def _categories(text: str, role: str) -> list[str]:
        issues = stage_script._confession_block_issues(
            text, role=role, cast_bible=CAST, min_dialogue_ratio=MIN_RATIO
        )
        return [category for category, _fix in issues]

    assert _categories(LEAKED_OPENING, "apertura") == ["confession_premature_resolution"]
    assert _categories(NARRATED, "acto_2") == ["confession_low_dialogue"]
    assert _categories(f"{TALK} Mi primo Sebastián me escribió.", "acto_3") == ["confession_role_contradiction"]
    assert _categories(f"{NARRATED} {TALK}", "acto_2") == []
    assert compute_direct_dialogue_ratio(NARRATED)[0] == 0.0


def test_block_check_catches_missing_updates_and_very_short_blocks() -> None:
    def _categories(text: str, role: str, target_words: int) -> list[str]:
        issues = stage_script._confession_block_issues(
            text, role=role, cast_bible=CAST, min_dialogue_ratio=MIN_RATIO, target_words=target_words
        )
        return [category for category, _fix in issues]

    act4_without_updates = ACT4.split("\n\n")[0]
    assert _categories(act4_without_updates, "acto_4", 20) == ["confession_missing_updates"]
    assert _categories(ACT4, "acto_4", 700) == ["confession_short_block"]
    assert _categories(ACT4, "acto_4", 100) == []


def test_updates_planned_in_the_outro_move_to_act4() -> None:
    """Caso real de `qwen2.5:7b`: el outline puso las dos actualizaciones en el bloque de cierre."""
    blocks = _blocks()
    updates = ["Actualización 1 (3 semanas después): Valeria llama", "Actualización final (4 meses después): se muda"]
    blocks[5] = blocks[5].model_copy(update={"title": "Actualización final: desenlace y cierre", "beats": updates})
    blueprint = types.SimpleNamespace(blocks=blocks)
    blueprint.model_copy = lambda update: types.SimpleNamespace(**update)
    moved = stage_script._move_confession_update_beats_to_act4(blueprint).blocks
    assert moved[4].beats == [*blocks[4].beats, *updates]
    assert "ctualización" not in moved[5].title + " ".join(moved[5].beats)
    assert [b.beats for b in moved[:4]] == [b.beats for b in blocks[:4]]
    healthy = types.SimpleNamespace(blocks=moved)
    assert stage_script._move_confession_update_beats_to_act4(healthy) is healthy


def test_missing_updates_are_requested_before_dialogue_not_together() -> None:
    """Con los dos pedidos juntos, `gemma3:12b` mejoraba el diálogo y omitía las actualizaciones."""
    # Sin las réplicas de `TALK`, que ya están en la escena anterior: copiarlas descarta el candidato.
    silent_act4 = ACT4.replace(TALK, "Le mostré la carpeta y bajó la mirada.").replace('"', "")
    narrated_act4 = " ".join([NARRATED] * 2)
    replies = iter(
        [
            silent_act4,
            'La esperé en el estudio. "Esto termina hoy mismo", avisé. "Eres muy cruel", murmuró.',
            'Dos semanas después llamó llorando. "Perdóname, fue un error", dijo. "Ya es tarde para eso", contesté.',
            'Valeria renunció al departamento. "¿Podemos hablar un rato?", escribió. "No queda nada pendiente", respondí.',
        ]
    )
    provider = _Provider(lambda _sid: next(replies))
    repaired = _run_gate(_good_scenes(s5=narrated_act4), provider)
    updates_request, *dialogue_requests = (system for _sid, system in provider.calls)
    assert {sid for sid, _system in provider.calls} == {5}
    assert "Son EXACTAMENTE 2 actualizaciones" in updates_request
    assert "más diálogo directo" not in updates_request
    assert dialogue_requests and all("más diálogo directo" in system for system in dialogue_requests)
    assert all("tres meses después:" not in system for system in dialogue_requests), "El encabezado no se le envía"
    act4 = repaired.scenes[4].narration_text
    assert "\n\nActualización: " in act4 and "\n\nSegunda actualización, tres meses después: " in act4
    assert compute_direct_dialogue_ratio(act4)[0] > compute_direct_dialogue_ratio(silent_act4)[0]


def test_cast_bible_must_reuse_outline_names() -> None:
    """Caso real: el outline llamaba María a la novia y la ficha Valeria; el guion mezclaba los dos nombres."""
    valeria = CAST
    maria = CAST.model_copy(update={"antagonist_name": "Maria"})
    outline = ["Ana Martínez", "María Hernández"]
    assert not stage_script.cast_antagonist_in_outline(valeria, outline)
    assert stage_script.cast_antagonist_in_outline(maria, outline)
    assert stage_script.cast_antagonist_in_outline(valeria, ["Yo", "Vecina"]), "Sin nombres propios no hay qué comparar"


def test_cast_and_outline_prompts_do_not_suggest_names_to_copy() -> None:
    cast_prompt = (PROMPTS / "01_cast_bible_confesiones_venganza.md").read_text(encoding="utf-8")
    outline_prompt = (PROMPTS / "01a_outline_confesiones_venganza.md").read_text(encoding="utf-8")
    assert "{{outline_characters}}" in cast_prompt
    assert not re.search(r"Valeria|Rodrigo|Sebastián|Carolina Méndez|Esteban|Tomás", cast_prompt)
    characters_line = next(line for line in outline_prompt.splitlines() if '"characters"' in line)
    assert "narrador" in characters_line and "antagonista" in characters_line


# --- Otros canales ------------------------------------------------------------------------------------


@pytest.mark.parametrize("channel_id", ["relatos_nocturnos_es", "horror_nosleep_en"])
def test_other_channels_never_get_confession_findings(channel_id: str) -> None:
    cfg = load_channel_config(channel_id, channels_dir=REPO_ROOT / "channels")[0]
    scenes = _good_scenes(s1=LEAKED_OPENING, s3=NARRATED, s4=NARRATED)
    report = run_script_console_qa_gate(_script(scenes, channel_id), channel_cfg=cfg, blueprint=None)
    assert not [f for f in report.findings if f.category.startswith("confession_")]
