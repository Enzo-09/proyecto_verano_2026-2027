"""Medición justa, alerta de presupuesto y reparación quirúrgica del diálogo global (caso `20270101_003`, 19.7%)."""

from __future__ import annotations

import importlib
import logging
import re
import types
from collections.abc import Callable
from pathlib import Path

import pytest

from src.models import CastBible, Scene, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    compute_direct_dialogue_ratio,
    compute_script_global_dialogue_stats,
    detect_confession_new_repetitions,
    evaluate_confession_global_dialogue,
    resolve_confession_scene_dialogue_target,
    run_script_console_qa_gate,
    select_confession_dialogue_repair_positions,
    split_confession_update_sections,
)
from src.utils import get_logger, load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = REPO_ROOT / "prompts"
_BASE_CFG = load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]
# Guion corto: solo se desactiva el largo mínimo del canal; el resto del gate corre completo y sin filtros.
CFG = _BASE_CFG.model_copy(
    update={"script": _BASE_CFG.script.model_copy(update={"min_words": None, "max_words": None, "target_words": None})}
)
TARGET = float(CFG.script.min_dialogue_ratio or 0)

CAST = CastBible(
    narrator_gender="male",
    narrator_role="contador independiente de 35 años",
    antagonist_name="Valeria",
    antagonist_relation="novia",
    supporting_characters=["Sebastián (amante de Valeria)", "Carolina (abogada)"],
    core_asset_or_conflict="departamento compartido",
)

HOOK = (
    "¿Soy el malo por lo que hice cuando descubrí que mi novia me engañaba? Todo se rompió un miércoles, con una "
    "captura que llegó a mi celular mientras preparaba la cena."
)
ACT_1 = (
    "Trabajo como contador desde hace diez años y cada recibo del departamento salió de mi bolsillo. Valeria estudiaba "
    "de noche y prometía devolverme la mitad cuando consiguiera empleo. Una mañana, entre tazas de café, me dijo que "
    "confiaba en mi orden para los papeles. Le respondí que para eso estábamos los dos. Poco después empezó a volver "
    "tarde, siempre con una excusa distinta y el teléfono boca abajo."
)
ACT_2 = (
    "Esa semana la esperé despierto en la cocina. \"¿Dónde estuviste hasta las dos de la mañana?\", le pregunté. "
    '"En la casa de una compañera, no empieces otra vez", contestó sin mirarme. Discutimos sobre el dinero que faltaba '
    "en la cuenta común y ella me pidió que dejara de revisarla. El viernes encontré dos entradas de cine en su abrigo. "
    '"Son de mi hermana, te lo juro por mi madre", dijo. '
    "Quise creerle aunque las fechas no coincidían con nada. Terminé la noche "
    "durmiendo en el sillón, con la luz del pasillo encendida."
)
ACT_3 = (
    "La prueba apareció en la impresora: un contrato de alquiler a nombre de Valeria y Sebastián. Guardé una copia y "
    'visité a Carolina el lunes temprano. "Necesito saber qué puedo reclamar", le dije. "Todo lo que pagaste está '
    'documentado, no firmes nada todavía", respondió ella. Después preparé una carpeta con cada transferencia ordenada '
    "por mes. \"Con esto no tiene salida\", comentó mi abogada. Durante la cena Valeria me preguntó por qué estaba tan callado y le contesté que era cansancio del cierre "
    "fiscal. Lavé los platos despacio, sabiendo que faltaban pocos días."
)
UPDATE_1 = "Actualización:"
UPDATE_2 = "Segunda actualización, tres meses después:"
ACT_4 = (
    'El sábado puse la carpeta sobre la mesa. "Esto es lo que voy a presentar", le anuncié. "No te atreverías nunca", '
    f"murmuró Valeria, pálida.\n\n{UPDATE_1} dos semanas más tarde ella llamó desde otro número para pedirme que "
    "retirara el reclamo, y me negué con calma.\n\n"
    f"{UPDATE_2} Valeria renunció a sus derechos sobre el departamento y Sebastián ya no vive con ella. "
    '"Ojalá pudiera volver atrás y arreglar todo lo que rompí entre nosotros dos este año, perdóname", me escribió '
    "ayer. Firmé los "
    "últimos papeles junto a Carolina y cerré la puerta sin rencor."
)
OUTRO = (
    "A veces la mejor respuesta cabe en una carpeta bien ordenada. ¿Ustedes habrían avisado antes o también habrían "
    "esperado en silencio? Los leo en los comentarios, y si les gustó esta confesión, suscríbanse para la próxima."
)

ACT_1_FIXED = (
    "Trabajo como contador desde hace diez años y cada recibo del departamento salió de mi bolsillo. Valeria estudiaba "
    'de noche. "Cuando consiga empleo te devuelvo la mitad, te lo prometo", repetía. Una mañana, entre tazas de café, '
    'levantó la vista. "Confío en tu orden para los papeles, mi amor", me dijo. "Para eso estamos los dos, tranquila", '
    "le respondí. Poco después empezó a volver tarde, siempre con una excusa distinta y el teléfono boca abajo."
)


def _scenes(**overrides: str) -> list[Scene]:
    texts = {"s1": HOOK, "s2": ACT_1, "s3": ACT_2, "s4": ACT_3, "s5": ACT_4, "s6": OUTRO} | overrides
    titles = ["La captura", "Diez años de recibos", "Dos entradas de cine", "La impresora", "La carpeta", "Ustedes"]
    return [
        Scene(scene_id=i, chapter_title=title, narration_text=text, visual_prompt="departamento de noche", mood="tenso")
        for i, (title, text) in enumerate(zip(titles, texts.values(), strict=True), start=1)
    ]


def _script(scenes: list[Scene]) -> ScriptDocument:
    return ScriptDocument(
        job_id="20270101_003",
        channel_id="confesiones_venganza_es",
        title="Mi novia firmó un contrato con otro y yo tenía los recibos",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )


class _Provider:
    """LLM falso de texto plano: responde con `reply(escena, texto_recibido)` y registra cada pedido."""

    def __init__(self, reply: Callable[[int, str], str]) -> None:
        self.reply = reply
        self.calls: list[tuple[int, str]] = []

    def generate(self, *, system: str, prompt: str, json_schema: object = None, **_kw: object) -> LLMResponse:
        assert json_schema is None, "En modo JSON la comilla de la réplica cierra el string y corta la escena"
        sid = int(re.search(r"ÚNICAMENTE la Escena (\d+)", system).group(1))  # type: ignore[union-attr]
        self.calls.append((sid, system))
        body = system.split('TEXTO A EDITAR:\n"""\n')[1].split('\n"""')[0]
        return LLMResponse(
            content=self.reply(sid, body), input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0
        )


def _run_gate(scenes: list[Scene], provider: _Provider) -> ScriptDocument:
    return stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20270101_003",
        script=_script(scenes),
        channel_cfg=CFG,
        prompts_root=PROMPTS,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=2000,
        blueprint=types.SimpleNamespace(cast_bible=CAST, blocks=[]),
        test_mode=False,
    )


def _global(scenes: list[Scene]) -> float:
    return compute_script_global_dialogue_stats(scenes)[0]


def _logs(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(rec.getMessage() for rec in caplog.records)


@pytest.fixture(autouse=True)
def _propagate_logs(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    # `get_logger` apaga `propagate` la primera vez: llamarlo antes para que `caplog` reciba los mensajes.
    monkeypatch.setattr(get_logger(stage_script.__name__), "propagate", True)
    caplog.set_level(logging.INFO)


# --- Medición -----------------------------------------------------------------------------------------


def test_outro_is_excluded_from_global_ratio() -> None:
    scenes = _scenes()
    assert _global(scenes) == _global(_scenes(s6=OUTRO * 5)) == _global(_scenes(s6='"No cuenta ni esta cita", dije.'))
    assert evaluate_confession_global_dialogue(scenes, min_dialogue_ratio=TARGET).total_scenes == 5


def test_pure_separator_is_excluded_from_global_ratio() -> None:
    with_separator = [*_scenes()[:4], _scenes()[4].model_copy(update={"narration_text": "Tres meses después."})]
    without = with_separator[:4]
    spoken = [compute_direct_dialogue_ratio(s.narration_text)[1] for s in without]
    words = [len(re.findall(r"\b\w+\b", s.narration_text)) for s in without]
    assert _global(with_separator) == pytest.approx(sum(spoken) / sum(words))


@pytest.mark.parametrize(("opening", "closing"), [("“", "”"), ("«", "»"), ("—", "—")])
def test_global_ratio_is_the_same_for_every_quote_style(opening: str, closing: str) -> None:
    def _restyle(text: str) -> str:
        if opening == "—":
            # Solo la primera réplica de la escena abre su propia línea con raya.
            return re.sub(r'"([^"\n]+)", ', r"\n—\1 —", text, count=1)
        return re.sub(r'"([^"\n]+)"', rf"{opening}\1{closing}", text)

    scenes = _scenes(s4=ACT_3.replace(', le dije. "Todo', ', le dije.\n"Todo'))
    styled = [s.model_copy(update={"narration_text": _restyle(s.narration_text)}) for s in scenes]
    assert any(opening in s.narration_text for s in styled)
    if opening == "—":
        assert "—Necesito saber qué puedo reclamar —le dije." in styled[3].narration_text
        styled = [scenes[0], scenes[1], scenes[2], styled[3], scenes[4], scenes[5]]
    assert _global(styled) == pytest.approx(_global(scenes))


def test_between_floor_and_target_is_a_warning_and_below_floor_an_error() -> None:
    def _severity(scenes: list[Scene]) -> str:
        report = run_script_console_qa_gate(
            _script(scenes), channel_cfg=CFG, blueprint=types.SimpleNamespace(cast_bible=CAST)
        )
        (finding,) = [f for f in report.findings if f.category == "confession_low_dialogue_global"]
        return finding.severity

    assert 0.19 <= _global(_scenes()) < TARGET
    assert _severity(_scenes()) == "warning"
    diluted = _scenes(s2=f"{ACT_1} {ACT_1.replace('Trabajo', 'Vivo')}")
    assert _global(diluted) < 0.19
    assert _severity(diluted) == "error"


# --- Presupuesto dinámico -----------------------------------------------------------------------------


def test_central_acts_ask_for_a_28_to_35_percent_floor() -> None:
    raw = (PROMPTS / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    for role in ("acto_2", "acto_3"):
        pct = stage_script._confession_dialogue_prompt_variables(role, target_words=900, min_dialogue_ratio=TARGET)
        assert 28 <= pct["scene_dialogue_pct"] <= 35
        assert resolve_confession_scene_dialogue_target(role, TARGET) >= 0.28
        section = stage_script._select_confession_prompt_sections(raw, role=role, total_scenes=6)
        assert "**PISO: al menos el {{scene_dialogue_pct}}% de las palabras" in section
    for role in ("apertura", "acto_1", "acto_4", "narrator_outro"):
        assert "**PISO:" not in stage_script._select_confession_prompt_sections(raw, role=role, total_scenes=6)


def _alert(role: str, *previous: str) -> str:
    return stage_script._build_confession_dialogue_alert(
        PROMPTS, role=role, previous_texts=previous, min_dialogue_ratio=TARGET
    )


def test_alert_reports_running_ratio_only_to_central_scenes() -> None:
    alert = _alert("acto_2", HOOK, ACT_1)
    assert alert.startswith("ALERTA DE DIÁLOGO: el guión acumulado va en 0%.")
    assert '("...")' in alert and "superar el 30%" in alert and "{{" not in alert
    assert len(alert.splitlines()) <= 2
    for role in ("apertura", "acto_1", "acto_4", "narrator_outro"):
        assert _alert(role, HOOK, ACT_1) == ""


@pytest.mark.parametrize(("ratio", "expected"), [(0.22, True), (0.235, True), (0.245, False), (0.40, False)])
def test_alert_stops_above_target_plus_two_points(ratio: float, expected: bool) -> None:
    spoken = round(ratio * 1000)
    text = f'"{" ".join(["voz"] * spoken)}" {" ".join(["relato"] * (1000 - spoken))}.'
    assert bool(_alert("acto_3", text)) is expected


# --- Reparación quirúrgica ----------------------------------------------------------------------------


def test_19_7_percent_script_is_repaired_and_passes_the_real_gate(caplog: pytest.LogCaptureFixture) -> None:
    scenes = _scenes()
    assert 0.196 <= _global(scenes) <= 0.199, f"{_global(scenes):.4f}"
    provider = _Provider(lambda _sid, _body: ACT_1_FIXED)
    repaired = _run_gate(scenes, provider)

    assert [sid for sid, _system in provider.calls] == [2], "Corta apenas alcanza el objetivo"
    assert _global(list(repaired.scenes)) >= TARGET
    assert [s.narration_text for s in repaired.scenes if s.scene_id != 2] == [
        s.narration_text for s in scenes if s.scene_id != 2
    ]
    system = provider.calls[0][1]
    assert ACT_1 in system and "AHORA el 0% de las palabras es diálogo. META: al menos el 35%" in system
    assert HOOK.split("? ")[1] in system, "Recibe el final de la escena anterior como contexto negativo"
    assert "Antagonista único: Valeria" in system and "{{" not in system and "[[" not in system
    logs = _logs(caplog)
    assert "reparación de diálogo 1/3, Escena 2/6: escena 0.0%, global 19.7% (objetivo 22.0%)" in logs
    assert re.search(r"Escena 2/6 ACEPTADA: escena 0\.0% -> \d+\.\d%, global 19\.7% -> \d+\.\d%", logs)


@pytest.mark.parametrize(
    ("bad_reply", "reason"),
    [
        (ACT_1_FIXED.replace("repetía", "repetía Fernanda"), "undeclared_character_name (Fernanda)"),
        (ACT_1, "el diálogo de la escena no sube"),
        ('Valeria estudiaba de noche. "Te devuelvo la mitad, te lo prometo", repetía.', "escena recortada"),
        (ACT_1_FIXED + ' Entonces ella dijo: "no me', "truncated_block_ending"),
        (ACT_1_FIXED + " Esa semana la esperé despierto en la cocina.", "repite frases de una escena vecina"),
        (re.sub(r"\b(?:me|mi|le)\b ", "", ACT_1_FIXED).replace("los dos", "ellos"), "confession_pov_shift"),
    ],
)
def test_bad_candidate_is_rolled_back_and_next_scene_is_tried(
    bad_reply: str, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    improved = {
        3: ACT_2.replace(
            "Discutimos sobre el dinero que faltaba en la cuenta común y ella me pidió que dejara de revisarla.",
            '"Falta dinero en la cuenta común y quiero saber por qué", insistí. "Deja de revisarla, no eres mi jefe", '
            "me gritó.",
        ),
        4: ACT_3.replace(
            "Durante la cena Valeria me preguntó por qué estaba tan callado y le contesté que era cansancio del cierre "
            "fiscal.",
            '"¿Por qué estás tan callado esta noche?", quiso saber Valeria en la cena. "Es cansancio por el cierre '
            'fiscal, nada más", le contesté.',
        ),
    }
    provider = _Provider(lambda sid, body: bad_reply if sid == 2 else improved.get(sid, body))
    scenes = _scenes()
    repaired = _run_gate(scenes, provider)
    tried = list(dict.fromkeys(sid for sid, _system in provider.calls))
    assert tried[0] == 2 and len(tried) >= 2
    assert repaired.scenes[1].narration_text == ACT_1, "Se conserva el original"
    assert _global(list(repaired.scenes)) > _global(scenes)
    assert re.search(r"Escena 2/6 DESCARTADA: .*" + re.escape(reason), _logs(caplog)), _logs(caplog)


def test_llm_failure_does_not_abort_a_script_above_the_floor() -> None:
    def _boom(_sid: int, _body: str) -> str:
        raise TimeoutError("TOTAL TIMEOUT")

    provider = _Provider(_boom)
    repaired = _run_gate(_scenes(), provider)
    assert [s.narration_text for s in repaired.scenes] == [s.narration_text for s in _scenes()]
    assert len({sid for sid, _system in provider.calls}) == stage_script.MAX_CONFESSION_DIALOGUE_SCENE_REPAIRS


def test_script_below_floor_still_blocks_when_no_repair_helps() -> None:
    diluted = _scenes(s2=f"{ACT_1} {ACT_1.replace('Trabajo', 'Vivo')}")
    with pytest.raises(DeterministicQAGateError, match=r"confession_low_dialogue_global.*< 19%"):
        _run_gate(diluted, _Provider(lambda _sid, body: body))


def test_ranking_goes_from_least_to_most_dialogue_without_hook_or_outro() -> None:
    scenes = _scenes()
    ranking = select_confession_dialogue_repair_positions(scenes, min_dialogue_ratio=TARGET)
    ratios = [compute_direct_dialogue_ratio(scenes[pos].narration_text)[0] for pos in ranking]
    assert sorted(ranking) == [1, 2, 3, 4] and ratios == sorted(ratios)
    talking_hook = _scenes(s1=f'{HOOK} "¿Quién te mandó eso?", preguntó. "Alguien que te conoce bien", le dije.')
    assert 0 in select_confession_dialogue_repair_positions(talking_hook, min_dialogue_ratio=0.5)


def test_stock_phrase_in_dialogue_is_not_a_repetition() -> None:
    """Caso real: se descartó una escena que pasaba de 8.6% a 15.0% porque una réplica decía "a qué te refieres"."""
    neighbor = '"¿A qué te refieres?", dijo él. Caminé hasta su oficina para discutir el contrato.'
    assert detect_confession_new_repetitions("Nada.", 'Nada. "¿A qué te refieres?", le dije.', [neighbor]) == []
    assert detect_confession_new_repetitions("Nada.", "Fui a su oficina para discutir.", [neighbor])
    tags = '"No firmes", le dije. "Ya es tarde", me contestó.'
    assert detect_confession_new_repetitions("Nada.", '"Basta", le dije. "Como quieras", me contestó.', [tags]) == []
    copied = 'Nada. "Caminé hasta su oficina para discutir el contrato", dijo.'
    assert detect_confession_new_repetitions("Nada.", copied, [neighbor])


# --- Acto 4 -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("second", [UPDATE_2, "Actualización final — 4 meses después:", "Segunda actualización:"])
def test_update_sections_keep_every_character(second: str) -> None:
    text = ACT_4.replace(UPDATE_2, second)
    sections = split_confession_update_sections(text)
    assert "".join(header + body for header, body in sections) == text
    assert [header.strip() for header, _body in sections] == ["", UPDATE_1, second]
    assert split_confession_update_sections(ACT_1) == [("", ACT_1)]


@pytest.mark.parametrize("model_adds_headers", [False, True])
def test_act4_repair_preserves_update_headers_exactly(model_adds_headers: bool) -> None:
    rich_1 = ACT_1_FIXED + ' "Gracias por bancarme todo este tiempo, en serio", agregó.'
    rich_2 = ACT_2.replace(
        "Terminé la noche",
        '"No me esperes para cenar mañana, tengo turno doble", avisó. Terminé la noche',
    )
    rich_3 = ACT_3.replace(
        "Lavé los platos",
        '"Mañana vuelvo tarde otra vez, no te quedes despierto", avisó Valeria. "Como prefieras", dije. Lavé los platos',
    )
    act4 = ACT_4.replace('"', "")
    scenes = _scenes(s2=rich_1, s3=rich_2, s4=rich_3, s5=act4)

    def _reply(_sid: int, body: str) -> str:
        edited = body.replace(
            "ella llamó desde otro número para pedirme que retirara el reclamo, y me negué con calma.",
            'ella llamó desde otro número. "Retira el reclamo, por favor, te lo suplico", lloró. "No voy a retirar '
            'nada, Valeria", contesté con calma.',
        ).replace(
            "Esto es lo que voy a presentar, le anuncié. No te atreverías nunca, murmuró Valeria, pálida.",
            '"Esto es lo que voy a presentar", le anuncié. "No te atreverías nunca", murmuró Valeria, pálida.',
        )
        return f"Actualización: {edited}" if model_adds_headers else edited

    provider = _Provider(_reply)
    (pos,) = select_confession_dialogue_repair_positions(scenes, min_dialogue_ratio=0.30)[:1]
    assert pos == 4
    text = stage_script._rewrite_confession_scene_dialogue(
        scenes,
        4,
        cast_bible=CAST,
        language="es",
        prompts_root=PROMPTS,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
    )
    assert all("ctualización:" not in system.split("TEXTO A EDITAR:")[1] for _sid, system in provider.calls)
    assert re.findall(r"^(?:Actualización|Segunda actualización)[^:\n]*:", text, re.MULTILINE) == [UPDATE_1, UPDATE_2]
    if model_adds_headers:
        assert text == act4, "Una sección con encabezados inventados se descarta entera"
    else:
        assert compute_direct_dialogue_ratio(text)[0] > 0.2
        assert f"{UPDATE_1} dos semanas más tarde ella llamó" in text
        assert f"{UPDATE_2} Valeria renunció a sus derechos" in text
