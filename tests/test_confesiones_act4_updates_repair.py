"""Actualizaciones del Acto 4: índices, detección, normalización y reparación dedicada (`20270101_003`, 0/2)."""

from __future__ import annotations

import importlib
import logging
import re
import types
from collections.abc import Callable
from pathlib import Path

import pytest

from src.models import CastBible, ContemporarySceneRegenerationOutput, Scene, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    add_confession_update_headers,
    compute_script_global_dialogue_stats,
    detect_confession_dialogue_rewrite_issues,
    detect_confession_missing_updates,
    detect_confession_rewrite_regressions,
    find_confession_update_markers,
    find_confession_updates_problem,
    get_confession_act4_scene_indices,
    normalize_confession_update_headers,
    resolve_confession_scene_role,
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
    antagonist_name="Ana",
    antagonist_relation="gerente de la división contable",
    supporting_characters=["Mariano (abogado)"],
    core_asset_or_conflict="renuncia y cartera de clientes",
)
BLUEPRINT = types.SimpleNamespace(cast_bible=CAST, blocks=[])

HOOK = (
    "¿Soy el malo por lo que hice cuando descubrí que mi gerente quería echarme? Todo se rompió un miércoles, delante "
    "de la oficina entera."
)
ACT_1 = (
    "Llevaba diez años como contador y cada cierre fiscal salía de mi escritorio. \"Sin ti esto no funciona\", repetía "
    'Ana cada diciembre. "Entonces págame las horas extra", le contestaba yo, medio en broma. Una mañana encontré mi '
    "silla en el pasillo, sin ninguna explicación."
)
ACT_2 = (
    'Esa semana la busqué en la cafetería. "¿Quién firmó el cambio de mi puesto?", le pregunté. "No tengo que darte '
    'explicaciones, agradece que sigues aquí", contestó sin levantar la vista. Volví a mi lugar con las manos frías y '
    "guardé una copia de cada correo."
)
ACT_3 = (
    "La prueba apareció en la impresora: una carta para los clientes con mi firma falsificada. Visité a mi abogado Mariano el "
    'lunes temprano. "Con esto tienes un caso muy sólido", me dijo. "Entonces no voy a esperar más", le respondí. '
    "Preparé tres copias y las ordené por fecha."
)
OUTCOME = (
    'Dejé el sobre encima de su escritorio. "Aquí está mi renuncia y una copia para auditoría", le anuncié. '
    '"¿Te volviste loco?", balbuceó Ana, pálida. Salí del edificio sin apuro.'
)
UPDATE_1 = (
    "Actualización: dos semanas más tarde la empresa le quitó a Ana la cartera completa. "
    '"Diles que fue un malentendido, te lo ruego", me pidió por teléfono. Corté sin discutir.'
)
UPDATE_2 = (
    "Segunda actualización, tres meses después: Ana perdió el cargo y me propuso un café para arreglar las cosas. "
    '"No tengo nada que hablar contigo", le respondí. Hoy trabajo por mi cuenta y duermo tranquilo.'
)
ACT_4 = f"{OUTCOME}\n\n{UPDATE_1}\n\n{UPDATE_2}"
# Así llegó el bloque real: el modelo cerró el string JSON en la comilla de la primera réplica.
TRUNCATED_ACT_4 = f"{OUTCOME}\n\nActualización: Unas semanas después, recibí un mensaje en mi celular. Era de Ana. [VOZ_FEMENINA]"
OUTRO = (
    "A veces la mejor respuesta cabe en un sobre bien ordenado. ¿Ustedes habrían avisado antes? Los leo en los "
    "comentarios, y si les gustó esta confesión, suscríbanse para la próxima."
)


def _scenes(**overrides: str) -> list[Scene]:
    texts = {"s1": HOOK, "s2": ACT_1, "s3": ACT_2, "s4": ACT_3, "s5": ACT_4, "s6": OUTRO} | overrides
    titles = ["La oficina", "Diez años", "La cafetería", "La impresora", "El sobre", "Ustedes"]
    return [
        Scene(scene_id=i, chapter_title=title, narration_text=text, visual_prompt="oficina de noche", mood="tenso")
        for i, (title, text) in enumerate(zip(titles, texts.values(), strict=True), start=1)
    ]


class _Provider:
    """LLM falso: `reply(operación, intento)`; en texto plano devuelve `str` y en JSON la salida de regeneración."""

    def __init__(self, reply: Callable[[str, int], str]) -> None:
        self.reply = reply
        self.calls: list[dict[str, object]] = []

    @property
    def operations(self) -> list[str]:
        return [str(call["operation"]) for call in self.calls]

    def generate(self, *, system: str, prompt: str, operation: str = "", **kw: object) -> LLMResponse:
        self.calls.append({"system": system, "prompt": prompt, "operation": operation, **kw})
        text = self.reply(operation, self.operations.count(operation))
        content: object = text
        if kw.get("json_schema") is not None:
            content = ContemporarySceneRegenerationOutput(narration_text=text, chapter_title=None, visual_prompt=None)
        return LLMResponse(content=content, input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0)


REPAIR_OPERATION = "repair_updates_scene_5"


def _run_gate(scenes: list[Scene], provider: _Provider) -> ScriptDocument:
    """Gate completo, sin filtrar categorías ni degradar severidades."""
    return stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20270101_003",
        script=ScriptDocument(
            job_id="20270101_003",
            channel_id="confesiones_venganza_es",
            title="Mi gerente falsificó mi firma y renuncié con las pruebas",
            language="es",
            target_duration_sec=1320,
            scenes=scenes,
        ),
        channel_cfg=CFG,
        prompts_root=PROMPTS,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=2000,
        blueprint=BLUEPRINT,
        test_mode=False,
    )


def _dialogue(scenes: list[Scene]) -> float:
    return compute_script_global_dialogue_stats(scenes)[0]


@pytest.fixture(autouse=True)
def _propagate_logs(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_logger(stage_script.__name__), "propagate", True)
    caplog.set_level(logging.INFO)


# --- Índices ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("total", [5, 6, 7, 8, 10])
def test_act4_index_is_shared_and_never_the_outro(total: int) -> None:
    items = [_scenes()[0].model_copy(update={"scene_id": i, "narration_text": ACT_2}) for i in range(1, total + 1)]
    (pos,) = get_confession_act4_scene_indices(items)
    roles = [resolve_confession_scene_role(i, total) for i in range(total)]
    assert roles[pos] == "acto_4" and roles.count("acto_4") == 1
    if total >= 6:
        assert roles[-1] == "narrator_outro" and pos == total - 2
    reported = detect_confession_missing_updates(items)
    assert reported is not None
    assert reported[0] == stage_script._confession_act4_scene_id(items) == pos + 1


def test_updates_written_in_the_outro_do_not_count_for_act4() -> None:
    scenes = _scenes(s5=OUTCOME, s6=f"{UPDATE_1}\n\n{UPDATE_2}")
    reported = detect_confession_missing_updates(scenes)
    assert reported is not None and reported[0] == 5 and "0/2" in reported[1]


def test_short_scripts_have_no_act4() -> None:
    assert get_confession_act4_scene_indices(_scenes()[:4]) == []


# --- Detección y normalización ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "expected_first", "expected_second"),
    [
        ("Actualización:", "Segunda actualización, tres meses después:", None, None),
        ("Primera actualización:", "Segunda actualización, dos meses después:", "Actualización:", None),
        ("ACTUALIZACION:", "SEGUNDA ACTUALIZACION:", "Actualización:", "Segunda actualización:"),
        ("Actualización 1:", "Última actualización:", "Actualización:", "Segunda actualización:"),
        ("Actualización,", "Nueva actualización:", "Actualización:", "Segunda actualización:"),
        ("**Actualización:**", "**Actualización final:**", "Actualización:", "Segunda actualización:"),
        (
            "Primera actualización —",
            "Actualización final (4 meses después):",
            "Actualización:",
            "Segunda actualización, 4 meses después:",
        ),
        ("Actualización:", "Actualización, tres meses después:", None, "Segunda actualización, tres meses después:"),
    ],
)
def test_header_variants_are_detected_and_normalized(
    first: str, second: str, expected_first: str | None, expected_second: str | None
) -> None:
    body_1 = "El banco le cerró la cuenta a Ana y nadie quiso ayudarla."
    body_2 = "Me pidió perdón por escrito y no le contesté nunca más."
    text = f"{OUTCOME}\n\n{first} {body_1}\n\n{second} {body_2}"
    assert find_confession_updates_problem(text) is None, "Sin falsos 0/2 antes de normalizar"
    normalized = normalize_confession_update_headers(text)
    assert normalized == f"{OUTCOME}\n\n{expected_first or first} {body_1}\n\n{expected_second or second} {body_2}"
    assert normalize_confession_update_headers(normalized) == normalized
    assert detect_confession_missing_updates(_scenes(s5=normalized)) is None


def test_time_jump_of_the_first_header_moves_to_the_body() -> None:
    text = f"{OUTCOME} Actualización, dos semanas después: Ana perdió la cartera de clientes y el bono anual."
    assert normalize_confession_update_headers(text) == (
        f"{OUTCOME}\n\nActualización: Dos semanas después. Ana perdió la cartera de clientes y el bono anual."
    )


def test_normalized_headers_are_the_ones_audio_and_cards_recognize() -> None:
    from src.audio_master import _AUDIOBOOK_UPDATE_START_RE

    text = normalize_confession_update_headers(
        f"{OUTCOME}\n\n**Primera actualización:** Ana perdió la cartera de clientes esa semana.\n\n"
        "__Ultima actualizacion, 3 meses después:__ Ana me pidió perdón y no le contesté."
    )
    headers = [p for p in text.split("\n\n") if _AUDIOBOOK_UPDATE_START_RE.search(p)]
    assert [h.split(":")[0] for h in headers] == ["Actualización", "Segunda actualización, 3 meses después"]


@pytest.mark.parametrize(
    "text",
    [
        "Esta es la segunda actualización que instalo en la computadora. Nadie me ayudó con el trámite.",
        "Esperé una actualización. Nunca llegó ninguna respuesta del banco.",
        "Segunda actualización del sistema y todo seguía igual en la oficina.",
    ],
)
def test_prose_mentioning_an_update_is_not_a_marker(text: str) -> None:
    assert find_confession_update_markers(text) == []


def test_same_marker_or_same_paragraph_twice_counts_once() -> None:
    body = "Ana perdió la cartera completa y nadie la defendió en la empresa."
    other = "El abogado presentó los papeles y la empresa aceptó todo."
    for text in (
        f"{OUTCOME}\n\nActualización: {body}\n\nActualización: {other}",
        f"{OUTCOME}\n\nActualización: {body}\n\nSegunda actualización: {body}",
    ):
        reported = detect_confession_missing_updates(_scenes(s5=normalize_confession_update_headers(text)))
        assert reported is not None and "1/2" in reported[1]
    with_jump = f"{OUTCOME}\n\nActualización: {body}\n\nActualización: Tres meses después, {other.lower()}"
    assert "\n\nSegunda actualización: Tres meses después," in normalize_confession_update_headers(with_jump)


# --- Último recurso determinístico --------------------------------------------------------------------

JUMP_1 = "Semanas después, la empresa le quitó a Ana la cartera completa y el bono del año."
JUMP_2 = (
    'Tres meses más tarde, Ana me propuso un café para arreglar las cosas. "No tengo nada que hablar contigo", le '
    "respondí con calma."
)


def test_fallback_labels_two_paraphrased_time_jumps() -> None:
    assert add_confession_update_headers(f"{OUTCOME}\n\n{JUMP_1}\n\n{JUMP_2}") == (
        f"{OUTCOME}\n\nActualización: {JUMP_1}\n\nSegunda actualización: {JUMP_2}"
    )
    assert add_confession_update_headers(f"{OUTCOME}\n\n{UPDATE_1}\n\n{JUMP_2}") == (
        f"{OUTCOME}\n\n{UPDATE_1}\n\nSegunda actualización: {JUMP_2}"
    )
    assert add_confession_update_headers(f"{OUTCOME}\n\n{JUMP_1}\n\n{UPDATE_2}") == (
        f"{OUTCOME}\n\nActualización: {JUMP_1}\n\n{UPDATE_2}"
    )


@pytest.mark.parametrize(
    "text",
    [OUTCOME, f"{OUTCOME}\n\n{JUMP_1}", f"{JUMP_1}\n\n{JUMP_2}", f"{OUTCOME} {JUMP_1} {JUMP_2}", ACT_4],
    ids=["sin-saltos", "un-salto", "el-primero-es-el-desenlace", "mismo-párrafo", "ya-completo"],
)
def test_fallback_does_not_invent_updates(text: str) -> None:
    assert add_confession_update_headers(text) == text


# --- Reparación dedicada dentro del gate --------------------------------------------------------------


@pytest.mark.parametrize("broken", [OUTCOME, TRUNCATED_ACT_4], ids=["0-de-2", "cortado-en-la-comilla"])
def test_missing_updates_are_repaired_and_the_full_gate_passes(
    broken: str, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _Provider(lambda _op, _n: ACT_4)
    repaired = _run_gate(_scenes(s5=broken), provider)
    assert provider.operations == [REPAIR_OPERATION]
    assert detect_confession_missing_updates(repaired.scenes) is None
    assert repaired.scenes[4].narration_text == ACT_4
    assert _dialogue(list(repaired.scenes)) >= TARGET
    assert [s.narration_text for s in repaired.scenes if s.scene_id != 5] == [
        s.narration_text for s in _scenes() if s.scene_id != 5
    ]
    call = provider.calls[0]
    system = str(call["system"])
    assert call.get("json_schema") is None, "En JSON la comilla de la réplica corta la escena"
    assert OUTCOME in system and "Ana" in system and "Preparé tres copias" in system
    assert ACT_2 not in system and ACT_1 not in system, "Solo la escena, la Cast Bible y el final de la anterior"
    assert "{{" not in system and "[[" not in system
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "ACEPTADA (intento 1/2): 2/2 Actualizaciones" in logs


def test_repair_runs_before_ollama_is_released() -> None:
    """La descarga de VRAM está en el `finally` de la etapa; el gate con sus reparaciones, en el `try`."""
    source = (REPO_ROOT / "src/stages/01_script.py").read_text(encoding="utf-8")
    stage = source[source.index("def run_script_stage(") :]
    release = stage.index("provider.unload_active_models(verify_release=True)")
    gates = [m.start() for m in re.finditer(r"= enforce_script_deterministic_qa_gate\(", stage)]
    assert gates and max(gates) < stage.rindex("finally:", 0, release) < release
    assert stage.count("unload_active_models(") == 1


def test_second_attempt_receives_why_the_first_was_discarded() -> None:
    invented = ACT_4.replace("me pidió por teléfono", "me pidió Fernanda por teléfono")
    provider = _Provider(lambda _op, n: invented if n == 1 else ACT_4)
    repaired = _run_gate(_scenes(s5=OUTCOME), provider)
    assert provider.operations == [REPAIR_OPERATION] * 2
    assert "undeclared_character_name (Fernanda)" in str(provider.calls[1]["prompt"])
    assert repaired.scenes[4].narration_text == ACT_4


def test_fallback_runs_only_after_two_attempts_and_passes_the_full_gate(caplog: pytest.LogCaptureFixture) -> None:
    provider = _Provider(lambda _op, _n: f"{OUTCOME}\n\n{JUMP_1}\n\n{JUMP_2}")
    repaired = _run_gate(_scenes(s5=OUTCOME), provider)
    assert provider.operations[:2] == [REPAIR_OPERATION] * 2 and REPAIR_OPERATION not in provider.operations[2:]
    text = repaired.scenes[4].narration_text
    assert "\n\nActualización: Semanas después," in text and "\n\nSegunda actualización: Tres meses más tarde," in text
    assert "último recurso determinístico" in "\n".join(r.getMessage() for r in caplog.records)


def test_gate_still_fails_when_nothing_provides_two_updates() -> None:
    provider = _Provider(lambda _op, _n: OUTCOME)
    with pytest.raises(DeterministicQAGateError, match=r"confession_missing_updates.*0/2"):
        _run_gate(_scenes(s5=OUTCOME), provider)
    assert provider.operations.count(REPAIR_OPERATION) == 2


def test_institutions_are_not_invented_characters() -> None:
    """Caso real: se descartó un Acto 4 completo porque nombraba al "Consejo Directivo"."""

    def _names(text: str) -> list[str]:
        return detect_confession_dialogue_rewrite_issues(OUTCOME, f"{OUTCOME} {text}", known_text=CAST.model_dump_json())

    assert _names("La citaron del Consejo Directivo y de Recursos Humanos.") == []
    assert _names("La reemplazó Julián Pardo esa semana.") == ["undeclared_character_name (Julián, Pardo)"]


# --- Blindaje cruzado ---------------------------------------------------------------------------------


def test_dialogue_repair_that_drops_an_update_is_rolled_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    narrated_act4 = ACT_4.replace('"', "")
    scenes = _scenes(s5=narrated_act4)
    assert _dialogue(scenes) < TARGET

    def _drops_second_update(current: list[Scene], pos: int, **_kw: object) -> str:
        return f"{OUTCOME}\n\n{UPDATE_1}" if pos == 4 else current[pos].narration_text

    monkeypatch.setattr(stage_script, "_rewrite_confession_scene_dialogue", _drops_second_update)
    repaired = stage_script._repair_confession_global_dialogue(
        scenes,
        resolved_job_id="j",
        min_dialogue_ratio=TARGET,
        cast_bible=CAST,
        language="es",
        prompts_root=PROMPTS,
        provider=_Provider(lambda _op, _n: ""),
        track=lambda r: r,
        temperature=0.7,
        collect_findings=lambda _scenes: [],
    )
    assert repaired[4].narration_text == narrated_act4
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert re.search(r"Escena 5/6 DESCARTADA: .*confession_missing_updates", logs)


def test_any_rewrite_that_loses_a_marker_is_a_regression() -> None:
    def _regressions(before: str, after: str) -> list[str]:
        return [c for c in detect_confession_rewrite_regressions(_scenes(s5=before), 4, after) if "updates" in c]

    assert _regressions(ACT_4, f"{OUTCOME}\n\n{UPDATE_1}") == ["confession_missing_updates"]
    assert _regressions(f"{OUTCOME}\n\n{UPDATE_1}", OUTCOME) == ["confession_missing_updates"], "1/2 no puede pasar a 0/2"
    assert _regressions(OUTCOME, f"{OUTCOME}\n\n{UPDATE_1}") == []
    assert _regressions(ACT_4, ACT_4.replace("sin apuro", "despacio")) == []


@pytest.mark.parametrize(
    "raw",
    [
        'Me llamó. "[VOZ_FEMENINA]"No tengo nada que decirte", murmuró. "Mejor así", dije.',
        'Me llamó. “[VOZ_FEMENINA]”No tengo nada que decirte", murmuró. "Mejor así", dije.',
        'Me llamó. "[VOZ_FEMENINA] No tengo nada que decirte", murmuró. "Mejor así", dije.',
        'Me llamó. [VOZ_FEMENINA]"No tengo nada que decirte", murmuró. "Mejor así", dije.',
    ],
)
def test_double_opened_voice_tag_keeps_every_quote_balanced(raw: str) -> None:
    """Salida real de `gemma3:12b`: esa comilla de más cerraba el string JSON y cortaba el bloque."""
    resp = LLMResponse(content=raw, input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0)
    assert stage_script._confession_plain_text_narration(resp, language="es") == (
        'Me llamó. [VOZ_FEMENINA]"No tengo nada que decirte", murmuró. "Mejor así", dije.'
    )


# --- Redacción ----------------------------------------------------------------------------------------


def test_writer_asks_act4_as_plain_text_with_the_mandatory_structure() -> None:
    raw = (PROMPTS / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    act4 = stage_script._select_confession_prompt_sections(raw, role="acto_4", total_scenes=6, plain_text=True)
    order = ["**Desenlace inmediato:**", "`Actualización:`", "`Segunda actualización, tres meses después:`"]
    assert [act4.index(item) for item in order] == sorted(act4.index(item) for item in order)
    assert "JSON válido" not in act4 and "texto plano" in act4
    act3 = stage_script._select_confession_prompt_sections(raw, role="acto_3", total_scenes=6)
    assert "JSON válido" in act3 and "texto plano" not in act3 and "SALIDA_" not in act3 + act4
