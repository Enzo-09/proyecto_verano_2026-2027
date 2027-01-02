"""Techo de `num_ctx`, presupuesto por escena y alineación del Acto 4 (timeout de `20270101_001`, bloque 5)."""

from __future__ import annotations

import importlib
import json
import logging
import types
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from src.models import (
    BlockWriterOutput,
    CastBible,
    ContemporaryBlockWriterOutput,
    ContemporarySceneRegenerationOutput,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    save_json_model,
)
from src.providers import llm as llm_mod
from src.providers.llm import LLMResponse, LLMTimeoutError, OpenAICompatibleLLM, resolve_ollama_num_ctx_and_max_tokens
from src.script_guards import detect_confession_missing_updates
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
CFG = load_channel_config("confesiones_venganza_es")[0]
SILENT = "Me dijo que no pensaba firmar y le respondí que hablaríamos con la abogada esa misma semana."


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **kw: False)
    for name in (
        "OLLAMA_MAX_NUM_CTX",
        "OLLAMA_CONTEXT_LENGTH",
        "OLLAMA_MAX_CTX",
        "LLM_PROSE_MODEL",
        "LLM_STRUCTURED_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


# --- Techo de `num_ctx` --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "model", "configured", "expected"),
    [
        ({}, "gemma3:12b", None, 8192),
        ({}, "gemma3:12b", 32768, 8192),  # la config del canal tampoco lo supera
        ({}, "qwen2.5:7b", None, 12288),  # los modelos chicos conservan el escalado
        ({"OLLAMA_MAX_NUM_CTX": "8192"}, "qwen2.5:7b", None, 8192),
        ({"OLLAMA_CONTEXT_LENGTH": "8192"}, "qwen2.5:7b", 32768, 8192),
        ({"OLLAMA_MAX_NUM_CTX": "4096"}, "gemma3:12b", None, 4096),
        ({"OLLAMA_MAX_NUM_CTX": "8192", "OLLAMA_CONTEXT_LENGTH": "16384"}, "gemma3:12b", None, 8192),
        ({"OLLAMA_MAX_NUM_CTX": "16384"}, "gemma3:12b", None, 12288),  # subirlo es una decisión explícita
    ],
)
def test_num_ctx_never_exceeds_ceiling(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], model: str, configured: int | None, expected: int
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Valores reales del timeout: 3643 + 6000 + 512 = 10155, que antes elegía el tier de 12288.
    num_ctx, max_tokens = resolve_ollama_num_ctx_and_max_tokens(3643, 6000, configured_num_ctx=configured, model=model)
    assert num_ctx == expected
    assert max_tokens is not None and 0 < max_tokens <= num_ctx - 3643


def test_generate_keeps_ceiling_across_length_retries() -> None:
    def _completion(text: str, finish: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            model="gemma3:12b",
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text), finish_reason=finish)],
            usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _completion('{"narration_text": "cortado', "length"),
        _completion('{"narration_text": "también cortado', "length"),
        _completion('{"narration_text": "Listo."}', "stop"),
    ]
    provider = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1", api_key="x", model="gemma3:12b", num_ctx=16384, client=client
    )
    provider.generate("s" * 14000, "p" * 573, json_schema=ContemporarySceneRegenerationOutput, max_tokens=6000)
    used = [c.kwargs["extra_body"]["options"]["num_ctx"] for c in client.chat.completions.create.call_args_list]
    assert used == [8192, 8192, 8192]


# --- `operation` en los timeouts -----------------------------------------------------------------------


class _Stream:
    status_code = 200

    def __init__(self, lines: list[str], error: Exception | None = None) -> None:
        self.lines, self.error = lines, error

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_lines(self):
        yield from self.lines
        if self.error is not None:
            raise self.error


@pytest.mark.parametrize("kind", ["TOTAL TIMEOUT", "CHUNK TIMEOUT"])
def test_timeout_log_error_and_dump_name_the_operation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path, kind: str
) -> None:
    line = json.dumps({"message": {"content": "Hola"}, "done": False})
    error = httpx.ReadTimeout("sin chunks") if kind == "CHUNK TIMEOUT" else None
    monkeypatch.setattr(llm_mod.httpx, "stream", lambda *a, **kw: _Stream([line] * 3, error))
    if kind == "TOTAL TIMEOUT":
        clock = iter(range(0, 1_000_000, 400))
        monkeypatch.setattr(llm_mod, "time", types.SimpleNamespace(monotonic=lambda: float(next(clock))))
    provider = OpenAICompatibleLLM(base_url="http://localhost:11434/v1", api_key="x", model="gemma3:12b", timeout=480.0)
    provider.set_debug_context(debug_dir=tmp_path, stage="script")
    with caplog.at_level(logging.INFO), pytest.raises(LLMTimeoutError, match="operation=repair_scene_5"):
        provider.generate("s", "p", json_schema=ContemporarySceneRegenerationOutput, operation="repair_scene_5")
    assert any(kind in r.getMessage() and "operation=repair_scene_5" in r.getMessage() for r in caplog.records)
    dumps = list(tmp_path.glob("*.txt"))
    assert dumps and all("operation: repair_scene_5" in d.read_text(encoding="utf-8") for d in dumps)


# --- Redactor real con guiones de 6 y 7 escenas --------------------------------------------------------


class _Stop(BaseException):
    """Corta el pipeline al terminar el Paso 2 (no es `Exception` para que ningún fallback la absorba)."""


class _Writer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(self, **kwargs: object) -> LLMResponse:
        is_act4 = str(kwargs.get("operation")).startswith("generate_scene_") and kwargs.get("json_schema") is None
        if not is_act4 and kwargs.get("json_schema") is not ContemporaryBlockWriterOutput:
            raise _Stop
        self.calls.append(kwargs)
        n = len(self.calls)
        if is_act4:
            text = f'Ese día {n} entregué los recibos. "No voy a firmar nada", me dijo mi cuñada Sofía.'
            return LLMResponse(content=text, input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0)
        content = ContemporaryBlockWriterOutput(
            narration_text=f'Ese día {n} guardé otro recibo del banco. "No voy a firmar nada", me dijo mi cuñada Sofía.',
            updated_rolling_summary=f"En el bloque {n} el narrador junta otra prueba contra su cuñada Sofía.",
            updated_active_props_and_setting="Departamento, recibos del banco y audios de WhatsApp.",
            used_imagery=[f"recibo número {n}"],
        )
        return LLMResponse(content=content, input_tokens=1, output_tokens=1, model="m", estimated_cost_usd=0.0)


UPDATE_BEATS = [
    "Actualización: tres semanas después Sofía perdió el crédito del departamento y me llamó llorando a la oficina "
    "para pedirme que retirara la denuncia que había presentado con los recibos del banco.",
    "Segunda actualización, tres meses después: Sofía devolvió el dinero completo, perdió su puesto en la "
    "inmobiliaria y yo rechacé verla otra vez porque ya había rehecho mi vida.",
]


def _write_all_blocks(tmp_path: Path, total: int) -> list[dict[str, object]]:
    blocks = [
        {
            "block_index": i,
            "title": f"Parte {i} del conflicto con mi cuñada por el departamento familiar",
            "target_words": 533,
            "purpose": "rising_detail",
            "beats": UPDATE_BEATS
            if i == total - 1
            else [f"Martín encuentra la prueba número {i} entre los papeles del departamento y decide guardarla."],
            "exclusive_facts": [f"recibo {i} por un pago de mil dólares a nombre de Sofía"],
        }
        for i in range(1, total + 1)
    ]
    blueprint = ScriptBlueprint.model_validate(
        {
            "working_topic": "Mi cuñada Sofía intentó quedarse con mi departamento",
            "era_and_setting": "departamento actual en una ciudad costera",
            "core_angle": "El narrador junta pruebas y actúa legalmente.",
            "tone_profile": "investigative_documentary",
            "fact_sheet": {
                "entities": [
                    {"name": "Martín", "type": "person", "verified_role_or_detail": "narrador"},
                    {"name": "Sofía", "type": "person", "verified_role_or_detail": "cuñada"},
                ],
                "key_dates": [],
                "confirmed_facts": ["Martín paga el departamento"],
                "disputed_or_unknown": [],
            },
            "visual_anchors": ["departamento"],
            "blocks": blocks,
        }
    )
    save_json_model(blueprint, tmp_path / "02a_blueprint.json")
    save_json_model(
        CastBible(
            narrator_gender="male",
            narrator_role="ingeniero civil de 34 años, único titular y pagador del departamento familiar",
            antagonist_name="Sofía",
            antagonist_relation="cuñada",
            supporting_characters=["Carlos (hermano)", "Laura (abogada)"],
            core_asset_or_conflict="El departamento que Martín pagó durante siete años",
            scene_beats=[f"Escena {i}: avance causal número {i} del conflicto por el departamento" for i in range(1, 8)],
        ),
        tmp_path / "02a_cast_bible.json",
    )
    writer = _Writer()
    with pytest.raises(_Stop):
        stage_script._run_original_three_step_pipeline(
            resolved_job_id="j",
            channel_cfg=CFG,
            job_run_cfg=None,
            test_mode=False,
            force=False,
            source_path=tmp_path / "01_source.json",
            historical_card_path=tmp_path / "02a_historical_card.json",
            blueprint_path=tmp_path / "02a_blueprint.json",
            blocks_progress_path=tmp_path / "02a_blocks_progress.json",
            qa_report_path=tmp_path / "02b_script_qa.json",
            prompts_root=PROMPTS,
            db_path=tmp_path / "t.db",
            provider=writer,
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=6000,
        )
    # El redactor falso no escribe diálogo y cada bloque se reintenta: queda la primera llamada de cada escena.
    first_calls: dict[object, dict[str, object]] = {}
    for call in writer.calls:
        first_calls.setdefault(call["operation"], call)
    return list(first_calls.values())[:total]


@pytest.mark.parametrize("total", [6, 7])
def test_writer_validator_and_repair_target_the_same_act4_scene(tmp_path: Path, total: int) -> None:
    calls = _write_all_blocks(tmp_path, total)
    assert [c["operation"] for c in calls] == [f"generate_scene_{i}" for i in range(1, total + 1)]
    prompts = [str(c["system"]) for c in calls]

    asked = [i for i, p in enumerate(prompts, start=1) if "EXACTAMENTE 2" in p and "`Actualización:`" in p]
    outro = [i for i, p in enumerate(prompts, start=1) if "Cierre `narrator_outro`" in p]
    scenes = [
        Scene(scene_id=i, narration_text=SILENT, visual_prompt="departamento", mood="tenso")
        for i in range(1, total + 1)
    ]
    reported = detect_confession_missing_updates(scenes)
    assert reported is not None
    # Con 6 escenas es la 5 y con 7 es la 6: la última es el cierre hablado, no un error de índice.
    assert asked == [reported[0]] == [total - 1]
    assert outro == [total]
    assert f"Bloque {total - 1}/{total}" in prompts[total - 2]
    for i, prompt in enumerate(prompts, start=1):
        if i != total - 1:
            assert f"van únicamente en el Bloque {total - 1}" in prompt

    repaired: list[dict[str, object]] = []

    class _Repair:
        def generate(self, **kwargs: object) -> LLMResponse:
            repaired.append(kwargs)
            raise _Stop

    real_gate = stage_script.run_script_console_qa_gate

    def _only_updates(script: ScriptDocument, **kwargs: object):
        report = real_gate(script, **{**kwargs, "blueprint": types.SimpleNamespace()})
        report.findings[:] = [f for f in report.findings if f.category == "confession_missing_updates"]
        return report

    with pytest.MonkeyPatch.context() as mp, pytest.raises(_Stop):
        mp.setattr(stage_script, "run_script_console_qa_gate", _only_updates)
        stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="j",
            script=ScriptDocument(
                job_id="j",
                channel_id="confesiones_venganza_es",
                title="Mi cuñada",
                language="es",
                target_duration_sec=1320,
                scenes=scenes,
            ),
            channel_cfg=CFG,
            prompts_root=PROMPTS,
            provider=_Repair(),
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=6000,
            blueprint=None,
            test_mode=False,
        )
    assert repaired[0]["operation"] == f"repair_updates_scene_{total - 1}"
    assert f"ÚNICAMENTE la Escena {total - 1} de {total}" in str(repaired[0]["system"])


@pytest.mark.parametrize("total", [6, 7])
def test_writer_prompt_and_output_budget_fit_in_8192(tmp_path: Path, total: int) -> None:
    for call in _write_all_blocks(tmp_path, total):
        model = call.get("json_schema")  # el Acto 4 se pide en texto plano
        schema = json.dumps(model.model_json_schema(), ensure_ascii=False, separators=(",", ":")) if model else ""  # type: ignore[attr-defined]
        chars = len(str(call["system"])) + len("\n\nJSON_SCHEMA:\n") + len(schema) + len(str(call["prompt"]))
        assert chars < 8000, f"{call['operation']}: {chars} chars"
        assert str(call["system"]).count("DIRECTIVA OBLIGATORIA DE ESPAÑOL ORAL NATURAL") == 1
        budget = call["max_tokens"]
        assert isinstance(budget, int) and 2000 <= budget <= 2500
        assert resolve_ollama_num_ctx_and_max_tokens(chars // 4, budget, model="gemma3:12b") == (8192, budget)


def test_act4_prompt_receives_both_update_beats_complete_and_once(tmp_path: Path) -> None:
    """Antes cada beat llegaba tres veces y recortado: el de la segunda actualización perdía todo su contenido."""
    system = str(_write_all_blocks(tmp_path, 6)[4]["system"])
    for beat in UPDATE_BEATS:
        assert system.count(beat) == 1


def test_writer_schema_split_keeps_other_channels_contract() -> None:
    assert issubclass(BlockWriterOutput, ContemporaryBlockWriterOutput)
    assert list(BlockWriterOutput.model_fields) == [
        *ContemporaryBlockWriterOutput.model_fields,
        "evidence_bullets",
        "world_state",
    ]
