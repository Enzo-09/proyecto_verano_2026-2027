"""Transparencia del modelo LLM efectivo y benchmark A/B de prosa para `confesiones_venganza`."""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
from pydantic import BaseModel

from src.models import (
    CastBible,
    ContemporaryBlockWriterOutput,
    ContemporaryConfessionOutline,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAReport,
    load_json_model,
    save_json_model,
)
from src.providers import llm as llm_mod
from src.providers.llm import (
    LLMResponse,
    OpenAICompatibleLLM,
    describe_llm_endpoint,
    explain_model_for_task,
    log_effective_models,
    resolve_model_for_task,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]
OLLAMA_URL = "http://localhost:11434/v1"

_spec = importlib.util.spec_from_file_location(
    "benchmark_confesiones_models", REPO_ROOT / "scripts" / "benchmark_confesiones_models.py"
)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bench
_spec.loader.exec_module(bench)


# ---------------------------------------------------------------------------
# Modelo efectivo y origen
# ---------------------------------------------------------------------------


@pytest.fixture
def dotenv_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """`.env` falso con el caso real: dos modelos de Ollama y ningún modelo en la config."""
    values = {
        "LLM_BASE_URL": OLLAMA_URL,
        "LLM_DEFAULT_MODEL": "qwen2.5:7b",
        "LLM_STRUCTURED_MODEL": "qwen2.5:7b",
        "LLM_PROSE_MODEL": "gemma3:12b",
    }
    path = tmp_path / ".env"
    path.write_text("\n".join(f"{k}={v}" for k, v in values.items()), encoding="utf-8")
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(llm_mod, "find_dotenv", lambda: str(path))
    return path


def _log_lines(caplog: pytest.LogCaptureFixture, provider: OpenAICompatibleLLM, **kwargs: object) -> str:
    logger = logging.getLogger("src.providers.llm")
    logger.addHandler(caplog.handler)
    try:
        log_effective_models(
            provider,
            job_id="j",
            steps=(("outline", "structured"), ("escenas", "prose")),
            config_label="la config del canal",
            **kwargs,  # type: ignore[arg-type]
        )
    finally:
        logger.removeHandler(caplog.handler)
    return "\n".join(f"{r.levelname} {r.getMessage()}" for r in caplog.records)


def test_log_shows_env_models_and_that_declared_provider_is_not_used(
    dotenv_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    text = _log_lines(caplog, OpenAICompatibleLLM(client=object()), declared_provider="openai")
    assert f"proveedor=ollama | endpoint={OLLAMA_URL} <- `.env` (LLM_BASE_URL)" in text
    assert "outline: qwen2.5:7b <- `.env` (LLM_STRUCTURED_MODEL)" in text
    assert "escenas: gemma3:12b <- `.env` (LLM_PROSE_MODEL)" in text
    assert "WARNING" in text and "llm.provider=openai" in text


def test_log_distinguishes_config_shell_and_ignored_model(
    dotenv_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LLM_STRUCTURED_MODEL", "exportado:1b")
    provider = OpenAICompatibleLLM(client=object(), model="ignorado:1b", prose_model="del-canal:1b")
    text = _log_lines(caplog, provider, declared_provider="ollama")
    assert "escenas: del-canal:1b <- la config del canal (llm.prose_model)" in text
    assert "exportado:1b <- variable de entorno del proceso (LLM_STRUCTURED_MODEL, tiene prioridad sobre `.env`)" in text
    assert "llm.model=ignorado:1b de la config del canal queda sin efecto porque LLM_STRUCTURED_MODEL" in text
    assert "no elige el endpoint" not in text


def test_explain_and_resolve_share_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_DEFAULT_MODEL", "LLM_STRUCTURED_MODEL", "LLM_PROSE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert explain_model_for_task("prose").origin == "default"
    assert explain_model_for_task("prose", explicit_model="m").key == "model"
    monkeypatch.setenv("LLM_PROSE_MODEL", "env-prose")
    assert resolve_model_for_task("prose", explicit_model="m") == "env-prose"
    assert resolve_model_for_task("prose", explicit_model="m", prose_model="p") == "p"
    assert resolve_model_for_task("structured", explicit_model="m") == "m"


def test_endpoint_description_hides_credentials() -> None:
    assert describe_llm_endpoint("https://user:secreto@api.openai.com/v1?k=secreto") == (
        "openai",
        "https://api.openai.com/v1",
    )
    assert describe_llm_endpoint(None)[0] == "openai"


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

NARRATION = (
    "¿Soy el malo por mostrar los recibos de mi novia en plena cena familiar? Me llamo Martín y trabajo como contador. "
    "Esa noche encontré una reserva de hotel a nombre de Valeria. "
    '"Explícame esto ahora mismo", le dije. "No sé a qué te refieres, Martín", me contestó. '
    "Guardé el papel en la carpeta azul del escritorio. Al día siguiente llamé a la abogada y le pedí una cita. "
    "Mi hermana me prestó su auto para llegar a tiempo."
)


class _FakeBackend:
    """Responde según el esquema pedido; `name` identifica al modelo en la prosa."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.schemas: list[str] = []
        self.seeds: list[int | None] = []

    def generate(self, *, json_schema: type[BaseModel] | None = None, seed: int | None = None, **_kw: object) -> LLMResponse:
        assert json_schema is not None
        self.schemas.append(json_schema.__name__)
        self.seeds.append(seed)
        content: BaseModel
        if json_schema is ContemporaryConfessionOutline:
            content = ContemporaryConfessionOutline.model_validate(
                {
                    "protagonist_name": "Martín",
                    "protagonist_gender": "M",
                    "antagonist_name": "Valeria",
                    "antagonist_gender": "F",
                    "working_topic": "Mi novia me engañó en un hotel",
                    "setting": "Departamento en la ciudad, este año",
                    "core_angle": "Un contador descubre una reserva",
                    "characters": ["Martín (narrador)", "Valeria (novia)"],
                    "relationship": "novios",
                    "conflict": "infidelidad",
                    "timeline": ["El lunes aparece la reserva", "El martes llama a la abogada"],
                    "visual_anchors": ["departamento de noche"],
                    "blocks": [
                        {
                            "block_index": 1,
                            "title": "La reserva",
                            "target_words": 100,
                            "purpose": "hook_paradox",
                            "beats": ["Martín encuentra la reserva"],
                        }
                    ],
                }
            )
        elif json_schema is CastBible:
            content = CastBible(
                narrator_gender="male",
                narrator_role="contador",
                antagonist_name="Valeria",
                antagonist_relation="novia",
                supporting_characters=[],
                core_asset_or_conflict="reserva de hotel",
            )
        elif json_schema is ScriptQAReport:
            content = ScriptQAReport.model_validate({"pass": True, "severity": "none"})
        elif json_schema is ContemporaryBlockWriterOutput:
            content = ContemporaryBlockWriterOutput(
                narration_text=f"{NARRATION} Mi jefe, {self.name}, me dio el día libre.",
                updated_rolling_summary="Martín halló la reserva.",
                updated_active_props_and_setting="Carpeta azul.",
            )
        else:
            raise AssertionError(f"Esquema inesperado: {json_schema.__name__}")
        return LLMResponse(content=content, input_tokens=1, output_tokens=1, model=self.name, estimated_cost_usd=0.0)


def _tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode() + path.read_bytes())
    return digest.hexdigest()


def _spec_of(model: str) -> object:
    return bench.ModelSpec(model, OLLAMA_URL, "LLM_API_KEY")


def test_real_script_stage_runs_isolated_from_production(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Dos corridas de la etapa `script` real, desde un directorio con un `runs/` y una base de producción."""
    prod = tmp_path / "prod"
    (prod / "runs" / "20270101_001").mkdir(parents=True)
    (prod / "runs" / "20270101_001" / "02_script.json").write_text("{}", encoding="utf-8")
    (prod / "principal.db").write_bytes(b"no tocar")
    monkeypatch.chdir(prod)
    monkeypatch.setenv("DATABASE_PATH", str(prod / "principal.db"))
    before = _tree_hash(prod)

    backends: dict[str, _FakeBackend] = {}

    def _factory(prose, structured, _cfg, seed, _debug_dir):  # type: ignore[no-untyped-def]
        structured_backend = backends.setdefault("estructurado", _FakeBackend("estructurado"))
        backends[prose.model] = _FakeBackend({"a:1b": "Andrés", "b:1b": "Bruno"}[prose.model])
        return bench.BenchmarkLLM(prose=backends[prose.model], structured=structured_backend, seed=seed)

    bench_dir = tmp_path / "bench"
    report_path = bench.run_benchmark(
        [_spec_of("a:1b"), _spec_of("b:1b")],
        _spec_of("s:1b"),
        cfg=CFG,
        bench_dir=bench_dir,
        premise=None,
        seed=7,
        test_mode=True,
        provider_factory=_factory,
    )

    assert _tree_hash(prod) == before
    assert (bench_dir / "benchmark.db").is_file()
    report = report_path.read_text(encoding="utf-8")
    assert "FALLÓ" not in report, report
    assert "Andrés" in report and "Bruno" in report
    # El outline se genera una sola vez y ambos modelos escriben sobre el mismo.
    assert backends["estructurado"].schemas.count("ContemporaryConfessionOutline") == 1
    assert "ContemporaryConfessionOutline" not in backends["a:1b"].schemas
    blueprints = [
        load_json_model(ScriptBlueprint, bench_dir / "runs" / slug / "02a_blueprint.json")
        for slug in ("a-1b-ollama", "b-1b-ollama")
    ]
    assert blueprints[0] == blueprints[1]
    assert backends["a:1b"].seeds[0] == backends["b:1b"].seeds[0] == 7


def _full_script(model: str) -> ScriptDocument:
    talk = '"Explícame esto ahora mismo", le dije.\n\n"No sé a qué te refieres", me contestó.'
    texts = [
        f"¿Soy el malo? Gancho de {model} | con barra.",
        "Vivíamos juntos desde hacía dos años.",
        f"Revisé los recibos del departamento.\n\n{talk}",
        "Fui al estudio de la abogada.",
        f"La esperé en la cocina.\n\nActualización: dos semanas después llamó.\n\n"
        f"Segunda actualización, tres meses después: fin de {model}.",
        "¿Ustedes qué habrían hecho?",
    ]
    return ScriptDocument(
        job_id="j",
        channel_id=CFG.channel_id,
        title="Mi novia me engañó",
        language="es",
        target_duration_sec=1320,
        scenes=[
            Scene(scene_id=i, chapter_title=f"Parte {i}", narration_text=t, visual_prompt="cocina", mood="tenso")
            for i, t in enumerate(texts, start=1)
        ],
    )


def test_report_compares_metrics_and_excerpts_even_when_a_model_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _fake_stage(_cfg, *, job_id, runs_dir, llm, **_kw):  # type: ignore[no-untyped-def]
        llm.calls += [
            bench.CallRecord("outline", "structured", 5.0, 1),
            bench.CallRecord("generate_scene_1", "prose", 60.0, 2),
            bench.CallRecord("generate_scene_1", "prose", 30.0, 1),
            bench.CallRecord("generate_scene_2", "prose", 20.0, 1),
            bench.CallRecord("repair_scene_2", "prose", 10.0, 1),
        ]
        run_dir = Path(runs_dir) / job_id
        if job_id.startswith("b-"):
            save_json_model(_full_script("B"), run_dir / "debug" / "02_script_failed.json")
            raise RuntimeError("QA rechazó el guion")
        save_json_model(_full_script("A"), run_dir / "02_script.json")
        return types.SimpleNamespace(estimated_cost_usd=0.5)

    monkeypatch.setattr(bench.stage_script, "run_script_stage", _fake_stage)
    report = bench.run_benchmark(
        [_spec_of("a:1b"), _spec_of("b:1b")],
        None,
        cfg=CFG,
        bench_dir=tmp_path / "bench",
        premise="Mi novia me engañó",
        seed=1,
        test_mode=False,
        provider_factory=lambda *_a: bench.BenchmarkLLM(prose=_FakeBackend("x"), structured=_FakeBackend("x"), seed=1),
    ).read_text(encoding="utf-8")

    assert "| Resultado | aprobado | FALLÓ |" in report
    assert "borrador rechazado por QA" in report and "QA rechazó el guion" in report
    assert "2 de 4 llamadas (50%)" in report
    assert "| Reintentos internos (JSON, vacío, timeout) | 1 | 1 |" in report
    assert "| Tiempo de prosa | 2 min 00 s | 2 min 00 s |" in report
    assert "Gancho de A \\| con barra" in report and "Gancho de B" in report
    assert "(2/2 actualizaciones)<br><br>Actualización: dos semanas después" in report
    assert "fin de A." in report and "fin de B." in report
    assert '"Explícame esto ahora mismo"' in report
    assert "| Acto 4 (actualizaciones) | 700 |" in report
    assert "Reporte parcial" not in report


def test_repeated_operations_change_seed() -> None:
    backend = _FakeBackend("x")
    provider = bench.BenchmarkLLM(prose=backend, structured=backend, seed=10)
    for operation in ("generate_scene_1", "generate_scene_1", "generate_scene_2"):
        provider.generate("s", "p", json_schema=CastBible, task_type="prose", operation=operation)
    assert backend.seeds == [10, 11, 10]


def test_counting_provider_records_json_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["no es json", '{"pass": true, "severity": "none"}'])

    def _create(**_kw: object) -> object:
        message = types.SimpleNamespace(content=next(answers))
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message, finish_reason="stop")], usage=None, model="m"
        )

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create)))
    backend = bench._CountingLLM(client=client, base_url="https://api.openai.com/v1", model="m")
    provider = bench.BenchmarkLLM(prose=backend, structured=backend, seed=1)
    provider.generate("s", "p", json_schema=ScriptQAReport, task_type="structured", operation="script_qa_audit")
    assert provider.calls[0].attempts == 2


def test_dry_run_writes_nothing_and_never_runs_the_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", OLLAMA_URL)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(bench, "query_ollama_available_models", lambda **_kw: (True, {"a:1b", "b:1b", "s:1b"}, "ok"))
    monkeypatch.setattr(bench, "get_ollama_loaded_models", lambda **_kw: ["otro:12b"])
    monkeypatch.setattr(bench, "run_benchmark", lambda *_a, **_kw: pytest.fail("no debe correr"))
    base = ["--structured-model", "s:1b", "--output-dir", str(tmp_path / "out"), "--dry-run"]

    assert bench.main(["--models", "a:1b", "b:1b", *base]) == 0
    assert "Ollama ya tiene cargado otro:12b" in capsys.readouterr().out
    assert bench.main(["--models", "a:1b", "falta:1b", "gpt-4o-mini@openai", *base]) == 1
    out = capsys.readouterr().out
    assert "ollama pull falta:1b" in out and "falta OPENAI_API_KEY" in out
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        bench.main(["--models", "a:1b", "a:1b@ollama", *base])


def test_benchmark_refuses_production_runs_dir() -> None:
    with pytest.raises(ValueError, match="no puede escribir"):
        bench.run_benchmark(
            [],
            None,
            cfg=CFG,
            bench_dir=REPO_ROOT / "runs" / "bench_prohibido",
            premise=None,
            seed=1,
            test_mode=True,
        )
    assert not (REPO_ROOT / "runs" / "bench_prohibido").exists()
