#!/usr/bin/env python3
"""Benchmark A/B de modelos de prosa para `confesiones_venganza_es`.

Corre la etapa `script` real con la misma premisa y seed para 2 o más modelos y genera un reporte Markdown.
Todo queda en `output/benchmarks/<fecha>/` (runs, SQLite propia y reporte): no usa `runs/` ni la base principal.

Por defecto solo cambia el modelo de prosa: el modelo estructurado es el mismo para todos y el primer outline
generado se reutiliza, así los textos cuentan la misma historia. Con `--structured-model same`, cada modelo hace
todo, incluido su propio outline.

Ejemplos:
    uv run python scripts/benchmark_confesiones_models.py --models gemma3:12b qwen2.5:7b --premise "..." --dry-run
    uv run python scripts/benchmark_confesiones_models.py --models gemma3:12b gpt-4o-mini@openai --premise "..."

Un modelo se escribe `modelo` (usa `LLM_BASE_URL`) o `modelo@endpoint`, con endpoint `ollama`, `openai`
(`OPENAI_API_KEY`) u `openrouter` (`OPENROUTER_API_KEY`).
"""

from __future__ import annotations

import argparse
import html
import importlib
import os
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from src.db import get_db_path
from src.models import (
    BlocksProgressDocument,
    ChannelConfig,
    JobRunConfig,
    ScriptBlueprint,
    ScriptDocument,
    load_json_model,
    save_json_model,
)
from src.preflight import _ollama_model_matches, query_ollama_available_models
from src.providers.llm import (
    LLMProvider,
    LLMResponse,
    OpenAICompatibleLLM,
    describe_llm_endpoint,
    get_ollama_loaded_models,
    log_effective_models,
    resolve_model_for_task,
)
from src.script_guards import (
    ScriptConsoleQAReport,
    compute_direct_dialogue_ratio,
    compute_script_global_dialogue_stats,
    find_confession_update_markers,
    resolve_confession_scene_role,
    resolve_confession_scene_word_budgets,
    run_post_assembly_coherence_check,
)
from src.utils import JOB_CONFIG_FILENAME, load_channel_config

stage_script = importlib.import_module("src.stages.01_script")

CHANNEL_ID = "confesiones_venganza_es"
DEFAULT_OUTPUT_DIR = ROOT / "output" / "benchmarks"
DEFAULT_SEED = 2027
SAME_MODEL = "same"
REMOTE_ENDPOINTS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
SHARED_OUTLINE_FILES = (
    stage_script.BLUEPRINT_FILENAME,
    stage_script.CAST_BIBLE_FILENAME,
    stage_script.TOPIC_LOCK_FILENAME,
)
ROLE_LABELS = {
    "apertura": "Apertura (gancho)",
    "acto_1": "Acto 1",
    "acto_2": "Acto 2",
    "acto_3": "Acto 3",
    "acto_4": "Acto 4 (actualizaciones)",
    "narrator_outro": "Cierre del narrador",
}


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Modelo y endpoint que recibe sus llamadas."""

    model: str
    base_url: str | None
    key_env: str

    @property
    def provider_name(self) -> str:
        return describe_llm_endpoint(self.base_url)[0]

    @property
    def label(self) -> str:
        return f"{self.model} ({self.provider_name})"

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", f"{self.model}-{self.provider_name}".lower()).strip("-")

    @property
    def api_key(self) -> str | None:
        return (os.getenv(self.key_env) or "").strip() or None


def parse_model_spec(raw: str) -> ModelSpec:
    """Interpreta `modelo` o `modelo@endpoint`."""
    model, _, endpoint = raw.strip().partition("@")
    env_url = (os.getenv("LLM_BASE_URL") or "").strip() or None
    if not model:
        raise ValueError(f"Modelo vacío en {raw!r}.")
    if not endpoint:
        return ModelSpec(model, env_url, "LLM_API_KEY")
    if endpoint == "ollama":
        is_local = describe_llm_endpoint(env_url)[0] == "ollama"
        return ModelSpec(model, env_url if is_local else "http://localhost:11434/v1", "LLM_API_KEY")
    if endpoint in REMOTE_ENDPOINTS:
        return ModelSpec(model, *REMOTE_ENDPOINTS[endpoint])
    raise ValueError(f"Endpoint desconocido {endpoint!r} en {raw!r}; usá ollama, {' u '.join(REMOTE_ENDPOINTS)}.")


def check_spec(spec: ModelSpec) -> str | None:
    """Devuelve el motivo por el que el modelo no se puede usar, o `None`. No genera texto."""
    if spec.provider_name == "ollama":
        ok, available, detail = query_ollama_available_models(base_url=spec.base_url)
        if not ok:
            return detail
        if not _ollama_model_matches(spec.model, available):
            return f"no está instalado en Ollama (`ollama pull {spec.model}`)"
        return None
    return None if spec.api_key else f"falta {spec.key_env}"


@dataclass(slots=True)
class CallRecord:
    """Una llamada de la etapa al LLM. `attempts` > 1 indica reintentos por JSON inválido, vacío o timeout."""

    operation: str
    task: str
    seconds: float
    attempts: int


class _CountingLLM(OpenAICompatibleLLM):
    """Proveedor de producción que además cuenta los pedidos reales de cada `generate`."""

    requests_sent = 0

    def _call_with_format_fallback(self, *args: Any, **kwargs: Any) -> Any:
        self.requests_sent += 1
        return super()._call_with_format_fallback(*args, **kwargs)


class BenchmarkLLM(LLMProvider):
    """Separa prosa y tareas estructuradas, aplica la seed y registra tiempo e intentos de cada llamada."""

    def __init__(self, *, prose: LLMProvider, structured: LLMProvider, seed: int) -> None:
        self.prose = prose
        self.structured = structured
        self.seed = seed
        self.calls: list[CallRecord] = []

    def generate(  # type: ignore[override]
        self,
        system: str,
        prompt: str,
        *,
        task_type: str | None = None,
        operation: str | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        backend = self.structured if task_type == "structured" else self.prose
        label = operation or "sin_etiqueta"
        # Una seed distinta por repetición: con la misma, un reintento podría devolver el mismo texto.
        repeats = sum(call.operation == label for call in self.calls)
        sent_before = getattr(backend, "requests_sent", 0)
        started = time.perf_counter()
        try:
            return backend.generate(
                system=system,
                prompt=prompt,
                task_type=task_type,
                operation=operation,
                seed=seed if seed is not None else self.seed + repeats,
                **kwargs,
            )
        finally:
            sent = getattr(backend, "requests_sent", 0) - sent_before
            self.calls.append(
                CallRecord(label, task_type or "prose", time.perf_counter() - started, max(1, sent))
            )

    def backends(self) -> list[LLMProvider]:
        return [self.prose] if self.prose is self.structured else [self.prose, self.structured]


def build_provider(prose: ModelSpec, structured: ModelSpec, cfg: ChannelConfig, seed: int, debug_dir: Path) -> BenchmarkLLM:
    """Arma el proveedor con los mismos parámetros que usa la etapa `script` en producción."""

    def _backend(spec: ModelSpec, structured_model: str, prose_model: str) -> _CountingLLM:
        return _CountingLLM(
            base_url=spec.base_url,
            api_key=spec.api_key,
            structured_model=structured_model,
            prose_model=prose_model,
            max_tokens=cfg.llm.max_tokens,
            num_ctx=stage_script._resolve_script_num_ctx(cfg),
            debug_dir=debug_dir,
            debug_stage="benchmark",
        )

    if prose.base_url == structured.base_url:
        shared = _backend(prose, structured.model, prose.model)
        return BenchmarkLLM(prose=shared, structured=shared, seed=seed)
    return BenchmarkLLM(
        prose=_backend(prose, prose.model, prose.model),
        structured=_backend(structured, structured.model, structured.model),
        seed=seed,
    )


@dataclass(slots=True)
class ModelResult:
    """Resultado de un modelo; `scenes` puede ser parcial si la etapa falló."""

    spec: ModelSpec
    structured: ModelSpec
    run_dir: Path
    seconds: float
    calls: list[CallRecord]
    error: str | None
    source: str
    cost_usd: float = 0.0
    shared_outline: bool = False
    scenes: list[Any] = field(default_factory=list)
    qa: ScriptConsoleQAReport | None = None

    @property
    def prose_seconds(self) -> float:
        return sum(call.seconds for call in self.calls if call.task != "structured")

    @property
    def prose_calls(self) -> int:
        return sum(call.task != "structured" for call in self.calls)

    @property
    def rewrites(self) -> Counter[str]:
        """Llamadas de prosa que no son la primera versión de una escena, agrupadas por tipo de operación."""
        seen: set[str] = set()
        counts: Counter[str] = Counter()
        for call in self.calls:
            if call.task == "structured":
                continue
            if call.operation.startswith("generate_scene_") and call.operation not in seen:
                seen.add(call.operation)
                continue
            family = re.sub(r"_scene_\d+$|_\d+$", "", call.operation)
            counts["escena rehecha" if family == "generate" else family] += 1
        return counts

    @property
    def internal_retries(self) -> int:
        return sum(call.attempts - 1 for call in self.calls)


def _load_scenes(run_dir: Path) -> tuple[ScriptDocument | None, list[Any], str]:
    """Carga el guion aprobado; si no existe, el borrador fallido y, en última instancia, los bloques escritos."""
    for path, source in (
        (run_dir / stage_script.SCRIPT_FILENAME, "guion aprobado"),
        (run_dir / stage_script.FAILED_SCRIPT_DRAFT_RELPATH, "borrador rechazado por QA"),
    ):
        if path.is_file():
            script = load_json_model(ScriptDocument, path)
            return script, list(script.scenes), source
    progress = run_dir / stage_script.BLOCKS_PROGRESS_FILENAME
    if progress.is_file():
        blocks = load_json_model(BlocksProgressDocument, progress).blocks
        return None, list(blocks), f"parcial: {len(blocks)} bloque(s) escritos"
    return None, [], "sin texto"


def run_model(
    spec: ModelSpec,
    structured: ModelSpec,
    *,
    cfg: ChannelConfig,
    bench_dir: Path,
    premise: str | None,
    seed: int,
    test_mode: bool,
    outline_from: Path | None,
    provider_factory: Callable[..., BenchmarkLLM] = build_provider,
) -> ModelResult:
    """Corre la etapa `script` real para un modelo dentro de `bench_dir`."""
    runs_dir = bench_dir / "runs"
    run_dir = runs_dir / spec.slug
    run_dir.mkdir(parents=True)
    llm_cfg = cfg.llm.model_copy(
        update={
            "provider": spec.provider_name,
            "model": None,
            "prose_model": spec.model,
            "structured_model": structured.model,
        }
    )
    run_cfg = cfg.model_copy(update={"llm": llm_cfg}, deep=True)
    save_json_model(
        JobRunConfig(
            job_id=spec.slug,
            base_channel=cfg.channel_id,
            resolved_channel_config=run_cfg,
            source_mode="original",
            custom_topic=premise,
            test_mode=test_mode,
        ),
        run_dir / JOB_CONFIG_FILENAME,
    )
    if outline_from is not None:
        for name in SHARED_OUTLINE_FILES:
            if (outline_from / name).is_file():
                shutil.copy2(outline_from / name, run_dir / name)

    provider = provider_factory(spec, structured, run_cfg, seed, run_dir / "debug")
    for backend in provider.backends():
        if isinstance(backend, OpenAICompatibleLLM):
            handled = {"prose"} if backend is provider.prose else set()
            handled |= {"structured"} if backend is provider.structured else set()
            log_effective_models(
                backend,
                job_id=spec.slug,
                steps=[step for step in stage_script.SCRIPT_MODEL_STEPS if step[1] in handled and "package" not in step[0]],
                config_label="el benchmark",
            )

    error: str | None = None
    cost = 0.0
    started = time.perf_counter()
    try:
        outcome = stage_script.run_script_stage(
            run_cfg,
            job_id=spec.slug,
            test_mode=test_mode,
            runs_dir=runs_dir,
            prompts_dir=ROOT / "prompts",
            db_path=bench_dir / "benchmark.db",
            llm=provider,
        )
        cost = outcome.estimated_cost_usd
    except Exception as exc:  # un modelo que falla es un resultado más del benchmark
        error = f"{type(exc).__name__}: {exc}"
    seconds = time.perf_counter() - started
    for backend in provider.backends():
        if isinstance(backend, OpenAICompatibleLLM):
            backend.unload_active_models()

    script, scenes, source = _load_scenes(run_dir)
    qa: ScriptConsoleQAReport | None = None
    if script is not None:
        blueprint_path = run_dir / stage_script.BLUEPRINT_FILENAME
        qa = run_post_assembly_coherence_check(
            script,
            channel_cfg=run_cfg,
            blueprint=load_json_model(ScriptBlueprint, blueprint_path) if blueprint_path.is_file() else None,
            requested_topic=premise,
            test_mode=test_mode,
        )
    return ModelResult(
        spec=spec,
        structured=structured,
        run_dir=run_dir,
        seconds=seconds,
        calls=provider.calls,
        error=error,
        source=source,
        cost_usd=cost,
        shared_outline=outline_from is not None,
        scenes=scenes,
        qa=qa,
    )


# ---------------------------------------------------------------------------
# Extractos y reporte
# ---------------------------------------------------------------------------


def _text(scene: Any) -> str:
    return str(scene.narration_text).strip()


def _roles(result: ModelResult) -> list[tuple[str, Any]]:
    """Empareja cada escena con su función. En un guion parcial usa el total de bloques del outline."""
    total = len(result.scenes)
    blueprint_path = result.run_dir / stage_script.BLUEPRINT_FILENAME
    if result.source.startswith("parcial") and blueprint_path.is_file():
        total = max(total, len(load_json_model(ScriptBlueprint, blueprint_path).blocks))
    return [(resolve_confession_scene_role(pos, total), scene) for pos, scene in enumerate(result.scenes)]


def _clip(text: str, max_words: int) -> str:
    matches = list(re.finditer(r"\S+", text))
    return text if len(matches) <= max_words else f"{text[: matches[max_words - 1].end()]} […]"


def extract_hook(result: ModelResult) -> str:
    return _clip(_text(result.scenes[0]), 220) if result.scenes else "(sin texto)"


def extract_dialogue(result: ModelResult, *, window_words: int = 130) -> str:
    """Párrafos consecutivos de los Actos 2 y 3 con más palabras de diálogo directo."""
    best: tuple[int, str] = (0, "(sin diálogo directo en los Actos 2 y 3)")
    for role, scene in _roles(result):
        if role not in {"acto_2", "acto_3"}:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n+", _text(scene)) if p.strip()]
        for start in range(len(paragraphs)):
            window = ""
            for paragraph in paragraphs[start:]:
                if window and len(window.split()) + len(paragraph.split()) > window_words:
                    break
                window = f"{window}\n\n{paragraph}".strip()
            spoken = compute_direct_dialogue_ratio(window)[1]
            if spoken > best[0]:
                best = (spoken, window)
    return _clip(best[1], 220)


def extract_updates(result: ModelResult) -> str:
    """Acto 4 desde la primera actualización hasta el final de la escena."""
    for role, scene in _roles(result):
        if role == "acto_4":
            text = _text(scene)
            markers = find_confession_update_markers(text)
            if not markers:
                return f"(0/2 actualizaciones; final del Acto 4) … {' '.join(text.split()[-150:])}"
            return f"({len(markers)}/2 actualizaciones)\n\n{text[markers[0].start():]}"
    return "(no hay Acto 4)"


def _cell(text: str) -> str:
    escaped = html.escape(text, quote=False).replace("|", "\\|")
    return re.sub(r"\s*\n\s*", "<br><br>", escaped.strip())


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(_cell(str(cell)) for cell in line) + " |" for line in lines)


def _duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    return f"{minutes} min {secs:02d} s"


def _qa_count(result: ModelResult, severity: str) -> str:
    return "n/d" if result.qa is None else str(len(getattr(result.qa, severity)))


def _words(result: ModelResult, role: str) -> int | None:
    texts = [_text(scene) for scene_role, scene in _roles(result) if scene_role == role]
    return sum(len(text.split()) for text in texts) if texts else None


def render_report(
    results: Sequence[ModelResult],
    *,
    cfg: ChannelConfig,
    premise: str | None,
    seed: int,
    test_mode: bool,
    pending: Sequence[str] = (),
) -> str:
    """Arma el reporte Markdown comparativo."""
    headers = [result.spec.label for result in results]

    def _row(label: str, value: Callable[[ModelResult], str]) -> list[str]:
        return [label, *(value(result) for result in results)]

    def _dialogue(result: ModelResult) -> str:
        if not result.scenes:
            return "n/d"
        ratio, scenes_with, quotes = compute_script_global_dialogue_stats(result.scenes)
        return f"{ratio:.1%} ({quotes} citas en {scenes_with} escenas)"

    def _rewrites(result: ModelResult) -> str:
        total = sum(result.rewrites.values())
        if not result.prose_calls:
            return "n/d"
        return f"{total} de {result.prose_calls} llamadas ({total / result.prose_calls:.0%})"

    min_ratio = float(cfg.script.min_dialogue_ratio or 0.0)
    parts = [
        f"# Benchmark de prosa: {cfg.name}",
        "\n".join(
            [
                f"- Fecha: {datetime.now():%Y-%m-%d %H:%M}",
                f"- Premisa: {premise or f'(sin premisa: nicho del canal, {cfg.niche})'}",
                f"- Seed: {seed}",
                f"- Modo: {'`--test-mode` (guion reducido, sin Acto 4)' if test_mode else 'guion completo'}",
                f"- Outline: {'compartido' if any(r.shared_outline for r in results) else 'propio de cada corrida'}",
                *([f"- **Reporte parcial.** Falta correr: {', '.join(pending)}"] if pending else []),
            ]
        ),
        "## Resumen",
        _table(
            ["Métrica", *headers],
            [
                _row("Resultado", lambda r: "FALLÓ" if r.error else "aprobado"),
                _row("Texto evaluado", lambda r: r.source),
                _row("Modelo estructurado", lambda r: r.structured.label),
                _row("Tiempo total", lambda r: _duration(r.seconds)),
                _row("Tiempo de prosa", lambda r: _duration(r.prose_seconds)),
                _row("Reescrituras y auto-reparaciones", _rewrites),
                _row("Detalle", lambda r: ", ".join(f"{k}: {v}" for k, v in r.rewrites.most_common()) or "ninguna"),
                _row("Reintentos internos (JSON, vacío, timeout)", lambda r: str(r.internal_retries)),
                _row(f"Diálogo directo (mínimo {min_ratio:.0%})", _dialogue),
                _row("Errores de QA", lambda r: _qa_count(r, "errors")),
                _row("Warnings de QA", lambda r: _qa_count(r, "warnings")),
                _row("Palabras totales", lambda r: str(sum(len(_text(s).split()) for s in r.scenes))),
                _row("Costo estimado", lambda r: "n/d" if r.error else f"${r.cost_usd:.4f}"),
            ],
        ),
        "Una sola corrida por modelo no alcanza para decidir: repetí con otra `--seed` u otra premisa antes de elegir. "
        "Para comparar velocidad usá el tiempo de prosa, porque con outline compartido solo la primera corrida lo genera.",
    ]

    if not test_mode:
        total_scenes = max((len(_roles(result)) for result in results), default=0)
        targets: Counter[str] = Counter()
        if total_scenes >= 5:
            budgets = resolve_confession_scene_word_budgets(total_scenes, cfg.script.target_words or 3200)
            for pos, budget in enumerate(budgets):
                targets[resolve_confession_scene_role(pos, total_scenes)] += budget
        parts += [
            "## Palabras por acto",
            _table(
                ["Acto", "Objetivo", *headers],
                [
                    [
                        label,
                        str(targets[role]) if targets[role] else "n/d",
                        *("n/d" if (words := _words(result, role)) is None else str(words) for result in results),
                    ]
                    for role, label in ROLE_LABELS.items()
                ],
            ),
        ]

    parts += [
        "## Extractos",
        "### Escena 1 (gancho)",
        _table(headers, [[extract_hook(result) for result in results]]),
    ]
    if not test_mode:
        parts += [
            "### Diálogo de los Actos 2 y 3",
            _table(headers, [[extract_dialogue(result) for result in results]]),
            "### Actualizaciones del Acto 4",
            _table(headers, [[extract_updates(result) for result in results]]),
        ]

    parts.append("## Detalle de QA")
    for result in results:
        lines = [f"### {result.spec.label}", ""]
        if result.error:
            lines.append(f"- **Error de la etapa:** {_cell(_clip(result.error, 120))}")
        if result.qa is None:
            lines.append("- Sin QA final: no hay un guion ensamblado.")
        else:
            lines += [f"- {f.severity.upper()} `{f.category}`: {_cell(f.message)}" for f in [*result.qa.errors, *result.qa.warnings]]
            if result.qa.ok:
                lines.append("- Sin errores ni warnings.")
        lines.append(f"- Archivos: `runs/{result.spec.slug}/`")
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


def run_benchmark(
    specs: Sequence[ModelSpec],
    structured: ModelSpec | None,
    *,
    cfg: ChannelConfig,
    bench_dir: Path,
    premise: str | None,
    seed: int,
    test_mode: bool,
    provider_factory: Callable[..., BenchmarkLLM] = build_provider,
) -> Path:
    """Corre todos los modelos y reescribe el reporte después de cada uno. `structured=None`: cada modelo hace todo."""
    production_runs = (ROOT / "runs").resolve()
    resolved_dir = bench_dir.resolve()
    if resolved_dir == production_runs or production_runs in resolved_dir.parents:
        raise ValueError(f"El benchmark no puede escribir dentro de {production_runs}.")
    if (resolved_dir / "benchmark.db") == get_db_path().resolve():
        raise ValueError("El benchmark no puede usar la base SQLite principal.")
    bench_dir.mkdir(parents=True)

    report_path = bench_dir / "reporte.md"
    results: list[ModelResult] = []
    outline_from: Path | None = None
    for position, spec in enumerate(specs, start=1):
        print(f"[{position}/{len(specs)}] {spec.label}...", flush=True)
        result = run_model(
            spec,
            structured or spec,
            cfg=cfg,
            bench_dir=bench_dir,
            premise=premise,
            seed=seed,
            test_mode=test_mode,
            outline_from=outline_from,
            provider_factory=provider_factory,
        )
        results.append(result)
        if structured is not None and outline_from is None and (result.run_dir / stage_script.BLUEPRINT_FILENAME).is_file():
            outline_from = result.run_dir
        report = render_report(
            results,
            cfg=cfg,
            premise=premise,
            seed=seed,
            test_mode=test_mode,
            pending=[pending.label for pending in specs[position:]],
        )
        report_path.write_text(report, encoding="utf-8")
        print(f"    {'falló: ' + result.error[:200] if result.error else 'ok'} ({_duration(result.seconds)})", flush=True)
    return report_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark A/B de modelos de prosa para confesiones_venganza_es.")
    parser.add_argument("--models", nargs="+", required=True, metavar="MODELO[@ENDPOINT]", help="2 o más modelos de prosa.")
    parser.add_argument(
        "--structured-model",
        metavar="MODELO[@ENDPOINT]",
        help="Modelo común para outline y auditoría (default: el de la config o `.env`). `same`: cada modelo hace todo.",
    )
    parser.add_argument("--premise", help="Premisa de la historia (default: el nicho del canal).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--test-mode", action="store_true", help="Guion de 30-45 s: prueba rápida, sin Acto 4.")
    parser.add_argument("--dry-run", action="store_true", help="Muestra el plan sin llamar a los modelos ni escribir archivos.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    cfg, _ = load_channel_config(CHANNEL_ID, channels_dir=ROOT / "channels")
    try:
        specs = [parse_model_spec(raw) for raw in args.models]
        if args.structured_model == SAME_MODEL:
            structured = None
        else:
            default_structured = resolve_model_for_task(
                "structured", explicit_model=cfg.llm.model, structured_model=cfg.llm.structured_model
            )
            structured = parse_model_spec(args.structured_model or default_structured)
    except ValueError as exc:
        parser.error(str(exc))
    if len({spec.slug for spec in specs}) < 2 or len({spec.slug for spec in specs}) != len(specs):
        parser.error("--models necesita 2 o más modelos distintos.")

    bench_dir = args.output_dir / f"{datetime.now():%Y%m%d_%H%M%S}"
    print(f"Premisa: {args.premise or f'(nicho del canal: {cfg.niche})'}")
    print(f"Seed: {args.seed} | test-mode: {'sí' if args.test_mode else 'no'}")
    print(f"Outline y auditoría: {structured.label + ', outline compartido' if structured else 'a cargo de cada modelo'}")
    print(f"Salida: {bench_dir}")
    problems = 0
    for spec in dict.fromkeys([*specs, *([structured] if structured else [])]):
        problem = check_spec(spec)
        problems += problem is not None
        print(f"  - {spec.label}: {problem or 'disponible'}")
    for base_url in {spec.base_url for spec in specs if spec.provider_name == "ollama"}:
        loaded = get_ollama_loaded_models(base_url=base_url)
        if loaded:
            print(
                f"AVISO: Ollama ya tiene cargado {', '.join(loaded)}. Si hay otro job corriendo, esperá a que termine: "
                "compartir la GPU invalida los tiempos y el benchmark descarga los modelos al terminar."
            )
    if args.dry_run:
        print("Dry-run: no se llamó a ningún modelo ni se escribieron archivos.")
        return 1 if problems else 0
    if problems:
        print("No se inició el benchmark: hay modelos no disponibles.", file=sys.stderr)
        return 1

    report_path = run_benchmark(
        specs,
        structured,
        cfg=cfg,
        bench_dir=bench_dir,
        premise=args.premise,
        seed=args.seed,
        test_mode=args.test_mode,
    )
    print(f"Reporte: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
