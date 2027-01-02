"""Validación rápida preflight (< 5s, sin LLM ni render) de canales, assets, TTS, FFmpeg NVENC y Ollama."""

from __future__ import annotations

import importlib.util
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml
from dotenv import load_dotenv
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from src.models import ChannelConfig
from src.providers.llm import _is_local_base_url, resolve_model_for_task
from src.providers.tts import (
    DEFAULT_KOKORO_CACHE_DIR,
    KOKORO_MODEL_FILENAME,
    KOKORO_VOICES_FILENAME,
)
from src.utils import console as default_console
from src.utils import get_logger, run_cmd
from src.visual_scenes import (
    _FONT_CANDIDATES_BOLD,
    _FONT_CANDIDATES_ITALIC,
    _FONT_CANDIDATES_MONO,
    _FONT_CANDIDATES_SERIF,
)

DEFAULT_ACTIVE_CHANNELS: tuple[str, ...] = (
    "scifi_hfy_en",
    "horror_nosleep_en",
    "relatos_nocturnos_es",
    "confesiones_venganza_es",
)

PROCEDURAL_AMBIENT_BEDS: frozenset[str] = frozenset(
    {"auto", "fireplace", "wind", "rain", "night", "hum", "white_noise", "ocean"}
)

EVIDENCE_CARD_TEMPLATE = Path("templates/cards/evidence_card.html")
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_TIMEOUT_SEC = 2.5


@dataclass(slots=True)
class CheckResult:
    """Resultado individual de un chequeo de preflight."""

    name: str
    passed: bool
    detail: str
    critical: bool = True


@dataclass(slots=True)
class ChannelPreflightReport:
    """Resultado agregado de preflight para un archivo de canal YAML."""

    channel_id: str
    yaml_path: Path
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.critical)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.critical]


@dataclass(slots=True)
class PreflightReport:
    """Resultado global de la corrida de preflight."""

    global_checks: list[CheckResult]
    channels: list[ChannelPreflightReport]
    elapsed_sec: float

    @property
    def passed(self) -> bool:
        global_ok = all(c.passed for c in self.global_checks if c.critical)
        channels_ok = all(ch.passed for ch in self.channels)
        return global_ok and channels_ok and len(self.channels) > 0


def discover_channel_yamls(
    channels_dir: str | Path | None = None,
    *,
    channel_filter: list[str] | None = None,
    active_only: bool = False,
) -> list[Path]:
    """Descubre los archivos YAML de canal a validar.

    Si no se indica `channels_dir`, usa `configs/channels` si existe y tiene YAMLs,
    o `channels/` (directorio estándar del repositorio).
    """
    if channels_dir is not None:
        root = Path(channels_dir)
    elif Path("configs/channels").is_dir() and any(Path("configs/channels").glob("*.yaml")):
        root = Path("configs/channels")
    else:
        root = Path("channels")

    if not root.is_dir():
        return []

    yamls = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".yaml", ".yml"})
    if active_only:
        active_set = set(DEFAULT_ACTIVE_CHANNELS)
        yamls = [p for p in yamls if p.stem in active_set]
    if channel_filter:
        wanted = {c.strip() for c in channel_filter if c.strip()}
        filtered: list[Path] = []
        for p in yamls:
            if p.stem in wanted or p.name in wanted or str(p) in wanted:
                filtered.append(p)
        # También permitir rutas explícitas a archivos YAML
        for item in wanted:
            cand = Path(item)
            if cand.is_file() and cand not in filtered:
                filtered.append(cand)
        yamls = filtered
    return yamls


def _find_existing_font(candidates: tuple[str, ...]) -> Path | None:
    for raw in candidates:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() in {".ttf", ".otf"}:
            return p
    return None


def check_fonts_on_disk() -> CheckResult:
    """Verifica existencia física en disco de fuentes `.ttf/.otf` para overlays, tarjetas y subtítulos."""
    groups = {
        "bold": _FONT_CANDIDATES_BOLD,
        "mono": _FONT_CANDIDATES_MONO,
        "serif": _FONT_CANDIDATES_SERIF,
        "italic": _FONT_CANDIDATES_ITALIC,
    }
    found: dict[str, str] = {}
    missing: list[str] = []
    for label, candidates in groups.items():
        match = _find_existing_font(candidates)
        if match is not None:
            found[label] = match.name
        else:
            missing.append(label)

    if missing:
        return CheckResult(
            name="fonts",
            passed=False,
            detail=f"Faltan fuentes .ttf/.otf en disco para: {', '.join(missing)}",
            critical=True,
        )
    return CheckResult(
        name="fonts",
        passed=True,
        detail=", ".join(f"{k}={v}" for k, v in found.items()),
        critical=True,
    )


def check_ffmpeg_nvenc(*, logger: Any = None) -> CheckResult:
    """Verifica `ffmpeg`, `ffprobe` y que `h264_nvenc` esté operativo mediante prueba rápida de 1 frame."""
    log = logger or get_logger(__name__)
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if ffmpeg_path is None:
        return CheckResult(name="ffmpeg_nvenc", passed=False, detail="ffmpeg no encontrado en PATH", critical=True)
    if ffprobe_path is None:
        return CheckResult(name="ffmpeg_nvenc", passed=False, detail="ffprobe no encontrado en PATH", critical=True)

    enc_proc = run_cmd([ffmpeg_path, "-hide_banner", "-encoders"], check=False, logger=log)
    if enc_proc.returncode != 0 or "h264_nvenc" not in enc_proc.stdout:
        return CheckResult(
            name="ffmpeg_nvenc",
            passed=False,
            detail="ffmpeg disponible pero `h264_nvenc` no está compilado/listado en `-encoders`",
            critical=True,
        )

    probe_cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    probe_proc = run_cmd(probe_cmd, check=False, logger=log)
    if probe_proc.returncode != 0:
        err_snippet = (probe_proc.stderr or probe_proc.stdout or "error desconocido").strip().splitlines()
        detail = err_snippet[-1] if err_snippet else "falló prueba de encode 1-frame con h264_nvenc"
        return CheckResult(
            name="ffmpeg_nvenc",
            passed=False,
            detail=f"h264_nvenc no operativo: {detail}",
            critical=True,
        )

    return CheckResult(name="ffmpeg_nvenc", passed=True, detail="ffmpeg + ffprobe + h264_nvenc operativo", critical=True)


def _normalize_ollama_root(base_url: str | None) -> str:
    raw = (base_url or "").strip()
    if not raw:
        return DEFAULT_OLLAMA_BASE_URL
    parsed = urlparse(raw)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return DEFAULT_OLLAMA_BASE_URL


def _ollama_model_matches(requested: str, available_models: set[str]) -> bool:
    req = requested.strip().lower()
    if not req:
        return False
    if req in available_models:
        return True
    if ":" not in req and f"{req}:latest" in available_models:
        return True
    if req.endswith(":latest") and req[:-7] in available_models:
        return True
    return False


def query_ollama_available_models(
    *,
    base_url: str | None = None,
    timeout: float = DEFAULT_OLLAMA_TIMEOUT_SEC,
) -> tuple[bool, set[str], str]:
    """Consulta `/api/tags` en Ollama y devuelve `(ok, available_models_lower, detail)`."""
    root = _normalize_ollama_root(base_url)
    endpoint = f"{root}/api/tags"
    try:
        resp = httpx.get(endpoint, timeout=timeout)
        if resp.status_code != 200:
            return False, set(), f"Ollama respondió HTTP {resp.status_code} en {endpoint}"
        payload = resp.json()
        models_raw = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models_raw, list):
            return False, set(), f"Respuesta inesperada de Ollama en {endpoint}"
        names: set[str] = set()
        for item in models_raw:
            if isinstance(item, dict):
                for key in ("name", "model"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        names.add(val.strip().lower())
        return True, names, f"{len(names)} modelo(s) en {root}"
    except Exception as exc:
        return False, set(), f"No se pudo conectar a Ollama ({endpoint}): {exc}"


def _resolve_channel_required_models(cfg: ChannelConfig) -> list[str]:
    models: list[str] = []
    for task in ("structured", "prose"):
        resolved = resolve_model_for_task(
            task,
            explicit_model=cfg.llm.model,
            structured_model=cfg.llm.structured_model,
            prose_model=cfg.llm.prose_model,
        )
        if resolved and resolved not in models:
            models.append(resolved)
    return models


def _resolve_ambient_file(raw_path: str) -> Path:
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    under_music = Path("assets/music") / raw_path
    if under_music.is_file():
        return under_music
    return cand


def _resolve_loop_file(raw_path: str) -> Path:
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    under_loops = Path("assets/loops") / raw_path
    if under_loops.is_file():
        return under_loops
    return cand


def _check_channel_audio_assets(cfg: ChannelConfig) -> CheckResult:
    missing: list[str] = []
    checked: list[str] = []

    if cfg.audio.ambient_track:
        resolved = _resolve_ambient_file(cfg.audio.ambient_track)
        if resolved.is_file():
            checked.append(resolved.name)
        else:
            missing.append(cfg.audio.ambient_track)

    bed = cfg.audio.ambient_bed_track
    if bed and bed.strip().lower() not in PROCEDURAL_AMBIENT_BEDS:
        resolved_bed = _resolve_ambient_file(bed)
        if resolved_bed.is_file():
            checked.append(resolved_bed.name)
        else:
            missing.append(bed)

    if missing:
        return CheckResult(
            name="ambient_audio",
            passed=False,
            detail=f"Archivo(s) de audio ambiente faltantes: {', '.join(missing)}",
            critical=True,
        )
    return CheckResult(
        name="ambient_audio",
        passed=True,
        detail=", ".join(checked) if checked else "sin pista externa",
        critical=True,
    )


def _check_channel_visual_templates(cfg: ChannelConfig) -> CheckResult:
    missing: list[str] = []
    checked: list[str] = []

    thumb_path = Path(cfg.packaging.thumbnail_template)
    if thumb_path.is_file():
        checked.append(thumb_path.name)
    else:
        missing.append(cfg.packaging.thumbnail_template)

    if cfg.channel_mode == "archive_documentary" and cfg.visual.enable_doc_overlays:
        if EVIDENCE_CARD_TEMPLATE.is_file():
            checked.append(EVIDENCE_CARD_TEMPLATE.name)
        else:
            missing.append(str(EVIDENCE_CARD_TEMPLATE))

    if cfg.visual.loop_asset:
        resolved_loop = _resolve_loop_file(cfg.visual.loop_asset)
        if resolved_loop.is_file():
            checked.append(resolved_loop.name)
        else:
            missing.append(cfg.visual.loop_asset)

    if cfg.visual.fallback_loop_asset:
        resolved_fb = _resolve_loop_file(cfg.visual.fallback_loop_asset)
        if resolved_fb.is_file():
            checked.append(resolved_fb.name)
        else:
            missing.append(cfg.visual.fallback_loop_asset)

    if missing:
        return CheckResult(
            name="visual_templates",
            passed=False,
            detail=f"Falta(n) template/loop en disco: {', '.join(missing)}",
            critical=True,
        )
    return CheckResult(
        name="visual_templates",
        passed=True,
        detail=", ".join(checked),
        critical=True,
    )


def _check_channel_tts(cfg: ChannelConfig, *, kokoro_dir: Path = DEFAULT_KOKORO_CACHE_DIR) -> CheckResult:
    provider = cfg.tts.provider
    model_file = kokoro_dir / KOKORO_MODEL_FILENAME
    voices_file = kokoro_dir / KOKORO_VOICES_FILENAME

    if provider == "kokoro":
        missing: list[str] = []
        if importlib.util.find_spec("kokoro_onnx") is None:
            missing.append("paquete kokoro_onnx")
        if importlib.util.find_spec("soundfile") is None:
            missing.append("paquete soundfile")
        if not model_file.is_file():
            missing.append(str(model_file))
        if not voices_file.is_file():
            missing.append(str(voices_file))
        if missing:
            return CheckResult(
                name="tts_model",
                passed=False,
                detail=f"Kokoro incompleto: {', '.join(missing)}",
                critical=True,
            )
        return CheckResult(
            name="tts_model",
            passed=True,
            detail=f"kokoro ({cfg.tts.effective_voice}) ONNX+voices OK",
            critical=True,
        )

    if provider == "edge":
        if importlib.util.find_spec("edge_tts") is None:
            return CheckResult(
                name="tts_model",
                passed=False,
                detail="Paquete `edge_tts` no instalado",
                critical=True,
            )
        fallback_ok = model_file.is_file() and voices_file.is_file()
        suffix = " + fallback Kokoro OK" if fallback_ok else " (sin fallback Kokoro local)"
        return CheckResult(
            name="tts_model",
            passed=True,
            detail=f"edge ({cfg.tts.voice}){suffix}",
            critical=True,
        )

    if provider == "elevenlabs":
        has_key = bool((os.getenv("ELEVENLABS_API_KEY") or "").strip())
        return CheckResult(
            name="tts_model",
            passed=has_key,
            detail="ELEVENLABS_API_KEY configurada" if has_key else "Falta ELEVENLABS_API_KEY",
            critical=True,
        )

    if provider == "openai":
        has_key = bool((os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip())
        return CheckResult(
            name="tts_model",
            passed=has_key,
            detail="OPENAI_API_KEY configurada" if has_key else "Falta OPENAI_API_KEY",
            critical=True,
        )

    return CheckResult(name="tts_model", passed=False, detail=f"Proveedor TTS desconocido: {provider}", critical=True)


def _check_channel_ollama(
    cfg: ChannelConfig,
    *,
    ollama_ok: bool,
    ollama_models: set[str],
    ollama_detail: str,
    llm_base_url: str,
) -> CheckResult:
    uses_ollama = cfg.llm.provider.strip().lower() == "ollama" or _is_local_base_url(llm_base_url) or not llm_base_url
    if not uses_ollama:
        has_key = bool((os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip())
        return CheckResult(
            name="ollama_model",
            passed=has_key,
            detail=f"Endpoint remoto ({cfg.llm.provider})" if has_key else f"Falta LLM_API_KEY para {cfg.llm.provider}",
            critical=True,
        )

    if not ollama_ok:
        return CheckResult(name="ollama_model", passed=False, detail=ollama_detail, critical=True)

    required_models = _resolve_channel_required_models(cfg)
    missing = [m for m in required_models if not _ollama_model_matches(m, ollama_models)]
    if missing:
        return CheckResult(
            name="ollama_model",
            passed=False,
            detail=f"Modelo(s) no disponible(s) en Ollama: {', '.join(missing)}",
            critical=True,
        )
    return CheckResult(
        name="ollama_model",
        passed=True,
        detail=f"OK ({', '.join(required_models)})",
        critical=True,
    )


def validate_channel_yaml_strict(yaml_path: Path) -> tuple[ChannelConfig | None, CheckResult]:
    """Valida un archivo YAML de canal contra `ChannelConfig` estricto (`extra='forbid'`)."""
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None, CheckResult(
                name="schema",
                passed=False,
                detail="YAML raíz debe ser un mapeo clave-valor",
                critical=True,
            )
        cfg = ChannelConfig.model_validate(raw)
        return cfg, CheckResult(name="schema", passed=True, detail=f"{cfg.channel_mode} ({cfg.language})", critical=True)
    except ValidationError as exc:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first_err.get("loc", ()))
        msg = first_err.get("msg", str(exc))
        return None, CheckResult(
            name="schema",
            passed=False,
            detail=f"Schema inválido ({loc}: {msg})" if loc else f"Schema inválido: {msg}",
            critical=True,
        )
    except Exception as exc:
        return None, CheckResult(name="schema", passed=False, detail=f"Error leyendo YAML: {exc}", critical=True)


def run_preflight(
    *,
    channels_dir: str | Path | None = None,
    channel_filter: list[str] | None = None,
    active_only: bool = False,
    kokoro_dir: Path = DEFAULT_KOKORO_CACHE_DIR,
    ollama_base_url: str | None = None,
    ollama_timeout: float = DEFAULT_OLLAMA_TIMEOUT_SEC,
    check_ffmpeg_fn: Any = None,
    query_ollama_fn: Any = None,
    check_fonts_fn: Any = None,
) -> PreflightReport:
    """Ejecuta el preflight completo (< 5s, sin LLM ni render) sobre los canales configurados."""
    load_dotenv()
    started = time.monotonic()

    effective_base_url = (
        ollama_base_url if ollama_base_url is not None else (os.getenv("LLM_BASE_URL") or "")
    ).strip()

    fonts_check = (check_fonts_fn or check_fonts_on_disk)()
    ffmpeg_check = (check_ffmpeg_fn or check_ffmpeg_nvenc)()
    ollama_ok, ollama_models, ollama_detail = (query_ollama_fn or query_ollama_available_models)(
        base_url=effective_base_url or DEFAULT_OLLAMA_BASE_URL,
        timeout=ollama_timeout,
    )

    global_checks = [
        fonts_check,
        ffmpeg_check,
        CheckResult(name="ollama_service", passed=ollama_ok, detail=ollama_detail, critical=True),
    ]

    yamls = discover_channel_yamls(
        channels_dir,
        channel_filter=channel_filter,
        active_only=active_only,
    )
    channel_reports: list[ChannelPreflightReport] = []

    for yaml_path in yamls:
        cfg, schema_check = validate_channel_yaml_strict(yaml_path)
        ch_id = cfg.channel_id if cfg is not None else yaml_path.stem
        ch_checks = [schema_check]
        if cfg is not None:
            ch_checks.append(fonts_check)
            ch_checks.append(_check_channel_audio_assets(cfg))
            ch_checks.append(_check_channel_visual_templates(cfg))
            ch_checks.append(_check_channel_tts(cfg, kokoro_dir=kokoro_dir))
            ch_checks.append(ffmpeg_check)
            ch_checks.append(
                _check_channel_ollama(
                    cfg,
                    ollama_ok=ollama_ok,
                    ollama_models=ollama_models,
                    ollama_detail=ollama_detail,
                    llm_base_url=effective_base_url,
                )
            )
        channel_reports.append(
            ChannelPreflightReport(channel_id=ch_id, yaml_path=yaml_path, checks=ch_checks)
        )

    elapsed = time.monotonic() - started
    return PreflightReport(
        global_checks=global_checks,
        channels=channel_reports,
        elapsed_sec=elapsed,
    )


def _badge(passed: bool) -> str:
    return "[bold green]PASS[/bold green]" if passed else "[bold red]FAIL[/bold red]"


def print_preflight_report(
    report: PreflightReport,
    *,
    target_console: Console | None = None,
) -> None:
    """Imprime la tabla PASS/FAIL por canal y el detalle de fallos críticos."""
    out = target_console or default_console

    table = Table(
        title=f"yt-story-lab preflight ({report.elapsed_sec:.2f}s)",
        show_lines=False,
    )
    table.add_column("Canal", style="bold")
    table.add_column("Estado", justify="center")
    table.add_column("Schema", justify="center")
    table.add_column("Fonts", justify="center")
    table.add_column("Audio", justify="center")
    table.add_column("Templates", justify="center")
    table.add_column("TTS", justify="center")
    table.add_column("NVENC", justify="center")
    table.add_column("Ollama", justify="center")
    table.add_column("Detalle")

    check_cols = ("schema", "fonts", "ambient_audio", "visual_templates", "tts_model", "ffmpeg_nvenc", "ollama_model")

    for ch in report.channels:
        by_name = {c.name: c for c in ch.checks}
        cells: list[str] = []
        for col in check_cols:
            c = by_name.get(col)
            cells.append(_badge(c.passed) if c is not None else "[dim]-[/dim]")
        if ch.passed:
            detail = "[green]Todos los checks OK[/green]"
        else:
            detail = escape("; ".join(f"{c.name}: {c.detail}" for c in ch.failed_checks))
        table.add_row(ch.channel_id, _badge(ch.passed), *cells, detail)

    out.print(table)
    if not report.channels:
        out.print("[bold red]FAIL:[/bold red] No se encontraron archivos YAML de canales para validar.")
    elif report.passed:
        out.print(f"[bold green]PREFLIGHT PASS[/bold green] ({len(report.channels)} canal(es) validados en {report.elapsed_sec:.2f}s).")
    else:
        failed_names = ", ".join(ch.channel_id for ch in report.channels if not ch.passed)
        out.print(f"[bold red]PREFLIGHT FAIL[/bold red] — Canales con errores críticos: {escape(failed_names)}")
