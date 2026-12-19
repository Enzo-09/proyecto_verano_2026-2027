"""Utilidades compartidas: generación de job_id, logging con Rich y ejecución de comandos."""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
from datetime import date, datetime
from pathlib import Path

import yaml
from rich.console import Console
from rich.logging import RichHandler

from src.models import ChannelConfig, JobRunConfig, load_json_model

console = Console()
JOB_CONFIG_FILENAME = "00_job_config.json"


def get_logger(name: str = "yt_story_lab") -> logging.Logger:
    """Devuelve un logger configurado con RichHandler respetando `LOG_LEVEL`."""
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not any(isinstance(handler, RichHandler) for handler in logger.handlers):
        handler = RichHandler(
            console=console,
            rich_tracebacks=True,
            show_path=False,
            markup=False,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False

    return logger


def generate_job_id(runs_dir: str | Path = "runs", today: date | None = None) -> str:
    """Genera un `job_id` secuencial diario en formato `YYYYMMDD_NNN` mirando `runs/`."""
    day = today or datetime.now().date()
    prefix = day.strftime("%Y%m%d")
    pattern = re.compile(rf"^{prefix}_(\d+)$")

    base = Path(runs_dir)
    max_seq = 0
    if base.exists():
        for entry in base.iterdir():
            if not entry.is_dir():
                continue
            match = pattern.match(entry.name)
            if match:
                max_seq = max(max_seq, int(match.group(1)))

    return f"{prefix}_{max_seq + 1:03d}"


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    cwd: str | Path | None = None,
    logger: logging.Logger | None = None,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta un comando externo logueando primero su invocación literal y exacta.

    Captura stdout y stderr; si `check=True` y el código de salida es distinto de 0,
    loguea stderr y relanza `subprocess.CalledProcessError`.
    """
    log = logger or get_logger()
    literal = shlex.join(cmd)
    log.info("CMD: %s", literal)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
    )

    if check and result.returncode != 0:
        if result.stderr.strip():
            log.error("STDERR (%s):\n%s", literal, result.stderr.strip())
        raise subprocess.CalledProcessError(
            returncode=result.returncode,
            cmd=cmd,
            output=result.stdout,
            stderr=result.stderr,
        )

    return result


def load_channel_config(channel: str | Path, channels_dir: str | Path = "channels") -> tuple[ChannelConfig, Path]:
    """Carga y valida con Pydantic un perfil de canal YAML."""
    candidate = Path(channel)
    if candidate.suffix.lower() in {".yaml", ".yml"} or candidate.exists():
        config_path = candidate
    else:
        config_path = Path(channels_dir) / f"{channel}.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(f"Archivo de canal no encontrado: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return ChannelConfig.model_validate(raw), config_path


def load_job_run_config(job_dir: str | Path) -> JobRunConfig | None:
    """Carga `runs/{job_id}/00_job_config.json` si existe, o devuelve `None`."""
    config_path = Path(job_dir) / JOB_CONFIG_FILENAME
    if not config_path.is_file():
        return None
    return load_json_model(JobRunConfig, config_path)


def load_effective_channel_config(
    job_dir: str | Path | None,
    fallback_channel: str | Path | ChannelConfig,
    *,
    channels_dir: str | Path = "channels",
) -> tuple[ChannelConfig, JobRunConfig | None]:
    """Devuelve `(channel_config_efectiva, job_run_config_o_None)`.

    Si `job_dir/00_job_config.json` existe, usa `resolved_channel_config` de ese archivo.
    En caso contrario, carga `channels/{fallback_channel}.yaml` (o devuelve el `ChannelConfig`
    ya instanciado si se pasó uno).
    """
    if job_dir is not None:
        job_run_cfg = load_job_run_config(job_dir)
        if job_run_cfg is not None:
            return job_run_cfg.resolved_channel_config, job_run_cfg

    if isinstance(fallback_channel, ChannelConfig):
        return fallback_channel, None

    cfg, _ = load_channel_config(fallback_channel, channels_dir=channels_dir)
    return cfg, None
