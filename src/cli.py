"""Interfaz de línea de comandos (CLI) con Typer para ejecutar `yt-story-lab`."""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.markup import escape
from rich.table import Table

from src.db import init_db
from src.utils import console, load_channel_config, run_cmd

app = typer.Typer(
    name="yt-story-lab",
    help="Pipeline automatizado y modular para producir videos de historias largas para YouTube.",
    no_args_is_help=True,
)

TestModeOption = Annotated[
    bool,
    typer.Option("--test-mode", help="Genera salidas reducidas de 30-45 segundos para pruebas rápidas."),
]
ForceOption = Annotated[
    bool,
    typer.Option("--force", help="Regenera artefactos aunque ya existan y pasen validación Pydantic."),
]
ChannelOption = Annotated[
    str,
    typer.Option("--channel", "-c", help="ID del canal en `channels/` o ruta a un archivo YAML."),
]
JobIdOption = Annotated[
    str | None,
    typer.Option("--job", "--job-id", help="Identificador del job (formato YYYYMMDD_NNN)."),
]

REQUIRED_DIRS = ("channels", "prompts", "assets", "runs")


def _resolve_flags(ctx: typer.Context, test_mode: bool, force: bool) -> tuple[bool, bool]:
    state = ctx.obj if isinstance(ctx.obj, dict) else {}
    return bool(state.get("test_mode") or test_mode), bool(state.get("force") or force)


def _format_status(ok: bool, *, warn: bool = False) -> str:
    if ok:
        return "[bold green]OK[/bold green]"
    if warn:
        return "[bold yellow]WARN[/bold yellow]"
    return "[bold red]FAIL[/bold red]"


@app.callback()
def main_callback(
    ctx: typer.Context,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
) -> None:
    """Carga variables de entorno y configura opciones globales de ejecución."""
    load_dotenv()
    ctx.obj = {"test_mode": test_mode, "force": force}


@app.command()
def doctor(
    channel: ChannelOption = "demo_en",
) -> None:
    """Diagnostica el entorno local, dependencias externas, carpetas, SQLite y perfil de canal."""
    table = Table(title="yt-story-lab doctor", show_lines=False)
    table.add_column("Check", style="bold")
    table.add_column("Estado", justify="center")
    table.add_column("Detalle")

    has_failures = False

    def add_check(name: str, ok: bool, detail: str, *, required: bool = True) -> None:
        nonlocal has_failures
        if not ok and required:
            has_failures = True
        table.add_row(name, _format_status(ok, warn=not required), detail)

    # a) Python >= 3.11
    py_ver = sys.version_info
    py_ok = (py_ver.major, py_ver.minor) >= (3, 11)
    add_check(
        "Python >= 3.11",
        py_ok,
        f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} ({sys.executable})",
    )

    # b) ffmpeg, ffprobe y h264_nvenc
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    add_check("ffmpeg", ffmpeg_path is not None, ffmpeg_path or "No encontrado en PATH")
    add_check("ffprobe", ffprobe_path is not None, ffprobe_path or "No encontrado en PATH")

    if ffmpeg_path is not None:
        encoders_proc = run_cmd([ffmpeg_path, "-hide_banner", "-encoders"], check=False)
        nvenc_ok = encoders_proc.returncode == 0 and "h264_nvenc" in encoders_proc.stdout
        nvenc_detail = "Disponible" if nvenc_ok else "No disponible (se usará encoder por software)"
        add_check("h264_nvenc", nvenc_ok, nvenc_detail, required=False)
    else:
        add_check("h264_nvenc", False, "Omitido (ffmpeg no disponible)", required=False)

    # c) Carpetas clave
    for folder in REQUIRED_DIRS:
        path = Path(folder)
        exists = path.is_dir()
        add_check(f"Carpeta {folder}/", exists, str(path.resolve()) if exists else "No existe")

    # d) SQLite
    try:
        db_path = init_db()
        add_check("SQLite", True, f"Inicializada en {db_path.resolve()}")
    except Exception as exc:
        add_check("SQLite", False, f"Error al inicializar: {exc}")

    # e) Validación Pydantic de canal
    try:
        config, config_path = load_channel_config(channel)
        add_check(
            f"Canal ({channel})",
            True,
            escape(f"Válido: {config.name} [{config.language}, {config.visual.mode}] ({config_path})"),
        )
    except Exception as exc:
        add_check(f"Canal ({channel})", False, f"Error de validación: {exc}")

    console.print(table)
    if has_failures:
        raise typer.Exit(code=1)


def _not_implemented_stub(stage_name: str, ctx: typer.Context, channel: str, job_id: str | None, test_mode: bool, force: bool) -> None:
    eff_test, eff_force = _resolve_flags(ctx, test_mode, force)
    flags = f"channel={channel}, job_id={job_id or 'auto'}, test_mode={eff_test}, force={eff_force}"
    console.print(f"[yellow]El comando `{stage_name}` aún no está implementado.[/yellow] ({flags})")


@app.command()
def script(
    ctx: typer.Context,
    channel: ChannelOption = "demo_en",
    job_id: JobIdOption = None,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
) -> None:
    """Etapa 01: obtiene o genera la historia y produce `02_script.json`."""
    eff_test, eff_force = _resolve_flags(ctx, test_mode, force)
    try:
        channel_cfg, _ = load_channel_config(channel)
        stage_mod = importlib.import_module("src.stages.01_script")
        result = stage_mod.run_script_stage(
            channel_cfg,
            job_id=job_id,
            test_mode=eff_test,
            force=eff_force,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en etapa `script`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if result.skipped:
        console.print(
            f"[bold cyan]Omitido (ya existe y es válido):[/bold cyan] {result.script_path} "
            f"(job={result.job_id}, escenas={len(result.script.scenes)})"
        )
    else:
        console.print(
            f"[bold green]Guion generado:[/bold green] {result.script_path} "
            f"(job={result.job_id}, escenas={len(result.script.scenes)}, "
            f"tokens={result.input_tokens}/{result.output_tokens}, "
            f"costo=${result.estimated_cost_usd:.6f})"
        )


@app.command()
def audio(
    ctx: typer.Context,
    job_id: JobIdOption = None,
    channel: Annotated[
        str | None,
        typer.Option("--channel", "-c", help="ID del canal (por defecto se lee de `02_script.json`)."),
    ] = None,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
) -> None:
    """Etapa 02: sintetiza narración, masteriza audio y genera `04_timestamps.json` y `04_subtitles.ass`."""
    eff_test, eff_force = _resolve_flags(ctx, test_mode, force)
    if not job_id:
        console.print("[bold red]Error en etapa `audio`:[/bold red] debés indicar `--job <job_id>`.")
        raise typer.Exit(code=1)
    try:
        channel_cfg = load_channel_config(channel)[0] if channel else None
        stage_mod = importlib.import_module("src.stages.02_audio")
        result = stage_mod.run_audio_stage(
            job_id,
            channel_cfg=channel_cfg,
            test_mode=eff_test,
            force=eff_force,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en etapa `audio`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if result.skipped:
        console.print(
            f"[bold cyan]Omitido (ya existe y es válido):[/bold cyan] {result.master_audio_path} "
            f"(job={result.job_id}, duracion={result.manifest.duration_sec:.2f}s)"
        )
    else:
        console.print(
            f"[bold green]Audio generado:[/bold green] {result.master_audio_path} "
            f"(job={result.job_id}, duracion={result.manifest.duration_sec:.2f}s, "
            f"lufs={result.manifest.lufs_measured:.2f}, subtítulos={result.subtitles_path})"
        )


@app.command()
def video(
    ctx: typer.Context,
    job_id: JobIdOption = None,
    channel: Annotated[
        str | None,
        typer.Option("--channel", "-c", help="ID del canal (por defecto se lee de `02_script.json`)."),
    ] = None,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
    clean_tmp: Annotated[
        bool,
        typer.Option("--clean-tmp", help="Elimina `tmp_clips/` al finalizar correctamente."),
    ] = False,
) -> None:
    """Etapa 03: renderiza el video, une audio/subtítulos y genera `05_video_manifest.json`."""
    eff_test, eff_force = _resolve_flags(ctx, test_mode, force)
    if not job_id:
        console.print("[bold red]Error en etapa `video`:[/bold red] debés indicar `--job <job_id>`.")
        raise typer.Exit(code=1)
    try:
        channel_cfg = load_channel_config(channel)[0] if channel else None
        stage_mod = importlib.import_module("src.stages.03_video")
        result = stage_mod.run_video_stage(
            job_id,
            channel_cfg=channel_cfg,
            test_mode=eff_test,
            force=eff_force,
            clean_tmp=clean_tmp,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en etapa `video`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if result.skipped:
        console.print(
            f"[bold cyan]Omitido (ya existe y es válido):[/bold cyan] {result.output_path} "
            f"(job={result.job_id}, duracion={result.manifest.duration_sec:.2f}s)"
        )
    else:
        console.print(
            f"[bold green]Video generado:[/bold green] {result.output_path} "
            f"(job={result.job_id}, modo={result.manifest.visual_mode}, "
            f"duracion={result.manifest.duration_sec:.2f}s, "
            f"delta={result.duration_delta_ms:+.1f}ms, "
            f"encoder={result.manifest.encoder_used}, "
            f"subtítulos={result.subtitles_burned})"
        )


@app.command()
def package(
    ctx: typer.Context,
    channel: ChannelOption = "demo_en",
    job_id: JobIdOption = None,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
) -> None:
    """(Pendiente) Etapa 04: genera `06_metadata.json` y miniatura final."""
    _not_implemented_stub("package", ctx, channel, job_id, test_mode, force)


@app.command()
def run(
    ctx: typer.Context,
    channel: ChannelOption = "demo_en",
    job_id: JobIdOption = None,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
) -> None:
    """(Pendiente) Ejecuta el pipeline completo de punta a punta."""
    _not_implemented_stub("run", ctx, channel, job_id, test_mode, force)


if __name__ == "__main__":
    app()
