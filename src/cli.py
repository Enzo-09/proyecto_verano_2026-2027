"""Interfaz de línea de comandos (CLI) con Typer para ejecutar `yt-story-lab`."""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
from dotenv import load_dotenv
from rich.markup import escape
from rich.table import Table

from src.db import init_db, update_job_stage
from src.utils import console, load_channel_config, load_effective_channel_config, run_cmd

app = typer.Typer(
    name="yt-story-lab",
    help="Pipeline automatizado y modular para producir videos de historias largas para YouTube.",
    no_args_is_help=True,
)

TestModeOption = Annotated[
    bool,
    typer.Option("--test-mode", help="Genera salidas reducidas de 30-45 segundos para pruebas rápidas."),
]
SmokeOption = Annotated[
    bool,
    typer.Option(
        "--smoke",
        help="Modo smoke end-to-end: 2 escenas cortas (~20-25s) ejecutando script -> tts -> subtitles -> video con fade-out 1.5s.",
    ),
]
ForceOption = Annotated[
    bool,
    typer.Option("--force", help="Regenera artefactos aunque ya existan y pasen validación Pydantic."),
]
IgnoreStaleCheckpointOption = Annotated[
    bool,
    typer.Option(
        "--ignore-stale-checkpoint",
        help="Permite continuar aunque el checkpoint de `script` en `stage_status.json` esté desactualizado (emite WARNING con diff).",
    ),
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


def _resolve_flags(
    ctx: typer.Context,
    test_mode: bool,
    force: bool,
    smoke: bool = False,
) -> tuple[bool, bool, bool]:
    state = ctx.obj if isinstance(ctx.obj, dict) else {}
    eff_smoke = bool(state.get("smoke") or smoke)
    eff_test = bool(state.get("test_mode") or test_mode or eff_smoke)
    eff_force = bool(state.get("force") or force)
    return eff_test, eff_force, eff_smoke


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
    smoke: SmokeOption = False,
    force: ForceOption = False,
) -> None:
    """Carga variables de entorno y configura opciones globales de ejecución."""
    load_dotenv()
    ctx.obj = {"test_mode": test_mode or smoke, "smoke": smoke, "force": force}


@app.command()
def preflight(
    channels_dir: Annotated[
        Path | None,
        typer.Option("--channels-dir", help="Carpeta de perfiles YAML (por defecto `configs/channels` si existe, o `channels/`)."),
    ] = None,
    channel: Annotated[
        list[str] | None,
        typer.Option("--channel", "-c", help="Filtra por uno o más canales específicos (puede repetirse)."),
    ] = None,
    active_only: Annotated[
        bool,
        typer.Option("--active-only", help="Valida únicamente los 4 canales activos principales."),
    ] = False,
) -> None:
    """Validación rápida (< 5s, sin LLM ni render) de canales YAML, assets, TTS, FFmpeg NVENC y Ollama."""
    from src.preflight import print_preflight_report, run_preflight

    report = run_preflight(
        channels_dir=channels_dir,
        channel_filter=channel,
        active_only=active_only,
    )
    print_preflight_report(report, target_console=console)
    if not report.passed:
        raise typer.Exit(code=1)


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
    channel_config = None
    try:
        config, config_path = load_channel_config(channel)
        channel_config = config
        add_check(
            f"Canal ({channel})",
            True,
            escape(f"Válido: {config.name} [{config.language}, {config.visual.mode}] ({config_path})"),
        )
    except Exception as exc:
        add_check(f"Canal ({channel})", False, f"Error de validación: {exc}")

    # f) Dependencias TTS según proveedor del canal
    if channel_config is not None and channel_config.tts.provider == "kokoro":
        try:
            kokoro_mod = importlib.import_module("kokoro_onnx")
            importlib.import_module("soundfile")
            kokoro_origin = getattr(kokoro_mod, "__file__", "instalado")
            add_check(
                "TTS (kokoro-onnx)",
                True,
                escape(f"Disponible ({kokoro_origin})"),
            )
        except Exception as exc:
            add_check(
                "TTS (kokoro-onnx)",
                False,
                escape(f"No disponible: {exc}. Instalá con `uv add kokoro-onnx soundfile`."),
            )

    console.print(table)
    if has_failures:
        raise typer.Exit(code=1)


@app.command()
def script(
    ctx: typer.Context,
    channel: ChannelOption = "demo_en",
    job_id: JobIdOption = None,
    test_mode: TestModeOption = False,
    smoke: SmokeOption = False,
    force: ForceOption = False,
) -> None:
    """Etapa 01: obtiene o genera la historia y produce `02_script.json`."""
    eff_test, eff_force, eff_smoke = _resolve_flags(ctx, test_mode, force, smoke)
    try:
        run_dir = Path("runs") / job_id if job_id else None
        channel_cfg, job_run_cfg = load_effective_channel_config(run_dir, channel)
        if job_run_cfg is not None:
            eff_test = bool(eff_test or job_run_cfg.test_mode)
        stage_mod = importlib.import_module("src.stages.01_script")
        result = stage_mod.run_script_stage(
            channel_cfg,
            job_id=job_id,
            test_mode=eff_test,
            smoke=eff_smoke,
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
    smoke: SmokeOption = False,
    force: ForceOption = False,
    ignore_stale_checkpoint: IgnoreStaleCheckpointOption = False,
    subtitles_only: Annotated[
        bool,
        typer.Option("--subtitles-only", help="Regenera únicamente timestamps y subtítulos ASS/SRT sin repetir TTS."),
    ] = False,
    regenerate: Annotated[
        bool,
        typer.Option(
            "--regenerate",
            help="Rehace solo el audio de un job ya narrado con los `tts`/`audio` actuales del canal. No toca guion ni "
            "video y guarda el audio anterior en `audio_anterior/`.",
        ),
    ] = False,
) -> None:
    """Etapa 02: sintetiza narración, masteriza audio y genera `04_timestamps.json` y `04_subtitles.ass`."""
    eff_test, eff_force, eff_smoke = _resolve_flags(ctx, test_mode, force, smoke)
    if not job_id:
        console.print("[bold red]Error en etapa `audio`:[/bold red] debés indicar `--job <job_id>`.")
        raise typer.Exit(code=1)
    try:
        channel_cfg = (
            load_effective_channel_config(Path("runs") / job_id, channel)[0]
            if channel
            else None
        )
        stage_mod = importlib.import_module("src.stages.02_audio")
        if regenerate:
            if subtitles_only:
                raise ValueError("`--regenerate` y `--subtitles-only` no se combinan.")
            result = stage_mod.regenerate_job_audio(job_id, channel_id=channel, test_mode=eff_test, smoke=eff_smoke)
        else:
            result = stage_mod.run_audio_stage(
                job_id,
                channel_cfg=channel_cfg,
                test_mode=eff_test,
                smoke=eff_smoke,
                force=eff_force,
                subtitles_only=subtitles_only,
                ignore_stale_checkpoint=ignore_stale_checkpoint,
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
    smoke: SmokeOption = False,
    force: ForceOption = False,
    ignore_stale_checkpoint: IgnoreStaleCheckpointOption = False,
    clean_tmp: Annotated[
        bool,
        typer.Option("--clean-tmp", help="Elimina `tmp_clips/` al finalizar correctamente."),
    ] = False,
) -> None:
    """Etapa 03: renderiza el video, une audio/subtítulos y genera `05_video_manifest.json`."""
    eff_test, eff_force, eff_smoke = _resolve_flags(ctx, test_mode, force, smoke)
    if not job_id:
        console.print("[bold red]Error en etapa `video`:[/bold red] debés indicar `--job <job_id>`.")
        raise typer.Exit(code=1)
    try:
        channel_cfg = (
            load_effective_channel_config(Path("runs") / job_id, channel)[0]
            if channel
            else None
        )
        stage_mod = importlib.import_module("src.stages.03_video")
        result = stage_mod.run_video_stage(
            job_id,
            channel_cfg=channel_cfg,
            test_mode=eff_test,
            smoke=eff_smoke,
            force=eff_force,
            ignore_stale_checkpoint=ignore_stale_checkpoint,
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
    job_id: JobIdOption = None,
    channel: Annotated[
        str | None,
        typer.Option("--channel", "-c", help="ID del canal (por defecto se lee de `02_script.json`)."),
    ] = None,
    test_mode: TestModeOption = False,
    force: ForceOption = False,
    ignore_stale_checkpoint: IgnoreStaleCheckpointOption = False,
    only_metadata: Annotated[
        bool,
        typer.Option(
            "--only-metadata",
            help="Ejecuta solo la generación de metadatos/hooks vía LLM (carril GPU) sin renderizar miniaturas.",
        ),
    ] = False,
    only_thumbnails: Annotated[
        bool,
        typer.Option(
            "--only-thumbnails",
            help="Ejecuta solo el renderizado de miniaturas en Playwright (requiere `06_metadata.json`).",
        ),
    ] = False,
) -> None:
    """Etapa 04: genera `06_metadata.json` y `06_thumbnail.png`."""
    eff_test, eff_force, _eff_smoke = _resolve_flags(ctx, test_mode, force)
    if not job_id:
        console.print("[bold red]Error en etapa `package`:[/bold red] debés indicar `--job <job_id>`.")
        raise typer.Exit(code=1)
    if only_metadata and only_thumbnails:
        console.print(
            "[bold red]Error en etapa `package`:[/bold red] no podés usar `--only-metadata` y `--only-thumbnails` a la vez."
        )
        raise typer.Exit(code=1)
    try:
        channel_cfg = (
            load_effective_channel_config(Path("runs") / job_id, channel)[0]
            if channel
            else None
        )
        stage_mod = importlib.import_module("src.stages.04_package")
        result = stage_mod.run_package_stage(
            job_id,
            channel_cfg=channel_cfg,
            test_mode=eff_test,
            force=eff_force,
            ignore_stale_checkpoint=ignore_stale_checkpoint,
            only_metadata=only_metadata,
            only_thumbnails=only_thumbnails,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en etapa `package`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if only_metadata:
        if result.skipped:
            console.print(
                f"[bold cyan]Omitido (metadata ya existe y es válido):[/bold cyan] {result.metadata_path} "
                f"(job={result.job_id})"
            )
        else:
            console.print(
                f"[bold green]Metadata generada:[/bold green] {result.metadata_path} "
                f"(job={result.job_id}, títulos={len(result.metadata.title_options)}, "
                f"costo=${result.total_cost_usd:.6f})"
            )
        return

    if result.skipped:
        console.print(
            f"[bold cyan]Omitido (ya existe y es válido):[/bold cyan] {result.metadata_path} "
            f"y {result.thumbnail_path} (job={result.job_id})"
        )
    else:
        console.print(
            f"[bold green]Empaquetado generado:[/bold green] {result.metadata_path}, "
            f"{result.thumbnail_path} (job={result.job_id}, "
            f"títulos={len(result.metadata.title_options)}, "
            f"capítulos={len(result.metadata.chapters)}, "
            f"costo=${result.total_cost_usd:.6f})"
        )


@app.command()
def upload(
    job_id: JobIdOption = None,
    title_index: Annotated[
        int,
        typer.Option("--title-index", min=0, max=4, help="Índice (0-4) del título elegido de `title_options`."),
    ] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Valida todo el payload sin llamar a la API de YouTube."),
    ] = False,
) -> None:
    """Sube `05_final.mp4` y `06_thumbnail.png` a YouTube (SIEMPRE en estado `private`)."""
    if not job_id:
        console.print("[bold red]Error en `upload`:[/bold red] debés indicar `--job <job_id>`.")
        raise typer.Exit(code=1)
    try:
        from src.youtube_uploader import upload_video

        result = upload_video(job_id, title_index=title_index, dry_run=dry_run)
    except Exception as exc:
        console.print(f"[bold red]Error en `upload`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if result.dry_run:
        console.print(
            f"[bold yellow][DRY-RUN] Payload válido (no se llamó a la API):[/bold yellow] "
            f"job={result.job_id}, canal={result.channel_id}, privacy={result.privacy_status}, "
            f"título={escape(result.title)!r}, miniatura={result.thumbnail_path or 'ninguna'}"
        )
    else:
        console.print(
            f"[bold green]Video subido (PRIVADO):[/bold green] "
            f"https://studio.youtube.com/video/{result.video_id}/edit "
            f"(job={result.job_id}, miniatura={result.thumbnail_uploaded})"
        )


@app.command(name="preview-thumb")
def preview_thumb(
    channel: ChannelOption = "demo_en",
    hook: Annotated[
        str | None,
        typer.Option("--hook", help="Texto corto de prueba para sobreescribir el hook de cada plantilla."),
    ] = None,
    badge: Annotated[
        str | None,
        typer.Option("--badge", help="Etiqueta superior de prueba para sobreescribir el badge."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Carpeta donde se guardan las 3 previsualizaciones."),
    ] = Path("runs/_thumb_previews"),
) -> None:
    """Genera 3 variantes rápidas de miniatura 1280x720 en `runs/_thumb_previews/`."""
    try:
        from src.thumbnails import generate_preview_thumbnails

        channel_cfg, _ = load_channel_config(channel)
        results = generate_preview_thumbnails(
            channel_cfg,
            output_dir=output_dir,
            hook_text=hook,
            subtitle_badge=badge,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en `preview-thumb`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Previews de miniatura ({channel_cfg.channel_id})", show_lines=False)
    table.add_column("Plantilla", style="bold")
    table.add_column("Archivo")
    table.add_column("Dimensiones", justify="center")
    table.add_column("Peso", justify="right")
    for item in results:
        table.add_row(
            item.template_name,
            str(item.output_path),
            f"{item.width}x{item.height}",
            f"{item.size_bytes / 1024:.1f} KB",
        )
    console.print(table)
    console.print(
        "[dim]Nota: si Playwright aún no tiene Chromium gestionado, ejecutá "
        "`uv run playwright install chromium`.[/dim]"
    )


@app.command()
def run(
    ctx: typer.Context,
    channel: ChannelOption = "demo_en",
    job_id: JobIdOption = None,
    test_mode: TestModeOption = False,
    smoke: SmokeOption = False,
    force: ForceOption = False,
    ignore_stale_checkpoint: IgnoreStaleCheckpointOption = False,
    scripts_only: Annotated[
        bool,
        typer.Option("--scripts-only", help="Ejecuta únicamente la etapa `script` y se detiene."),
    ] = False,
    stop_after: Annotated[
        Literal["script", "audio", "video", "package"] | None,
        typer.Option("--stop-after", help="Detiene el pipeline al completar la etapa indicada (ej. `script`)."),
    ] = None,
    pause_after_script: Annotated[
        bool,
        typer.Option(
            "--pause-after-script",
            help="Ejecuta hasta `02_script.json`, marca `paused_after_script` en SQLite y termina con exit 0.",
        ),
    ] = False,
    from_stage: Annotated[
        Literal["script", "audio", "video", "package"] | None,
        typer.Option(
            "--from-stage",
            help="Retoma desde una etapa específica (`audio`, `video`, `package`) sobre un `--job-id` existente.",
        ),
    ] = None,
    resume_from: Annotated[
        Literal["script", "tts", "subtitles", "video"] | None,
        typer.Option(
            "--resume-from",
            help="Reanuda desde `script|tts|subtitles|video` sobre un `--job-id` existente reutilizando etapas previas.",
        ),
    ] = None,
    do_upload: Annotated[
        bool,
        typer.Option("--upload", help="Sube el video final como PRIVADO a YouTube al terminar el empaquetado."),
    ] = False,
    title_index: Annotated[
        int,
        typer.Option("--title-index", min=0, max=4, help="Índice (0-4) de título usado si se activa `--upload`."),
    ] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Si se combina con `--upload`, valida sin llamar a la API de YouTube."),
    ] = False,
) -> None:
    """Ejecuta el pipeline completo (`01_script -> 02_audio -> 03_video -> 04_package`)."""
    eff_test, eff_force, eff_smoke = _resolve_flags(ctx, test_mode, force, smoke)
    if from_stage is not None and resume_from is not None:
        console.print(
            "[bold red]Error en `run`:[/bold red] indicá `--from-stage` o `--resume-from`, no ambos a la vez."
        )
        raise typer.Exit(code=1)
    if (from_stage in {"audio", "video", "package"} or resume_from in {"tts", "subtitles", "video"}) and not job_id:
        console.print(
            "[bold red]Error en `run`:[/bold red] debés indicar `--job-id <job_id>` al usar `--from-stage` o `--resume-from`."
        )
        raise typer.Exit(code=1)

    try:
        run_dir = Path("runs") / job_id if job_id else None
        channel_cfg, job_run_cfg = load_effective_channel_config(run_dir, channel)
        if job_run_cfg is not None:
            eff_test = bool(eff_test or job_run_cfg.test_mode)

        effective_stop_after = stop_after
        if scripts_only:
            effective_stop_after = "script"
        elif eff_smoke and effective_stop_after is None:
            effective_stop_after = "video"
        elif pause_after_script or (
            job_run_cfg is not None
            and job_run_cfg.pause_after_script
            and from_stage is None
            and resume_from is None
            and effective_stop_after is None
        ):
            effective_stop_after = "script"

        # Mapear `--resume-from` a etapas ejecutables sin regenerar etapas anteriores
        resume_subtitles_only = resume_from == "subtitles"
        effective_from_stage = from_stage
        if resume_from == "script":
            effective_from_stage = "script"
        elif resume_from in {"tts", "subtitles"}:
            effective_from_stage = "audio"
        elif resume_from == "video":
            effective_from_stage = "video"

        # Cuando el usuario pide explícitamente `--resume-from`, forzar regeneración desde esa etapa en adelante
        resumed_force = bool(eff_force or resume_from is not None)

        stage_order = ("script", "audio", "video", "package")
        start_idx = stage_order.index(effective_from_stage) if effective_from_stage else 0

        script_mod = importlib.import_module("src.stages.01_script")
        audio_mod = importlib.import_module("src.stages.02_audio")
        video_mod = importlib.import_module("src.stages.03_video")
        package_mod = importlib.import_module("src.stages.04_package")

        active_job_id = job_id

        if start_idx <= 0:
            console.print(
                f"[bold]1/4 Etapa script[/bold] (canal={channel_cfg.channel_id}, test_mode={eff_test}, smoke={eff_smoke})"
            )
            script_res = script_mod.run_script_stage(
                channel_cfg,
                job_id=job_id,
                test_mode=eff_test,
                smoke=eff_smoke,
                force=resumed_force if resume_from == "script" else eff_force,
            )
            active_job_id = script_res.job_id
            if effective_stop_after == "script":
                if not scripts_only:
                    update_job_stage(
                        active_job_id,
                        status="paused_after_script",
                        current_stage="01_script",
                        clear_error=True,
                    )
                console.print(
                    f"[bold yellow]Pipeline detenido tras etapa script:[/bold yellow] "
                    f"job={active_job_id}, guion={script_res.script_path}"
                )
                return

        assert active_job_id is not None

        if start_idx <= 1:
            step_label = "2/4 Etapa subtitles" if resume_subtitles_only else "2/4 Etapa audio (tts + subtitles)"
            console.print(f"[bold]{step_label}[/bold] (job={active_job_id})")
            audio_mod.run_audio_stage(
                active_job_id,
                channel_cfg=channel_cfg,
                test_mode=eff_test,
                smoke=eff_smoke,
                force=resumed_force,
                subtitles_only=resume_subtitles_only,
                ignore_stale_checkpoint=ignore_stale_checkpoint,
            )
            if effective_stop_after == "audio":
                console.print(f"[bold yellow]Pipeline detenido tras etapa audio:[/bold yellow] job={active_job_id}")
                return

        if start_idx <= 2:
            console.print(f"[bold]3/4 Etapa video[/bold] (job={active_job_id})")
            video_mod.run_video_stage(
                active_job_id,
                channel_cfg=channel_cfg,
                test_mode=eff_test,
                smoke=eff_smoke,
                force=resumed_force,
                ignore_stale_checkpoint=ignore_stale_checkpoint,
            )
            if effective_stop_after == "video":
                console.print(f"[bold yellow]Pipeline detenido tras etapa video:[/bold yellow] job={active_job_id}")
                return

        console.print(f"[bold]4/4 Etapa package[/bold] (job={active_job_id})")
        package_res = package_mod.run_package_stage(
            active_job_id,
            channel_cfg=channel_cfg,
            test_mode=eff_test,
            force=resumed_force,
            ignore_stale_checkpoint=ignore_stale_checkpoint,
        )

        if do_upload:
            from src.youtube_uploader import upload_video

            console.print(f"[bold]5/5 Subida a YouTube (PRIVADO)[/bold] (job={active_job_id}, dry_run={dry_run})")
            upload_res = upload_video(
                active_job_id,
                title_index=title_index,
                dry_run=dry_run,
            )
            if upload_res.dry_run:
                console.print(f"[bold yellow][DRY-RUN] Subida validada[/bold yellow] (job={active_job_id})")
            else:
                console.print(
                    f"[bold green]Subido como PRIVADO:[/bold green] "
                    f"https://studio.youtube.com/video/{upload_res.video_id}/edit"
                )
    except Exception as exc:
        console.print(f"[bold red]Error en `run`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold green]Pipeline completado:[/bold green] job={active_job_id}, "
        f"metadata={package_res.metadata_path}, miniatura={package_res.thumbnail_path}"
    )


@app.command()
def batch(
    ctx: typer.Context,
    queue: Annotated[
        Path | None,
        typer.Option("--queue", "-q", help="Archivo YAML con la cola de jobs (`{channel, count, test_mode}`)."),
    ] = None,
    channel: Annotated[
        str | None,
        typer.Option("--channel", "-c", help="ID del canal para generar `--count` videos directamente."),
    ] = None,
    count: Annotated[
        int | None,
        typer.Option("--count", "-n", min=1, help="Cantidad de videos a producir cuando se usa `--channel`."),
    ] = None,
    max_cost_usd: Annotated[
        float | None,
        typer.Option("--max-cost-usd", min=0.0, help="Presupuesto máximo acumulado en USD para detener nuevos jobs."),
    ] = None,
    test_mode: TestModeOption = False,
    smoke: SmokeOption = False,
    scripts_only: Annotated[
        bool,
        typer.Option(
            "--scripts-only",
            help="Corre únicamente la etapa `script` en todos los canales y genera `batch_scripts_review.md`.",
        ),
    ] = False,
    review_output: Annotated[
        Path | None,
        typer.Option(
            "--review-output",
            help="Ruta de salida para `batch_scripts_review.md` cuando se usa `--scripts-only`.",
        ),
    ] = None,
    force: ForceOption = False,
    clean_tmp: Annotated[
        bool,
        typer.Option("--clean-tmp", help="Elimina `tmp_clips/` al finalizar cada video."),
    ] = False,
) -> None:
    """Ejecuta una cola secuencial de videos con aislamiento de fallos y control de presupuesto."""
    eff_test, eff_force, eff_smoke = _resolve_flags(ctx, test_mode, force, smoke)
    try:
        from src.batch import print_batch_summary, run_batch

        result = run_batch(
            queue_path=queue,
            channel=channel,
            count=count,
            test_mode=eff_test,
            smoke=eff_smoke,
            scripts_only=scripts_only,
            review_output=review_output,
            force=eff_force,
            clean_tmp=clean_tmp,
            max_cost_usd=max_cost_usd,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en `batch`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    print_batch_summary(result, target_console=console)
    if result.review_report_path is not None:
        console.print(
            f"[bold cyan]Resumen de revisión de guiones:[/bold cyan] {result.review_report_path}"
        )
    if result.failed_count > 0:
        raise typer.Exit(code=1)


@app.command()
def ui(
    port: Annotated[
        int,
        typer.Option("--port", "-p", min=1024, max=65535, help="Puerto local en `127.0.0.1`."),
    ] = 8000,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Activa recarga automática de Uvicorn para desarrollo."),
    ] = False,
) -> None:
    """Levanta la interfaz web local de revisión en `http://127.0.0.1:<port>`."""
    from src.web.api import DEFAULT_HOST, run_server

    console.print(
        f"[bold green]Iniciando yt-story-lab Studio UI:[/bold green] "
        f"http://{DEFAULT_HOST}:{port} (solo loopback local)"
    )
    if not Path("web/dist/index.html").is_file():
        console.print(
            "[dim]Aviso: `web/dist/` no está compilado aún. Ejecutá `cd web && npm install && npm run build` "
            "para servir el frontend integrado.[/dim]"
        )
    run_server(port=port, reload=reload)


@app.command(name="verify-video")
def verify_video_cmd(
    ctx: typer.Context,
    video_path: Annotated[
        Path,
        typer.Argument(help="Ruta al archivo `.mp4` a verificar visual y técnicamente."),
    ],
    channel: Annotated[
        str | None,
        typer.Option("--channel", "-c", help="ID o ruta YAML del canal para aplicar sus umbrales `visual.qa`."),
    ] = None,
    srt: Annotated[
        Path | None,
        typer.Option("--srt", help="Ruta explícita al `.srt` o `.ass` para muestrear subtítulos activos."),
    ] = None,
    contact_sheet: Annotated[
        Path | None,
        typer.Option("--contact-sheet", help="Ruta de salida para `contact_sheet.jpg` (default: junto al `.mp4`)."),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Ruta opcional para guardar el reporte `05_visual_qa.json`."),
    ] = None,
    expect_intro: Annotated[
        bool | None,
        typer.Option("--expect-intro/--no-expect-intro", help="Fuerza exigir u omitir el check de placa inicial."),
    ] = None,
    expect_subtitles: Annotated[
        bool | None,
        typer.Option("--expect-subtitles/--no-expect-subtitles", help="Fuerza exigir u omitir el check de subtítulos burn-in."),
    ] = None,
    test_mode: TestModeOption = False,
) -> None:
    """Verifica un `.mp4` (frames clave, placa inicial, movimiento, subtítulos, ffprobe/LUFS y `contact_sheet.jpg`)."""
    eff_test, _, _ = _resolve_flags(ctx, test_mode, False)
    try:
        from src.video_qa import verify_video_visual_qa

        ch_cfg = None
        if channel is not None:
            ch_cfg, _ = load_channel_config(channel)

        report = verify_video_visual_qa(
            video_path,
            channel_cfg=ch_cfg,
            srt_path=srt,
            contact_sheet_path=contact_sheet,
            report_path=json_out,
            expect_intro_card=expect_intro,
            expect_subtitles=expect_subtitles,
            test_mode=eff_test,
        )
    except Exception as exc:
        console.print(f"[bold red]Error en `verify-video`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    status_style = {
        "PASS": "bold green",
        "WARN": "bold yellow",
        "FAIL": "bold red",
    }.get(report.status, "bold")

    table = Table(
        title=(
            f"Visual QA: {Path(report.video_path).name} "
            f"[{status_style}]{report.status}[/{status_style}] "
            f"({report.elapsed_sec:.2f}s)"
        ),
        show_lines=False,
    )
    table.add_column("Check", style="bold")
    table.add_column("Estado", justify="center")
    table.add_column("Detalle")

    for chk in report.checks:
        c_style = {"PASS": "bold green", "WARN": "bold yellow", "FAIL": "bold red"}.get(chk.status, "")
        table.add_row(chk.name, f"[{c_style}]{chk.status}[/{c_style}]", chk.summary)

    console.print(table)
    if report.contact_sheet_path:
        console.print(f"[bold cyan]Contact sheet:[/bold cyan] {report.contact_sheet_path}")
    if report.status == "FAIL":
        raise typer.Exit(code=1)


@app.command(name="sync-metrics")
def sync_metrics_cmd(
    channel: Annotated[
        str | None,
        typer.Option("--channel", "-c", help="Filtra la sincronización a un canal específico."),
    ] = None,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Genera métricas realistas de prueba si el canal aún no reporta datos."),
    ] = False,
) -> None:
    """Sincroniza métricas de YouTube Analytics (o `--mock`) en SQLite `video_metrics`."""
    try:
        from src.analytics import sync_metrics

        result = sync_metrics(channel_id=channel, mock=mock)
    except Exception as exc:
        console.print(f"[bold red]Error en `sync-metrics`:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if not result.synced and not result.errors:
        console.print(
            "[yellow]No se encontraron jobs con `youtube_video_id` para sincronizar.[/yellow] "
            "Usá `--mock` para poblar métricas de prueba."
        )
        return

    table = Table(
        title=f"Métricas sincronizadas{' (MOCK)' if result.mocked else ''}",
        show_lines=False,
    )
    table.add_column("Job ID", style="bold")
    table.add_column("Canal")
    table.add_column("YouTube ID")
    table.add_column("Views", justify="right")
    table.add_column("CTR %", justify="right")
    table.add_column("Ret. 30s %", justify="right")
    table.add_column("Avg View %", justify="right")

    for rec in result.synced:
        table.add_row(
            rec.job_id,
            rec.channel_id,
            rec.youtube_video_id,
            str(rec.views),
            f"{rec.ctr_pct:.2f}%",
            f"{rec.retention_30s_pct:.2f}%",
            f"{rec.avg_view_percentage:.2f}%",
        )

    console.print(table)
    if result.errors:
        for job_id, err in result.errors:
            console.print(f"[bold red]Error en {job_id}:[/bold red] {escape(err)}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
