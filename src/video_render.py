"""Motor de renderizado de video en dos pasos (Modo Escenas y Modo Atmósfera).

Evita `filter_complex` gigantes y desbordes de RAM en videos largos:
- En modo `scenes`, renderiza cada escena como clip independiente con Ken Burns
  y fade-in/fade-out sutil (Paso 1, idempotente por clip) y luego concatena con
  `concat demuxer -c:v copy` (Paso 2) para mantener sincronía exacta con el audio.
- En modo `atmosphere`, normaliza cada loop único, los encadena en orden variado
  vía `concat demuxer` y aplica viñeta oscura sutil (y onda `showwaves` opcional).

Todas las invocaciones a `ffmpeg` y `ffprobe` pasan por `run_cmd()` de `src/utils.py`.
"""

from __future__ import annotations

import os
import random
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.models import AudioManifest
from src.providers.image import parse_resolution, scene_image_path
from src.utils import get_logger, run_cmd

TMP_CLIPS_DIRNAME = "tmp_clips"
CLIPS_LIST_FILENAME = "clips.txt"
DEFAULT_LOOPS_DIR = Path("assets/loops")
SYNTHETIC_LOOP_FILENAME = "synthetic_dark_loop.mp4"
SUPPORTED_LOOP_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}
SUPPORTED_LOOP_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_LOOP_EXTENSIONS = SUPPORTED_LOOP_VIDEO_EXTENSIONS | SUPPORTED_LOOP_IMAGE_EXTENSIONS

DEFAULT_FPS = 30
DEFAULT_FADE_SEC = 0.3
DEFAULT_ZOOM_MAX = 1.08
DEFAULT_UPSCALE_FACTOR = 2
DEFAULT_AUDIO_BITRATE = "192k"


@dataclass(slots=True)
class RenderResult:
    """Resultado técnico del renderizado de video."""

    output_path: Path
    duration_sec: float
    encoder_used: str
    resolution: str
    fps: int
    visual_mode: Literal["scenes", "atmosphere"]
    clips_rendered: int = 0
    clips_skipped: int = 0


def get_encoder_args(encoder: str) -> list[str]:
    """Devuelve los flags de codec, preset, calidad y `yuv420p` para el encoder elegido."""
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-pix_fmt", "yuv420p"]
    if encoder == "libx264":
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"]
    raise ValueError(f"Encoder de video no soportado: {encoder!r}. Usá 'h264_nvenc' o 'libx264'.")


def detect_video_encoder(*, logger: Any = None) -> str:
    """Detecta si `h264_nvenc` funciona realmente con un render dummy de 1 frame.

    Si `VIDEO_ENCODER` está definido en el entorno (`libx264` o `h264_nvenc`), lo respeta
    directamente (por ejemplo para evitar colisión de VRAM con modelos Ollama >= 8B).
    Si falla (sin GPU NVIDIA, driver ausente o FFmpeg sin NVENC), retorna `libx264`.
    """
    log = logger or get_logger(__name__)
    env_encoder = (os.getenv("VIDEO_ENCODER") or "").strip().lower()
    if env_encoder in {"libx264", "h264_nvenc"}:
        log.info("Encoder forzado por entorno (VIDEO_ENCODER): %s", env_encoder)
        return env_encoder
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1:r=30",
        "-frames:v",
        "1",
        *get_encoder_args("h264_nvenc"),
        "-f",
        "null",
        "-",
    ]
    result = run_cmd(cmd, check=False, logger=log)
    if result.returncode == 0:
        log.info("Encoder detectado: h264_nvenc")
        return "h264_nvenc"

    log.info("h264_nvenc no disponible; usando fallback libx264.")
    return "libx264"


def get_media_duration_sec(media_path: str | Path, *, logger: Any = None) -> float:
    """Devuelve la duración en segundos de un archivo de audio o video vía `ffprobe`."""
    log = logger or get_logger(__name__)
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Archivo multimedia no encontrado: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = run_cmd(cmd, logger=log)
    raw = result.stdout.strip()
    try:
        duration = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"No se pudo interpretar la duración de `{path}`: {raw!r}") from exc
    if duration <= 0:
        raise RuntimeError(f"El archivo `{path}` tiene duración inválida: {duration}")
    return duration


def _is_valid_video_file(path: Path, *, logger: Any = None) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    log = logger or get_logger(__name__)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = run_cmd(cmd, check=False, logger=log)
    return result.returncode == 0 and result.stdout.strip() == "video"


def _write_concat_list(clip_paths: list[Path], list_path: Path) -> Path:
    list_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for clip in clip_paths:
        escaped = str(clip.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def _atomic_tmp_mp4(target: Path) -> Path:
    return target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp.mp4")


def scene_clip_path(run_dir: str | Path, scene_id: int) -> Path:
    """Devuelve la ruta canónica `runs/{job_id}/tmp_clips/clip_{scene_id:04d}.mp4`."""
    if scene_id < 1:
        raise ValueError(f"`scene_id` debe ser >= 1; se recibió {scene_id}.")
    return Path(run_dir) / TMP_CLIPS_DIRNAME / f"clip_{scene_id:04d}.mp4"


def _build_ken_burns_filter(
    *,
    scene_id: int,
    width: int,
    height: int,
    fps: int,
    total_frames: int,
    fade_sec: float,
    zoom_max: float,
    upscale_factor: int,
) -> str:
    scale_w = width * max(1, upscale_factor)
    scale_h = height * max(1, upscale_factor)
    denom = max(1, total_frames - 1)
    zoom_delta = max(0.0, zoom_max - 1.0)

    # Alterna zoom-in (impares) y zoom-out (pares).
    if scene_id % 2 == 1:
        z_expr = f"1.0+{zoom_delta:.6f}*on/{denom}"
    else:
        z_expr = f"{zoom_max:.6f}-{zoom_delta:.6f}*on/{denom}"

    # Paneo sutil dentro del margen disponible de zoom (sin bordes negros).
    pan_variant = scene_id % 4
    if pan_variant == 1:
        x_expr = f"(iw-iw/zoom)*(0.35+0.30*on/{denom})"
        y_expr = "(ih-ih/zoom)*0.5"
    elif pan_variant == 2:
        x_expr = f"(iw-iw/zoom)*(0.65-0.30*on/{denom})"
        y_expr = "(ih-ih/zoom)*0.5"
    elif pan_variant == 3:
        x_expr = f"(iw-iw/zoom)*(0.40+0.20*on/{denom})"
        y_expr = f"(ih-ih/zoom)*(0.42+0.16*on/{denom})"
    else:
        x_expr = f"(iw-iw/zoom)*(0.60-0.20*on/{denom})"
        y_expr = f"(ih-ih/zoom)*(0.58-0.16*on/{denom})"

    clip_dur = total_frames / float(fps)
    fade_d = min(max(0.0, fade_sec), clip_dur / 3.0)
    filters = [
        f"scale={scale_w}:{scale_h}:force_original_aspect_ratio=increase",
        f"crop={scale_w}:{scale_h}",
        (
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}'"
            f":d={total_frames}:s={width}x{height}:fps={fps}"
        ),
    ]
    if fade_d > 0.0:
        fade_out_st = max(0.0, clip_dur - fade_d)
        filters.append(f"fade=t=in:st=0:d={fade_d:.4f}")
        filters.append(f"fade=t=out:st={fade_out_st:.4f}:d={fade_d:.4f}")
    # Nota: no encadenar `fps={fps}` después de `zoompan`; `zoompan` ya emite
    # CFR exacto con `:fps={fps}` y un filtro `fps` redundante descarta el último
    # frame por clip (eof_action=round), acumulando drift en videos largos.
    filters.append("format=yuv420p")
    filters.append("setpts=PTS-STARTPTS")
    return ",".join(filters)


def render_scene_clip(
    image_path: str | Path,
    output_clip: str | Path,
    *,
    duration_ms: int,
    scene_id: int,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_FPS,
    encoder: str = "libx264",
    total_frames: int | None = None,
    fade_sec: float = DEFAULT_FADE_SEC,
    zoom_max: float = DEFAULT_ZOOM_MAX,
    upscale_factor: int = DEFAULT_UPSCALE_FACTOR,
    force: bool = False,
    logger: Any = None,
) -> tuple[Path, bool]:
    """Paso 1 (Modo Escenas): renderiza un clip individual con Ken Burns y fade-in/out.

    Devuelve `(ruta_clip, skipped)`. Si el clip ya existe y es válido y `force=False`,
    se omite el renderizado.
    """
    log = logger or get_logger(__name__)
    src = Path(image_path)
    dst = Path(output_clip)

    if duration_ms <= 0 and (total_frames is None or total_frames <= 0):
        raise ValueError("`duration_ms` (o `total_frames`) debe ser mayor a 0.")
    if not src.is_file():
        raise FileNotFoundError(f"Imagen de escena no encontrada: {src}")

    if not force and _is_valid_video_file(dst, logger=log):
        log.info("Clip %04d: reutilizando archivo existente (%s).", scene_id, dst)
        return dst, True

    frames = total_frames if total_frames is not None else max(1, round((duration_ms / 1000.0) * fps))
    vf = _build_ken_burns_filter(
        scene_id=scene_id,
        width=width,
        height=height,
        fps=fps,
        total_frames=frames,
        fade_sec=fade_sec,
        zoom_max=zoom_max,
        upscale_factor=upscale_factor,
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = _atomic_tmp_mp4(dst)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        vf,
        "-frames:v",
        str(frames),
        "-r",
        str(fps),
        "-video_track_timescale",
        str(fps * 1000),
        *get_encoder_args(encoder),
        "-an",
        str(tmp_dst),
    ]
    try:
        run_cmd(cmd, logger=log)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)

    return dst, False


def concat_video_clips(
    clip_paths: list[Path],
    output_video: str | Path,
    *,
    list_path: str | Path | None = None,
    audio_path: str | Path | None = None,
    logger: Any = None,
) -> Path:
    """Paso 2: concatena clips homogéneos usando `concat demuxer` y `-c:v copy`."""
    if not clip_paths:
        raise ValueError("No hay clips de video para concatenar.")
    log = logger or get_logger(__name__)
    dst = Path(output_video)
    dst.parent.mkdir(parents=True, exist_ok=True)

    concat_file = Path(list_path) if list_path is not None else clip_paths[0].parent / CLIPS_LIST_FILENAME
    _write_concat_list(clip_paths, concat_file)

    tmp_dst = _atomic_tmp_mp4(dst)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
    ]
    if audio_path is not None:
        audio = Path(audio_path)
        if not audio.is_file():
            raise FileNotFoundError(f"Archivo de audio no encontrado: {audio}")
        cmd.extend(
            [
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                DEFAULT_AUDIO_BITRATE,
                "-shortest",
            ]
        )
    else:
        cmd.extend(["-c", "copy", "-an"])

    cmd.extend(["-movflags", "+faststart", str(tmp_dst)])

    try:
        run_cmd(cmd, logger=log)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)

    return dst


def render_scenes_video(
    audio_manifest: AudioManifest,
    run_dir: str | Path,
    output_video: str | Path,
    *,
    audio_path: str | Path | None = None,
    include_audio: bool = True,
    resolution: str = "1920x1080",
    fps: int = DEFAULT_FPS,
    encoder: str | None = None,
    fade_sec: float = DEFAULT_FADE_SEC,
    zoom_max: float = DEFAULT_ZOOM_MAX,
    upscale_factor: int = DEFAULT_UPSCALE_FACTOR,
    force: bool = False,
    logger: Any = None,
) -> RenderResult:
    """Renderiza el video completo en modo `scenes` usando el patrón de dos pasos."""
    log = logger or get_logger(__name__)
    width, height = parse_resolution(resolution)
    selected_encoder = encoder or detect_video_encoder(logger=log)
    run_path = Path(run_dir)
    resolved_audio: Path | None = None
    if include_audio:
        resolved_audio = Path(audio_path) if audio_path is not None else Path(audio_manifest.master_audio_path)

    timings = audio_manifest.scene_timings
    target_total_ms = max(timings[-1].end_ms, round(audio_manifest.duration_sec * 1000.0))

    clip_paths: list[Path] = []
    clips_rendered = 0
    clips_skipped = 0
    prev_end_frame = 0

    for idx, timing in enumerate(timings):
        img_path = scene_image_path(run_path, timing.scene_id)
        clip_dst = scene_clip_path(run_path, timing.scene_id)
        end_ms = target_total_ms if idx == len(timings) - 1 else timing.end_ms
        # Cuantización acumulada en frames para evitar drift acumulado en videos largos.
        end_frame = round((end_ms / 1000.0) * fps)
        num_frames = max(1, end_frame - prev_end_frame)
        prev_end_frame += num_frames

        duration_ms = max(1, end_ms - timing.start_ms)
        rendered_path, skipped = render_scene_clip(
            img_path,
            clip_dst,
            duration_ms=duration_ms,
            scene_id=timing.scene_id,
            width=width,
            height=height,
            fps=fps,
            encoder=selected_encoder,
            total_frames=num_frames,
            fade_sec=fade_sec,
            zoom_max=zoom_max,
            upscale_factor=upscale_factor,
            force=force,
            logger=log,
        )
        clip_paths.append(rendered_path)
        if skipped:
            clips_skipped += 1
        else:
            clips_rendered += 1

    list_file = run_path / TMP_CLIPS_DIRNAME / CLIPS_LIST_FILENAME
    final_path = concat_video_clips(
        clip_paths,
        output_video,
        list_path=list_file,
        audio_path=resolved_audio,
        logger=log,
    )
    actual_duration = get_media_duration_sec(final_path, logger=log)
    return RenderResult(
        output_path=final_path,
        duration_sec=actual_duration,
        encoder_used=selected_encoder,
        resolution=f"{width}x{height}",
        fps=fps,
        visual_mode="scenes",
        clips_rendered=clips_rendered,
        clips_skipped=clips_skipped,
    )


def ensure_synthetic_loop(
    loops_dir: str | Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_FPS,
    duration_sec: float = 5.0,
    encoder: str = "libx264",
    logger: Any = None,
) -> Path:
    """Genera un loop sintético oscuro de 5 segundos con FFmpeg cuando `assets/loops/` está vacío."""
    log = logger or get_logger(__name__)
    directory = Path(loops_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / SYNTHETIC_LOOP_FILENAME

    if _is_valid_video_file(target, logger=log):
        return target

    tmp_dst = _atomic_tmp_mp4(target)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=#0B1120:s={width}x{height}:d={duration_sec:.3f}:r={fps}",
        "-vf",
        "noise=alls=4:allf=t+u,vignette=PI/4,format=yuv420p",
        "-r",
        str(fps),
        "-video_track_timescale",
        str(fps * 1000),
        *get_encoder_args(encoder),
        "-an",
        str(tmp_dst),
    ]
    try:
        run_cmd(cmd, logger=log)
        tmp_dst.replace(target)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)

    log.info("Loop sintético oscuro generado en %s (%.1fs).", target, duration_sec)
    return target


def resolve_loop_asset_path(
    loop_asset: str,
    *,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
) -> Path:
    """Resuelve un `loop_asset` de canal dentro de `loops_dir` bloqueando path traversal.

    Acepta tanto rutas relativas con prefijo `assets/loops/archivo.mp4` como nombres
    directos `archivo.mp4`, garantizando que el destino resuelto permanezca dentro de
    `loops_dir` y tenga una extensión multimedia soportada.
    """
    raw = loop_asset.strip()
    if not raw:
        raise ValueError("`loop_asset` no puede estar vacío.")

    raw_path = Path(raw.replace("\\", "/"))
    if raw_path.is_absolute() or ".." in raw_path.parts:
        raise ValueError(f"Ruta de loop inválida o fuera de `assets/loops/`: {loop_asset!r}")

    if len(raw_path.parts) >= 2 and raw_path.parts[0] == "assets" and raw_path.parts[1] == "loops":
        rel_path = Path(*raw_path.parts[2:])
    else:
        rel_path = raw_path

    if not rel_path.parts or rel_path == Path("."):
        raise ValueError(f"Ruta de loop inválida: {loop_asset!r}")

    loops_root = Path(loops_dir).resolve()
    candidate = (loops_root / rel_path).resolve()
    if candidate == loops_root or not candidate.is_relative_to(loops_root):
        raise ValueError(f"Ruta de loop fuera del directorio permitido ({loops_root}): {loop_asset!r}")

    if candidate.suffix.lower() not in SUPPORTED_LOOP_EXTENSIONS:
        raise ValueError(
            f"Extensión de loop no soportada ({candidate.suffix!r}) en {loop_asset!r}. "
            f"Permitidas: {', '.join(sorted(SUPPORTED_LOOP_EXTENSIONS))}."
        )
    return candidate


def _normalize_loop_clip(
    src: Path,
    dst: Path,
    *,
    width: int,
    height: int,
    fps: int,
    encoder: str,
    logger: Any,
) -> tuple[Path, float]:
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=yuv420p,setpts=PTS-STARTPTS"
    )
    tmp_dst = _atomic_tmp_mp4(dst)
    input_args = (
        ["-loop", "1", "-t", "5.0", "-i", str(src)]
        if src.suffix.lower() in SUPPORTED_LOOP_IMAGE_EXTENSIONS
        else ["-i", str(src)]
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *input_args,
        "-vf",
        vf,
        "-r",
        str(fps),
        "-video_track_timescale",
        str(fps * 1000),
        *get_encoder_args(encoder),
        "-an",
        str(tmp_dst),
    ]
    try:
        run_cmd(cmd, logger=logger)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
    return dst, get_media_duration_sec(dst, logger=logger)


def _select_varied_loop_sequence(
    loops: list[tuple[Path, float]],
    target_duration_sec: float,
    *,
    seed: int | None = None,
) -> list[Path]:
    rng = random.Random(seed)
    sequence: list[Path] = []
    accumulated = 0.0
    last_path: Path | None = None

    while accumulated < target_duration_sec:
        candidates = [item for item in loops if item[0] != last_path] if len(loops) > 1 else loops
        chosen_path, chosen_dur = rng.choice(candidates)
        sequence.append(chosen_path)
        accumulated += chosen_dur
        last_path = chosen_path

    return sequence


def render_atmosphere_video(
    audio_path: str | Path,
    output_video: str | Path,
    *,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    loop_asset: str | None = None,
    include_audio: bool = True,
    resolution: str = "1920x1080",
    fps: int = DEFAULT_FPS,
    encoder: str | None = None,
    enable_waveform: bool = False,
    test_mode: bool = False,
    seed: int | None = None,
    logger: Any = None,
) -> RenderResult:
    """Renderiza un video en modo `atmosphere` encadenando loops en orden variado.

    Si se especifica `loop_asset`, valida que permanezca dentro de `loops_dir` y
    utiliza exclusivamente ese archivo. Si es `None`, rota entre los loops disponibles.
    Aplica una viñeta oscura sutil (`vignette`) y, si `enable_waveform=True`,
    superpone una onda de audio minimalista (`showwaves`).
    """
    log = logger or get_logger(__name__)
    audio = Path(audio_path)
    if not audio.is_file():
        raise FileNotFoundError(f"Archivo de audio no encontrado: {audio}")

    width, height = parse_resolution(resolution)
    selected_encoder = encoder or detect_video_encoder(logger=log)
    audio_duration = get_media_duration_sec(audio, logger=log)

    loops_path = Path(loops_dir)
    raw_loops: list[Path] = []
    if loop_asset is not None and loop_asset.strip():
        resolved_loop = resolve_loop_asset_path(loop_asset, loops_dir=loops_path)
        if resolved_loop.is_file():
            raw_loops = [resolved_loop]
            log.info("Modo atmosphere: usando loop configurado del canal: %s", resolved_loop)
        elif test_mode:
            log.warning(
                "Loop configurado `%s` no encontrado en `%s`; usando fallback seguro en --test-mode.",
                loop_asset,
                loops_path,
            )
        else:
            raise FileNotFoundError(
                f"El loop configurado `{loop_asset}` no existe en `{loops_path}`."
            )

    if not raw_loops:
        raw_loops = (
            sorted(
                p
                for p in loops_path.iterdir()
                if p.is_file()
                and not p.name.startswith(".")
                and p.suffix.lower() in SUPPORTED_LOOP_EXTENSIONS
            )
            if loops_path.is_dir()
            else []
        )
    if not raw_loops:
        if test_mode:
            raw_loops = [
                ensure_synthetic_loop(
                    loops_path,
                    width=width,
                    height=height,
                    fps=fps,
                    duration_sec=5.0,
                    encoder=selected_encoder,
                    logger=log,
                )
            ]
        else:
            raise FileNotFoundError(
                f"No se encontraron loops multimedia en `{loops_path}` para el modo `atmosphere`. "
                "Agregá uno o más loops o ejecutá con `--test-mode` para generar un loop sintético."
            )

    dst = Path(output_video)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = _atomic_tmp_mp4(dst)

    with tempfile.TemporaryDirectory(prefix="atmosphere_loops_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        normalized_loops: list[tuple[Path, float]] = []
        for idx, raw_loop in enumerate(raw_loops):
            norm_path = tmp_dir / f"loop_{idx:03d}.mp4"
            normalized_loops.append(
                _normalize_loop_clip(
                    raw_loop,
                    norm_path,
                    width=width,
                    height=height,
                    fps=fps,
                    encoder=selected_encoder,
                    logger=log,
                )
            )

        sequence = _select_varied_loop_sequence(normalized_loops, audio_duration + 0.5, seed=seed)
        concat_file = _write_concat_list(sequence, tmp_dir / CLIPS_LIST_FILENAME)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-i",
            str(audio),
        ]

        if enable_waveform:
            wave_w = max(160, int(width * 0.5))
            wave_h = max(36, int(height * 0.08))
            wave_margin = max(24, int(height * 0.06))
            filter_complex = (
                f"[0:v]vignette=PI/4[bg];"
                f"[1:a]aformat=channel_layouts=mono,"
                f"showwaves=s={wave_w}x{wave_h}:mode=cline:rate={fps}:colors=white@0.55[wave];"
                f"[bg][wave]overlay=(W-w)/2:H-h-{wave_margin}:shortest=1,format=yuv420p[v]"
            )
            cmd.extend(["-filter_complex", filter_complex, "-map", "[v]"])
        else:
            cmd.extend(["-vf", "vignette=PI/4,format=yuv420p", "-map", "0:v:0"])

        if include_audio:
            cmd.extend(["-map", "1:a:0"])

        cmd.extend(
            [
                "-t",
                f"{audio_duration:.6f}",
                "-r",
                str(fps),
                "-video_track_timescale",
                str(fps * 1000),
                *get_encoder_args(selected_encoder),
            ]
        )
        if include_audio:
            cmd.extend(["-c:a", "aac", "-b:a", DEFAULT_AUDIO_BITRATE, "-shortest"])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", str(tmp_dst)])

        try:
            run_cmd(cmd, logger=log)
            tmp_dst.replace(dst)
        finally:
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)

    actual_duration = get_media_duration_sec(dst, logger=log)
    return RenderResult(
        output_path=dst,
        duration_sec=actual_duration,
        encoder_used=selected_encoder,
        resolution=f"{width}x{height}",
        fps=fps,
        visual_mode="atmosphere",
        clips_rendered=len(sequence),
        clips_skipped=0,
    )
