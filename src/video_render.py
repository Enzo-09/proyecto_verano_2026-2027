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

import json
import math
import os
import random
import re
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from src.models import AudioManifest, FactSheet, HistoricalCard, Scene, ScriptBlueprint, ScriptDocument, StoryBible
from src.providers.image import parse_resolution, scene_image_path
from src.utils import get_logger, run_cmd
from src.visual_scenes import (
    BROLL_PROCEDURAL_SHOT_TYPES,
    CONFESIONES_INTRO_CARD_DURATION_SEC,
    CONFESIONES_INTRO_CROSSFADE_SEC,
    MAX_BROLL_SCENE_SHARE,
    RELATOS_INTRO_CARD_DURATION_SEC,
    RELATOS_INTRO_CROSSFADE_SEC,
    SLEEP_INTRO_CARD_DURATION_SEC,
    SLEEP_INTRO_CROSSFADE_SEC,
    SLEEP_VARIANT_COUNT,
    DocumentaryOverlay,
    DocumentaryShotType,
    _is_modern_era,
    build_evidence_card_data,
    classify_documentary_shot,
    classify_sleep_scene_visual_type,
    collect_future_only_spoiler_terms,
    evidence_card_content_signature,
    extract_distinct_timeline_entries,
    extract_documentary_overlay,
    extract_map_place_labels,
    extract_primary_quote,
    extract_quote_highlight_phrase,
    filter_timeline_entries_without_spoilers,
    get_compatible_shot_types,
    has_real_numeric_data,
    infer_environment,
    infer_theme_category,
    infer_visual_theme,
    normalize_environment,
    render_confesiones_intro_card,
    render_confesiones_scene_plate,
    render_confesiones_update_separator_png,
    render_documentary_overlay_png,
    render_documentary_plate,
    render_relatos_atmosphere_plate,
    render_relatos_intro_title_plate,
    render_sleep_atmosphere_plate,
    render_sleep_intro_title_plate,
    resolve_active_timeline_index,
    resolve_scene_date_truth,
    resolve_sleep_segment_theme,
    resolve_sleep_thematic_mode,
    select_next_documentary_shot,
    validate_evidence_card,
    validate_hud_card_date_consistency,
    validate_timeline_entries,
)

_HEADERED_DOC_PLATES: frozenset[str] = frozenset(
    {
        "evidence_dossier",
        "timeline_card",
        "transmission_excerpt",
        "archival_ledger",
        "atmospheric_chart",
        "radar_sonar_grid",
        "quote_highlight",
        "chronology_strip",
        "telegram_transcript",
    }
)

TMP_CLIPS_DIRNAME = "tmp_clips"
CLIPS_LIST_FILENAME = "clips.txt"
DEFAULT_LOOPS_DIR = Path("assets/loops")
LOOP_CATALOG_FILENAME = "catalog.yaml"
SYNTHETIC_LOOP_FILENAME = "synthetic_dark_loop.mp4"
SUPPORTED_LOOP_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}
SUPPORTED_LOOP_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_LOOP_EXTENSIONS = SUPPORTED_LOOP_VIDEO_EXTENSIONS | SUPPORTED_LOOP_IMAGE_EXTENSIONS

DEFAULT_FPS = 30
DEFAULT_FADE_SEC = 0.3
DEFAULT_CROSSFADE_SEC = 1.5
DEFAULT_DOC_CROSSFADE_SEC = 0.8
DEFAULT_DOC_SEGMENT_MIN_SEC = 6.5
DEFAULT_DOC_SEGMENT_MAX_SEC = 10.0
DOC_STATIC_GRAPHIC_MAX_SEC = 10.0
DOC_MAX_CONSECUTIVE_VECTOR_PLATES = 3
DEFAULT_SLEEP_CROSSFADE_SEC = 5.0
SLEEP_MIN_LOOP_RECYCLE_SEC = 270.0
SLEEP_KEN_BURNS_ZOOM_MAX = 1.04
SLEEP_STATIC_LOOP_KEN_BURNS_SEC = 40.0
DEFAULT_SLEEP_DIM_START_SEC = 300.0
DEFAULT_SLEEP_DIM_END_SEC = 600.0
DEFAULT_SLEEP_DIM_MAX_OPACITY = 0.55
DEFAULT_DOCUMENTARY_ROTATION_CLIPS = 8
MAX_XFADE_CHUNK_SIZE = 8
DEFAULT_ZOOM_MAX = 1.08
DEFAULT_UPSCALE_FACTOR = 2
DEFAULT_AUDIO_BITRATE = "192k"
DEFAULT_AUDIO_SAMPLE_RATE = "48000"

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_ERA_KEYWORDS: dict[str, set[str]] = {
    "ancient_rome": {
        "rome",
        "roman",
        "romans",
        "pompeii",
        "caesar",
        "augustus",
        "senate",
        "colosseum",
        "gladiator",
        "tiber",
        "latin",
        "vesuvius",
        "forum",
        "emperor",
    },
    "ancient_greece": {
        "greece",
        "greek",
        "athens",
        "sparta",
        "parthenon",
        "hellenic",
        "homer",
        "olympus",
    },
    "ancient_egypt": {
        "egypt",
        "egyptian",
        "pharaoh",
        "nile",
        "pyramid",
        "pyramids",
        "alexandria",
        "cleopatra",
    },
    "antiquity": {
        "ancient",
        "antiquity",
        "bce",
        "bc",
        "bronze",
        "classical",
        "legion",
        "toga",
        "papyrus",
        "parchment",
    },
    "medieval": {
        "medieval",
        "feudal",
        "castle",
        "knight",
        "monastery",
        "plague",
        "crusade",
    },
    "arctic_ocean": {
        "arctic",
        "polar",
        "iceberg",
        "ice",
        "glacier",
        "franklin",
        "erebus",
        "terror",
        "northwest",
        "frozen",
        "ocean",
        "sea",
        "ship",
        "expedition",
        "maritime",
        "voyage",
        "atlantic",
        "pacific",
        "vessel",
    },
    "cozy_rain": {
        "rain",
        "rainy",
        "window",
        "apartment",
        "cafe",
        "subway",
        "modern",
        "city",
        "neon",
        "streetlight",
        "hotel",
    },
    "desert": {"desert", "sahara", "dune", "dunes", "caravan", "oasis", "sand"},
    "forest": {"forest", "woods", "wilderness", "mountain", "mountains", "cabin", "pine"},
}


_WATER_ASSET_TAGS: frozenset[str] = frozenset(
    {"ocean", "sea", "dark_ocean", "cold_sea", "arctic_ocean", "maritime", "open_water", "great_lakes_storm", "water"}
)
_LAND_NON_WATER_ENVIRONMENTS: frozenset[str] = frozenset(
    {
        "coastal_hill",
        "urban_archive",
        "snow_mountains",
        "volcanic_climate",
        "cabin_woods",
        "desert",
        "forest",
        "renaissance_city",
        "interior_apothecary",
        "ancient_city",
        "medieval_town",
    }
)
_MODERN_WINDOW_ASSET_TAGS: frozenset[str] = frozenset({"modern_window", "night_city", "cozy_rain", "neon"})
_NON_MODERN_WINDOW_ENVIRONMENTS: frozenset[str] = frozenset(
    {
        "snow_mountains",
        "volcanic_climate",
        "cabin_woods",
        "desert",
        "open_water",
        "great_lakes_storm",
        "arctic_ice",
        "renaissance_city",
        "ancient_harbor",
        "ancient_city",
        "medieval_town",
    }
)


_SLEEP_EXCLUSIVE_LOOP_TAGS: frozenset[str] = frozenset({"cozy_rain", "night_rain", "sleep_only", "bedtime"})


@dataclass(slots=True)
class LoopAssetMetadata:
    """Metadatos de época/escenario para un clip o imagen dentro de `assets/loops/`."""

    path: Path
    rel_path: str
    tags: set[str] = field(default_factory=set)
    environments: set[str] = field(default_factory=set)
    exclude_eras: set[str] = field(default_factory=set)
    exclude_environments: set[str] = field(default_factory=set)
    channel_modes: set[str] = field(default_factory=set)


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


NVENC_DEBAND_DITHER_FILTER = "gradfun=strength=1.2:radius=16,noise=alls=2:allf=t+u"
NVENC_DEBAND_INTERMEDIATE_FILTER = "gradfun=strength=1.2:radius=16,noise=alls=1:allf=t+u"


def build_anti_banding_filter(
    encoder: str,
    *,
    for_dark_gradients: bool = False,
    intermediate: bool = False,
) -> str:
    """Devuelve el filtro suave de deband/dithering previo a `yuv420p` para evitar banding en degradés oscuros."""
    if encoder == "h264_nvenc" or for_dark_gradients:
        return NVENC_DEBAND_INTERMEDIATE_FILTER if intermediate else NVENC_DEBAND_DITHER_FILTER
    return ""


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
    center_pan: bool = False,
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

    # Paneo sutil dentro del margen disponible de zoom (o centrado estricto en tarjetas/timelines para nunca recortar extremos).
    if center_pan:
        x_expr = "(iw-iw/zoom)*0.5"
        y_expr = "(ih-ih/zoom)*0.5"
    else:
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
                "-ar",
                DEFAULT_AUDIO_SAMPLE_RATE,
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
    sleep_ken_burns: bool = False,
    segment_index: int = 0,
) -> tuple[Path, float]:
    tmp_dst = _atomic_tmp_mp4(dst)
    is_static_image = src.suffix.lower() in SUPPORTED_LOOP_IMAGE_EXTENSIONS
    if is_static_image and sleep_ken_burns:
        kb_frames = max(1, round(SLEEP_STATIC_LOOP_KEN_BURNS_SEC * fps))
        vf = _build_ken_burns_filter(
            scene_id=segment_index + 1,
            width=width,
            height=height,
            fps=fps,
            total_frames=kb_frames,
            fade_sec=0.0,
            zoom_max=SLEEP_KEN_BURNS_ZOOM_MAX,
            upscale_factor=DEFAULT_UPSCALE_FACTOR,
        )
        input_args = ["-i", str(src)]
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},format=yuv420p,setpts=PTS-STARTPTS"
        )
        input_args = (
            ["-loop", "1", "-t", "5.0", "-i", str(src)]
            if is_static_image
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
    min_recycle_sec: float = 0.0,
) -> list[Path]:
    rng = random.Random(seed)
    sequence: list[Path] = []
    accumulated = 0.0
    last_path: Path | None = None
    last_used_at: dict[Path, float] = {}

    while accumulated < target_duration_sec:
        if len(loops) == 1:
            chosen_path, chosen_dur = loops[0]
        else:
            candidates = [item for item in loops if item[0] != last_path]
            if min_recycle_sec > 0.0:
                fresh = [
                    item
                    for item in candidates
                    if item[0] not in last_used_at or (accumulated - last_used_at[item[0]]) >= min_recycle_sec
                ]
                if fresh:
                    chosen_path, chosen_dur = rng.choice(fresh)
                else:
                    # Elegir el loop usado hace más tiempo para maximizar el intervalo de reciclado
                    chosen_path, chosen_dur = min(candidates, key=lambda item: last_used_at.get(item[0], -1.0))
            else:
                chosen_path, chosen_dur = rng.choice(candidates)
        sequence.append(chosen_path)
        last_used_at[chosen_path] = accumulated
        accumulated += chosen_dur
        last_path = chosen_path

    return sequence


def _normalize_tag(value: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", value.strip().lower()).strip("_")


def load_loop_catalog(loops_dir: str | Path = DEFAULT_LOOPS_DIR) -> list[LoopAssetMetadata]:
    """Descubre loops/imágenes en `loops_dir` (incluyendo subcarpetas) y carga etiquetas de `catalog.yaml`."""
    root = Path(loops_dir)
    if not root.is_dir():
        return []

    catalog_entries: dict[str, dict[str, Any]] = {}
    catalog_path = root / LOOP_CATALOG_FILENAME
    if catalog_path.is_file():
        try:
            raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
            assets_map = raw.get("assets") if isinstance(raw, dict) else None
            if isinstance(assets_map, dict):
                for key, val in assets_map.items():
                    if isinstance(val, dict):
                        catalog_entries[str(key).replace("\\", "/")] = val
        except Exception:
            pass

    items: list[LoopAssetMetadata] = []
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        rel = candidate.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if candidate.suffix.lower() not in SUPPORTED_LOOP_EXTENSIONS:
            continue

        rel_posix = rel.as_posix()
        tags: set[str] = set()
        environments: set[str] = set()
        exclude_eras: set[str] = set()
        exclude_environments: set[str] = set()
        channel_modes: set[str] = set()

        # Subcarpetas funcionan como etiquetas directas (ej. `assets/loops/snow_mountains/clip.mp4`).
        for parent_part in rel.parts[:-1]:
            norm = _normalize_tag(parent_part)
            if norm:
                tags.add(norm)
                norm_env = normalize_environment(norm)
                if norm_env and norm_env != "generic_archive":
                    environments.add(norm_env)

        # Tokens alfabéticos del nombre de archivo también suman contexto.
        for tok in _TOKEN_SPLIT_RE.split(candidate.stem.lower()):
            if len(tok) >= 3 and tok.isalpha() and tok not in {"hd", "uhd", "fps", "mp4", "loop"}:
                tags.add(tok)

        meta = catalog_entries.get(rel_posix) or catalog_entries.get(candidate.name)
        if meta:
            for t in meta.get("tags") or []:
                norm = _normalize_tag(str(t))
                if norm:
                    tags.add(norm)
            for env in meta.get("environments") or []:
                norm_env = normalize_environment(str(env)) or _normalize_tag(str(env))
                if norm_env:
                    environments.add(norm_env)
            for e in meta.get("exclude_eras") or []:
                norm = _normalize_tag(str(e))
                if norm:
                    exclude_eras.add(norm)
            for e_env in meta.get("exclude_environments") or []:
                norm_env = normalize_environment(str(e_env)) or _normalize_tag(str(e_env))
                if norm_env:
                    exclude_environments.add(norm_env)
            for cm in meta.get("channel_modes") or []:
                norm_cm = _normalize_tag(str(cm))
                if norm_cm:
                    channel_modes.add(norm_cm)

        items.append(
            LoopAssetMetadata(
                path=candidate.resolve(),
                rel_path=rel_posix,
                tags=tags,
                environments=environments,
                exclude_eras=exclude_eras,
                exclude_environments=exclude_environments,
                channel_modes=channel_modes,
            )
        )
    return items


def is_loop_compatible_with_environment(
    meta: LoopAssetMetadata | None,
    environment: str | None,
    *,
    channel_mode: str | None = None,
) -> bool:
    """Devuelve False si un loop es incompatible con `channel_mode`, `environment` o categoría del video."""
    if meta is None:
        return True

    if channel_mode:
        norm_mode = _normalize_tag(channel_mode)
        if meta.channel_modes and norm_mode not in meta.channel_modes:
            return False
        if norm_mode == "archive_documentary" and (meta.tags & _SLEEP_EXCLUSIVE_LOOP_TAGS) and norm_mode not in meta.channel_modes:
            return False

    norm_env = (normalize_environment(environment) or _normalize_tag(environment)) if environment else "generic_archive"
    asset_all_tags = meta.tags | meta.environments
    theme_category = infer_theme_category(norm_env)

    # Regla dura por categoría temática: B-roll de océano/marítimo solo para temas marítimos o aéreos
    # (nunca en temas terrestres, climáticos/volcánicos, urbanos/históricos ni genéricos).
    if (asset_all_tags & _WATER_ASSET_TAGS) and theme_category not in {"maritime", "aerial"}:
        return False

    if not norm_env or norm_env == "generic_archive":
        return True

    if norm_env in meta.exclude_environments:
        return False

    # Regla dura: nunca mezclar agua/océano en escenarios terrestres (nieve/montaña, volcán/clima, cabaña, desierto, ciudad, interior)
    if norm_env in _LAND_NON_WATER_ENVIRONMENTS and (asset_all_tags & _WATER_ASSET_TAGS):
        return False

    # Regla dura: nunca mezclar ventanas modernas de lluvia en escenarios históricos o exteriores no urbanos
    if norm_env in _NON_MODERN_WINDOW_ENVIRONMENTS and (asset_all_tags & _MODERN_WINDOW_ASSET_TAGS):
        return False

    # Si el asset declara entornos específicos y no es un fallback neutral, debe incluir el entorno actual
    if meta.environments and not (meta.tags & {"neutral", "fallback"}):
        if norm_env not in meta.environments:
            return False

    return True


def detect_episode_eras(blueprint: ScriptBlueprint | None) -> tuple[set[str], set[str]]:
    """Detecta épocas y palabras clave visuales a partir de `era_and_setting` y `visual_anchors`."""
    if blueprint is None:
        return set(), set()

    chunks = [blueprint.era_and_setting, blueprint.working_topic, *blueprint.visual_anchors]
    full_text = " ".join(c for c in chunks if c).lower()
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(full_text) if len(tok) >= 2}

    detected_eras: set[str] = set()
    for era, keywords in _ERA_KEYWORDS.items():
        if tokens & keywords:
            detected_eras.add(era)

    if detected_eras & {"ancient_rome", "ancient_greece", "ancient_egypt"}:
        detected_eras.add("antiquity")

    return detected_eras, tokens


def select_era_coherent_loops(
    *,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    fact_sheet: FactSheet | None = None,
    story_bible: StoryBible | None = None,
    script: ScriptDocument | None = None,
    environment: str | None = None,
    channel_mode: str | None = None,
    loop_asset: str | None = None,
    fallback_loop_asset: str | None = None,
    test_mode: bool = False,
    logger: Any = None,
) -> list[Path]:
    """Selecciona clips/imágenes coherentes con `channel_mode`, `setting_type`, `environment`, `era_and_setting` y `visual_anchors`."""
    log = logger or get_logger(__name__)
    loops_path = Path(loops_dir)
    catalog = load_loop_catalog(loops_path)
    meta_by_path = {item.path: item for item in catalog}
    detected_eras, anchor_tokens = detect_episode_eras(blueprint)
    resolved_env = infer_environment(
        blueprint=blueprint,
        historical_card=historical_card,
        fact_sheet=fact_sheet,
        script=script,
        explicit_environment=environment,
    )

    def _is_excluded(path: Path) -> bool:
        meta = meta_by_path.get(path.resolve())
        if meta is None:
            return False
        if detected_eras and (meta.exclude_eras & detected_eras):
            return True
        if not is_loop_compatible_with_environment(meta, resolved_env, channel_mode=channel_mode):
            return True
        return False

    if loop_asset is not None and loop_asset.strip():
        resolved_loop = resolve_loop_asset_path(loop_asset, loops_dir=loops_path)
        if resolved_loop.is_file():
            if _is_excluded(resolved_loop):
                log.warning(
                    "Loop configurado `%s` es incompatible con el escenario/época (%s / %s); "
                    "se omitirá para evitar incompatibilidades visuales.",
                    loop_asset,
                    resolved_env,
                    ", ".join(sorted(detected_eras)) or "n/d",
                )
            else:
                log.info("Modo atmosphere: usando loop configurado del canal: %s", resolved_loop)
                return [resolved_loop]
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

    compatible = [item for item in catalog if not _is_excluded(item.path)]

    if (resolved_env and resolved_env != "generic_archive") or detected_eras or anchor_tokens:
        scored: list[tuple[int, LoopAssetMetadata]] = []
        for item in compatible:
            score = 0
            if resolved_env != "generic_archive" and resolved_env in item.environments:
                score += 10
            for tag in item.tags:
                if tag == resolved_env:
                    score += 8
                if tag in detected_eras:
                    score += 6
                tag_words = {w for w in tag.split("_") if len(w) >= 3}
                if tag_words & anchor_tokens:
                    score += 2
            if item.path.name == SYNTHETIC_LOOP_FILENAME and score > 0:
                score -= 1
            if score > 0:
                scored.append((score, item))

        if scored:
            scored.sort(key=lambda pair: (-pair[0], pair[1].rel_path))
            selected = [item.path for _, item in scored]
            log.info(
                "Selección coherente por escenario/época (env=%s, eras=%s): %d asset(s) compatibles (%s).",
                resolved_env,
                ", ".join(sorted(detected_eras)) or "n/d",
                len(selected),
                ", ".join(p.name for p in selected[:4]),
            )
            return selected

    if fallback_loop_asset is not None and fallback_loop_asset.strip():
        resolved_fallback = resolve_loop_asset_path(fallback_loop_asset, loops_dir=loops_path)
        if resolved_fallback.is_file() and not _is_excluded(resolved_fallback):
            log.info("Modo atmosphere: usando fallback seguro del canal: %s", resolved_fallback)
            return [resolved_fallback]

    if compatible:
        if detected_eras or resolved_env != "generic_archive":
            timeless = [
                item.path
                for item in compatible
                if item.tags & {"timeless", "ancient_safe", "neutral", "fallback"}
            ]
            if timeless:
                return timeless
        return [item.path for item in compatible]

    return []


@dataclass(slots=True)
class DocumentaryBeatSpec:
    """Especificación determinística de un beat visual documental (duración, tipo de plano, B-roll y fecha unificada)."""

    segment_index: int
    duration_sec: float
    is_broll: bool
    shot_type: DocumentaryShotType | None
    broll_path: Path | None = None
    primary_year: str = ""
    date_label: str = ""


def validate_documentary_beat_plan(
    beats: list[DocumentaryBeatSpec],
    *,
    has_broll_pool: bool = False,
    max_static_sec: float = DOC_STATIC_GRAPHIC_MAX_SEC,
    max_consecutive_vectors: int = DOC_MAX_CONSECUTIVE_VECTOR_PLATES,
) -> tuple[bool, list[str]]:
    """Valida ritmo visual documental: <= 10s en gráficos estáticos, sin layouts repetidos seguidos y cuota mínima de B-roll."""
    reasons: list[str] = []
    consecutive_vectors = 0
    prev_graphic_shot: DocumentaryShotType | None = None

    for beat in beats:
        if not beat.is_broll:
            if beat.duration_sec > max_static_sec + 1e-6:
                reasons.append(
                    f"beat {beat.segment_index} ({beat.shot_type}) exceeds max static graphic duration "
                    f"({beat.duration_sec:.2f}s > {max_static_sec:.2f}s)"
                )
            if prev_graphic_shot is not None and beat.shot_type == prev_graphic_shot:
                reasons.append(
                    f"beat {beat.segment_index} repeats identical graphic layout '{beat.shot_type}' in consecutive beats"
                )
            prev_graphic_shot = beat.shot_type
            consecutive_vectors += 1
            if has_broll_pool and consecutive_vectors > max_consecutive_vectors:
                reasons.append(
                    f"beat {beat.segment_index} exceeds B-roll interleave quota "
                    f"({consecutive_vectors} consecutive vector plates > {max_consecutive_vectors})"
                )
        else:
            consecutive_vectors = 0

    return (len(reasons) == 0), reasons


def plan_documentary_segments(
    audio_duration: float,
    *,
    min_sec: float = DEFAULT_DOC_SEGMENT_MIN_SEC,
    max_sec: float = DEFAULT_DOC_SEGMENT_MAX_SEC,
    rotation_clip_count: int | None = None,
    crossfade_sec: float = DEFAULT_DOC_CROSSFADE_SEC,
) -> tuple[int, float, float]:
    """Calcula `(segment_count, segment_duration_sec, effective_crossfade_sec)` para `archive_documentary`.

    Impone un tope estricto de `<= 10.0s` para gráficos estáticos o de movimiento mínimo
    (evitando planos congelados de 18–20s) con crossfades suaves de 0.6s–1.0s.
    """
    if audio_duration < 20.0:
        desired = rotation_clip_count if rotation_clip_count is not None else DEFAULT_DOCUMENTARY_ROTATION_CLIPS
        segment_count = max(2, min(desired, int(audio_duration // 3.0)))
        fade_d = max(0.25, min(crossfade_sec, 1.0))
        seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
        while seg_dur > DOC_STATIC_GRAPHIC_MAX_SEC and segment_count < 60:
            segment_count += 1
            seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
        if seg_dur <= fade_d * 2.2:
            fade_d = max(0.25, seg_dur / 3.0)
            seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
        return segment_count, seg_dur, fade_d

    clamped_max = min(DOC_STATIC_GRAPHIC_MAX_SEC, max(5.0, max_sec))
    clamped_min = min(clamped_max, max(3.0, min_sec))
    fade_d = max(0.6, min(crossfade_sec, 1.0))
    target_avg = (clamped_min + clamped_max) / 2.0

    segment_count = max(2, math.ceil((audio_duration - fade_d) / max(1.0, target_avg - fade_d)))
    seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
    while seg_dur > clamped_max and segment_count < 900:
        segment_count += 1
        seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
    if seg_dur <= fade_d * 2.2:
        fade_d = max(0.6, min(1.0, seg_dur / 3.0))
        seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
    return segment_count, seg_dur, fade_d


def plan_sleep_segments(
    audio_duration: float,
    *,
    crossfade_sec: float = DEFAULT_SLEEP_CROSSFADE_SEC,
) -> tuple[int, float, float]:
    """Calcula segmentos atmosféricos nocturnos, crossfades largos y suaves (3–6s) y ciclo >= 2 min sin reciclar loops."""
    if audio_duration < 12.0:
        return 1, audio_duration, 0.0
    if audio_duration < 60.0:
        # En --test-mode (30–45s), mostrar al menos 2–3 escenas con transición larga visible (3–5s).
        fade_d = max(3.0, min(crossfade_sec, 6.0))
        segment_count = max(2, min(3, int(audio_duration // 14.0)))
        seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
        if seg_dur <= fade_d * 2.1:
            fade_d = max(3.0, min(fade_d, seg_dur / 2.2))
            seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
        return segment_count, seg_dur, fade_d

    fade_d = max(3.0, min(crossfade_sec, 6.0))
    # Garantizar que el ciclo de `SLEEP_VARIANT_COUNT` variantes nunca recicle una escena en < 120s.
    min_step_sec = SLEEP_MIN_LOOP_RECYCLE_SEC / float(SLEEP_VARIANT_COUNT)
    target_step_sec = max(min_step_sec + 6.0, 26.0)
    if audio_duration < SLEEP_MIN_LOOP_RECYCLE_SEC:
        segment_count = max(2, min(SLEEP_VARIANT_COUNT, math.ceil((audio_duration - fade_d) / target_step_sec)))
    else:
        max_segments_for_no_early_recycle = max(
            SLEEP_VARIANT_COUNT,
            int((audio_duration - fade_d) // min_step_sec),
        )
        desired = math.ceil((audio_duration - fade_d) / target_step_sec)
        max_cap = max(48, math.ceil((audio_duration - fade_d) / 52.0))
        segment_count = max(SLEEP_VARIANT_COUNT, min(max_cap, desired, max_segments_for_no_early_recycle))
    seg_dur = (audio_duration + (segment_count - 1) * fade_d) / float(segment_count)
    return segment_count, seg_dur, fade_d


def build_sleep_dim_filter_chain(
    input_label: str,
    output_label: str,
    *,
    width: int,
    height: int,
    fps: int,
    audio_duration: float,
    dim_start_sec: float = DEFAULT_SLEEP_DIM_START_SEC,
    dim_end_sec: float = DEFAULT_SLEEP_DIM_END_SEC,
    max_opacity: float = DEFAULT_SLEEP_DIM_MAX_OPACITY,
) -> list[str]:
    """Construye filtros FFmpeg para oscurecimiento gradual (`sleep dim`) entre minuto 5 y 10."""
    if max_opacity <= 0.0 or audio_duration <= dim_start_sec:
        return []
    dim_dur = max(1.0, dim_end_sec - dim_start_sec)
    veil_label = f"{output_label}_veil"
    return [
        (
            f"color=c=black:s={width}x{height}:r={fps}:d={audio_duration:.6f},"
            f"format=yuva420p,colorchannelmixer=aa={max_opacity:.3f},"
            f"fade=t=in:st={dim_start_sec:.3f}:d={dim_dur:.3f}:alpha=1[{veil_label}]"
        ),
        f"[{input_label}][{veil_label}]overlay=0:0:shortest=1[{output_label}]",
    ]


def _scene_for_time_window(
    script: ScriptDocument | None,
    audio_manifest: AudioManifest | None,
    *,
    mid_sec: float,
    segment_index: int,
    total_segments: int,
) -> Scene | None:
    if script is None or not script.scenes:
        return None
    if audio_manifest is not None and audio_manifest.scene_timings:
        mid_ms = int(round(mid_sec * 1000.0))
        scene_by_id = {s.scene_id: s for s in script.scenes}
        for timing in audio_manifest.scene_timings:
            if timing.start_ms <= mid_ms <= timing.end_ms:
                found = scene_by_id.get(timing.scene_id)
                if found is not None:
                    return found
        # Fallback al timing más cercano
        nearest = min(
            audio_manifest.scene_timings,
            key=lambda t: abs(((t.start_ms + t.end_ms) / 2.0) - mid_ms),
        )
        if nearest.scene_id in scene_by_id:
            return scene_by_id[nearest.scene_id]
    idx = min(len(script.scenes) - 1, int((segment_index / max(1, total_segments)) * len(script.scenes)))
    return script.scenes[idx]


def build_sleep_shader_filter(
    thematic_mode: str | None,
    *,
    subtle_hearth_pulse: bool = False,
) -> str:
    """Construye un shader/post-filtro FFmpeg oscuro temático para Bedtime Stories (paleta baja, cero flashes)."""
    if thematic_mode == "space_station":
        return "vignette=PI/3.6,eq=contrast=1.02:saturation=0.92"
    if thematic_mode == "rain_cabin":
        if subtle_hearth_pulse:
            # Respiración cálida ultra lenta (±1.0% cada 7.5s, cero flashes)
            return "vignette=PI/4,eq=saturation=0.94:brightness=0.010*sin(2*PI*t/7.5):eval=frame"
        return "vignette=PI/4,eq=saturation=0.94"
    if thematic_mode == "ocean_night":
        return "vignette=PI/4,eq=contrast=1.01:saturation=0.90"
    if thematic_mode == "night_window":
        return "vignette=PI/3.8,eq=saturation=0.92"
    if subtle_hearth_pulse:
        return "vignette=PI/4,eq=brightness=0.012*sin(2*PI*t/6.8):eval=frame"
    return "vignette=PI/4"


def _render_segment_for_rotation(
    src: Path,
    dst: Path,
    *,
    segment_index: int,
    duration_sec: float,
    width: int,
    height: int,
    fps: int,
    encoder: str,
    zoom_max: float = 1.06,
    center_pan: bool = False,
    overlay_png: Path | None = None,
    crossfade_sec: float = 0.0,
    allow_hflip: bool = False,
    subtle_hearth_pulse: bool = False,
    sleep_thematic_mode: str | None = None,
    logger: Any,
) -> Path:
    """Renderiza un segmento individual (imagen con Ken Burns lento o clip de video con offset variado)."""
    total_frames = max(1, round(duration_sec * fps))
    tmp_dst = _atomic_tmp_mp4(dst)

    if src.suffix.lower() in SUPPORTED_LOOP_IMAGE_EXTENSIONS:
        kb_vf = _build_ken_burns_filter(
            scene_id=segment_index + 1,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            fade_sec=0.0,
            zoom_max=zoom_max,
            upscale_factor=DEFAULT_UPSCALE_FACTOR,
            center_pan=center_pan,
        )
        shader_vf = build_sleep_shader_filter(
            sleep_thematic_mode,
            subtle_hearth_pulse=subtle_hearth_pulse,
        )
        base_vf = f"{kb_vf},{shader_vf}"
        base_inputs = ["-i", str(src)]
    else:
        src_dur = get_media_duration_sec(src, logger=logger)
        seek_offset = 0.0
        if src_dur > 4.0 and segment_index > 0:
            # Distribuye el punto de entrada del loop para evitar repetición idéntica.
            seek_offset = (segment_index * 2.7) % max(1.0, src_dur - 2.0)

        vf_parts = [
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
        ]
        if allow_hflip and segment_index % 2 == 1:
            vf_parts.append("hflip")
        vf_parts.extend([f"fps={fps}", "vignette=PI/4", "setpts=PTS-STARTPTS"])
        base_vf = ",".join(vf_parts)
        base_inputs = [
            "-stream_loop",
            "-1",
            "-ss",
            f"{seek_offset:.3f}",
            "-i",
            str(src),
            "-t",
            f"{duration_sec:.6f}",
        ]

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *base_inputs,
    ]

    anti_band = build_anti_banding_filter(encoder, intermediate=True)
    final_fmt = f"{anti_band},format=yuv420p" if anti_band else "format=yuv420p"

    if overlay_png is not None and overlay_png.is_file():
        ov_fade = 0.35
        safe_margin = max(0.0, crossfade_sec) + 0.15
        ov_in = max(0.6 if duration_sec >= 4.0 else 0.2, safe_margin)
        ov_out = max(ov_in + ov_fade + 0.25, duration_sec - safe_margin - ov_fade)
        if ov_out + ov_fade >= duration_sec - max(0.0, crossfade_sec):
            ov_out = max(ov_in + 0.2, duration_sec - max(0.0, crossfade_sec) - ov_fade - 0.05)
        cmd.extend(["-loop", "1", "-t", f"{duration_sec:.6f}", "-i", str(overlay_png)])
        fc = (
            f"[0:v]{base_vf}[base];"
            f"[1:v]format=rgba,fade=t=in:st={ov_in:.3f}:d={ov_fade:.3f}:alpha=1,"
            f"fade=t=out:st={ov_out:.3f}:d={ov_fade:.3f}:alpha=1[ov];"
            f"[base][ov]overlay=0:0:shortest=1,{final_fmt}[vout]"
        )
        cmd.extend(["-filter_complex", fc, "-map", "[vout]"])
    else:
        cmd.extend(["-vf", f"{base_vf},{final_fmt}"])

    cmd.extend(
        [
            "-frames:v",
            str(total_frames),
            "-r",
            str(fps),
            "-video_track_timescale",
            str(fps * 1000),
            *get_encoder_args(encoder),
            "-an",
            str(tmp_dst),
        ]
    )

    try:
        run_cmd(cmd, logger=logger)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
    return dst


def _xfade_segment_group(
    segment_paths: list[Path],
    segment_durations: list[float],
    dst: Path,
    *,
    crossfade_sec: float,
    first_crossfade_sec: float | None = None,
    xfade_transition: str = "fade",
    fps: int,
    encoder: str,
    audio: Path | None = None,
    audio_duration: float | None = None,
    width: int = 1920,
    height: int = 1080,
    include_audio: bool = False,
    enable_waveform: bool = False,
    sleep_dim_params: tuple[float, float, float] | None = None,
    logger: Any,
) -> tuple[Path, float]:
    """Une un grupo acotado de clips con `xfade` y filtros opcionales finales (waveform / sleep dim)."""
    tmp_dst = _atomic_tmp_mp4(dst)
    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for seg in segment_paths:
        cmd.extend(["-i", str(seg)])

    audio_idx: int | None = None
    if audio is not None and (include_audio or enable_waveform):
        audio_idx = len(segment_paths)
        cmd.extend(["-i", str(audio)])

    filter_parts: list[str] = []
    if len(segment_paths) == 1:
        current_label = "0:v"
        group_duration = segment_durations[0]
    else:
        for idx in range(len(segment_paths)):
            filter_parts.append(
                f"[{idx}:v]settb=AVTB,fps={fps},setpts=PTS-STARTPTS[in{idx}]"
            )
        prev_label = "in0"
        acc_dur = segment_durations[0]
        for idx in range(1, len(segment_paths)):
            out_label = f"xf{idx}"
            base_fade = first_crossfade_sec if (idx == 1 and first_crossfade_sec is not None) else crossfade_sec
            effective_fade = min(base_fade, max(0.25, acc_dur * 0.45), max(0.25, segment_durations[idx] * 0.45))
            offset = max(0.05, acc_dur - effective_fade)
            filter_parts.append(
                f"[{prev_label}][in{idx}]xfade=transition={xfade_transition}:"
                f"duration={effective_fade:.4f}:offset={offset:.4f}[{out_label}]"
            )
            acc_dur = offset + segment_durations[idx]
            prev_label = out_label
        current_label = prev_label
        group_duration = acc_dur

    target_dur = audio_duration if audio_duration is not None else group_duration

    if sleep_dim_params is not None:
        dim_start, dim_end, dim_opacity = sleep_dim_params
        dim_filters = build_sleep_dim_filter_chain(
            current_label,
            "vdim",
            width=width,
            height=height,
            fps=fps,
            audio_duration=target_dur,
            dim_start_sec=dim_start,
            dim_end_sec=dim_end,
            max_opacity=dim_opacity,
        )
        if dim_filters:
            filter_parts.extend(dim_filters)
            current_label = "vdim"

    anti_band = build_anti_banding_filter(
        encoder,
        for_dark_gradients=(sleep_dim_params is not None),
        intermediate=False,
    )
    final_fmt = f"{anti_band},format=yuv420p" if anti_band else "format=yuv420p"

    if enable_waveform and audio_idx is not None:
        wave_w = max(160, int(width * 0.5))
        wave_h = max(36, int(height * 0.08))
        wave_margin = max(24, int(height * 0.06))
        filter_parts.append(
            f"[{audio_idx}:a]aformat=channel_layouts=mono,"
            f"showwaves=s={wave_w}x{wave_h}:mode=cline:rate={fps}:colors=white@0.55[wave]"
        )
        filter_parts.append(
            f"[{current_label}][wave]overlay=(W-w)/2:H-h-{wave_margin}:shortest=1,{final_fmt}[vout]"
        )
    else:
        filter_parts.append(f"[{current_label}]{final_fmt}[vout]")

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
    if include_audio and audio_idx is not None:
        cmd.extend(["-map", f"{audio_idx}:a:0"])

    cmd.extend(
        [
            "-t",
            f"{target_dur:.6f}",
            "-r",
            str(fps),
            "-video_track_timescale",
            str(fps * 1000),
            *get_encoder_args(encoder),
        ]
    )
    if include_audio and audio_idx is not None:
        cmd.extend(["-c:a", "aac", "-b:a", DEFAULT_AUDIO_BITRATE, "-ar", DEFAULT_AUDIO_SAMPLE_RATE, "-shortest"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(tmp_dst)])

    try:
        run_cmd(cmd, logger=logger)
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
    return dst, target_dur


def _compose_crossfaded_segments(
    segment_paths: list[Path],
    audio: Path,
    dst: Path,
    *,
    audio_duration: float,
    segment_duration: float,
    segment_durations: list[float] | None = None,
    crossfade_sec: float,
    first_crossfade_sec: float | None = None,
    xfade_transition: str = "fade",
    width: int,
    height: int,
    fps: int,
    encoder: str,
    include_audio: bool,
    enable_waveform: bool,
    sleep_dim_params: tuple[float, float, float] | None = None,
    logger: Any,
) -> Path:
    """Ensambla `segment_paths` con `xfade` suave, dividiendo en bloques si hay muchos segmentos."""
    durations = list(segment_durations) if segment_durations is not None else [segment_duration] * len(segment_paths)
    if len(segment_paths) <= MAX_XFADE_CHUNK_SIZE:
        out_path, _ = _xfade_segment_group(
            segment_paths,
            durations,
            dst,
            crossfade_sec=crossfade_sec,
            first_crossfade_sec=first_crossfade_sec,
            xfade_transition=xfade_transition,
            fps=fps,
            encoder=encoder,
            audio=audio,
            audio_duration=audio_duration,
            width=width,
            height=height,
            include_audio=include_audio,
            enable_waveform=enable_waveform,
            sleep_dim_params=sleep_dim_params,
            logger=logger,
        )
        return out_path

    # Composición jerárquica por bloques (evita filter_complex gigantes en videos de 15–30 min).
    with tempfile.TemporaryDirectory(prefix="xfade_chunks_") as chunk_tmp_str:
        chunk_dir = Path(chunk_tmp_str)
        current_paths = list(segment_paths)
        current_durs = list(durations)
        pass_idx = 0
        while len(current_paths) > MAX_XFADE_CHUNK_SIZE:
            pass_idx += 1
            next_paths: list[Path] = []
            next_durs: list[float] = []
            for start in range(0, len(current_paths), MAX_XFADE_CHUNK_SIZE):
                sub_paths = current_paths[start : start + MAX_XFADE_CHUNK_SIZE]
                sub_durs = current_durs[start : start + MAX_XFADE_CHUNK_SIZE]
                chunk_out = chunk_dir / f"pass{pass_idx}_chunk_{start:03d}.mp4"
                out_p, out_d = _xfade_segment_group(
                    sub_paths,
                    sub_durs,
                    chunk_out,
                    crossfade_sec=crossfade_sec,
                    first_crossfade_sec=first_crossfade_sec if (pass_idx == 0 and start == 0) else None,
                    xfade_transition=xfade_transition,
                    fps=fps,
                    encoder=encoder,
                    width=width,
                    height=height,
                    include_audio=False,
                    enable_waveform=False,
                    sleep_dim_params=None,
                    logger=logger,
                )
                next_paths.append(out_p)
                next_durs.append(out_d)
            current_paths = next_paths
            current_durs = next_durs

        out_path, _ = _xfade_segment_group(
            current_paths,
            current_durs,
            dst,
            crossfade_sec=crossfade_sec,
            xfade_transition=xfade_transition,
            fps=fps,
            encoder=encoder,
            audio=audio,
            audio_duration=audio_duration,
            width=width,
            height=height,
            include_audio=include_audio,
            enable_waveform=enable_waveform,
            sleep_dim_params=sleep_dim_params,
            logger=logger,
        )
        return out_path


GAMEPLAY_BACKGROUND_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".webm")
CONFESIONES_GAMEPLAY_EQ_VIGNETTE_FILTER = "eq=brightness=-0.04:contrast=1.05,vignette"
CONFESIONES_UPDATE_SEPARATOR_DURATION_SEC = 1.6
CONFESIONES_GAMEPLAY_XFADE_SEC = 0.35
# Cambio de plano dentro de un clip (cueva -> mapa de día): los cortes reales puntúan >= 17 y el movimiento normal < 15
CONFESIONES_GAMEPLAY_HARD_CUT_THRESHOLD = 15.0
CONFESIONES_GAMEPLAY_CUT_SCAN_WORKERS = 4
CONFESIONES_INTRO_FADE_IN_SEC = 0.25
CONFESIONES_INTRO_SCALE_IN_START = 0.94
CONFESIONES_GAMEPLAY_SEGMENT_MIN_SEC = 35.0
CONFESIONES_GAMEPLAY_SEGMENT_MAX_SEC = 45.0
# Inicio y final de cada clip que nunca se usan (menús, fundidos, diferencia entre contenedor y pista de video)
CONFESIONES_GAMEPLAY_CLIP_EDGE_SEC = 3.0
CONFESIONES_GAMEPLAY_CLIP_EDGE_RATIO = 0.05
# Material extra leído tras cada crossfade: absorbe el redondeo a cuadros sin dejar huecos
CONFESIONES_GAMEPLAY_READ_GUARD_SEC = 0.1
CONFESIONES_GAMEPLAY_MIN_SPAN_SEC = 1.0
# Tramos por comando FFmpeg (33 tramos = 22 min usan ~2 GB de RAM); los grupos extra se unen sin recodificar
CONFESIONES_GAMEPLAY_MAX_SEGMENTS_PER_CMD = 40
CONFESIONES_UPDATE_FADE_IN_SEC = 0.20
CONFESIONES_UPDATE_FADE_OUT_SEC = 0.25
CONFESIONES_UPDATE_SLIDE_PX = 28
CONFESIONES_UPDATE_MIN_VISIBLE_SEC = 0.8

CONFESIONES_GAMEPLAY_GUIDELINES: str = (
    "Requisitos para fondos de gameplay en `assets/backgrounds/confesiones/`: "
    "clips de Minecraft parkour 1080p60 (1920x1080, >= 50-60 fps) SIN HUD, SIN barra de inventario, "
    "SIN carteles de servidor ni textos flotantes ('Double Jump', 'Speed Boost', etc.). "
    "Si un clip tiene texto residual en bordes, activar `visual.gameplay_crop_margin_pct` (ej. 0.06)."
)

_HUD_BANNER_FILENAME_RE = re.compile(
    r"(?:hud|double[_ -]?jump|speed[_ -]?boost|server[_ -]?text|watermark|overlay)",
    re.IGNORECASE,
)


def validate_gameplay_background_clip(
    clip_path: str | Path,
    *,
    logger: Any = None,
) -> list[str]:
    """Valida calidad de un clip de gameplay (1080p60 sin HUD ni carteles de servidor) vía `ffprobe`."""
    path = Path(clip_path)
    warnings_list: list[str] = []
    if not path.is_file():
        return [f"Clip de gameplay no encontrado: {path}"]
    if _HUD_BANNER_FILENAME_RE.search(path.stem):
        warnings_list.append(
            f"Nombre de archivo sugiere HUD/texto flotante prohibido ({path.name}). "
            "Usa clips limpios sin HUD ni carteles de servidor."
        )
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    try:
        res = run_cmd(cmd, logger=logger)
        payload = json.loads(res.stdout or "{}")
        streams = payload.get("streams") or []
        if streams:
            st = streams[0]
            w = int(st.get("width") or 0)
            h = int(st.get("height") or 0)
            if w < 1920 or h < 1080:
                warnings_list.append(
                    f"Resolución inferior a 1080p en {path.name} ({w}x{h}; se recomienda 1920x1080)."
                )
            rate_str = str(st.get("r_frame_rate") or "0/1")
            if "/" in rate_str:
                num, den = rate_str.split("/", 1)
                fps_val = float(num) / max(1.0, float(den))
            else:
                fps_val = float(rate_str)
            if fps_val < 50.0:
                warnings_list.append(
                    f"Framerate inferior a 60fps en {path.name} ({fps_val:.1f} fps; se recomienda 1080p60)."
                )
    except Exception as exc:
        warnings_list.append(f"No se pudo inspeccionar metadata de {path.name} con ffprobe: {exc}")
    return warnings_list


def list_gameplay_background_clips(backgrounds_dir: str | Path | None) -> list[Path]:
    """Lista clips de gameplay válidos dentro de la carpeta configurada del canal (ver `CONFESIONES_GAMEPLAY_GUIDELINES`)."""
    if not backgrounds_dir:
        return []
    folder = Path(backgrounds_dir)
    if not folder.is_dir():
        return []
    return [
        p
        for p in sorted(folder.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() in GAMEPLAY_BACKGROUND_EXTENSIONS
    ]


def select_validated_gameplay_background_clips(
    backgrounds_dir: str | Path | None,
    *,
    logger: Any = None,
) -> list[Path]:
    """Lista y valida los clips de gameplay (1080p60 sin HUD ni carteles de servidor).

    Prioriza clips que pasan `validate_gameplay_background_clip` sin advertencias; si existen
    clips limpios, descarta aquellos con HUD/texto flotante en el nombre. Si todos presentan
    advertencias, emite los avisos junto a `CONFESIONES_GAMEPLAY_GUIDELINES` y devuelve la lista
    disponible como fallback seguro.
    """
    log = logger or get_logger(__name__)
    candidates = list_gameplay_background_clips(backgrounds_dir)
    if not candidates:
        return []

    clean_clips: list[Path] = []
    non_hud_clips: list[Path] = []
    for clip in candidates:
        issues = validate_gameplay_background_clip(clip, logger=log)
        if not issues:
            clean_clips.append(clip)
            non_hud_clips.append(clip)
            continue
        for issue in issues:
            log.warning("Gameplay QA (%s): %s", clip.name, issue)
        if not _HUD_BANNER_FILENAME_RE.search(clip.stem):
            non_hud_clips.append(clip)

    if clean_clips:
        return clean_clips
    log.warning("%s", CONFESIONES_GAMEPLAY_GUIDELINES)
    return non_hud_clips or candidates


def extract_confesiones_update_timestamps(
    script: ScriptDocument | None,
    audio_manifest: AudioManifest | None,
) -> list[tuple[float, str]]:
    """Devuelve `[(start_sec, label)]` para cada escena donde comienza una ACTUALIZACIÓN del guion."""
    if script is None or audio_manifest is None:
        return []
    timing_by_scene = {t.scene_id: t for t in audio_manifest.scene_timings}
    updates: list[tuple[float, str]] = []
    update_num = 1
    for scene in script.scenes:
        title = (scene.chapter_title or "").strip()
        text_head = (scene.narration_text or "").strip()[:120]
        if re.search(r"\bactualizaci[oó]n\b", f"{title} {text_head}", re.IGNORECASE):
            timing = timing_by_scene.get(scene.scene_id)
            if timing is None:
                continue
            start_sec = timing.start_ms / 1000.0
            if start_sec < 6.0:
                continue
            label = (
                "ACTUALIZACIÓN FINAL"
                if re.search(r"\bactualizaci[oó]n\s+final\b", f"{title} {text_head}", re.IGNORECASE)
                else f"ACTUALIZACIÓN {update_num}"
            )
            updates.append((start_sec, label))
            update_num += 1
    return updates


@dataclass(frozen=True, slots=True)
class GameplaySegment:
    """Tramo de un clip de gameplay: se lee `[start_sec, start_sec + read_sec]` y se ve durante `span_sec`."""

    clip: Path
    start_sec: float
    span_sec: float
    read_sec: float


def _confesiones_gameplay_read_sec(span_sec: float) -> float:
    return span_sec + CONFESIONES_GAMEPLAY_XFADE_SEC + CONFESIONES_GAMEPLAY_READ_GUARD_SEC


def _confesiones_gameplay_edge_sec(clip_duration: float) -> float:
    return min(CONFESIONES_GAMEPLAY_CLIP_EDGE_SEC, clip_duration * CONFESIONES_GAMEPLAY_CLIP_EDGE_RATIO)


def _pick_gameplay_start(
    rng: random.Random,
    *,
    clip_duration: float,
    read_sec: float,
    used: list[tuple[float, float]],
) -> float:
    """Elige un inicio válido que no pise los tramos ya usados del clip; si no queda lugar, solo evita el último."""
    edge = _confesiones_gameplay_edge_sec(clip_duration)
    first, last = edge, max(edge, clip_duration - edge - read_sec)
    for avoid in (used, used[-1:]):
        gaps: list[tuple[float, float]] = []
        cursor = first
        for used_start, used_end in sorted(avoid):
            if used_start - read_sec >= cursor:
                gaps.append((cursor, min(last, used_start - read_sec)))
            cursor = max(cursor, used_end)
        if cursor <= last:
            gaps.append((cursor, last))
        if gaps:
            low, high = rng.choices(gaps, weights=[high - low + 0.001 for low, high in gaps])[0]
            return rng.uniform(low, high)
    # Clip demasiado corto para dos tramos separados: el extremo más lejano al último inicio.
    return max((first, last), key=lambda start: abs(start - used[-1][0]))


def plan_confesiones_gameplay_segments(
    clip_durations: dict[Path, float],
    total_sec: float,
    *,
    seed_key: str | int,
    fps: int = DEFAULT_FPS,
) -> list[GameplaySegment]:
    """Planifica los tramos de fondo de un video de `confesiones`; el mismo `seed_key` da siempre el mismo plan.

    - Cada vuelta mezcla el orden de los clips y nunca repite el mismo clip en dos tramos seguidos (si hay más de uno).
    - Los tramos duran 35–45 s, salvo que el clip o el video sean más cortos.
    - Ningún tramo empieza en 0 ni termina fuera de la duración real del clip.
    """
    capacity = {
        clip: duration
        - 2 * _confesiones_gameplay_edge_sec(duration)
        - _confesiones_gameplay_read_sec(0.0)
        for clip, duration in clip_durations.items()
    }
    usable = [clip for clip in clip_durations if capacity[clip] >= CONFESIONES_GAMEPLAY_MIN_SPAN_SEC]
    if not usable:
        raise ValueError("Ningún clip de gameplay tiene duración suficiente para usarse como fondo.")
    # `random.Random(str)` no depende de PYTHONHASHSEED, a diferencia de `hash(str)`.
    rng = random.Random(f"confesiones-gameplay:{seed_key}")
    if len(usable) == 1 and min(capacity[usable[0]], CONFESIONES_GAMEPLAY_SEGMENT_MAX_SEC) < total_sec:
        # Con un solo clip, leer hasta un tercio por vez garantiza que el tramo siguiente entre antes o después del último.
        read_gap = _confesiones_gameplay_read_sec(0.0)
        capacity[usable[0]] = max(CONFESIONES_GAMEPLAY_MIN_SPAN_SEC, (capacity[usable[0]] + read_gap) / 3.0 - read_gap)

    segments: list[GameplaySegment] = []
    used: dict[Path, list[tuple[float, float]]] = {clip: [] for clip in usable}
    queue: list[Path] = []
    remaining_frames = max(1, math.ceil(round(total_sec * fps, 3)))
    min_sec, max_sec = CONFESIONES_GAMEPLAY_SEGMENT_MIN_SEC, CONFESIONES_GAMEPLAY_SEGMENT_MAX_SEC
    while remaining_frames > 0:
        if not queue:
            queue = list(usable)
            rng.shuffle(queue)
            if segments and len(queue) > 1 and queue[0] == segments[-1].clip:
                queue.append(queue.pop(0))
        clip = queue.pop(0)

        remaining = remaining_frames / fps
        count = max(math.ceil(remaining / max_sec), round(remaining / ((min_sec + max_sec) / 2.0)))
        if count <= 1:
            span = remaining
        else:
            # Límites que dejan al resto del video repartirse también en tramos de 35–45 s.
            low = max(min_sec, remaining - max_sec * (count - 1))
            high = min(max_sec, remaining - min_sec * (count - 1))
            span = rng.uniform(low, high) if low <= high else remaining / count
        span_frames = min(remaining_frames, max(1, math.floor(min(span, capacity[clip]) * fps + 1e-6)))
        remaining_frames -= span_frames

        read_sec = _confesiones_gameplay_read_sec(span_frames / fps)
        start = _pick_gameplay_start(
            rng, clip_duration=clip_durations[clip], read_sec=read_sec, used=used[clip]
        )
        used[clip].append((start, start + read_sec))
        segments.append(
            GameplaySegment(clip=clip, start_sec=round(start, 3), span_sec=span_frames / fps, read_sec=read_sec)
        )
    return segments


def detect_gameplay_hard_cuts(segment: GameplaySegment, *, logger: Any = None) -> list[float]:
    """Devuelve los segundos del clip donde el propio material de `segment` cambia de plano de golpe."""
    log = logger or get_logger(__name__)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "4",
        *_gameplay_segment_input_args(segment),
        "-an",
        "-vf",
        (
            f"scale=160:-2:flags=fast_bilinear,scdet=threshold={CONFESIONES_GAMEPLAY_HARD_CUT_THRESHOLD:g},"
            "metadata=mode=print:key=lavfi.scd.time:file=-"
        ),
        "-f",
        "null",
        "-",
    ]
    try:
        stdout = run_cmd(cmd, logger=log).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("No se pudieron buscar cortes internos en %s: %s", segment.clip.name, exc)
        return []
    return [segment.start_sec + float(value) for value in re.findall(r"lavfi\.scd\.time=([\d.]+)", stdout)]


def split_segment_at_hard_cuts(
    segment: GameplaySegment, cuts: list[float], *, clip_duration: float, fps: int = DEFAULT_FPS
) -> list[GameplaySegment]:
    """Divide un tramo en cada corte interno para que también ahí haya crossfade, sin cambiar la duración total.

    El tramo previo termina de leerse justo antes del corte y el siguiente empieza en él, así que lo que dura el
    crossfade se compensa leyendo un poco más allá del final original.
    """
    overlap = _confesiones_gameplay_read_sec(0.0)
    pieces: list[GameplaySegment] = []
    start = segment.start_sec
    remaining_frames = round(segment.span_sec * fps)
    for cut in sorted(cuts):
        next_start = round(cut + 0.5 / fps, 3)
        span_frames = math.floor((cut - start - overlap) * fps + 1e-6)
        if next_start <= start:
            continue
        if span_frames >= remaining_frames:
            break
        too_short = span_frames < CONFESIONES_GAMEPLAY_MIN_SPAN_SEC * fps
        left_frames = remaining_frames if too_short else remaining_frames - span_frames
        if next_start + _confesiones_gameplay_read_sec(left_frames / fps) > clip_duration:
            break
        if not too_short:
            span = span_frames / fps
            pieces.append(GameplaySegment(segment.clip, start, span, _confesiones_gameplay_read_sec(span)))
            remaining_frames = left_frames
        # Con un resto demasiado corto antes del corte, el tramo arranca directamente después.
        start = next_start
    span = remaining_frames / fps
    pieces.append(GameplaySegment(segment.clip, start, span, _confesiones_gameplay_read_sec(span)))
    return pieces


def smooth_gameplay_hard_cuts(
    segments: list[GameplaySegment],
    clip_durations: dict[Path, float],
    *,
    fps: int = DEFAULT_FPS,
    logger: Any = None,
) -> list[GameplaySegment]:
    """Reemplaza por crossfades los cortes que los clips de gameplay ya traen grabados."""
    with ThreadPoolExecutor(max_workers=CONFESIONES_GAMEPLAY_CUT_SCAN_WORKERS) as pool:
        cuts = list(pool.map(lambda seg: detect_gameplay_hard_cuts(seg, logger=logger), segments))
    return [
        piece
        for segment, segment_cuts in zip(segments, cuts, strict=True)
        for piece in split_segment_at_hard_cuts(
            segment, segment_cuts, clip_duration=clip_durations[segment.clip], fps=fps
        )
    ]


def group_gameplay_segments(segments: list[GameplaySegment], *, fps: int = DEFAULT_FPS) -> list[list[GameplaySegment]]:
    """Reparte los tramos en comandos FFmpeg de tamaño acotado.

    Los grupos se unen sin recodificar, es decir, sin crossfade: por eso el límite cae a mitad de un tramo, donde el
    video sigue de corrido, y nunca entre dos clips distintos.
    """
    groups: list[list[GameplaySegment]] = []
    pending = list(segments)
    while len(pending) > CONFESIONES_GAMEPLAY_MAX_SEGMENTS_PER_CMD:
        group = pending[:CONFESIONES_GAMEPLAY_MAX_SEGMENTS_PER_CMD]
        shared = group[-1]
        head = round(shared.span_sec * fps) // 2 / fps
        tail = shared.span_sec - head
        group[-1] = GameplaySegment(shared.clip, shared.start_sec, head, _confesiones_gameplay_read_sec(head))
        pending = [
            GameplaySegment(
                shared.clip, round(shared.start_sec + head, 3), tail, _confesiones_gameplay_read_sec(tail)
            ),
            *pending[CONFESIONES_GAMEPLAY_MAX_SEGMENTS_PER_CMD:],
        ]
        groups.append(group)
    groups.append(pending)
    return groups


def _gameplay_segment_input_args(segment: GameplaySegment) -> list[str]:
    return ["-ss", f"{segment.start_sec:.3f}", "-t", f"{segment.read_sec:.3f}", "-i", str(segment.clip)]


def build_confesiones_background_cmd(
    segments: list[GameplaySegment],
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: int,
    encoder: str,
) -> list[str]:
    """Arma el comando FFmpeg que une los tramos con crossfade; la salida dura la suma exacta de los `span_sec`."""
    cmd: list[str] = ["ffmpeg", "-y"]
    filter_parts: list[str] = []
    for idx, segment in enumerate(segments):
        cmd.extend(_gameplay_segment_input_args(segment))
        filter_parts.append(
            f"[{idx}:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[gv{idx}]"
        )
    prev_label = "gv0"
    offset_sec = 0.0
    for idx in range(1, len(segments)):
        offset_sec += segments[idx - 1].span_sec
        filter_parts.append(
            f"[{prev_label}][gv{idx}]xfade=transition=fade:duration={CONFESIONES_GAMEPLAY_XFADE_SEC:.2f}:"
            f"offset={offset_sec:.3f}[gxf{idx}]"
        )
        prev_label = f"gxf{idx}"
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            f"[{prev_label}]",
            "-t",
            f"{sum(segment.span_sec for segment in segments):.3f}",
            "-an",
            *get_encoder_args(encoder),
            str(output_path),
        ]
    )
    return cmd


def resolve_confesiones_update_windows(
    script: ScriptDocument | None,
    audio_manifest: AudioManifest | None,
    *,
    audio_duration: float,
    intro_end_sec: float,
) -> list[tuple[float, float, str]]:
    """Devuelve `[(inicio, fin, etiqueta)]` de cada separador, con los tiempos que midió la etapa de audio.

    Un separador nunca se superpone con la tarjeta inicial, con el siguiente separador ni con el final del video.
    """
    manifest_updates = list(getattr(audio_manifest, "update_timestamps", []) or []) if audio_manifest is not None else []
    if manifest_updates:
        windows = [
            (float(start), float(end), "ACTUALIZACIÓN" if idx == 0 else f"ACTUALIZACIÓN {idx + 1}")
            for idx, (start, end) in enumerate(manifest_updates)
        ]
    else:
        windows = [
            (start, start + CONFESIONES_UPDATE_SEPARATOR_DURATION_SEC, label)
            for start, label in extract_confesiones_update_timestamps(script, audio_manifest)
        ]
    resolved: list[tuple[float, float, str]] = []
    for idx, (start, end, label) in enumerate(windows):
        limit = windows[idx + 1][0] if idx + 1 < len(windows) else audio_duration
        start = max(start, intro_end_sec)
        end = min(end, limit, audio_duration)
        if end - start >= CONFESIONES_UPDATE_MIN_VISIBLE_SEC:
            resolved.append((start, end, label))
    return resolved


def render_confesiones_gameplay_video(
    audio_path: Path,
    output_video: Path,
    *,
    gameplay_clips: list[Path],
    episode_title: str,
    script: ScriptDocument | None,
    audio_manifest: AudioManifest | None,
    audio_duration: float,
    width: int,
    height: int,
    fps: int,
    encoder: str,
    intro_card_enabled: bool = True,
    intro_card_theme: str = "light",
    gameplay_crop_margin_pct: float = 0.0,
    include_audio: bool = True,
    seed: int | None = None,
    logger: Any = None,
) -> RenderResult:
    """Renderiza fondo dinámico de gameplay (estilo Dastories/TK) con tarjeta inicial sincronizada a `hook_end_sec`.

    El orden y los tramos de gameplay se derivan de `seed` o, si no se indica, del `job_id` del guion.
    """
    log = logger or get_logger(__name__)
    seed_key: str | int = seed if seed is not None else ((script.job_id if script is not None else "") or episode_title)

    # Usar la duración exacta entregada por el stage de audio (`hook_end_sec` o `title_intro_end_ms`) si existe
    hook_end_sec = getattr(audio_manifest, "hook_end_sec", None) if audio_manifest is not None else None
    title_intro_end_ms = getattr(audio_manifest, "title_intro_end_ms", None) if audio_manifest is not None else None
    if isinstance(hook_end_sec, (int, float)) and hook_end_sec > 0:
        intro_dur = min(audio_duration, max(0.8, float(hook_end_sec)))
    elif isinstance(title_intro_end_ms, int) and title_intro_end_ms > 0:
        intro_dur = min(audio_duration, max(0.8, title_intro_end_ms / 1000.0))
    else:
        intro_dur = min(5.2, max(4.0, audio_duration * 0.35))
    intro_fade_in_dur = min(CONFESIONES_INTRO_FADE_IN_SEC, intro_dur * 0.20)
    intro_fade_dur = min(0.45, max(0.20, intro_dur * 0.15))
    intro_fade_start = max(intro_fade_in_dur + 0.1, intro_dur - intro_fade_dur)

    update_windows = resolve_confesiones_update_windows(
        script,
        audio_manifest,
        audio_duration=audio_duration,
        intro_end_sec=intro_dur if intro_card_enabled else 0.0,
    )

    clip_durations: dict[Path, float] = {}
    for clip in gameplay_clips:
        try:
            clip_durations[clip] = get_media_duration_sec(clip, logger=log)
        except Exception as exc:
            log.warning("Clip de gameplay descartado, no se pudo leer su duración (%s): %s", clip.name, exc)
    planned = plan_confesiones_gameplay_segments(clip_durations, audio_duration, seed_key=seed_key, fps=fps)
    segments = smooth_gameplay_hard_cuts(planned, clip_durations, fps=fps, logger=log)

    log.info(
        "Modo confesiones_venganza (gameplay dinámico): %d clip(s) de fondo, %d tramo(s), semilla=%s, intro=%.1fs "
        "sobre movimiento, %d separador(es) de ACTUALIZACIÓN, encoder=%s.",
        len(clip_durations),
        len(segments),
        seed_key,
        intro_dur,
        len(update_windows),
        encoder,
    )
    log.info(
        "Tramos de gameplay: %s",
        ", ".join(f"{seg.clip.name}@{seg.start_sec:.1f}s+{seg.span_sec:.1f}s" for seg in segments),
    )

    with tempfile.TemporaryDirectory(prefix="confesiones_gameplay_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        # 1) Fondo continuo: un solo tramo se lee directo; varios se unen antes con crossfade de 0.35 s
        if len(segments) == 1:
            background_input = _gameplay_segment_input_args(segments[0])
        else:
            group_paths: list[Path] = []
            for group in group_gameplay_segments(segments, fps=fps):
                group_path = tmp_dir / f"gameplay_xfade_{len(group_paths):02d}.mp4"
                run_cmd(
                    build_confesiones_background_cmd(
                        group,
                        group_path,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=encoder,
                    ),
                    logger=log,
                )
                group_paths.append(group_path)
            if len(group_paths) == 1:
                background_input = ["-i", str(group_paths[0])]
            else:
                background_input = [
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(_write_concat_list(group_paths, tmp_dir / "gameplay_concat.txt")),
                ]

        # 2) Renderizar tarjeta viral transparente (solo si intro_card_enabled=True) + separadores ACTUALIZACIÓN
        intro_png: Path | None = None
        if intro_card_enabled:
            intro_png = render_confesiones_intro_card(
                tmp_dir / "reddit_intro_overlay.png",
                episode_title=episode_title,
                theme=intro_card_theme,
                width=width,
                height=height,
                transparent_background=True,
            )
        sep_pngs: list[tuple[float, float, Path]] = []
        for u_idx, (u_start, u_end, u_label) in enumerate(update_windows):
            sep_path = render_confesiones_update_separator_png(
                tmp_dir / f"update_sep_{u_idx:02d}.png",
                label=u_label,
                theme=intro_card_theme,
                width=width,
                height=height,
            )
            sep_pngs.append((u_start, u_end, sep_path))

        # 3) Composición final con crop opcional anti-HUD, eq+vignette, tarjeta inicial opcional y separadores
        cmd: list[str] = ["ffmpeg", "-y", *background_input]
        next_in_idx = 1
        intro_in_idx: int | None = None
        if intro_png is not None:
            cmd.extend(["-loop", "1", "-framerate", str(fps), "-t", f"{intro_dur:.3f}", "-i", str(intro_png)])
            intro_in_idx = next_in_idx
            next_in_idx += 1
        sep_in_start = next_in_idx
        for u_start, u_end, sep_path in sep_pngs:
            cmd.extend(["-loop", "1", "-framerate", str(fps), "-t", f"{u_end - u_start:.3f}", "-i", str(sep_path)])
            next_in_idx += 1
        audio_input_idx = next_in_idx
        if include_audio:
            cmd.extend(["-i", str(audio_path)])

        crop_prefix = ""
        if gameplay_crop_margin_pct > 0.0:
            keep_ratio = max(0.70, 1.0 - 2.0 * float(gameplay_crop_margin_pct))
            crop_prefix = f"crop=iw*{keep_ratio:.4f}:ih*{keep_ratio:.4f},"

        filter_parts: list[str] = [
            (
                f"[0:v]{crop_prefix}scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps={fps},{CONFESIONES_GAMEPLAY_EQ_VIGNETTE_FILTER},format=yuv420p[bg]"
            ),
        ]
        prev_label = "bg"
        if intro_in_idx is not None:
            scale_span = round(1.0 - CONFESIONES_INTRO_SCALE_IN_START, 4)
            filter_parts.append(
                f"[{intro_in_idx}:v]format=rgba,fade=t=in:st=0:d={intro_fade_in_dur:.3f}:alpha=1,"
                f"fade=t=out:st={intro_fade_start:.3f}:d={intro_fade_dur:.3f}:alpha=1,"
                f"scale=w='iw*({CONFESIONES_INTRO_SCALE_IN_START:.2f}+{scale_span:.4f}*min(t/{intro_fade_in_dur:.3f},1))':"
                f"h='ih*({CONFESIONES_INTRO_SCALE_IN_START:.2f}+{scale_span:.4f}*min(t/{intro_fade_in_dur:.3f},1))':eval=frame[intro]"
            )
            filter_parts.append(
                f"[{prev_label}][intro]overlay=(W-w)/2:(H-h)/2:eof_action=pass:enable='between(t,0,{intro_dur:.3f})'[v0]"
            )
            prev_label = "v0"
        slide_px = round(CONFESIONES_UPDATE_SLIDE_PX * height / 1080.0)
        for s_idx, (u_start, u_end, _sep_path) in enumerate(sep_pngs):
            in_idx = sep_in_start + s_idx
            next_label = f"v{s_idx + 1}"
            # La placa solo existe durante su ventana: entra junto al SFX, baja unos píxeles y se desvanece al final.
            filter_parts.append(
                f"[{in_idx}:v]format=rgba,fade=t=in:st=0:d={CONFESIONES_UPDATE_FADE_IN_SEC:.3f}:alpha=1,"
                f"fade=t=out:st={u_end - u_start - CONFESIONES_UPDATE_FADE_OUT_SEC:.3f}:"
                f"d={CONFESIONES_UPDATE_FADE_OUT_SEC:.3f}:alpha=1,setpts=PTS+{u_start:.3f}/TB[sep{s_idx}]"
            )
            filter_parts.append(
                f"[{prev_label}][sep{s_idx}]overlay=x=0:"
                f"y='-{slide_px}*max(0,1-(t-{u_start:.3f})/{CONFESIONES_UPDATE_FADE_IN_SEC:.3f})':"
                f"eof_action=pass:enable='between(t,{u_start:.3f},{u_end:.3f})'[{next_label}]"
            )
            prev_label = next_label
        filter_parts.append(f"[{prev_label}]format=yuv420p[vout]")

        output_video.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
        if include_audio:
            cmd.extend(["-map", f"{audio_input_idx}:a", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
        else:
            cmd.append("-an")
        cmd.extend(["-t", f"{audio_duration:.3f}", *get_encoder_args(encoder), "-movflags", "+faststart", str(output_video)])
        run_cmd(cmd, logger=log)

    return RenderResult(
        output_path=output_video,
        resolution=f"{width}x{height}",
        fps=fps,
        duration_sec=audio_duration,
        encoder_used=encoder,
        visual_mode="atmosphere",
        clips_rendered=len(segments),
        clips_skipped=0,
    )


def render_atmosphere_video(
    audio_path: str | Path,
    output_video: str | Path,
    *,
    loops_dir: str | Path = DEFAULT_LOOPS_DIR,
    loop_asset: str | None = None,
    fallback_loop_asset: str | None = None,
    gameplay_backgrounds_dir: str | Path | None = None,
    gameplay_crop_margin_pct: float = 0.0,
    intro_card_enabled: bool = True,
    intro_card_theme: str = "light",
    blueprint: ScriptBlueprint | None = None,
    historical_card: HistoricalCard | None = None,
    fact_sheet: FactSheet | None = None,
    story_bible: StoryBible | None = None,
    script: ScriptDocument | None = None,
    audio_manifest: AudioManifest | None = None,
    channel_mode: str = "sleep_history",
    language: str | None = None,
    rotation_clip_count: int | None = None,
    crossfade_sec: float = DEFAULT_CROSSFADE_SEC,
    doc_segment_min_sec: float = DEFAULT_DOC_SEGMENT_MIN_SEC,
    doc_segment_max_sec: float = DEFAULT_DOC_SEGMENT_MAX_SEC,
    enable_doc_overlays: bool = True,
    sleep_dim_start_sec: float = DEFAULT_SLEEP_DIM_START_SEC,
    sleep_dim_end_sec: float = DEFAULT_SLEEP_DIM_END_SEC,
    sleep_dim_max_opacity: float = DEFAULT_SLEEP_DIM_MAX_OPACITY,
    extra_visual_assets: list[Path] | None = None,
    include_audio: bool = True,
    resolution: str = "1920x1080",
    fps: int = DEFAULT_FPS,
    encoder: str | None = None,
    enable_waveform: bool = False,
    test_mode: bool = False,
    seed: int | None = None,
    logger: Any = None,
) -> RenderResult:
    """Renderiza un video en modo `atmosphere` diferenciado por modo editorial.

    - `archive_documentary`: divide el video en segmentos de 10–18s máximo (nunca > 20s seguidos),
      alterna planos acordes al párrafo actual (mapas/rutas, radio, artefactos de época, paisajes
      archivísticos y loops compatibles) con Ken Burns lento, crossfades suaves de 0.6s–1.0s y
      overlays minimalistas opcionales de fecha/lugar o transmisión de radio.
    - `sleep_history`: reemplaza degradados planos por escenas nocturnas oscurecidas (20%–30%
      luminancia, azul noche / ámbar tenue) con zoom imperceptible, transiciones largas de 3–4s
      y oscurecimiento gradual adicional (`sleep dim`) a partir del minuto 5 al 10.
    """
    log = logger or get_logger(__name__)
    audio = Path(audio_path)
    if not audio.is_file():
        raise FileNotFoundError(f"Archivo de audio no encontrado: {audio}")

    width, height = parse_resolution(resolution)
    selected_encoder = encoder or detect_video_encoder(logger=log)
    audio_duration = get_media_duration_sec(audio, logger=log)
    effective_language = (
        language
        or (script.language if script is not None and script.language else None)
        or "en"
    )

    episode_env = infer_environment(
        script.title if script is not None else None,
        blueprint=blueprint,
        historical_card=historical_card,
        fact_sheet=fact_sheet,
        script=script,
    )
    modern_era = _is_modern_era(
        script.title if script is not None else None,
        blueprint=blueprint,
        historical_card=historical_card,
    )

    loops_path = Path(loops_dir)
    raw_loops = select_era_coherent_loops(
        loops_dir=loops_path,
        blueprint=blueprint,
        historical_card=historical_card,
        fact_sheet=fact_sheet,
        script=script,
        environment=episode_env,
        channel_mode=channel_mode,
        loop_asset=loop_asset,
        fallback_loop_asset=fallback_loop_asset,
        test_mode=test_mode,
        logger=log,
    )

    if extra_visual_assets:
        for extra in extra_visual_assets:
            p = Path(extra)
            if p.is_file() and p.suffix.lower() in SUPPORTED_LOOP_EXTENSIONS and p.resolve() not in raw_loops:
                raw_loops.append(p.resolve())

    if not raw_loops:
        if test_mode or (
            episode_env != "generic_archive"
            and (blueprint is not None or historical_card is not None or script is not None)
        ):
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

    episode_theme = (
        episode_env
        if episode_env != "generic_archive"
        else infer_visual_theme(
            script.title if script is not None else None,
            blueprint=blueprint,
            historical_card=historical_card,
        )
    )

    # ------------------------------------------------------------------
    # Rama 1: `archive_documentary` — Ritmo visual 10–18s + placas + xfade 0.6–1.0s
    # ------------------------------------------------------------------
    use_doc_rotation = (
        channel_mode == "archive_documentary"
        and audio_duration >= 6.0
        and not (loop_asset and rotation_clip_count is None)
    )
    if use_doc_rotation:
        segment_count, seg_dur, fade_d = plan_documentary_segments(
            audio_duration,
            min_sec=doc_segment_min_sec,
            max_sec=doc_segment_max_sec,
            rotation_clip_count=rotation_clip_count,
            crossfade_sec=crossfade_sec,
        )

        # Separar loops de video reales (no sintéticos) e imágenes existentes para intercalar variedad.
        real_video_loops = [
            p
            for p in raw_loops
            if p.suffix.lower() in SUPPORTED_LOOP_VIDEO_EXTENSIONS and p.name != SYNTHETIC_LOOP_FILENAME
        ]
        real_image_assets = [p for p in raw_loops if p.suffix.lower() in SUPPORTED_LOOP_IMAGE_EXTENSIONS]

        log.info(
            "Modo archive_documentary: %d segmentos visuales (%.2fs c/u, crossfade=%.2fs, tema=%s, overlays=%s).",
            segment_count,
            seg_dur,
            fade_d,
            episode_theme,
            enable_doc_overlays,
        )

        effective_bible = story_bible or (blueprint.story_bible if blueprint is not None else None)

        with tempfile.TemporaryDirectory(prefix="doc_rotation_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            segment_paths: list[Path] = []
            prev_shot: DocumentaryShotType | None = None
            recent_shots: list[DocumentaryShotType] = []
            used_overlays: set[str] = set()
            used_excerpts: set[str] = set()
            used_evidence_bullets: set[str] = set()
            used_evidence_signatures: set[str] = set()
            used_evidence_scene_ids: set[int] = set()
            used_quote_highlights: set[str] = set()
            used_map_signatures: set[str] = set()
            used_timeline_signatures: set[str] = set()
            last_evidence_card: Any = None
            last_timeline_node = -1
            evidence_card_counter = 0
            episode_theme_category = infer_theme_category(episode_theme)
            timeline_entries = extract_distinct_timeline_entries(
                blueprint,
                historical_card,
                story_bible=effective_bible,
                language=effective_language,
            )

            timeline_is_valid, _timeline_err = validate_timeline_entries(
                timeline_entries,
                story_bible=effective_bible,
            )
            if not timeline_is_valid:
                timeline_entries = []
            distinct_timeline_count = len(timeline_entries)
            max_timeline_nodes = min(5, distinct_timeline_count)
            last_used_src: Path | None = None
            last_chapter_key: str | None = None
            consecutive_vector_plates = 0
            broll_cursor = 0
            broll_pool: list[Path] = [*real_video_loops, *real_image_assets]
            planned_beats: list[DocumentaryBeatSpec] = []
            step_sec = max(0.1, seg_dur - fade_d)

            # Precalcular total de clips por escena para aplicar el tope <= 30% de B-roll por escena
            scene_total_clips_by_id: dict[int, int] = {}
            for pre_idx in range(segment_count):
                pre_mid = pre_idx * step_sec + seg_dur * 0.5
                pre_scene = _scene_for_time_window(
                    script,
                    audio_manifest,
                    mid_sec=pre_mid,
                    segment_index=pre_idx,
                    total_segments=segment_count,
                )
                pre_sid = pre_scene.scene_id if pre_scene is not None else 0
                scene_total_clips_by_id[pre_sid] = scene_total_clips_by_id.get(pre_sid, 0) + 1
            scene_shot_counts_by_id: dict[int, dict[str, int]] = {}

            for idx in range(segment_count):
                mid_sec = idx * step_sec + seg_dur * 0.5
                scene = _scene_for_time_window(
                    script,
                    audio_manifest,
                    mid_sec=mid_sec,
                    segment_index=idx,
                    total_segments=segment_count,
                )
                cur_scene_id = scene.scene_id if scene is not None else 0
                cur_scene_total = scene_total_clips_by_id.get(cur_scene_id, 1)
                cur_scene_counts = scene_shot_counts_by_id.setdefault(cur_scene_id, {})
                chapter_title = (scene.chapter_title or "").strip() if scene else ""
                chapter_key = chapter_title.casefold() if chapter_title else None
                chapter_changed = bool(chapter_key) and (chapter_key != last_chapter_key)
                if chapter_key:
                    last_chapter_key = chapter_key

                # Fuente única de verdad temporal para TODO el segmento (HUD + tarjeta + encabezado)
                seg_primary_year, seg_date_label = resolve_scene_date_truth(
                    scene=scene,
                    scene_text=scene.narration_text if scene else None,
                    chapter_title=chapter_title or None,
                    evidence_bullets=scene.evidence_bullets if scene else None,
                    historical_card=historical_card,
                    blueprint=blueprint,
                    story_bible=effective_bible,
                    segment_index=idx,
                    language=effective_language,
                )
                canonical_seg_date = (
                    seg_date_label
                    if seg_date_label.upper() not in {"ARCHIVAL RECORD", "REGISTRO DE ARCHIVO"}
                    else ""
                )

                # Intercalar B-roll / metraje atmosférico al menos cada 2–3 planos vectoriales
                chosen_src: Path | None = None
                used_plate_shot: DocumentaryShotType | None = None
                if broll_pool and consecutive_vector_plates >= 2:
                    candidate_broll = broll_pool[broll_cursor % len(broll_pool)]
                    broll_cursor += 1
                    chosen_src = candidate_broll
                    consecutive_vector_plates = 0

                if chosen_src is None:
                    paragraph_text = " ".join(
                        part
                        for part in (
                            scene.chapter_title if scene else None,
                            scene.narration_text if scene else None,
                            scene.visual_prompt if scene else None,
                        )
                        if part
                    )
                    primary_quote = extract_primary_quote(
                        scene.narration_text if scene else None,
                        blueprint=blueprint,
                        historical_card=historical_card,
                        used_quotes=used_excerpts,
                        segment_index=idx,
                        require_scene_match=True,
                    )
                    # Filtrar spoilers futuros (ej. "Tamám Shud" o años posteriores) antes del timestamp donde el guion los menciona
                    seg_future_spoilers: set[str] = (
                        collect_future_only_spoiler_terms(
                            all_scenes=script.scenes,
                            current_scene_id=scene.scene_id,
                        )
                        if script is not None and scene is not None
                        else set()
                    )
                    seg_timeline_entries = filter_timeline_entries_without_spoilers(
                        timeline_entries,
                        all_scenes=script.scenes if script is not None else None,
                        current_scene_id=scene.scene_id if scene is not None else None,
                        future_spoiler_terms=seg_future_spoilers,
                    )
                    seg_tl_count = len(seg_timeline_entries)
                    seg_max_tl_nodes = min(5, seg_tl_count)
                    can_advance_timeline = (
                        seg_tl_count >= 3
                        and last_timeline_node < seg_max_tl_nodes - 1
                        and "timeline_card" not in recent_shots[-3:]
                    )
                    has_numeric = has_real_numeric_data(
                        paragraph_text,
                        blueprint=blueprint,
                        historical_card=historical_card,
                    )
                    shot_type = select_next_documentary_shot(
                        paragraph_text,
                        segment_index=idx,
                        prev_shot=prev_shot,
                        recent_shots=recent_shots[-5:],
                        scene_shot_counts=cur_scene_counts,
                        scene_total_clips=cur_scene_total,
                        theme=episode_theme,
                        theme_category=episode_theme_category,
                        has_primary_quote=bool(primary_quote),
                        distinct_date_count=seg_tl_count if can_advance_timeline else 0,
                        has_numeric_data=has_numeric,
                    )

                    # Evitar repetir `map_route` idéntico o sin al menos 2 ubicaciones geográficas verificables
                    if shot_type == "map_route":
                        map_places = extract_map_place_labels(
                            scene.narration_text if scene else None,
                            story_bible=effective_bible,
                            blueprint=blueprint,
                            historical_card=historical_card,
                            fact_sheet=fact_sheet,
                            max_labels=3,
                        )
                        map_sig = "|".join(map_places)
                        if len(map_places) < 2 or map_sig in used_map_signatures:
                            compat = get_compatible_shot_types(
                                episode_theme_category,
                                has_primary_quote=bool(primary_quote),
                                distinct_date_count=seg_tl_count if can_advance_timeline else 0,
                                has_numeric_data=has_numeric,
                            )
                            alt = next(
                                (s for s in compat if s != "map_route" and s != prev_shot and s not in recent_shots[-3:]),
                                next((s for s in compat if s != "map_route" and s != prev_shot), "evidence_dossier"),
                            )
                            shot_type = alt
                        else:
                            used_map_signatures.add(map_sig)

                    # Evitar repetir exactamente el mismo gráfico de `timeline_card` en los últimos bloques
                    planned_active_tl_idx: int | None = None
                    if shot_type == "timeline_card":
                        tl_slice = seg_timeline_entries[:seg_max_tl_nodes]
                        if len(tl_slice) < 3 or "timeline_card" in recent_shots[-3:]:
                            compat = get_compatible_shot_types(
                                episode_theme_category,
                                has_primary_quote=bool(primary_quote),
                                distinct_date_count=0,
                                has_numeric_data=has_numeric,
                            )
                            shot_type = next(
                                (s for s in compat if s != "timeline_card" and s != prev_shot and s not in recent_shots[-3:]),
                                next((s for s in compat if s != "timeline_card" and s != prev_shot), "evidence_dossier"),
                            )
                            planned_active_tl_idx = None
                        else:
                            planned_active_tl_idx = resolve_active_timeline_index(
                                tl_slice,
                                scene_text=scene.narration_text if scene else None,
                                chapter_title=chapter_title or None,
                                story_bible=effective_bible,
                                segment_index=idx,
                                total_segments=segment_count,
                                min_index=last_timeline_node + 1,
                            )
                            tl_sig = "|".join(dt for dt, _ in tl_slice) + f"#active={planned_active_tl_idx}"
                            if tl_sig in used_timeline_signatures or prev_shot == "timeline_card":
                                compat = get_compatible_shot_types(
                                    episode_theme_category,
                                    has_primary_quote=bool(primary_quote),
                                    distinct_date_count=0,
                                    has_numeric_data=has_numeric,
                                )
                                shot_type = next(
                                    (s for s in compat if s != "timeline_card" and s != prev_shot and s not in recent_shots[-3:]),
                                    next((s for s in compat if s != "timeline_card" and s != prev_shot), "evidence_dossier"),
                                )
                                planned_active_tl_idx = None
                            else:
                                used_timeline_signatures.add(tl_sig)

                    # Evitar repetir Evidence File con el mismo header/date consecutivo, escena ya cubierta,
                    # video_title en subject, títulos truncados, bullets rotos, spoilers o discrepancias de año
                    planned_evidence_card: Any = None
                    if shot_type == "evidence_dossier":
                        scene_already_carded = (
                            scene is not None and scene.scene_id in used_evidence_scene_ids
                        ) or ("evidence_dossier" in recent_shots[-2:])
                        preview_card = build_evidence_card_data(
                            file_number=evidence_card_counter + 1,
                            scene=scene,
                            canonical_date_override=canonical_seg_date or None,
                            scene_text=scene.narration_text if scene else None,
                            chapter_title=chapter_title or None,
                            evidence_bullets=scene.evidence_bullets if scene else None,
                            fact_sheet=fact_sheet,
                            historical_card=historical_card,
                            blueprint=blueprint,
                            story_bible=effective_bible,
                            used_excerpts=set(used_excerpts),
                            used_evidence_bullets=set(used_evidence_bullets),
                            future_spoiler_terms=seg_future_spoilers,
                            video_title=script.title if script else None,
                            theme=episode_theme,
                            segment_index=idx,
                            language=effective_language,
                        )
                        card_ok, _card_reasons = validate_evidence_card(
                            preview_card,
                            video_title=script.title if script else None,
                            prev_card=last_evidence_card,
                            seen_signatures=used_evidence_signatures,
                            scene_text=scene.narration_text if scene else None,
                        )
                        ev_sig = evidence_card_content_signature(preview_card)
                        if (
                            scene_already_carded
                            or not card_ok
                            or not preview_card.key_evidence
                            or ev_sig in used_evidence_signatures
                        ):
                            compat = get_compatible_shot_types(
                                episode_theme_category,
                                has_primary_quote=bool(primary_quote),
                                distinct_date_count=seg_tl_count if can_advance_timeline else 0,
                                has_numeric_data=has_numeric,
                            )
                            max_broll_uses = max(1, int(math.floor(max(1, cur_scene_total) * MAX_BROLL_SCENE_SHARE)))
                            eligible_alt = [
                                s
                                for s in compat
                                if s != "evidence_dossier"
                                and s != prev_shot
                                and (s not in BROLL_PROCEDURAL_SHOT_TYPES or cur_scene_counts.get(s, 0) < max_broll_uses)
                            ]
                            shot_type = next(
                                (s for s in eligible_alt if s not in recent_shots[-3:]),
                                eligible_alt[0] if eligible_alt else next((s for s in compat if s != "evidence_dossier" and s != prev_shot), "network_nodes"),
                            )
                        else:
                            used_evidence_signatures.add(ev_sig)
                            if scene is not None:
                                used_evidence_scene_ids.add(scene.scene_id)
                            planned_evidence_card = preview_card

                    # Bloquear duplicados de texto en `quote_highlight` entre tarjetas del mismo video
                    if shot_type == "quote_highlight":
                        candidate_quote = extract_quote_highlight_phrase(
                            scene.narration_text if scene else None,
                            evidence_bullets=scene.evidence_bullets if scene else None,
                            chapter_title=chapter_title or None,
                            max_words=12,
                            language=effective_language,
                            segment_index=idx,
                            exclude_phrases=used_quote_highlights,
                            strict_unique=True,
                        )
                        if not candidate_quote:
                            compat = get_compatible_shot_types(
                                episode_theme_category,
                                has_primary_quote=bool(primary_quote),
                                distinct_date_count=seg_tl_count if can_advance_timeline else 0,
                                has_numeric_data=has_numeric,
                            )
                            eligible_alt = [
                                s
                                for s in compat
                                if s != "quote_highlight" and s != prev_shot and s != "evidence_dossier"
                            ]
                            shot_type = next(
                                (s for s in eligible_alt if s not in recent_shots[-3:]),
                                eligible_alt[0] if eligible_alt else "chronology_strip",
                            )

                    # Garantía estricta anti-repetición en dos beats gráficos seguidos
                    if prev_shot is not None and shot_type == prev_shot:
                        compat = get_compatible_shot_types(
                            episode_theme_category,
                            has_primary_quote=bool(primary_quote),
                            distinct_date_count=0,
                            has_numeric_data=has_numeric,
                        )
                        max_broll_uses = max(1, int(math.floor(max(1, cur_scene_total) * MAX_BROLL_SCENE_SHARE)))
                        shot_type = next(
                            (
                                s
                                for s in compat
                                if s != prev_shot
                                and (s not in BROLL_PROCEDURAL_SHOT_TYPES or cur_scene_counts.get(s, 0) < max_broll_uses)
                            ),
                            next((s for s in compat if s != prev_shot), "network_nodes"),
                        )

                    prev_shot = shot_type
                    recent_shots.append(shot_type)
                    cur_scene_counts[shot_type] = cur_scene_counts.get(shot_type, 0) + 1
                    used_plate_shot = shot_type
                    consecutive_vector_plates += 1

                    card_num: int | None = None
                    active_tl_idx: int | None = None
                    if shot_type == "evidence_dossier":
                        evidence_card_counter += 1
                        card_num = evidence_card_counter
                    elif shot_type == "timeline_card":
                        active_tl_idx = (
                            planned_active_tl_idx
                            if planned_active_tl_idx is not None
                            else resolve_active_timeline_index(
                                seg_timeline_entries[:seg_max_tl_nodes],
                                scene_text=scene.narration_text if scene else None,
                                chapter_title=chapter_title or None,
                                story_bible=effective_bible,
                                segment_index=idx,
                                total_segments=segment_count,
                                min_index=last_timeline_node + 1,
                            )
                        )
                        last_timeline_node = active_tl_idx

                    plate_path = tmp_dir / f"plate_{idx:03d}.png"
                    chosen_src = render_documentary_plate(
                        plate_path,
                        shot_type=shot_type,
                        theme=episode_theme,
                        segment_index=idx,
                        width=width,
                        height=height,
                        modern_era=modern_era,
                        scene=scene,
                        canonical_date_override=canonical_seg_date or None,
                        historical_card=historical_card,
                        blueprint=blueprint,
                        fact_sheet=fact_sheet,
                        story_bible=effective_bible,
                        scene_text=scene.narration_text if scene else None,
                        chapter_title=chapter_title or None,
                        evidence_bullets=scene.evidence_bullets if scene else None,
                        evidence_card_number=card_num,
                        primary_quote=primary_quote if shot_type == "transmission_excerpt" else None,
                        used_excerpts=used_excerpts,
                        used_evidence_bullets=used_evidence_bullets,
                        used_quote_highlights=used_quote_highlights,
                        future_spoiler_terms=seg_future_spoilers,
                        timeline_entries_override=seg_timeline_entries[:seg_max_tl_nodes] if shot_type == "timeline_card" else None,
                        video_title=script.title if script else None,
                        prev_evidence_card=last_evidence_card,
                        active_timeline_index=active_tl_idx,
                        total_segments=segment_count,
                        language=effective_language,
                    )
                    if shot_type == "evidence_dossier" and planned_evidence_card is not None:
                        last_evidence_card = planned_evidence_card

                planned_beats.append(
                    DocumentaryBeatSpec(
                        segment_index=idx,
                        duration_sec=seg_dur,
                        is_broll=(used_plate_shot is None),
                        shot_type=used_plate_shot,
                        broll_path=chosen_src if used_plate_shot is None else None,
                        primary_year=seg_primary_year,
                        date_label=seg_date_label,
                    )
                )
                last_used_src = chosen_src

                # Nunca superponer `ARCHIVE LOG` sobre placas que ya tienen su propio encabezado (`EVIDENCE FILE #XX`, etc.)
                overlay_png: Path | None = None
                allow_overlay_on_segment = (
                    enable_doc_overlays
                    and scene is not None
                    and (used_plate_shot is None or used_plate_shot not in _HEADERED_DOC_PLATES)
                )
                if allow_overlay_on_segment:
                    ov: DocumentaryOverlay | None = extract_documentary_overlay(
                        scene.narration_text,
                        scene=scene,
                        canonical_date_override=canonical_seg_date or None,
                        historical_card=historical_card,
                        blueprint=blueprint,
                        story_bible=effective_bible,
                        used_overlays=used_overlays,
                        used_excerpts=used_excerpts,
                        chapter_title=chapter_title or None,
                        chapter_changed=chapter_changed,
                        theme=episode_theme,
                        segment_index=idx,
                        language=effective_language,
                    )
                    if ov is not None:
                        hud_ok, hud_reasons = validate_hud_card_date_consistency(
                            ov,
                            canonical_date=canonical_seg_date or None,
                            scene_text=scene.narration_text if scene else None,
                        )
                        if hud_ok:
                            overlay_png = render_documentary_overlay_png(
                                ov,
                                tmp_dir / f"overlay_{idx:03d}.png",
                                width=width,
                                height=height,
                            )
                        else:
                            log.warning(
                                "Segmento %d: overlay HUD descartado por discrepancia temporal: %s",
                                idx,
                                "; ".join(hud_reasons),
                            )

                seg_out = tmp_dir / f"seg_{idx:03d}.mp4"
                is_text_graphic_plate = used_plate_shot in _HEADERED_DOC_PLATES
                segment_paths.append(
                    _render_segment_for_rotation(
                        chosen_src,
                        seg_out,
                        segment_index=idx,
                        duration_sec=seg_dur,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=selected_encoder,
                        zoom_max=1.02 if is_text_graphic_plate else 1.06,
                        center_pan=is_text_graphic_plate,
                        overlay_png=overlay_png,
                        crossfade_sec=fade_d,
                        logger=log,
                    )
                )

            plan_ok, plan_reasons = validate_documentary_beat_plan(
                planned_beats,
                has_broll_pool=bool(broll_pool),
            )
            if not plan_ok:
                log.warning("Auditoría de ritmo visual documental reportó advertencias: %s", "; ".join(plan_reasons))

            # Transición limpia con fade-out completo a negro (250ms) + fade-in (250ms) para evitar
            # texto superpuesto/fantasma entre tarjetas y timelines documentales.
            doc_xfade_sec = min(fade_d, 0.50)
            _compose_crossfaded_segments(
                segment_paths,
                audio,
                dst,
                audio_duration=audio_duration,
                segment_duration=seg_dur,
                crossfade_sec=doc_xfade_sec,
                xfade_transition="fadeblack",
                width=width,
                height=height,
                fps=fps,
                encoder=selected_encoder,
                include_audio=include_audio,
                enable_waveform=enable_waveform,
                sleep_dim_params=None,
                logger=log,
            )

        actual_duration = get_media_duration_sec(dst, logger=log)
        return RenderResult(
            output_path=dst,
            duration_sec=actual_duration,
            encoder_used=selected_encoder,
            resolution=f"{width}x{height}",
            fps=fps,
            visual_mode="atmosphere",
            clips_rendered=segment_count,
            clips_skipped=0,
        )

    # ------------------------------------------------------------------
    # Rama 2: `sleep_history` — Escenas nocturnas vivas (20–30% luma) + xfade 3–4s + sleep dim
    # ------------------------------------------------------------------
    only_synthetic_available = all(p.name == SYNTHETIC_LOOP_FILENAME for p in raw_loops)
    use_sleep_living_scenes = (
        channel_mode == "sleep_history"
        and audio_duration >= 12.0
        and (loop_asset is None or only_synthetic_available)
        and (only_synthetic_available or blueprint is not None or historical_card is not None)
    )
    if use_sleep_living_scenes:
        intro_title = (
            (script.title.strip() if script is not None and script.title.strip() else "")
            or (blueprint.working_topic.strip() if blueprint is not None and blueprint.working_topic.strip() else "")
        )
        use_intro_card = bool(intro_title) and audio_duration >= 12.0
        intro_dur = (
            SLEEP_INTRO_CARD_DURATION_SEC
            if audio_duration >= 15.0
            else min(SLEEP_INTRO_CARD_DURATION_SEC, max(8.0, audio_duration * 0.55))
        )
        intro_fade = SLEEP_INTRO_CROSSFADE_SEC if use_intro_card else 0.0
        body_target_duration = (
            max(6.0, audio_duration - (intro_dur - intro_fade))
            if use_intro_card
            else audio_duration
        )

        segment_count, seg_dur, fade_d = plan_sleep_segments(
            body_target_duration,
            crossfade_sec=crossfade_sec if crossfade_sec >= 3.0 else DEFAULT_SLEEP_CROSSFADE_SEC,
        )
        log.info(
            "Modo sleep_history: %s%d escenas nocturnas (%.2fs c/u, crossfade=%.2fs, tema=%s, sleep_dim=%.0f-%.0fs).",
            f"placa apertura {intro_dur:.1f}s (xfade {intro_fade:.1f}s) + " if use_intro_card else "",
            segment_count,
            seg_dur,
            fade_d,
            episode_theme,
            sleep_dim_start_sec,
            sleep_dim_end_sec,
        )

        with tempfile.TemporaryDirectory(prefix="sleep_scenes_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            segment_paths: list[Path] = []
            segment_durations_list: list[float] = []

            if use_intro_card:
                first_scene = script.scenes[0] if (script is not None and script.scenes) else None
                first_theme = resolve_sleep_segment_theme(
                    blueprint,
                    segment_index=0,
                    total_segments=segment_count,
                    fallback_theme=episode_theme,
                )
                first_thematic_mode = resolve_sleep_thematic_mode(
                    first_theme,
                    scene=first_scene,
                    blueprint=blueprint,
                    environment_lock=blueprint.environment_lock if blueprint is not None else None,
                    sleep_scene_bible=blueprint.sleep_scene_bible if blueprint is not None else None,
                )
                intro_plate_path = render_sleep_intro_title_plate(
                    tmp_dir / "sleep_intro_title.png",
                    episode_title=intro_title,
                    theme=first_theme,
                    thematic_mode=first_thematic_mode,
                    sleep_scene_bible=blueprint.sleep_scene_bible if blueprint is not None else None,
                    subtitle=(blueprint.era_and_setting if blueprint is not None else None),
                    width=width,
                    height=height,
                )
                intro_seg_out = tmp_dir / "sleep_intro_seg.mp4"
                segment_paths.append(
                    _render_segment_for_rotation(
                        intro_plate_path,
                        intro_seg_out,
                        segment_index=0,
                        duration_sec=intro_dur,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=selected_encoder,
                        zoom_max=1.02,
                        overlay_png=None,
                        allow_hflip=False,
                        subtle_hearth_pulse=False,
                        sleep_thematic_mode=first_thematic_mode,
                        logger=log,
                    )
                )
                segment_durations_list.append(intro_dur)

            # Garantizar que nunca se haga crossfade entre dos segmentos con el mismo visual:
            # si solo hay 1 segmento, se renderiza un clip continuo sin xfade; si hay varios,
            # cada segmento usa una composición nocturna distinta a la inmediatamente anterior
            # y vincula su paleta oscura al tipo de escena (exterior_moon, warm_hearth_interior, dim_bedroom).
            prev_variant_idx: int | None = None
            step_sec = max(1.0, seg_dur - fade_d)
            body_seg_dur = body_target_duration if segment_count == 1 else seg_dur
            for idx in range(segment_count):
                variant_idx = idx % SLEEP_VARIANT_COUNT
                if prev_variant_idx is not None and variant_idx == prev_variant_idx:
                    variant_idx = (variant_idx + 1) % SLEEP_VARIANT_COUNT
                prev_variant_idx = variant_idx

                mid_sec = (intro_dur - intro_fade if use_intro_card else 0.0) + idx * step_sec + body_seg_dur * 0.5
                active_scene = _scene_for_time_window(
                    script,
                    audio_manifest,
                    mid_sec=mid_sec,
                    segment_index=idx,
                    total_segments=segment_count,
                )
                seg_theme = resolve_sleep_segment_theme(
                    blueprint,
                    segment_index=idx,
                    total_segments=segment_count,
                    fallback_theme=episode_theme,
                )
                scene_visual_type = classify_sleep_scene_visual_type(
                    scene=active_scene,
                    blueprint=blueprint,
                    theme=seg_theme,
                    segment_index=idx,
                    total_segments=segment_count,
                )
                thematic_mode = resolve_sleep_thematic_mode(
                    seg_theme,
                    scene=active_scene,
                    blueprint=blueprint,
                    environment_lock=blueprint.environment_lock if blueprint is not None else None,
                    sleep_scene_bible=blueprint.sleep_scene_bible if blueprint is not None else None,
                )
                plate_path = render_sleep_atmosphere_plate(
                    tmp_dir / f"sleep_plate_{idx:03d}.png",
                    theme=seg_theme,
                    scene_index=variant_idx,
                    width=width,
                    height=height,
                    modern_era=modern_era,
                    environment_lock=blueprint.environment_lock if blueprint is not None else None,
                    sleep_scene_bible=blueprint.sleep_scene_bible if blueprint is not None else None,
                    scene_visual_type=scene_visual_type,
                    thematic_mode=thematic_mode,
                    scene_text=active_scene.narration_text if active_scene is not None else None,
                )
                seg_out = tmp_dir / f"sleep_seg_{idx:03d}.mp4"
                segment_paths.append(
                    _render_segment_for_rotation(
                        plate_path,
                        seg_out,
                        segment_index=idx,
                        duration_sec=body_seg_dur,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=selected_encoder,
                        zoom_max=SLEEP_KEN_BURNS_ZOOM_MAX,
                        overlay_png=None,
                        allow_hflip=False,
                        subtle_hearth_pulse=(
                            scene_visual_type == "warm_hearth_interior"
                            and thematic_mode not in {"space_station", "ocean_night", "night_window"}
                        ),
                        sleep_thematic_mode=thematic_mode,
                        logger=log,
                    )
                )
                segment_durations_list.append(body_seg_dur)

            _compose_crossfaded_segments(
                segment_paths,
                audio,
                dst,
                audio_duration=audio_duration,
                segment_duration=body_seg_dur,
                segment_durations=segment_durations_list,
                crossfade_sec=fade_d if (segment_count > 1 or use_intro_card) else 0.0,
                first_crossfade_sec=intro_fade if use_intro_card else None,
                width=width,
                height=height,
                fps=fps,
                encoder=selected_encoder,
                include_audio=include_audio,
                enable_waveform=enable_waveform,
                sleep_dim_params=(sleep_dim_start_sec, sleep_dim_end_sec, sleep_dim_max_opacity),
                logger=log,
            )

        actual_duration = get_media_duration_sec(dst, logger=log)
        return RenderResult(
            output_path=dst,
            duration_sec=actual_duration,
            encoder_used=selected_encoder,
            resolution=f"{width}x{height}",
            fps=fps,
            visual_mode="atmosphere",
            clips_rendered=len(segment_paths),
            clips_skipped=0,
        )

    # ------------------------------------------------------------------
    # Rama 2b: `relatos_nocturnos` — Placa título 00:00–00:05 + fondo atmosférico en movimiento lento
    # ------------------------------------------------------------------
    use_relatos_scenes = (
        channel_mode == "relatos_nocturnos"
        and audio_duration >= 8.0
        and (loop_asset is None or only_synthetic_available)
    )
    if use_relatos_scenes:
        intro_title = (
            (script.title.strip() if script is not None and script.title.strip() else "")
            or (blueprint.working_topic.strip() if blueprint is not None and blueprint.working_topic.strip() else "")
            or "Relato Nocturno"
        )
        location_sub = (
            (
                f"{historical_card.specific_location} · {historical_card.exact_period}"
                if historical_card is not None and historical_card.specific_location and historical_card.exact_period
                else None
            )
            or (blueprint.era_and_setting.strip() if blueprint is not None and blueprint.era_and_setting else None)
            or ""
        )
        intro_dur = min(RELATOS_INTRO_CARD_DURATION_SEC, max(3.0, audio_duration * 0.35))
        intro_fade = min(RELATOS_INTRO_CROSSFADE_SEC, intro_dur * 0.35)
        body_target_duration = max(4.0, audio_duration - (intro_dur - intro_fade))

        seg_target = max(10.0, min(18.0, (doc_segment_min_sec + doc_segment_max_sec) * 0.5))
        body_fade = max(0.6, min(2.0, crossfade_sec if crossfade_sec > 0 else 1.5))
        segment_count = max(1, min(60, math.ceil(body_target_duration / max(6.0, seg_target - body_fade))))
        body_seg_dur = (
            body_target_duration
            if segment_count == 1
            else (body_target_duration + body_fade * (segment_count - 1)) / segment_count
        )
        log.info(
            "Modo relatos_nocturnos: placa apertura %.1fs (xfade %.1fs) + %d escenas atmosféricas (%.2fs c/u, xfade=%.2fs).",
            intro_dur,
            intro_fade,
            segment_count,
            body_seg_dur,
            body_fade,
        )

        with tempfile.TemporaryDirectory(prefix="relatos_scenes_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            segment_paths = []
            segment_durations_list = []

            intro_plate_path = render_relatos_intro_title_plate(
                tmp_dir / "relatos_intro_title.png",
                episode_title=intro_title,
                location_subtitle=location_sub,
                width=width,
                height=height,
            )
            segment_paths.append(
                _render_segment_for_rotation(
                    intro_plate_path,
                    tmp_dir / "relatos_intro_seg.mp4",
                    segment_index=0,
                    duration_sec=intro_dur,
                    width=width,
                    height=height,
                    fps=fps,
                    encoder=selected_encoder,
                    zoom_max=1.025,
                    overlay_png=None,
                    allow_hflip=False,
                    logger=log,
                )
            )
            segment_durations_list.append(intro_dur)

            step_sec = max(1.0, body_seg_dur - body_fade)
            for idx in range(segment_count):
                mid_sec = (intro_dur - intro_fade) + idx * step_sec + body_seg_dur * 0.5
                active_scene = _scene_for_time_window(
                    script,
                    audio_manifest,
                    mid_sec=mid_sec,
                    segment_index=idx,
                    total_segments=segment_count,
                )
                plate_path = render_relatos_atmosphere_plate(
                    tmp_dir / f"relatos_plate_{idx:03d}.png",
                    scene_index=idx,
                    theme=episode_theme,
                    scene_text=active_scene.narration_text if active_scene is not None else "",
                    width=width,
                    height=height,
                )
                segment_paths.append(
                    _render_segment_for_rotation(
                        plate_path,
                        tmp_dir / f"relatos_seg_{idx:03d}.mp4",
                        segment_index=idx + 1,
                        duration_sec=body_seg_dur,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=selected_encoder,
                        zoom_max=1.045,
                        overlay_png=None,
                        allow_hflip=False,
                        logger=log,
                    )
                )
                segment_durations_list.append(body_seg_dur)

            _compose_crossfaded_segments(
                segment_paths,
                audio,
                dst,
                audio_duration=audio_duration,
                segment_duration=body_seg_dur,
                segment_durations=segment_durations_list,
                crossfade_sec=body_fade,
                first_crossfade_sec=intro_fade,
                width=width,
                height=height,
                fps=fps,
                encoder=selected_encoder,
                include_audio=include_audio,
                enable_waveform=enable_waveform,
                logger=log,
            )

        actual_duration = get_media_duration_sec(dst, logger=log)
        return RenderResult(
            output_path=dst,
            duration_sec=actual_duration,
            encoder_used=selected_encoder,
            resolution=f"{width}x{height}",
            fps=fps,
            visual_mode="atmosphere",
            clips_rendered=len(segment_paths),
            clips_skipped=0,
        )

    # ------------------------------------------------------------------
    # Rama 2c-gameplay: `confesiones_venganza` con fondos dinámicos de gameplay (estilo Dastories)
    # ------------------------------------------------------------------
    if channel_mode == "confesiones_venganza":
        gameplay_clips = select_validated_gameplay_background_clips(
            gameplay_backgrounds_dir,
            logger=log,
        )
        if gameplay_clips:
            intro_title = (
                (script.title.strip() if script is not None and script.title.strip() else "")
                or (blueprint.working_topic.strip() if blueprint is not None and blueprint.working_topic.strip() else "")
                or "Confesión de Venganza"
            )
            return render_confesiones_gameplay_video(
                audio,
                dst,
                gameplay_clips=gameplay_clips,
                episode_title=intro_title,
                script=script,
                audio_manifest=audio_manifest,
                audio_duration=audio_duration,
                width=width,
                height=height,
                fps=fps,
                encoder=selected_encoder,
                intro_card_enabled=intro_card_enabled,
                intro_card_theme=intro_card_theme,
                gameplay_crop_margin_pct=gameplay_crop_margin_pct,
                include_audio=include_audio,
                seed=seed,
                logger=log,
            )
        if gameplay_backgrounds_dir:
            log.warning(
                "Modo confesiones_venganza: carpeta de gameplay '%s' vacía o inexistente; "
                "usando fallback seguro de placas oscuras.",
                gameplay_backgrounds_dir,
            )

    # ------------------------------------------------------------------
    # Rama 2c: `confesiones_venganza` — Tarjeta post 00:00–00:06 + fondo dark minimalista + cards de contexto/chat
    # ------------------------------------------------------------------
    use_confesiones_scenes = (
        channel_mode == "confesiones_venganza"
        and audio_duration >= 8.0
        and (loop_asset is None or only_synthetic_available)
    )
    if use_confesiones_scenes:
        intro_title = (
            (script.title.strip() if script is not None and script.title.strip() else "")
            or (blueprint.working_topic.strip() if blueprint is not None and blueprint.working_topic.strip() else "")
            or "Confesión de Venganza"
        )
        hook_end_sec = getattr(audio_manifest, "hook_end_sec", None) if audio_manifest is not None else None
        title_intro_end_ms = getattr(audio_manifest, "title_intro_end_ms", None) if audio_manifest is not None else None
        if isinstance(hook_end_sec, (int, float)) and hook_end_sec > 0:
            intro_dur = min(audio_duration, max(0.8, float(hook_end_sec)))
        elif isinstance(title_intro_end_ms, int) and title_intro_end_ms > 0:
            intro_dur = min(audio_duration, max(0.8, title_intro_end_ms / 1000.0))
        else:
            intro_dur = min(CONFESIONES_INTRO_CARD_DURATION_SEC, max(3.5, audio_duration * 0.38))
        intro_fade = min(CONFESIONES_INTRO_CROSSFADE_SEC, intro_dur * 0.30)
        body_target_duration = max(4.0, audio_duration - (intro_dur - intro_fade))

        seg_target = max(9.0, min(16.0, (doc_segment_min_sec + doc_segment_max_sec) * 0.5))
        body_fade = max(0.5, min(1.2, crossfade_sec if crossfade_sec > 0 else 0.8))
        segment_count = max(1, min(28, math.ceil(body_target_duration / max(5.0, seg_target - body_fade))))
        body_seg_dur = (
            body_target_duration
            if segment_count == 1
            else (body_target_duration + body_fade * (segment_count - 1)) / segment_count
        )
        log.info(
            "Modo confesiones_venganza: tarjeta post %.1fs (xfade %.1fs) + %d escenas dark minimalistas (%.2fs c/u, xfade=%.2fs).",
            intro_dur,
            intro_fade,
            segment_count,
            body_seg_dur,
            body_fade,
        )

        with tempfile.TemporaryDirectory(prefix="confesiones_scenes_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            segment_paths = []
            segment_durations_list = []

            intro_card_path = render_confesiones_intro_card(
                tmp_dir / "confesiones_intro_card.png",
                episode_title=intro_title,
                width=width,
                height=height,
            )
            segment_paths.append(
                _render_segment_for_rotation(
                    intro_card_path,
                    tmp_dir / "confesiones_intro_seg.mp4",
                    segment_index=0,
                    duration_sec=intro_dur,
                    width=width,
                    height=height,
                    fps=fps,
                    encoder=selected_encoder,
                    zoom_max=1.02,
                    overlay_png=None,
                    allow_hflip=False,
                    logger=log,
                )
            )
            segment_durations_list.append(intro_dur)

            step_sec = max(1.0, body_seg_dur - body_fade)
            shown_chat_scene_ids: set[int] = set()
            for idx in range(segment_count):
                mid_sec = (intro_dur - intro_fade) + idx * step_sec + body_seg_dur * 0.5
                active_scene = _scene_for_time_window(
                    script,
                    audio_manifest,
                    mid_sec=mid_sec,
                    segment_index=idx,
                    total_segments=segment_count,
                )
                active_sid = int(active_scene.scene_id) if active_scene is not None else -1
                suppress_chat = active_sid in shown_chat_scene_ids
                if active_sid >= 0:
                    shown_chat_scene_ids.add(active_sid)
                plate_path = render_confesiones_scene_plate(
                    tmp_dir / f"confesiones_plate_{idx:03d}.png",
                    scene_index=idx,
                    scene_text=active_scene.narration_text if active_scene is not None else "",
                    chapter_title=active_scene.chapter_title if active_scene is not None else None,
                    suppress_chat_card=suppress_chat,
                    width=width,
                    height=height,
                )
                segment_paths.append(
                    _render_segment_for_rotation(
                        plate_path,
                        tmp_dir / f"confesiones_seg_{idx:03d}.mp4",
                        segment_index=idx + 1,
                        duration_sec=body_seg_dur,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=selected_encoder,
                        zoom_max=1.035,
                        overlay_png=None,
                        allow_hflip=False,
                        logger=log,
                    )
                )
                segment_durations_list.append(body_seg_dur)

            # Usar `fadeblack` para garantizar fade-out completo del texto anterior antes del fade-in del nuevo (cero solapamiento)
            _compose_crossfaded_segments(
                segment_paths,
                audio,
                dst,
                audio_duration=audio_duration,
                segment_duration=body_seg_dur,
                segment_durations=segment_durations_list,
                crossfade_sec=body_fade,
                first_crossfade_sec=intro_fade,
                xfade_transition="fadeblack",
                width=width,
                height=height,
                fps=fps,
                encoder=selected_encoder,
                include_audio=include_audio,
                enable_waveform=enable_waveform,
                logger=log,
            )

        actual_duration = get_media_duration_sec(dst, logger=log)
        return RenderResult(
            output_path=dst,
            duration_sec=actual_duration,
            encoder_used=selected_encoder,
            resolution=f"{width}x{height}",
            fps=fps,
            visual_mode="atmosphere",
            clips_rendered=len(segment_paths),
            clips_skipped=0,
        )

    # ------------------------------------------------------------------
    # Rama 3: Fallback clásico de loops concatenados (ej. loop_asset explícito o clip < 12s)
    # ------------------------------------------------------------------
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
                    sleep_ken_burns=(channel_mode == "sleep_history"),
                    segment_index=idx,
                )
            )

        sequence = _select_varied_loop_sequence(
            normalized_loops,
            audio_duration + 0.5,
            seed=seed,
            min_recycle_sec=SLEEP_MIN_LOOP_RECYCLE_SEC if channel_mode == "sleep_history" else 0.0,
        )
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

        dim_filters = (
            build_sleep_dim_filter_chain(
                "bg",
                "bgdim",
                width=width,
                height=height,
                fps=fps,
                audio_duration=audio_duration,
                dim_start_sec=sleep_dim_start_sec,
                dim_end_sec=sleep_dim_end_sec,
                max_opacity=sleep_dim_max_opacity,
            )
            if channel_mode == "sleep_history"
            else []
        )

        anti_band = build_anti_banding_filter(
            selected_encoder,
            for_dark_gradients=(channel_mode == "sleep_history"),
            intermediate=False,
        )
        final_fmt = f"{anti_band},format=yuv420p" if anti_band else "format=yuv420p"

        if enable_waveform or dim_filters:
            fc_parts = ["[0:v]vignette=PI/4[bg]"]
            v_cur = "bg"
            if dim_filters:
                fc_parts.extend(dim_filters)
                v_cur = "bgdim"
            if enable_waveform:
                wave_w = max(160, int(width * 0.5))
                wave_h = max(36, int(height * 0.08))
                wave_margin = max(24, int(height * 0.06))
                fc_parts.append(
                    f"[1:a]aformat=channel_layouts=mono,"
                    f"showwaves=s={wave_w}x{wave_h}:mode=cline:rate={fps}:colors=white@0.55[wave]"
                )
                fc_parts.append(
                    f"[{v_cur}][wave]overlay=(W-w)/2:H-h-{wave_margin}:shortest=1,{final_fmt}[v]"
                )
            else:
                fc_parts.append(f"[{v_cur}]{final_fmt}[v]")
            cmd.extend(["-filter_complex", ";".join(fc_parts), "-map", "[v]"])
        else:
            cmd.extend(["-vf", f"vignette=PI/4,{final_fmt}", "-map", "0:v:0"])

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
            cmd.extend(["-c:a", "aac", "-b:a", DEFAULT_AUDIO_BITRATE, "-ar", DEFAULT_AUDIO_SAMPLE_RATE, "-shortest"])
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
