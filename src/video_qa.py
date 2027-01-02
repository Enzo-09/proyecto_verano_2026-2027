"""Verificación visual y técnica automática post-render para videos `.mp4` (< 3 segundos).

Valida cada video generado usando FFmpeg + Pillow/NumPy:
1. Muestreo rápido de 4 frames clave (`t=2s`, `t=15s`, `50%`, `85%`) en una sola invocación FFmpeg.
2. Checks automáticos con umbrales configurables por canal en YAML (`visual.qa`):
   - Anti pantalla negra/vacía (luminancia media, desviación estándar y entropía mínima).
   - Verificación de placa inicial (`t=2s` vs `t=15s` + píxeles de texto en zona central).
   - Verificación de movimiento (`t=15s` vs `50%`, o `85%` en videos ~30s).
   - Verificación de subtítulos burn-in (3 instantes activos del `.srt`/`.ass`, banda inferior).
   - Integridad técnica (`ffprobe`: resolución, FPS, codec, stream de audio + sonoridad `loudnorm`/LUFS).
3. Generación de grilla 2×2 `contact_sheet.jpg` y persistencia de `05_visual_qa.json`.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.media_qa_gate import parse_subtitle_cues
from src.models import (
    ChannelConfig,
    ScriptDocument,
    VideoQAConfig,
    VideoVisualQACheck,
    VideoVisualQAReport,
    VisualQAStatus,
    load_json_model,
    save_json_model,
)
from src.providers.image import parse_resolution
from src.subtitles import CAPTIONS_SRT_FILENAME, SUBTITLES_FILENAME
from src.utils import get_logger, load_effective_channel_config, run_cmd

CONTACT_SHEET_FILENAME = "contact_sheet.jpg"
VISUAL_QA_REPORT_FILENAME = "05_visual_qa.json"

INTRO_CARD_DEFAULT_MODES: frozenset[str] = frozenset(
    {"sleep_history", "relatos_nocturnos", "confesiones_venganza"}
)
DEFAULT_STANDARD_LUFS = -16.0
DEFAULT_SLEEP_LUFS = -18.0
MAX_FULL_LOUDNORM_DURATION_SEC = 900.0
LONG_VIDEO_LOUDNORM_WINDOW_SEC = 180.0

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


@dataclass(slots=True)
class VideoProbeInfo:
    """Metadatos técnicos extraídos vía `ffprobe`."""

    duration_sec: float
    width: int
    height: int
    fps: float
    video_codec: str
    has_video: bool
    has_audio: bool
    audio_codec: str | None = None
    audio_sample_rate: int | None = None


def _parse_rate_fraction(raw: str | None) -> float:
    if not raw or raw in {"0/0", "N/A"}:
        return 0.0
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def probe_video_streams(video_path: str | Path, *, logger: Any = None) -> VideoProbeInfo:
    """Inspecciona resolución, FPS, codecs, duración y streams vía `ffprobe`."""
    log = logger or get_logger(__name__)
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video no encontrado: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    res = run_cmd(cmd, logger=log)
    payload = json.loads(res.stdout or "{}")
    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_raw = fmt.get("duration") or (v_stream or {}).get("duration") or (a_stream or {}).get("duration")
    try:
        duration_sec = float(duration_raw) if duration_raw is not None else 0.0
    except (TypeError, ValueError):
        duration_sec = 0.0

    width = int((v_stream or {}).get("width") or 0)
    height = int((v_stream or {}).get("height") or 0)
    fps = _parse_rate_fraction((v_stream or {}).get("avg_frame_rate"))
    if fps <= 0.0:
        fps = _parse_rate_fraction((v_stream or {}).get("r_frame_rate"))
    video_codec = str((v_stream or {}).get("codec_name") or "").strip().lower()

    audio_codec = str(a_stream.get("codec_name") or "").strip().lower() if a_stream else None
    audio_sr_raw = a_stream.get("sample_rate") if a_stream else None
    try:
        audio_sr = int(audio_sr_raw) if audio_sr_raw is not None else None
    except (TypeError, ValueError):
        audio_sr = None

    return VideoProbeInfo(
        duration_sec=max(0.0, duration_sec),
        width=width,
        height=height,
        fps=fps,
        video_codec=video_codec,
        has_video=v_stream is not None,
        has_audio=a_stream is not None,
        audio_codec=audio_codec,
        audio_sample_rate=audio_sr,
    )


def measure_integrated_lufs(
    video_path: str | Path,
    *,
    duration_sec: float = 0.0,
    logger: Any = None,
) -> float | None:
    """Mide la sonoridad integrada (LUFS) del stream de audio vía FFmpeg `loudnorm`.

    Usa decodificación solo de audio (`-vn -sn -dn`) para mantener la medición muy por debajo
    de 1 segundo. En videos muy largos (> 15 min) muestrea una ventana representativa de 180s
    desde el 20% para garantizar el presupuesto total `< 3s`.
    """
    log = logger or get_logger(__name__)
    path = Path(video_path)

    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if duration_sec > MAX_FULL_LOUDNORM_DURATION_SEC:
        seek_start = max(10.0, duration_sec * 0.20)
        cmd.extend(["-ss", f"{seek_start:.2f}", "-t", f"{LONG_VIDEO_LOUDNORM_WINDOW_SEC:.2f}"])
    cmd.extend(
        [
            "-i",
            str(path),
            "-vn",
            "-sn",
            "-dn",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]
    )
    res = run_cmd(cmd, check=False, logger=log)
    combined = f"{res.stderr or ''}\n{res.stdout or ''}"
    matches = _LOUDNORM_JSON_RE.findall(combined)
    if not matches:
        return None
    try:
        data = json.loads(matches[-1])
        raw_i = str(data.get("input_i", "")).strip().lower()
        if raw_i in {"-inf", "-infinity", "inf", "nan", ""}:
            return float("-inf") if "inf" in raw_i else None
        return float(raw_i)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def compute_key_frame_timestamps(duration_sec: float) -> list[tuple[str, str, float]]:
    """Calcula los 4 instantes clave: `t=2s` (intro), `t=15s`, `t=50%`, `t=85%`."""
    safe_dur = max(0.0, float(duration_sec))
    max_t = max(0.0, safe_dur - 0.1)

    t_intro = 2.0 if safe_dur >= 6.0 else safe_dur * 0.15
    t_early = 15.0 if safe_dur >= 18.0 else safe_dur * 0.35
    t_mid = safe_dur * 0.50
    t_late = safe_dur * 0.85

    def _clamp(t: float) -> float:
        return round(min(max(0.0, t), max_t), 3)

    return [
        ("intro", f"t={_clamp(t_intro):.1f}s (Intro)", _clamp(t_intro)),
        ("early", f"t={_clamp(t_early):.1f}s", _clamp(t_early)),
        ("mid", f"50% ({_clamp(t_mid):.1f}s)", _clamp(t_mid)),
        ("late", f"85% ({_clamp(t_late):.1f}s)", _clamp(t_late)),
    ]


def extract_frames_fast(
    video_path: str | Path,
    timestamps: list[tuple[str, float]],
    tmp_dir: Path,
    *,
    logger: Any = None,
) -> dict[str, Image.Image]:
    """Extrae todos los frames pedidos en una sola invocación FFmpeg usando input seeking (`-ss` antes de `-i`)."""
    log = logger or get_logger(__name__)
    if not timestamps:
        return {}

    path = Path(video_path)
    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    out_paths: list[tuple[str, float, Path]] = []

    for idx, (key, ts) in enumerate(timestamps):
        out_file = tmp_dir / f"frame_{idx:02d}_{key}.bmp"
        cmd.extend(["-ss", f"{max(0.0, ts):.3f}", "-i", str(path)])
        out_paths.append((key, ts, out_file))

    for idx, (_, _, out_file) in enumerate(out_paths):
        cmd.extend(["-map", f"{idx}:v:0", "-frames:v", "1", str(out_file)])

    run_cmd(cmd, check=False, logger=log)

    frames: dict[str, Image.Image] = {}
    for key, ts, out_file in out_paths:
        if not out_file.is_file() or out_file.stat().st_size == 0:
            # Reintento ligero retrocediendo 0.5s si el timestamp cayó justo en EOF
            retry_ts = max(0.0, ts - 0.5)
            retry_cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{retry_ts:.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                str(out_file),
            ]
            run_cmd(retry_cmd, check=False, logger=log)
        if out_file.is_file() and out_file.stat().st_size > 0:
            with Image.open(out_file) as img:
                frames[key] = img.convert("RGB")
    return frames


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )


def compute_frame_luma_stats(img: Image.Image) -> dict[str, float]:
    """Calcula luminancia media, desviación estándar y entropía de Shannon (bits) de un frame."""
    rgb = np.asarray(img, dtype=np.uint8)
    luma = _rgb_to_luma(rgb)
    mean_luma = float(np.mean(luma))
    std_luma = float(np.std(luma))

    hist = np.bincount(np.clip(luma, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total > 0.0:
        probs = hist[hist > 0] / total
        entropy = max(0.0, float(-np.sum(probs * np.log2(probs))))
    else:
        entropy = 0.0

    return {
        "mean_luma": round(mean_luma, 3),
        "std_luma": round(std_luma, 3),
        "entropy": round(entropy, 3),
    }


def compute_frame_diff_metrics(img_a: Image.Image, img_b: Image.Image) -> tuple[float, float]:
    """Devuelve `(mean_abs_diff, psnr_db)` entre dos frames RGB."""
    if img_a.size != img_b.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
    arr_a = np.asarray(img_a, dtype=np.float32)
    arr_b = np.asarray(img_b, dtype=np.float32)
    diff = arr_a - arr_b
    mean_abs_diff = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    psnr = 100.0 if mse <= 1e-9 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    return round(mean_abs_diff, 3), round(psnr, 2)


def compute_center_text_metrics(img: Image.Image) -> dict[str, float]:
    """Analiza la zona central (`y=20..80%`, `x=15..85%`) de un frame para detectar texto legible de intro card."""
    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.20), max(int(h * 0.20) + 1, int(h * 0.80))
    x0, x1 = int(w * 0.15), max(int(w * 0.15) + 1, int(w * 0.85))
    full_luma = _rgb_to_luma(rgb)
    center = full_luma[y0:y1, x0:x1]

    frame_median = float(np.median(full_luma))
    bright_thresh = max(frame_median + 22.0, 38.0)
    center_std = float(np.std(center))
    bright_ratio = float(np.mean(center > bright_thresh))

    gx = np.abs(np.diff(center, axis=1))
    gy = np.abs(np.diff(center, axis=0))
    edge_mean = float(0.5 * (np.mean(gx) if gx.size else 0.0) + 0.5 * (np.mean(gy) if gy.size else 0.0))

    return {
        "center_std": round(center_std, 3),
        "center_bright_ratio": round(bright_ratio, 5),
        "center_edge_mean": round(edge_mean, 3),
    }


def compute_subtitle_band_metrics(
    img: Image.Image,
    *,
    top_ratio: float = 0.72,
    bottom_ratio: float = 0.98,
) -> dict[str, float]:
    """Mide contraste y píxeles brillantes de subtítulos en la banda inferior del frame."""
    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    y0 = max(0, min(h - 1, int(h * top_ratio)))
    y1 = max(y0 + 1, min(h, int(h * bottom_ratio)))
    x0 = max(0, min(w - 1, int(w * 0.10)))
    x1 = max(x0 + 1, min(w, int(w * 0.90)))

    band = _rgb_to_luma(rgb[y0:y1, x0:x1])
    band_median = float(np.median(band))
    band_std = float(np.std(band))
    bright_thresh = max(band_median + 45.0, 140.0)
    bright_ratio = float(np.mean(band > bright_thresh))

    gx = np.abs(np.diff(band, axis=1))
    gy = np.abs(np.diff(band, axis=0))
    edge_mean = float(0.5 * (np.mean(gx) if gx.size else 0.0) + 0.5 * (np.mean(gy) if gy.size else 0.0))

    return {
        "band_std": round(band_std, 3),
        "band_bright_ratio": round(bright_ratio, 5),
        "band_edge_mean": round(edge_mean, 3),
    }


def select_active_subtitle_timestamps(
    subtitle_path: str | Path,
    duration_sec: float,
    *,
    count: int = 3,
) -> list[float]:
    """Selecciona hasta `count` instantes bien espaciados donde el `.srt`/`.ass` tiene texto activo."""
    path = Path(subtitle_path)
    if not path.is_file() or path.stat().st_size == 0:
        return []
    try:
        cues = parse_subtitle_cues(path)
    except Exception:
        return []

    valid_midpoints: list[float] = []
    max_t = max(0.0, duration_sec - 0.15)
    for cue in cues:
        text = " ".join(ln for ln in cue.lines if ln.strip()).strip()
        if not text:
            continue
        start_s = cue.start_ms / 1000.0
        end_s = cue.end_ms / 1000.0
        if end_s <= start_s or start_s >= max_t:
            continue
        mid_s = min(max_t, (start_s + min(end_s, duration_sec)) * 0.5)
        if mid_s >= 0.0:
            valid_midpoints.append(round(mid_s, 3))

    if not valid_midpoints:
        return []
    if len(valid_midpoints) <= count:
        return valid_midpoints

    ratios = [0.20, 0.50, 0.80] if count == 3 else [i / float(count + 1) for i in range(1, count + 1)]
    chosen: list[float] = []
    seen: set[int] = set()
    for r in ratios:
        idx = min(len(valid_midpoints) - 1, max(0, int(round(r * (len(valid_midpoints) - 1)))))
        while idx in seen and idx + 1 < len(valid_midpoints):
            idx += 1
        seen.add(idx)
        chosen.append(valid_midpoints[idx])
    return chosen


def _load_contact_sheet_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_contact_sheet(
    tiles: list[tuple[str, Image.Image, dict[str, float]]],
    output_path: str | Path,
    *,
    title: str,
    status: VisualQAStatus,
    subtitle_line: str = "",
) -> Path:
    """Genera una grilla 2×2 `contact_sheet.jpg` (1280×780) con barra de resumen y métricas por frame."""
    tile_w, tile_h = 640, 360
    header_h = 60
    canvas = Image.new("RGB", (tile_w * 2, header_h + tile_h * 2), color=(14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_contact_sheet_font(20)
    font_sub = _load_contact_sheet_font(14)
    font_badge = _load_contact_sheet_font(18)

    badge_colors = {
        "PASS": ((22, 163, 74), (255, 255, 255)),
        "WARN": ((217, 119, 6), (255, 255, 255)),
        "FAIL": ((220, 38, 38), (255, 255, 255)),
    }
    bg_col, fg_col = badge_colors.get(status, ((100, 116, 139), (255, 255, 255)))

    # Header
    draw.rectangle([(0, 0), (tile_w * 2, header_h)], fill=(15, 23, 42))
    draw.rounded_rectangle([(16, 12), (112, 48)], radius=6, fill=bg_col)
    draw.text((34, 19), status, fill=fg_col, font=font_badge)
    draw.text((128, 10), title[:95], fill=(241, 245, 249), font=font_title)
    if subtitle_line:
        draw.text((128, 36), subtitle_line[:130], fill=(148, 163, 184), font=font_sub)

    positions = [
        (0, header_h),
        (tile_w, header_h),
        (0, header_h + tile_h),
        (tile_w, header_h + tile_h),
    ]

    for idx, pos in enumerate(positions):
        px, py = pos
        if idx < len(tiles):
            label, img, stats = tiles[idx]
            resized = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(resized, (px, py))

            # Banda oscura inferior por tile
            bar_h = 30
            draw.rectangle([(px, py + tile_h - bar_h), (px + tile_w, py + tile_h)], fill=(9, 13, 20))
            stat_txt = (
                f"{label}  |  luma={stats.get('mean_luma', 0.0):.1f}  "
                f"std={stats.get('std_luma', 0.0):.1f}  ent={stats.get('entropy', 0.0):.2f}"
            )
            draw.text((px + 10, py + tile_h - bar_h + 7), stat_txt, fill=(226, 232, 240), font=font_sub)
        else:
            draw.rectangle([(px, py), (px + tile_w, py + tile_h)], fill=(24, 24, 27))
            draw.text((px + 20, py + tile_h // 2), "Frame no disponible", fill=(161, 161, 170), font=font_sub)

    # Líneas divisorias sutiles
    draw.line([(tile_w, header_h), (tile_w, header_h + tile_h * 2)], fill=(51, 65, 85), width=2)
    draw.line([(0, header_h + tile_h), (tile_w * 2, header_h + tile_h)], fill=(51, 65, 85), width=2)

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp.jpg", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        canvas.save(tmp_path, format="JPEG", quality=88, optimize=True)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst


def _auto_resolve_channel_from_video_dir(
    video_path: Path,
    *,
    channels_dir: str | Path = "channels",
) -> ChannelConfig | None:
    """Intenta resolver el `ChannelConfig` si el video vive dentro de una carpeta de job `runs/{job_id}/`."""
    job_dir = video_path.parent
    job_cfg_path = job_dir / "00_job_config.json"
    if job_cfg_path.is_file():
        try:
            cfg, _ = load_effective_channel_config(job_dir, "demo_en", channels_dir=channels_dir)
            return cfg
        except Exception:
            pass
    script_path = job_dir / "02_script.json"
    if script_path.is_file():
        try:
            script = load_json_model(ScriptDocument, script_path)
            cfg, _ = load_effective_channel_config(job_dir, script.channel_id, channels_dir=channels_dir)
            return cfg
        except Exception:
            pass
    return None


def _resolve_subtitle_candidate(video_path: Path, srt_path: str | Path | None) -> Path | None:
    if srt_path is not None:
        candidate = Path(srt_path)
        return candidate if candidate.is_file() else None
    parent = video_path.parent
    for name in (CAPTIONS_SRT_FILENAME, f"{video_path.stem}.srt", SUBTITLES_FILENAME):
        cand = parent / name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _aggregate_status(checks: list[VideoVisualQACheck]) -> VisualQAStatus:
    if any(c.status == "FAIL" for c in checks):
        return "FAIL"
    if any(c.status == "WARN" for c in checks):
        return "WARN"
    return "PASS"


def verify_video_visual_qa(
    video_path: str | Path,
    *,
    channel_cfg: ChannelConfig | None = None,
    srt_path: str | Path | None = None,
    contact_sheet_path: str | Path | None = None,
    report_path: str | Path | None = None,
    expect_intro_card: bool | None = None,
    expect_subtitles: bool | None = None,
    test_mode: bool = False,
    channels_dir: str | Path = "channels",
    logger: Any = None,
) -> VideoVisualQAReport:
    """Ejecuta la verificación visual y técnica completa sobre cualquier `.mp4` en < 3 segundos."""
    started_at = time.monotonic()
    log = logger or get_logger(__name__)
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Archivo de video no encontrado: {vpath}")

    resolved_cfg = channel_cfg or _auto_resolve_channel_from_video_dir(vpath, channels_dir=channels_dir)
    qa_cfg: VideoQAConfig = resolved_cfg.visual.qa if resolved_cfg is not None else VideoQAConfig()
    channel_mode = resolved_cfg.channel_mode if resolved_cfg is not None else None

    if expect_intro_card is not None:
        should_check_intro = expect_intro_card
    elif qa_cfg.expect_intro_card is not None:
        should_check_intro = qa_cfg.expect_intro_card
    else:
        should_check_intro = channel_mode in INTRO_CARD_DEFAULT_MODES

    if expect_subtitles is not None:
        should_check_subs = expect_subtitles
    elif resolved_cfg is not None:
        should_check_subs = resolved_cfg.visual.should_burn_subtitles
    else:
        should_check_subs = False

    # 1. Integridad técnica básica vía ffprobe
    probe = probe_video_streams(vpath, logger=log)

    # 2. Calcular instantes clave + subtítulos activos y extraer todos los frames en 1 sola llamada FFmpeg
    key_specs = compute_key_frame_timestamps(probe.duration_sec)
    extract_jobs: list[tuple[str, float]] = [(k, ts) for k, _, ts in key_specs]

    resolved_sub_file = _resolve_subtitle_candidate(vpath, srt_path)
    sub_timestamps: list[float] = []
    if should_check_subs and resolved_sub_file is not None:
        sub_timestamps = select_active_subtitle_timestamps(resolved_sub_file, probe.duration_sec, count=3)
        for s_idx, s_ts in enumerate(sub_timestamps):
            extract_jobs.append((f"sub_{s_idx}", s_ts))

    with tempfile.TemporaryDirectory(prefix="yt_video_qa_") as tmp_str:
        frames = extract_frames_fast(vpath, extract_jobs, Path(tmp_str), logger=log)

    # 3. Medición integrada de sonoridad (LUFS) vía loudnorm
    measured_lufs: float | None = None
    if probe.has_audio:
        measured_lufs = measure_integrated_lufs(vpath, duration_sec=probe.duration_sec, logger=log)

    checks: list[VideoVisualQACheck] = []

    # Estadísticas de luminancia/entropía de los 4 frames clave
    key_stats: dict[str, dict[str, float]] = {}
    for key, _, _ in key_specs:
        if key in frames:
            key_stats[key] = compute_frame_luma_stats(frames[key])

    # -----------------------------------------------------------------------
    # Check 1: Anti pantalla negra/vacía (sobre frames de contenido: t=15s, 50%, 85%)
    # -----------------------------------------------------------------------
    content_keys = ["early", "mid", "late"]
    missing_content = [k for k in content_keys if k not in key_stats]
    if missing_content:
        checks.append(
            VideoVisualQACheck(
                name="black_or_empty_frames",
                status="FAIL",
                summary=f"No se pudieron extraer frames de contenido: {', '.join(missing_content)}.",
                metrics={"missing": missing_content},
            )
        )
    else:
        black_fails: list[str] = []
        texture_warns: list[str] = []
        per_frame_metrics: dict[str, dict[str, float]] = {}
        for k in content_keys:
            st = key_stats[k]
            per_frame_metrics[k] = st
            low_luma = st["mean_luma"] < qa_cfg.min_mean_luma
            low_std = st["std_luma"] < qa_cfg.min_std_luma
            low_ent = st["entropy"] < qa_cfg.min_entropy
            if low_luma or (low_std and low_ent):
                black_fails.append(
                    f"{k}(luma={st['mean_luma']:.1f},std={st['std_luma']:.1f},ent={st['entropy']:.2f})"
                )
            elif low_std or low_ent:
                texture_warns.append(
                    f"{k}(luma={st['mean_luma']:.1f},std={st['std_luma']:.1f},ent={st['entropy']:.2f})"
                )

        if black_fails:
            checks.append(
                VideoVisualQACheck(
                    name="black_or_empty_frames",
                    status="FAIL",
                    summary="Fondo negro o plano/vacío detectado en: " + ", ".join(black_fails),
                    metrics=per_frame_metrics,
                )
            )
        elif texture_warns:
            checks.append(
                VideoVisualQACheck(
                    name="black_or_empty_frames",
                    status="WARN",
                    summary="Textura/variación visual baja en: " + ", ".join(texture_warns),
                    metrics=per_frame_metrics,
                )
            )
        else:
            min_l = min(per_frame_metrics[k]["mean_luma"] for k in content_keys)
            min_s = min(per_frame_metrics[k]["std_luma"] for k in content_keys)
            min_e = min(per_frame_metrics[k]["entropy"] for k in content_keys)
            checks.append(
                VideoVisualQACheck(
                    name="black_or_empty_frames",
                    status="PASS",
                    summary=f"Contenido visual válido (mín luma={min_l:.1f}, std={min_s:.1f}, entropía={min_e:.2f}).",
                    metrics=per_frame_metrics,
                )
            )

    # -----------------------------------------------------------------------
    # Check 2: Verificación de placa inicial (t=2s vs t=15s + texto central)
    # -----------------------------------------------------------------------
    if not should_check_intro:
        checks.append(
            VideoVisualQACheck(
                name="intro_card",
                status="PASS",
                summary="Placa inicial no requerida para este canal.",
                metrics={"required": False},
            )
        )
    elif "intro" not in frames or "early" not in frames:
        checks.append(
            VideoVisualQACheck(
                name="intro_card",
                status="FAIL",
                summary="Faltan frames t=2s o t=15s para verificar la placa inicial.",
                metrics={"required": True},
            )
        )
    else:
        diff_intro, psnr_intro = compute_frame_diff_metrics(frames["intro"], frames["early"])
        center_m = compute_center_text_metrics(frames["intro"])
        differs_ok = (diff_intro >= qa_cfg.intro_min_mean_diff) or (psnr_intro <= qa_cfg.intro_max_psnr)
        text_ok = (
            center_m["center_std"] >= qa_cfg.intro_center_min_std
            or center_m["center_bright_ratio"] >= qa_cfg.intro_center_min_bright_ratio
        )
        intro_metrics = {
            "required": True,
            "mean_abs_diff_vs_15s": diff_intro,
            "psnr_vs_15s": psnr_intro,
            **center_m,
        }
        if differs_ok and text_ok:
            checks.append(
                VideoVisualQACheck(
                    name="intro_card",
                    status="PASS",
                    summary=(
                        f"Placa inicial detectada (diff={diff_intro:.1f}, PSNR={psnr_intro:.1f}dB, "
                        f"centro std={center_m['center_std']:.1f})."
                    ),
                    metrics=intro_metrics,
                )
            )
        else:
            reasons: list[str] = []
            if not differs_ok:
                reasons.append(f"t=2s casi idéntico a t=15s (diff={diff_intro:.1f}, PSNR={psnr_intro:.1f}dB)")
            if not text_ok:
                reasons.append(
                    f"sin texto legible en zona central (std={center_m['center_std']:.1f}, "
                    f"bright={center_m['center_bright_ratio']:.4f})"
                )
            checks.append(
                VideoVisualQACheck(
                    name="intro_card",
                    status="FAIL",
                    summary="Placa inicial ausente o ilegible: " + "; ".join(reasons),
                    metrics=intro_metrics,
                )
            )

    # -----------------------------------------------------------------------
    # Check 3: Verificación de movimiento (t=15s vs 50%, o 85% si t=15s ≈ 50%)
    # -----------------------------------------------------------------------
    t_early_val = key_specs[1][2]
    t_mid_val = key_specs[2][2]
    motion_target_key = "mid" if abs(t_mid_val - t_early_val) >= 1.5 else "late"
    motion_target_label = "t=50%" if motion_target_key == "mid" else "t=85%"

    if "early" not in frames or motion_target_key not in frames:
        checks.append(
            VideoVisualQACheck(
                name="motion",
                status="FAIL",
                summary=f"Faltan frames t=15s o {motion_target_label} para verificar movimiento.",
                metrics={},
            )
        )
    else:
        diff_motion, psnr_motion = compute_frame_diff_metrics(frames["early"], frames[motion_target_key])
        motion_ok = (diff_motion >= qa_cfg.motion_min_mean_diff) or (psnr_motion <= qa_cfg.motion_max_psnr)
        motion_metrics = {
            "compared_pair": f"early_vs_{motion_target_key}",
            "mean_abs_diff": diff_motion,
            "psnr_db": psnr_motion,
        }
        if motion_ok:
            checks.append(
                VideoVisualQACheck(
                    name="motion",
                    status="PASS",
                    summary=(
                        f"Movimiento confirmado entre t=15s y {motion_target_label} "
                        f"(diff={diff_motion:.2f}, PSNR={psnr_motion:.1f}dB)."
                    ),
                    metrics=motion_metrics,
                )
            )
        else:
            checks.append(
                VideoVisualQACheck(
                    name="motion",
                    status="FAIL",
                    summary=(
                        f"Video congelado o sin movimiento entre t=15s y {motion_target_label} "
                        f"(diff={diff_motion:.2f}, PSNR={psnr_motion:.1f}dB)."
                    ),
                    metrics=motion_metrics,
                )
            )

    # -----------------------------------------------------------------------
    # Check 4: Verificación de subtítulos burn-in (3 instantes activos del .srt)
    # -----------------------------------------------------------------------
    if not should_check_subs:
        checks.append(
            VideoVisualQACheck(
                name="subtitles",
                status="PASS",
                summary="Subtítulos burn-in desactivados para este canal.",
                metrics={"required": False},
            )
        )
    elif resolved_sub_file is None or not sub_timestamps:
        checks.append(
            VideoVisualQACheck(
                name="subtitles",
                status="FAIL",
                summary="Subtítulos burn-in habilitados pero no se encontró `.srt`/`.ass` con cues activos.",
                metrics={"required": True, "subtitle_file": str(resolved_sub_file) if resolved_sub_file else None},
            )
        )
    else:
        active_hits = 0
        sub_samples_metrics: list[dict[str, Any]] = []
        for s_idx, s_ts in enumerate(sub_timestamps):
            f_key = f"sub_{s_idx}"
            if f_key not in frames:
                continue
            bm = compute_subtitle_band_metrics(
                frames[f_key],
                top_ratio=qa_cfg.subtitle_band_top_ratio,
                bottom_ratio=qa_cfg.subtitle_band_bottom_ratio,
            )
            has_text = (
                bm["band_std"] >= qa_cfg.subtitle_min_contrast_std
                or bm["band_bright_ratio"] >= qa_cfg.subtitle_min_bright_ratio
            )
            if has_text:
                active_hits += 1
            sub_samples_metrics.append({"timestamp_sec": s_ts, "detected": has_text, **bm})

        total_sampled = len(sub_samples_metrics)
        sub_metrics = {
            "required": True,
            "subtitle_file": str(resolved_sub_file),
            "detected_count": active_hits,
            "sampled_count": total_sampled,
            "samples": sub_samples_metrics,
        }
        if total_sampled == 0 or active_hits == 0:
            checks.append(
                VideoVisualQACheck(
                    name="subtitles",
                    status="FAIL",
                    summary=f"Sin actividad de subtítulos en banda inferior (0/{total_sampled} instantes activos).",
                    metrics=sub_metrics,
                )
            )
        elif active_hits < max(1, total_sampled - 1):
            checks.append(
                VideoVisualQACheck(
                    name="subtitles",
                    status="WARN",
                    summary=f"Actividad parcial de subtítulos ({active_hits}/{total_sampled} instantes activos).",
                    metrics=sub_metrics,
                )
            )
        else:
            checks.append(
                VideoVisualQACheck(
                    name="subtitles",
                    status="PASS",
                    summary=f"Subtítulos burn-in visibles en banda inferior ({active_hits}/{total_sampled} instantes).",
                    metrics=sub_metrics,
                )
            )

    # -----------------------------------------------------------------------
    # Check 5: Integridad técnica (resolución, FPS, codec, audio y LUFS)
    # -----------------------------------------------------------------------
    tech_fails: list[str] = []
    tech_warns: list[str] = []

    if not probe.has_video or probe.width <= 0 or probe.height <= 0:
        tech_fails.append("stream de video ausente o resolución inválida")
    if not probe.has_audio:
        tech_fails.append("stream de audio ausente")

    if resolved_cfg is not None:
        exp_w, exp_h = parse_resolution(resolved_cfg.visual.resolution)
        if probe.width != exp_w or probe.height != exp_h:
            tech_fails.append(f"resolución {probe.width}x{probe.height} != {exp_w}x{exp_h}")
        exp_fps = float(resolved_cfg.visual.fps)
        if abs(probe.fps - exp_fps) > qa_cfg.fps_tolerance:
            tech_fails.append(f"FPS {probe.fps:.2f} fuera de {exp_fps:.0f}±{qa_cfg.fps_tolerance:.1f}")
    else:
        if probe.fps <= 0.0:
            tech_fails.append("FPS inválido (0)")

    expected_codec = qa_cfg.expected_video_codec.strip().lower()
    if probe.video_codec and expected_codec and probe.video_codec != expected_codec:
        tech_fails.append(f"codec `{probe.video_codec}` != `{expected_codec}`")

    if qa_cfg.expected_lufs is not None:
        target_lufs = qa_cfg.expected_lufs
    elif channel_mode == "sleep_history":
        target_lufs = DEFAULT_SLEEP_LUFS
    else:
        target_lufs = DEFAULT_STANDARD_LUFS
    lufs_tol = qa_cfg.lufs_tolerance

    lufs_value_for_json: float | None = None
    if probe.has_audio:
        if measured_lufs is None:
            tech_warns.append("no se pudo medir LUFS con loudnorm")
        elif math.isinf(measured_lufs):
            if test_mode:
                tech_warns.append("audio en silencio absoluto (-inf LUFS en test_mode)")
            else:
                tech_fails.append("audio en silencio absoluto (-inf LUFS)")
        else:
            lufs_value_for_json = round(measured_lufs, 2)
            if abs(measured_lufs - target_lufs) > lufs_tol:
                tech_fails.append(
                    f"sonoridad {measured_lufs:.1f} LUFS fuera de {target_lufs:.1f}±{lufs_tol:.1f} LUFS"
                )

    tech_metrics = {
        "resolution": f"{probe.width}x{probe.height}",
        "fps": round(probe.fps, 2),
        "video_codec": probe.video_codec,
        "has_audio": probe.has_audio,
        "audio_codec": probe.audio_codec,
        "audio_sample_rate": probe.audio_sample_rate,
        "lufs_integrated": lufs_value_for_json,
        "expected_lufs": target_lufs,
        "lufs_tolerance": lufs_tol,
    }
    if tech_fails:
        checks.append(
            VideoVisualQACheck(
                name="technical_integrity",
                status="FAIL",
                summary="Integridad técnica fallida: " + "; ".join(tech_fails),
                metrics=tech_metrics,
            )
        )
    elif tech_warns:
        checks.append(
            VideoVisualQACheck(
                name="technical_integrity",
                status="WARN",
                summary="Integridad técnica con advertencias: " + "; ".join(tech_warns),
                metrics=tech_metrics,
            )
        )
    else:
        lufs_str = f"{lufs_value_for_json:.1f} LUFS" if lufs_value_for_json is not None else "N/A"
        checks.append(
            VideoVisualQACheck(
                name="technical_integrity",
                status="PASS",
                summary=(
                    f"{probe.width}x{probe.height} @ {probe.fps:.1f}fps ({probe.video_codec}), "
                    f"audio {probe.audio_codec or 'ok'}, {lufs_str}."
                ),
                metrics=tech_metrics,
            )
        )

    overall_status = _aggregate_status(checks)
    elapsed_sec = round(time.monotonic() - started_at, 3)

    # 4. Generar grilla contact_sheet.jpg (si se solicitó ruta o por defecto junto al video)
    final_contact_sheet: Path | None = None
    target_sheet = Path(contact_sheet_path) if contact_sheet_path is not None else vpath.parent / CONTACT_SHEET_FILENAME
    tiles: list[tuple[str, Image.Image, dict[str, float]]] = []
    for key, label, _ in key_specs:
        if key in frames:
            tiles.append((label, frames[key], key_stats.get(key, {})))

    if tiles:
        lufs_hdr = f"{lufs_value_for_json:.1f} LUFS" if lufs_value_for_json is not None else "LUFS N/A"
        ch_label = resolved_cfg.channel_id if resolved_cfg is not None else vpath.stem
        final_contact_sheet = render_contact_sheet(
            tiles,
            target_sheet,
            title=f"{ch_label} — {vpath.name}",
            status=overall_status,
            subtitle_line=(
                f"{probe.width}x{probe.height} @ {probe.fps:.1f}fps ({probe.video_codec}) | "
                f"{probe.duration_sec:.1f}s | {lufs_hdr} | QA {elapsed_sec:.2f}s"
            ),
        )

    report = VideoVisualQAReport(
        video_path=str(vpath),
        channel_id=resolved_cfg.channel_id if resolved_cfg is not None else None,
        channel_mode=channel_mode,
        status=overall_status,
        duration_sec=round(probe.duration_sec, 3),
        elapsed_sec=elapsed_sec,
        sampled_timestamps_sec=[ts for _, _, ts in key_specs],
        contact_sheet_path=str(final_contact_sheet) if final_contact_sheet is not None else None,
        checks=checks,
    )

    if report_path is not None:
        save_json_model(report, report_path)

    log.info(
        "Visual QA [%s] en %.2fs para `%s` (contact_sheet=%s).",
        report.status,
        report.elapsed_sec,
        vpath.name,
        report.contact_sheet_path or "-",
    )
    for chk in checks:
        if chk.status == "FAIL":
            log.error("  [FAIL] %s: %s", chk.name, chk.summary)
        elif chk.status == "WARN":
            log.warning("  [WARN] %s: %s", chk.name, chk.summary)
        else:
            log.info("  [PASS] %s: %s", chk.name, chk.summary)

    return report


_PRE_PUBLISH_DANGLING_TAIL_RE = re.compile(
    r"(?:\.\.\.|…|\b(?:de|del|en|el|la|los|las|al|por|para|con|of|in|on|at|to|for|with|the|a|an))\s*$",
    re.IGNORECASE,
)
_PRE_PUBLISH_INTERNAL_CHAPTER_RE = re.compile(
    r"^(?:(?:1\d{3}|20\d{2})\s*[:–—-]\s*)?"
    r"(?:compound\s+record|archive\s+record|evidence\s+file|case\s+file|scene|section|block|segment)\s*(?:#|no\.?\s*)?\d*\b",
    re.IGNORECASE,
)


def run_pre_publish_visual_text_qa(
    *,
    rendered_texts: Sequence[str] = (),
    quote_card_texts: Sequence[str] = (),
    evidence_card_texts: Sequence[str] = (),
    chapter_titles: Sequence[str] = (),
    thumbnail_eyebrow: str | None = None,
    thumbnail_hook: str | None = None,
) -> dict[str, Any]:
    """Chequeo automático Pre-Publish QA visual sobre textos renderizados en placas, tarjetas, miniaturas y capítulos.

    Falla rápido (`passed=False`) si detecta:
    - `truncated_or_dangling_text`: strings truncados (`...`) o terminados en preposición/artículo (`Verano de`).
    - `duplicate_card_text`: repetición exacta de texto en más de 1 tarjeta de cita o ficha de evidencia.
    - `internal_chapter_placeholder`: placeholders o nombres internos filtrados en capítulos (`Compound Record`, `Scene `, `Section `).
    """
    issues_by_rule: dict[str, list[str]] = {
        "truncated_or_dangling_text": [],
        "duplicate_card_text": [],
        "internal_chapter_placeholder": [],
    }

    # 1. Textos truncados o terminados en preposición/artículo colgante
    all_visible_texts: list[tuple[str, str]] = [(f"plate[{i + 1}]", t) for i, t in enumerate(rendered_texts) if t and t.strip()]
    if thumbnail_eyebrow and thumbnail_eyebrow.strip():
        all_visible_texts.append(("thumbnail_eyebrow", thumbnail_eyebrow))
    if thumbnail_hook and thumbnail_hook.strip():
        all_visible_texts.append(("thumbnail_hook", thumbnail_hook))

    for source_lbl, raw_txt in all_visible_texts:
        cleaned = " ".join(raw_txt.strip().split())
        if _PRE_PUBLISH_DANGLING_TAIL_RE.search(cleaned):
            issues_by_rule["truncated_or_dangling_text"].append(
                f"{source_lbl}: texto truncado o terminado en preposición/artículo ({cleaned!r})."
            )

    # 2. Repetición exacta de texto en > 1 quote card o ficha de evidencia
    def _check_dups(label: str, items: Sequence[str]) -> None:
        seen: dict[str, int] = {}
        for raw in items:
            norm = " ".join((raw or "").strip().split()).casefold()
            if not norm:
                continue
            seen[norm] = seen.get(norm, 0) + 1
            if seen[norm] == 2:
                issues_by_rule["duplicate_card_text"].append(
                    f"{label}: texto repetido exactamente en más de 1 tarjeta ({raw.strip()!r})."
                )

    _check_dups("quote_card", quote_card_texts)
    _check_dups("evidence_card", evidence_card_texts)

    # 3. Placeholders o nombres internos filtrados en capítulos
    for idx, raw_ch in enumerate(chapter_titles, start=1):
        ch = " ".join((raw_ch or "").strip().split())
        if not ch:
            continue
        if _PRE_PUBLISH_INTERNAL_CHAPTER_RE.match(ch):
            issues_by_rule["internal_chapter_placeholder"].append(
                f"chapter[{idx}]: nombre interno/placeholder filtrado ({ch!r})."
            )

    grouped_non_empty = {rule: msgs for rule, msgs in issues_by_rule.items() if msgs}
    total_issues = sum(len(msgs) for msgs in grouped_non_empty.values())
    return {
        "passed": total_issues == 0,
        "status": "PASS" if total_issues == 0 else "FAIL",
        "total_issues": total_issues,
        "issues_by_rule": grouped_non_empty,
    }
