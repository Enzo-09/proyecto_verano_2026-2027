"""Motor de audio (Etapa 02): silencios, fades, concatenación, mezcla ambiente y normalización.

Todas las invocaciones a `ffmpeg` y `ffprobe` se ejecutan mediante `run_cmd()`
de `src/utils.py` para garantizar el logging literal previo a la ejecución.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models import Scene, SceneTiming
from src.providers.tts import (
    TTS_CHANNELS,
    TTS_CODEC,
    TTS_SAMPLE_RATE,
    TTSProvider,
    get_audio_duration_sec,
)
from src.utils import get_logger, run_cmd

VOICE_CLEAN_FILENAME = "03_voice_clean.wav"
MASTER_AUDIO_FILENAME = "03_master.wav"
DEFAULT_AMBIENT_DIR = Path("assets/music")
DEFAULT_DEMO_AMBIENT_FILENAME = "demo_ambient.wav"

DEFAULT_FADE_MS = 8
DEFAULT_TARGET_LUFS = -14.0
DEFAULT_TARGET_LRA = 11.0
DEFAULT_TARGET_TP = -1.5
DEFAULT_AMBIENT_DB = -24.0
DEFAULT_AMBIENT_FADE_SEC = 2.0
DEFAULT_DUCKING_ATTACK_MS = 30.0
DEFAULT_DUCKING_RELEASE_MS = 500.0
DEFAULT_DUCKING_THRESHOLD = 0.02
DEFAULT_DUCKING_RATIO = 6.0
DEFAULT_LIMITER_CEILING = 0.89125  # -1.0 dBFS

_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)
_EBUR128_INTEGRATED_RE = re.compile(r"Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", re.DOTALL)
_EBUR128_TRUE_PEAK_RE = re.compile(r"True peak:\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", re.DOTALL)


@dataclass(slots=True)
class SceneAudioClip:
    """Clip WAV sintetizado correspondiente a una escena y su pausa posterior."""

    scene_id: int
    wav_path: Path
    pause_after_ms: int = 0


@dataclass(slots=True)
class MasterResult:
    """Resultado de la masterización hacia `03_master.wav`."""

    master_wav: Path
    duration_sec: float
    lufs_measured: float
    ambient_used: Path | None


def generate_silence_wav(
    duration_ms: int,
    output_wav: str | Path,
    *,
    sample_rate: int = TTS_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
    logger: Any = None,
) -> Path:
    """Genera un archivo WAV de silencio exacto en milisegundos usando FFmpeg `anullsrc`."""
    if duration_ms <= 0:
        raise ValueError("`duration_ms` debe ser mayor a 0.")

    log = logger or get_logger(__name__)
    target = Path(output_wav)
    target.parent.mkdir(parents=True, exist_ok=True)
    channel_layout = "mono" if channels == 1 else "stereo"
    duration_sec = duration_ms / 1000.0

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={sample_rate}:cl={channel_layout}",
        "-t",
        f"{duration_sec:.6f}",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        TTS_CODEC,
        str(target),
    ]
    run_cmd(cmd, logger=log)
    return target


def apply_edge_fades(
    input_wav: str | Path,
    output_wav: str | Path,
    *,
    fade_ms: int = DEFAULT_FADE_MS,
    logger: Any = None,
) -> Path:
    """Aplica micro fade-in y fade-out (5–10 ms) en los bordes del clip para evitar clicks."""
    if fade_ms < 0:
        raise ValueError("`fade_ms` no puede ser negativo.")

    log = logger or get_logger(__name__)
    src = Path(input_wav)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    duration_sec = get_audio_duration_sec(src, logger=log)
    fade_sec = min(fade_ms / 1000.0, duration_sec / 2.0)

    if fade_sec <= 0:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ar",
            str(TTS_SAMPLE_RATE),
            "-ac",
            str(TTS_CHANNELS),
            "-c:a",
            TTS_CODEC,
            str(dst),
        ]
    else:
        fade_out_start = max(0.0, duration_sec - fade_sec)
        af = f"afade=t=in:st=0:d={fade_sec:.6f},afade=t=out:st={fade_out_start:.6f}:d={fade_sec:.6f}"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-af",
            af,
            "-ar",
            str(TTS_SAMPLE_RATE),
            "-ac",
            str(TTS_CHANNELS),
            "-c:a",
            TTS_CODEC,
            str(dst),
        ]
    run_cmd(cmd, logger=log)
    return dst


def synthesize_script_scenes(
    scenes: list[Scene],
    tts: TTSProvider,
    voice: str,
    output_dir: str | Path,
    *,
    speed: float = 1.0,
    force: bool = False,
    logger: Any = None,
) -> list[SceneAudioClip]:
    """Sintetiza cada escena con `tts` y devuelve la lista de clips en orden.

    Si `force=False` y `scene_XXX.wav` ya existe con tamaño > 0 y duración > 0
    según `ffprobe`, se reutiliza sin volver a invocar al TTS.
    """
    if not scenes:
        raise ValueError("`scenes` no puede estar vacía.")

    log = logger or get_logger(__name__)
    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    clips: list[SceneAudioClip] = []

    for scene in scenes:
        clip_path = dest_dir / f"scene_{scene.scene_id:03d}.wav"
        reuse = False
        if not force and clip_path.is_file() and clip_path.stat().st_size > 0:
            try:
                get_audio_duration_sec(clip_path, logger=log)
                reuse = True
            except Exception as exc:
                log.warning("Escena %d: clip existente inválido (%s); se regenerará.", scene.scene_id, exc)

        if reuse:
            log.info("Escena %d: reutilizando clip existente `%s`.", scene.scene_id, clip_path.name)
        else:
            tts.synthesize(scene.narration_text, voice, clip_path, speed=speed)

        clips.append(
            SceneAudioClip(
                scene_id=scene.scene_id,
                wav_path=clip_path,
                pause_after_ms=scene.pause_after_ms,
            )
        )
    return clips


def concat_scene_clips(
    clips: list[SceneAudioClip],
    output_wav: str | Path,
    *,
    fade_ms: int = DEFAULT_FADE_MS,
    logger: Any = None,
) -> tuple[list[SceneTiming], float]:
    """Concatena clips de escena con fades y silencios en `03_voice_clean.wav`.

    Devuelve `(scene_timings, total_duration_sec)`.
    """
    if not clips:
        raise ValueError("`clips` no puede estar vacía.")

    log = logger or get_logger(__name__)
    target = Path(output_wav)
    target.parent.mkdir(parents=True, exist_ok=True)

    timings: list[SceneTiming] = []
    ordered_parts: list[Path] = []
    cursor_sec = 0.0
    prev_end_ms = 0

    with tempfile.TemporaryDirectory(prefix="voice_clean_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx, clip in enumerate(clips):
            if clip.pause_after_ms < 0:
                raise ValueError(f"Escena {clip.scene_id}: `pause_after_ms` no puede ser negativo.")

            faded_path = tmp_dir / f"clip_{idx:03d}.wav"
            apply_edge_fades(clip.wav_path, faded_path, fade_ms=fade_ms, logger=log)
            clip_dur = get_audio_duration_sec(faded_path, logger=log)

            start_ms = max(prev_end_ms, round(cursor_sec * 1000))
            end_ms = max(start_ms + 1, round((cursor_sec + clip_dur) * 1000))
            timings.append(SceneTiming(scene_id=clip.scene_id, start_ms=start_ms, end_ms=end_ms))

            ordered_parts.append(faded_path)
            cursor_sec += clip_dur
            prev_end_ms = end_ms

            if clip.pause_after_ms > 0:
                silence_path = tmp_dir / f"silence_{idx:03d}.wav"
                generate_silence_wav(clip.pause_after_ms, silence_path, logger=log)
                silence_dur = get_audio_duration_sec(silence_path, logger=log)
                ordered_parts.append(silence_path)
                cursor_sec += silence_dur

        list_file = tmp_dir / "concat_list.txt"
        lines = [
            f"file '{str(part.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for part in ordered_parts
        ]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-ar",
            str(TTS_SAMPLE_RATE),
            "-ac",
            str(TTS_CHANNELS),
            "-c:a",
            TTS_CODEC,
            str(target),
        ]
        run_cmd(cmd, logger=log)

    total_duration = get_audio_duration_sec(target, logger=log)
    return timings, total_duration


def _parse_loudnorm_stats(stderr: str) -> dict[str, str] | None:
    matches = _LOUDNORM_JSON_RE.findall(stderr)
    if not matches:
        return None
    try:
        data = json.loads(matches[-1])
    except json.JSONDecodeError:
        return None
    return {str(k): str(v) for k, v in data.items()}


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _measure_loudness(
    wav_path: Path,
    *,
    target_lufs: float,
    target_lra: float = DEFAULT_TARGET_LRA,
    target_tp: float = DEFAULT_TARGET_TP,
    logger: Any = None,
) -> dict[str, str] | None:
    af = f"loudnorm=I={target_lufs}:LRA={target_lra}:TP={target_tp}:print_format=json"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(wav_path),
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    result = run_cmd(cmd, logger=logger)
    return _parse_loudnorm_stats(result.stderr)


def _normalize_voice_wav(
    input_wav: Path,
    output_wav: Path,
    *,
    target_lufs: float,
    two_pass: bool,
    logger: Any = None,
) -> float:
    """Normaliza la voz a `target_lufs` y devuelve el LUFS medido (`<= 0.0`)."""
    log = logger or get_logger(__name__)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, str] | None = None
    if two_pass:
        stats = _measure_loudness(input_wav, target_lufs=target_lufs, logger=log)

    input_i = _safe_float(stats.get("input_i")) if stats else None
    input_lra = _safe_float(stats.get("input_lra")) if stats else None
    input_tp = _safe_float(stats.get("input_tp")) if stats else None
    input_thresh = _safe_float(stats.get("input_thresh")) if stats else None
    target_offset = _safe_float(stats.get("target_offset")) if stats else None

    if two_pass and None not in (input_i, input_lra, input_tp, input_thresh, target_offset):
        assert stats is not None
        af = (
            f"loudnorm=I={target_lufs}:LRA={DEFAULT_TARGET_LRA}:TP={DEFAULT_TARGET_TP}:"
            f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
            f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:linear=true:print_format=json"
        )
    else:
        af = f"loudnorm=I={target_lufs}:LRA={DEFAULT_TARGET_LRA}:TP={DEFAULT_TARGET_TP}:print_format=json"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_wav),
        "-af",
        af,
        "-ar",
        str(TTS_SAMPLE_RATE),
        "-ac",
        str(TTS_CHANNELS),
        "-c:a",
        TTS_CODEC,
        str(output_wav),
    ]
    result = run_cmd(cmd, logger=log)
    out_stats = _parse_loudnorm_stats(result.stderr)
    output_i = _safe_float(out_stats.get("output_i")) if out_stats else None
    measured = output_i if output_i is not None else (input_i if input_i is not None else target_lufs)
    return min(0.0, round(measured, 2))


def _resolve_ambient_path(ambient_track: str | Path | None, ambient_dir: Path) -> Path | None:
    if ambient_track is None:
        return None
    raw = str(ambient_track).strip()
    if not raw:
        return None

    direct = Path(raw)
    if direct.is_file():
        return direct

    in_dir = ambient_dir / raw
    if in_dir.is_file():
        return in_dir

    return None


def measure_ebur128(
    audio_path: str | Path,
    *,
    logger: Any = None,
) -> tuple[float | None, float | None]:
    """Mide Integrated LUFS y True Peak (dBFS) usando `ffmpeg -af ebur128=peak=true`."""
    log = logger or get_logger(__name__)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(audio_path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    result = run_cmd(cmd, logger=log)
    integrated_match = _EBUR128_INTEGRATED_RE.search(result.stderr)
    peak_match = _EBUR128_TRUE_PEAK_RE.search(result.stderr)
    integrated = _safe_float(integrated_match.group(1)) if integrated_match else None
    true_peak = _safe_float(peak_match.group(1)) if peak_match else None
    return integrated, true_peak


def build_master_mix_filter(
    *,
    voice_duration: float,
    music_gain_db: float,
    fade_sec: float,
    enable_ducking: bool = True,
    ducking_attack_ms: float = DEFAULT_DUCKING_ATTACK_MS,
    ducking_release_ms: float = DEFAULT_DUCKING_RELEASE_MS,
    ducking_threshold: float = DEFAULT_DUCKING_THRESHOLD,
    ducking_ratio: float = DEFAULT_DUCKING_RATIO,
    limiter_ceiling: float = DEFAULT_LIMITER_CEILING,
    sample_rate: int = TTS_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
) -> str:
    """Construye el grafo de filtros FFmpeg para mezclar voz + música con ducking y limitador."""
    channel_layout = "mono" if channels == 1 else "stereo"
    clamped_fade = min(max(0.0, fade_sec), voice_duration / 2.0)
    fade_out_start = max(0.0, voice_duration - clamped_fade)
    amb_chain = (
        f"[1:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
        f"atrim=0:{voice_duration:.6f},asetpts=PTS-STARTPTS,"
        f"volume={music_gain_db}dB,"
        f"afade=t=in:st=0:d={clamped_fade:.6f},"
        f"afade=t=out:st={fade_out_start:.6f}:d={clamped_fade:.6f}[amb_bed];"
    )
    limiter = f"alimiter=limit={limiter_ceiling}:attack=5:release=50:level=false"
    if enable_ducking:
        return (
            f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
            f"asplit=2[voice_mix][voice_sc];"
            f"{amb_chain}"
            f"[amb_bed][voice_sc]sidechaincompress="
            f"threshold={ducking_threshold}:ratio={ducking_ratio}:"
            f"attack={ducking_attack_ms}:release={ducking_release_ms}:makeup=1:knee=3[amb_ducked];"
            f"[voice_mix][amb_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"{limiter}[out]"
        )
    return (
        f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout}[voice_mix];"
        f"{amb_chain}"
        f"[voice_mix][amb_bed]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
        f"{limiter}[out]"
    )


def master_audio(
    voice_clean_wav: str | Path,
    output_master_wav: str | Path,
    *,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    target_voice_lufs: float | None = None,
    ambient_track: str | Path | None = None,
    ambient_db: float = DEFAULT_AMBIENT_DB,
    music_gain_db_under_voice: float | None = None,
    enable_ducking: bool = True,
    ducking_attack_ms: float = DEFAULT_DUCKING_ATTACK_MS,
    ducking_release_ms: float = DEFAULT_DUCKING_RELEASE_MS,
    ambient_dir: str | Path = DEFAULT_AMBIENT_DIR,
    ambient_fade_sec: float = DEFAULT_AMBIENT_FADE_SEC,
    two_pass: bool = True,
    logger: Any = None,
) -> MasterResult:
    """Normaliza la voz y, si existe pista ambiente, la mezcla con ducking y limitador hacia `03_master.wav`."""
    effective_voice_lufs = target_voice_lufs if target_voice_lufs is not None else target_lufs
    effective_music_db = music_gain_db_under_voice if music_gain_db_under_voice is not None else ambient_db

    if effective_voice_lufs > 0.0:
        raise ValueError("`target_lufs`/`target_voice_lufs` debe ser menor o igual a 0.0.")
    if effective_music_db > 0.0:
        raise ValueError("`ambient_db`/`music_gain_db_under_voice` debe ser menor o igual a 0.0.")

    log = logger or get_logger(__name__)
    voice_path = Path(voice_clean_wav)
    if not voice_path.is_file():
        raise FileNotFoundError(f"Archivo de voz no encontrado: {voice_path}")

    master_path = Path(output_master_wav)
    master_path.parent.mkdir(parents=True, exist_ok=True)
    amb_dir = Path(ambient_dir)

    with tempfile.TemporaryDirectory(prefix="audio_master_") as tmp_dir_str:
        normalized_wav = Path(tmp_dir_str) / "voice_normalized.wav"
        lufs_measured = _normalize_voice_wav(
            voice_path,
            normalized_wav,
            target_lufs=effective_voice_lufs,
            two_pass=two_pass,
            logger=log,
        )

        ambient_path = _resolve_ambient_path(ambient_track, amb_dir)
        if ambient_path is None:
            if ambient_track:
                log.warning(
                    "Pista ambiente `%s` no encontrada en `%s`; se usará la voz normalizada como `%s`.",
                    ambient_track,
                    amb_dir,
                    master_path.name,
                )
            else:
                log.warning(
                    "No hay pista ambiente configurada; se usará la voz normalizada como `%s`.",
                    master_path.name,
                )
            shutil.copy2(normalized_wav, master_path)
            duration_sec = get_audio_duration_sec(master_path, logger=log)
            return MasterResult(
                master_wav=master_path,
                duration_sec=duration_sec,
                lufs_measured=lufs_measured,
                ambient_used=None,
            )

        voice_duration = get_audio_duration_sec(normalized_wav, logger=log)
        filter_complex = build_master_mix_filter(
            voice_duration=voice_duration,
            music_gain_db=effective_music_db,
            fade_sec=ambient_fade_sec,
            enable_ducking=enable_ducking,
            ducking_attack_ms=ducking_attack_ms,
            ducking_release_ms=ducking_release_ms,
        )

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(normalized_wav),
            "-stream_loop",
            "-1",
            "-i",
            str(ambient_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-t",
            f"{voice_duration:.6f}",
            "-ar",
            str(TTS_SAMPLE_RATE),
            "-ac",
            str(TTS_CHANNELS),
            "-c:a",
            TTS_CODEC,
            str(master_path),
        ]
        run_cmd(cmd, logger=log)
        duration_sec = get_audio_duration_sec(master_path, logger=log)
        measured_final, _ = measure_ebur128(master_path, logger=log)
        final_lufs = min(0.0, round(measured_final, 2)) if measured_final is not None else lufs_measured
        return MasterResult(
            master_wav=master_path,
            duration_sec=duration_sec,
            lufs_measured=final_lufs,
            ambient_used=ambient_path,
        )


def ensure_demo_ambient(
    music_dir: str | Path = DEFAULT_AMBIENT_DIR,
    *,
    filename: str = DEFAULT_DEMO_AMBIENT_FILENAME,
    duration_sec: float = 5.0,
    color: str = "pink",
    amplitude: float = 0.08,
    logger: Any = None,
) -> Path | None:
    """Genera un WAV de ruido suave en `music_dir` con FFmpeg `anoisesrc` si la carpeta está vacía.

    Si ya existe algún archivo de audio en `music_dir`, no genera nada y devuelve `None`.
    """
    if color not in {"white", "pink", "brown", "blue", "violet", "velvet"}:
        raise ValueError(f"Color de ruido inválido: {color!r}")
    if duration_sec <= 0:
        raise ValueError("`duration_sec` debe ser mayor a 0.")

    log = logger or get_logger(__name__)
    target_dir = Path(music_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    existing = [p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS]
    if existing:
        log.info("Carpeta `%s` ya contiene audio (%d archivo(s)); se omite generación de demo.", target_dir, len(existing))
        return None

    output_wav = target_dir / filename
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anoisesrc=d={duration_sec:.3f}:c={color}:r={TTS_SAMPLE_RATE}:a={amplitude}",
        "-ar",
        str(TTS_SAMPLE_RATE),
        "-ac",
        str(TTS_CHANNELS),
        "-c:a",
        TTS_CODEC,
        str(output_wav),
    ]
    run_cmd(cmd, logger=log)
    return output_wav


if __name__ == "__main__":
    generated = ensure_demo_ambient()
    if generated is not None:
        print(f"Generado: {generated}")
