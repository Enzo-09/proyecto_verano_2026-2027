"""Gates determinísticos de calidad post-TTS (Audio QA) y post-Whisper/pre-render (Subtitles QA)."""

from __future__ import annotations

import math
import re
import shutil
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.models import AudioManifest, ChannelConfig, Scene, ScriptDocument
from src.providers.tts import TTS_CODEC, TTS_SAMPLE_RATE
from src.subtitles import normalize_subtitle_file
from src.tts_text_normalizer import detect_markdown_syntax
from src.utils import get_logger, run_cmd

# Rangos ideales de velocidad de habla (WPM) por perfil de canal (fuera de rango -> WARNING)
CHANNEL_WPM_BOUNDS: dict[str, tuple[float, float]] = {
    "sleep_history": (100.0, 155.0),
    "relatos_nocturnos": (95.0, 150.0),
    "archive_documentary": (135.0, 175.0),
    "confesiones_venganza": (135.0, 175.0),
}
DEFAULT_WPM_BOUNDS: tuple[float, float] = (100.0, 175.0)

# Rangos críticos de WPM por perfil de canal (solo HARD_FAIL ante audio corrupto, mudo o acelerado)
DEFAULT_CRITICAL_WPM_BOUNDS: tuple[float, float] = (65.0, 225.0)
CHANNEL_CRITICAL_WPM_BOUNDS: dict[str, tuple[float, float]] = {
    "sleep_history": DEFAULT_CRITICAL_WPM_BOUNDS,
    "relatos_nocturnos": DEFAULT_CRITICAL_WPM_BOUNDS,
    "archive_documentary": DEFAULT_CRITICAL_WPM_BOUNDS,
    "confesiones_venganza": DEFAULT_CRITICAL_WPM_BOUNDS,
}

# Pausas controladas dejadas al recortar silencios muertos por perfil de canal (segundos)
CHANNEL_CONTROLLED_SILENCE_SEC: dict[str, float] = {
    "sleep_history": 0.35,
    "relatos_nocturnos": 0.25,
    "archive_documentary": 0.25,
    "confesiones_venganza": 0.18,
}

DEFAULT_MAX_PEAK_DBFS = -1.0
DEFAULT_HARD_CLIP_PEAK_DBFS = -0.1
DEFAULT_SAFE_PEAK_CEILING_DBFS = -1.5
DEFAULT_CLIPPED_SAMPLE_THRESHOLD = 0.999
DEFAULT_MIN_CONSECUTIVE_CLIPPED_SAMPLES = 25
DEFAULT_MAX_CLIPPED_SAMPLE_RATIO = 0.005  # 0.5% del total de muestras del clip
DEFAULT_MAX_INTERNAL_SILENCE_SEC = 1.8
DEFAULT_SILENCE_THRESHOLD_DB = -45.0
DEFAULT_SUBTITLE_MAX_LINES = 2
DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE = 42
DEFAULT_SUBTITLE_WARN_MAX_CHARS_PER_LINE = 54
DEFAULT_SUBTITLE_HARD_MAX_CHARS_PER_LINE = 65
DEFAULT_SUBTITLE_MAX_SPEECH_GAP_SEC = 2.5
DEFAULT_ACTIVE_AUDIO_THRESHOLD_DBFS = -35.0

_SUB_NOISE_TAG_RE = re.compile(
    r"\[(?:music|m[uú]sica|applause|aplausos|laughter|risas|silence|silencio|inaudible|blank_audio|sound|sfx)[^\]]*\]"
    r"|\((?:music|m[uú]sica|applause|laughter|silence)\)"
    r"|<unk>|\ufffd",
    re.IGNORECASE,
)
_SUB_FORBIDDEN_PUNCT_RE = re.compile(r"[;—]")
_SUB_BROKEN_MARKUP_RE = re.compile(
    r"(?:(?<!\\)[{}])|(?:</?[a-zA-Z][^>]*$)|(?:^[^<]*</[a-zA-Z]+>)"
)
_SRT_RAW_ASS_TAG_RE = re.compile(r"\{\\[a-zA-Z]+[^}]*\}")
_ASS_OVERRIDE_TAG_RE = re.compile(r"\{[^}]*\}")
_ASS_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")
_SRT_TIME_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})$")


class AudioQAGateError(RuntimeError):
    """Error lanzado cuando un segmento de audio falla el Audio QA Gate."""


class SubtitlesQAGateError(RuntimeError):
    """Error lanzado cuando los subtítulos fallan el Subtitles QA Gate pre-render."""


@dataclass(slots=True)
class SceneAudioQAResult:
    """Métricas de QA medidas sobre un segmento de audio de escena."""

    scene_id: int
    wav_path: str
    duration_sec: float
    word_count: int
    wpm: float
    peak_dbfs: float
    trimmed_silence: bool = False
    peak_normalized: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AudioQAReport:
    """Resultado agregado del Audio QA Gate."""

    scenes: list[SceneAudioQAResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


@dataclass(slots=True)
class SubtitleCue:
    """Cue individual parseado de un archivo `.ass` o `.srt`."""

    index: int
    start_ms: int
    end_ms: int
    lines: list[str]


@dataclass(slots=True)
class SubtitleQAReport:
    """Resultado agregado del Subtitles QA Gate."""

    subtitle_files: list[str] = field(default_factory=list)
    cue_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


# ---------------------------------------------------------------------------
# Lectura y análisis PCM WAV (pico dBFS, RMS por intervalo, silencios)
# ---------------------------------------------------------------------------


def _read_wav_pcm_normalized(wav_path: Path) -> tuple[np.ndarray, int]:
    """Lee un WAV PCM 16/32-bit en float32 normalizado `[-1.0, 1.0]` mono + sample_rate."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        if sample_rate <= 0 or n_frames <= 0:
            return np.zeros(0, dtype=np.float32), max(1, sample_rate)
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Ancho de muestra WAV no soportado: {sampwidth} bytes en {wav_path}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sample_rate


def measure_wav_stats(wav_path: str | Path) -> tuple[float, float, float]:
    """Devuelve `(duration_sec, peak_dbfs, rms_dbfs)` de un archivo WAV PCM."""
    path = Path(wav_path)
    if not path.is_file() or path.stat().st_size <= 44:
        raise ValueError(f"WAV inexistente o vacío: {path}")
    samples, sr = _read_wav_pcm_normalized(path)
    if samples.size == 0:
        raise ValueError(f"WAV sin frames de audio: {path}")
    duration_sec = float(samples.size) / float(sr)
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak_dbfs = 20.0 * math.log10(peak) if peak > 1e-12 else -120.0
    rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-12 else -120.0
    return duration_sec, peak_dbfs, rms_dbfs


def measure_wav_segment_rms_dbfs(
    wav_path: str | Path,
    start_sec: float,
    end_sec: float,
) -> float:
    """Mide el nivel RMS en dBFS del segmento `[start_sec, end_sec]` de un archivo WAV."""
    path = Path(wav_path)
    if not path.is_file() or path.stat().st_size <= 44:
        return -120.0
    try:
        samples, sr = _read_wav_pcm_normalized(path)
    except Exception:
        return -120.0
    if samples.size == 0:
        return -120.0
    i0 = max(0, min(samples.size, int(round(start_sec * sr))))
    i1 = max(i0, min(samples.size, int(round(end_sec * sr))))
    if i1 <= i0:
        return -120.0
    seg = samples[i0:i1]
    rms = float(np.sqrt(np.mean(seg * seg)))
    return 20.0 * math.log10(rms) if rms > 1e-12 else -120.0


def _detect_silence_anomalies_in_samples(
    samples: np.ndarray,
    sr: int,
    *,
    max_internal_silence_sec: float = DEFAULT_MAX_INTERNAL_SILENCE_SEC,
    max_edge_silence_sec: float = 0.65,
    threshold_db: float = DEFAULT_SILENCE_THRESHOLD_DB,
) -> tuple[bool, float, float, float]:
    """Detecta silencios largos en inicio, interior o final del clip.

    Devuelve `(needs_trim, leading_sec, max_internal_sec, trailing_sec)`.
    """
    if samples.size == 0 or sr <= 0:
        return False, 0.0, 0.0, 0.0

    frame_len = max(1, int(sr * 0.02))  # ventanas de 20 ms
    n_frames = samples.size // frame_len
    if n_frames <= 0:
        return False, 0.0, 0.0, 0.0

    framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms_per_frame = np.sqrt(np.mean(framed * framed, axis=1))
    threshold_lin = 10.0 ** (threshold_db / 20.0)
    is_silent = rms_per_frame < threshold_lin

    if np.all(is_silent):
        total = float(n_frames * frame_len) / float(sr)
        return False, total, total, total

    active_indices = np.flatnonzero(~is_silent)
    first_active = int(active_indices[0])
    last_active = int(active_indices[-1])

    leading_sec = (first_active * frame_len) / float(sr)
    trailing_sec = ((n_frames - 1 - last_active) * frame_len) / float(sr)

    # Mayor racha silenciosa interna entre first_active y last_active
    max_internal_frames = 0
    current_run = 0
    for silent_flag in is_silent[first_active : last_active + 1]:
        if silent_flag:
            current_run += 1
            if current_run > max_internal_frames:
                max_internal_frames = current_run
        else:
            current_run = 0
    max_internal_sec = (max_internal_frames * frame_len) / float(sr)

    needs_trim = (
        leading_sec > max_edge_silence_sec
        or trailing_sec > max_edge_silence_sec
        or max_internal_sec > max_internal_silence_sec
    )
    return needs_trim, leading_sec, max_internal_sec, trailing_sec


def trim_scene_clip_silences(
    wav_path: str | Path,
    *,
    channel_mode: str = "archive_documentary",
    max_internal_silence_sec: float = DEFAULT_MAX_INTERNAL_SILENCE_SEC,
    max_edge_silence_sec: float = 0.65,
    threshold_db: float = DEFAULT_SILENCE_THRESHOLD_DB,
    logger: Any = None,
) -> bool:
    """Detecta silencios internos > 1.8s o bloques mudos en inicio/fin de escena y los recorta vía FFmpeg.

    Deja pausas controladas según el perfil del canal. Devuelve `True` si se aplicó recorte.
    """
    log = logger or get_logger(__name__)
    src = Path(wav_path)
    if not src.is_file() or src.stat().st_size <= 44:
        return False

    try:
        samples, sr = _read_wav_pcm_normalized(src)
    except Exception:
        return False

    duration_sec = float(samples.size) / float(sr) if sr > 0 else 0.0
    if duration_sec < 0.8:
        return False

    needs_trim, lead_s, max_int_s, trail_s = _detect_silence_anomalies_in_samples(
        samples,
        sr,
        max_internal_silence_sec=max_internal_silence_sec,
        max_edge_silence_sec=max_edge_silence_sec,
        threshold_db=threshold_db,
    )
    if not needs_trim:
        return False

    controlled_pause = CHANNEL_CONTROLLED_SILENCE_SEC.get(channel_mode, 0.25)
    edge_keep = min(0.15, controlled_pause * 0.6)
    tmp_out = src.with_name(f".{src.stem}.{uuid.uuid4().hex}.qatrim.wav")

    # Recortar silencio inicial, silencios internos > max_internal_silence_sec y silencio final (via areverse)
    af = (
        f"silenceremove=start_periods=1:start_duration=0.05:start_threshold={threshold_db:.1f}dB:start_silence={edge_keep:.2f},"
        f"silenceremove=stop_periods=-1:stop_duration={max_internal_silence_sec:.2f}:stop_threshold={threshold_db:.1f}dB:stop_silence={controlled_pause:.2f},"
        f"areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold={threshold_db:.1f}dB:start_silence={edge_keep:.2f},areverse"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-af",
        af,
        "-ar",
        str(TTS_SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        TTS_CODEC,
        str(tmp_out),
    ]
    log.info(
        "Audio QA: recortando silencios en `%s` (inicio=%.2fs, interno_max=%.2fs, fin=%.2fs -> pausa=%.2fs).",
        src.name,
        lead_s,
        max_int_s,
        trail_s,
        controlled_pause,
    )
    try:
        run_cmd(cmd, logger=log)
        if tmp_out.is_file() and tmp_out.stat().st_size > 44:
            tmp_out.replace(src)
            return True
        return False
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)


def count_max_consecutive_clipped_samples(
    samples: np.ndarray,
    *,
    threshold: float = DEFAULT_CLIPPED_SAMPLE_THRESHOLD,
) -> int:
    """Cuenta la racha máxima de muestras consecutivas en saturación digital (`|x| >= threshold`)."""
    if samples.size == 0:
        return 0
    clipped = np.abs(samples) >= threshold
    if not np.any(clipped):
        return 0
    padded = np.concatenate(([False], clipped, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    if starts.size == 0 or ends.size == 0:
        return 0
    return int(np.max(ends - starts))


def compute_clipped_sample_ratio(
    samples: np.ndarray,
    *,
    threshold: float = DEFAULT_CLIPPED_SAMPLE_THRESHOLD,
) -> float:
    """Devuelve la proporción [0.0, 1.0] de muestras saturadas (`|x| >= threshold`)."""
    if samples.size == 0:
        return 0.0
    clipped_count = int(np.count_nonzero(np.abs(samples) >= threshold))
    return float(clipped_count) / float(samples.size)


def measure_wav_clipping_details(
    wav_path: str | Path,
    *,
    clipped_sample_threshold: float = DEFAULT_CLIPPED_SAMPLE_THRESHOLD,
) -> tuple[float, float, float, int, float]:
    """Devuelve `(duration_sec, peak_dbfs, rms_dbfs, max_consecutive_clipped_samples, clipped_ratio)`."""
    path = Path(wav_path)
    if not path.is_file() or path.stat().st_size <= 44:
        raise ValueError(f"WAV inexistente o vacío: {path}")
    samples, sr = _read_wav_pcm_normalized(path)
    if samples.size == 0:
        raise ValueError(f"WAV sin frames de audio: {path}")
    duration_sec = float(samples.size) / float(sr)
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak_dbfs = 20.0 * math.log10(peak) if peak > 1e-12 else -120.0
    rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-12 else -120.0
    max_consec_clipped = count_max_consecutive_clipped_samples(
        samples,
        threshold=clipped_sample_threshold,
    )
    clipped_ratio = compute_clipped_sample_ratio(
        samples,
        threshold=clipped_sample_threshold,
    )
    return duration_sec, peak_dbfs, rms_dbfs, max_consec_clipped, clipped_ratio


def measure_wav_clipping_stats(
    wav_path: str | Path,
    *,
    clipped_sample_threshold: float = DEFAULT_CLIPPED_SAMPLE_THRESHOLD,
) -> tuple[float, float, float, int]:
    """Devuelve `(duration_sec, peak_dbfs, rms_dbfs, max_consecutive_clipped_samples)` de un WAV PCM."""
    dur, peak_dbfs, rms_dbfs, max_consec_clipped, _ = measure_wav_clipping_details(
        wav_path,
        clipped_sample_threshold=clipped_sample_threshold,
    )
    return dur, peak_dbfs, rms_dbfs, max_consec_clipped


def normalize_wav_peak_ceiling(
    wav_path: str | Path,
    *,
    target_ceiling_dbfs: float = DEFAULT_SAFE_PEAK_CEILING_DBFS,
    skip_if_consecutive_clipped: bool = False,
    min_consecutive_clipped_samples: int = DEFAULT_MIN_CONSECUTIVE_CLIPPED_SAMPLES,
    max_clipped_sample_ratio: float = DEFAULT_MAX_CLIPPED_SAMPLE_RATIO,
    logger: Any = None,
) -> tuple[bool, float, float]:
    """Aplica normalización de ganancia + `alimiter` seguro (`level=disabled`, techo `-1.5 dBFS`) si el pico supera el techo.

    Devuelve `(was_normalized, peak_before_dbfs, peak_after_dbfs)`.
    Si el archivo no existe, está corrupto o ya cumple `peak <= target_ceiling_dbfs`, no lo modifica.
    Cuando `skip_if_consecutive_clipped=True`, solo omite la normalización ante distorsión severa
    (`>= min_consecutive_clipped_samples` o `> max_clipped_sample_ratio`) para que el Audio QA Gate la reporte.
    """
    log = logger or get_logger(__name__)
    src = Path(wav_path)
    if not src.is_file() or src.stat().st_size <= 44:
        return False, -120.0, -120.0

    try:
        _, peak_before, _, max_consec_clipped, clipped_ratio = measure_wav_clipping_details(src)
    except Exception:
        return False, -120.0, -120.0

    if skip_if_consecutive_clipped and (
        max_consec_clipped >= min_consecutive_clipped_samples
        or clipped_ratio > max_clipped_sample_ratio
    ):
        return False, peak_before, peak_before

    if peak_before <= target_ceiling_dbfs + 0.05:
        return False, peak_before, peak_before

    gain_db = target_ceiling_dbfs - peak_before
    ceiling_lin = 10.0 ** (target_ceiling_dbfs / 20.0)
    af = f"volume={gain_db:.3f}dB,alimiter=limit={ceiling_lin:.3f}:attack=5:release=50:level=disabled"
    tmp_out = src.with_name(f".{src.stem}.{uuid.uuid4().hex}.qapeak.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-af",
        af,
        "-ar",
        str(TTS_SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        TTS_CODEC,
        str(tmp_out),
    ]
    if peak_before >= DEFAULT_HARD_CLIP_PEAK_DBFS:
        log.warning(
            "Audio peak-limit: micro-picos detectados en `%s` (pico=%.2f dBFS, consec=%d); "
            "re-normalizando automáticamente a techo=%.1f dBFS (gain=%.2f dB).",
            src.name,
            peak_before,
            max_consec_clipped,
            target_ceiling_dbfs,
            gain_db,
        )
    else:
        log.info(
            "Audio peak-limit: normalizando `%s` (pico=%.2f dBFS -> techo=%.1f dBFS, gain=%.2f dB).",
            src.name,
            peak_before,
            target_ceiling_dbfs,
            gain_db,
        )
    try:
        run_cmd(cmd, logger=log)
        if tmp_out.is_file() and tmp_out.stat().st_size > 44:
            tmp_out.replace(src)
            _, peak_after, _ = measure_wav_stats(src)
            return True, peak_before, peak_after
        return False, peak_before, peak_before
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)


def resolve_wpm_bounds(channel_mode: str) -> tuple[float, float]:
    """Devuelve el rango ideal `(min_wpm, max_wpm)` para el perfil del canal (fuera -> WARNING)."""
    return CHANNEL_WPM_BOUNDS.get((channel_mode or "").strip().lower(), DEFAULT_WPM_BOUNDS)


def resolve_critical_wpm_bounds(channel_mode: str) -> tuple[float, float]:
    """Devuelve el rango crítico `(crit_min_wpm, crit_max_wpm)` para el perfil del canal (fuera -> HARD_FAIL)."""
    return CHANNEL_CRITICAL_WPM_BOUNDS.get((channel_mode or "").strip().lower(), DEFAULT_CRITICAL_WPM_BOUNDS)


def run_audio_clips_qa_gate(
    scenes: list[Scene],
    clip_paths: dict[int, Path],
    *,
    channel_cfg: ChannelConfig,
    auto_trim_silences: bool = True,
    max_peak_dbfs: float = DEFAULT_MAX_PEAK_DBFS,
    hard_clip_peak_dbfs: float = DEFAULT_HARD_CLIP_PEAK_DBFS,
    safe_peak_ceiling_dbfs: float = DEFAULT_SAFE_PEAK_CEILING_DBFS,
    min_consecutive_clipped_samples: int = DEFAULT_MIN_CONSECUTIVE_CLIPPED_SAMPLES,
    max_clipped_sample_ratio: float = DEFAULT_MAX_CLIPPED_SAMPLE_RATIO,
    max_internal_silence_sec: float = DEFAULT_MAX_INTERNAL_SILENCE_SEC,
    enforce_wpm: bool = True,
    test_mode: bool = False,
    logger: Any = None,
) -> AudioQAReport:
    """Audio QA Gate post-TTS sobre los clips individuales de escena (`scene_XXX.wav`).

    Verifica existencia, tamaño > 44B, duración válida, saturación digital real (`pico >= -0.1 dBFS`
    o muestras clipeadas consecutivas), auto-normaliza picos intermedios (`-1.0 < pico < -0.1 dBFS`)
    logueando solo `WARNING`, recorta silencios internos > 1.8s / bordes mudos y separa `WARNING`
    (rango ideal WPM) vs `HARD_FAIL` (rango crítico `< 65` o `> 225` WPM).
    Lanza `AudioQAGateError` si falla algún check crítico indicando la escena culpable.
    """
    log = logger or get_logger(__name__)
    min_wpm, max_wpm = resolve_wpm_bounds(channel_cfg.channel_mode)
    crit_min_wpm, crit_max_wpm = resolve_critical_wpm_bounds(channel_cfg.channel_mode)
    report = AudioQAReport()

    for scene in scenes:
        wav_path = clip_paths.get(scene.scene_id)
        if wav_path is None or not wav_path.is_file() or wav_path.stat().st_size <= 44:
            err = f"Escena {scene.scene_id}: clip TTS inexistente o vacío ({wav_path})."
            report.errors.append(err)
            report.scenes.append(
                SceneAudioQAResult(
                    scene_id=scene.scene_id,
                    wav_path=str(wav_path or ""),
                    duration_sec=0.0,
                    word_count=len((scene.narration_text or "").split()),
                    wpm=0.0,
                    peak_dbfs=-120.0,
                    errors=[err],
                )
            )
            continue

        trimmed = False
        if auto_trim_silences:
            trimmed = trim_scene_clip_silences(
                wav_path,
                channel_mode=channel_cfg.channel_mode,
                max_internal_silence_sec=max_internal_silence_sec,
                logger=log,
            )

        try:
            dur_sec, peak_dbfs, rms_dbfs, max_consec_clipped, clipped_ratio = measure_wav_clipping_details(wav_path)
        except Exception as exc:
            err = f"Escena {scene.scene_id}: clip TTS corrupto `{wav_path.name}` ({exc})."
            report.errors.append(err)
            report.scenes.append(
                SceneAudioQAResult(
                    scene_id=scene.scene_id,
                    wav_path=str(wav_path),
                    duration_sec=0.0,
                    word_count=len((scene.narration_text or "").split()),
                    wpm=0.0,
                    peak_dbfs=-120.0,
                    trimmed_silence=trimmed,
                    errors=[err],
                )
            )
            continue

        words = len(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+", scene.narration_text or ""))
        wpm = (words / (dur_sec / 60.0)) if dur_sec > 0.0 else 0.0
        sc_errors: list[str] = []
        sc_warnings: list[str] = []
        peak_normalized = False

        if dur_sec <= 0.15:
            sc_errors.append(
                f"Escena {scene.scene_id}: duración anómala ({dur_sec:.2f}s) en `{wav_path.name}`."
            )
        if rms_dbfs <= -65.0:
            sc_errors.append(
                f"Escena {scene.scene_id}: audio completamente mudo (RMS={rms_dbfs:.1f} dBFS) en `{wav_path.name}`."
            )
        is_severe_clipping = (
            max_consec_clipped >= min_consecutive_clipped_samples
            or clipped_ratio > max_clipped_sample_ratio
        )
        if is_severe_clipping:
            sc_errors.append(
                f"Escena {scene.scene_id}: clipping digital real detectado "
                f"(pico={peak_dbfs:.2f} dBFS, "
                f"muestras_clipeadas_consecutivas={max_consec_clipped}, "
                f"saturadas={clipped_ratio * 100.0:.2f}%) en `{wav_path.name}`."
            )
        elif peak_dbfs > max_peak_dbfs:
            peak_before = peak_dbfs
            consec_before = max_consec_clipped
            normalized, _, _ = normalize_wav_peak_ceiling(
                wav_path,
                target_ceiling_dbfs=safe_peak_ceiling_dbfs,
                skip_if_consecutive_clipped=False,
                logger=log,
            )
            peak_normalized = normalized
            _, peak_dbfs, _, post_consec_clipped, post_clipped_ratio = measure_wav_clipping_details(wav_path)
            if (
                post_consec_clipped >= min_consecutive_clipped_samples
                or post_clipped_ratio > max_clipped_sample_ratio
            ):
                sc_errors.append(
                    f"Escena {scene.scene_id}: clipping digital real persistente tras normalización "
                    f"(pico={peak_dbfs:.2f} dBFS, "
                    f"muestras_clipeadas_consecutivas={post_consec_clipped}, "
                    f"saturadas={post_clipped_ratio * 100.0:.2f}%) en `{wav_path.name}`."
                )
            else:
                warn_msg = (
                    f"Escena {scene.scene_id}: pico elevado ({peak_before:.2f} dBFS, "
                    f"muestras_clipeadas_consecutivas={consec_before}) en `{wav_path.name}`; "
                    f"normalizado automáticamente a {peak_dbfs:.2f} dBFS."
                )
                sc_warnings.append(warn_msg)
                log.warning("Audio QA WARN: %s", warn_msg)

        # Chequeo WPM: HARD_FAIL solo en rango crítico (<65 o >225 WPM); desviación del rango ideal -> solo WARNING
        if words > 0 and dur_sec > 0.15:
            if wpm < crit_min_wpm or wpm > crit_max_wpm:
                msg = (
                    f"Escena {scene.scene_id}: velocidad WPM fuera de rango crítico "
                    f"({wpm:.1f} WPM; crítico {crit_min_wpm:.0f}–{crit_max_wpm:.0f} WPM, "
                    f"ideal {min_wpm:.0f}–{max_wpm:.0f} WPM para `{channel_cfg.channel_mode}`, "
                    f"{words} palabras en {dur_sec:.2f}s)."
                )
                if enforce_wpm and not test_mode and words >= 20:
                    sc_errors.append(msg)
                else:
                    sc_warnings.append(msg)
                    log.warning("Audio QA WARN: %s", msg)
            elif wpm < min_wpm or wpm > max_wpm:
                msg = (
                    f"Escena {scene.scene_id}: velocidad WPM fuera del rango ideal "
                    f"({wpm:.1f} WPM; ideal {min_wpm:.0f}–{max_wpm:.0f} WPM, "
                    f"crítico {crit_min_wpm:.0f}–{crit_max_wpm:.0f} WPM para `{channel_cfg.channel_mode}`, "
                    f"{words} palabras en {dur_sec:.2f}s)."
                )
                sc_warnings.append(msg)
                log.warning("Audio QA WARN: %s", msg)

        report.errors.extend(sc_errors)
        report.warnings.extend(sc_warnings)
        report.scenes.append(
            SceneAudioQAResult(
                scene_id=scene.scene_id,
                wav_path=str(wav_path),
                duration_sec=dur_sec,
                word_count=words,
                wpm=wpm,
                peak_dbfs=peak_dbfs,
                trimmed_silence=trimmed,
                peak_normalized=peak_normalized,
                errors=sc_errors,
                warnings=sc_warnings,
            )
        )

    if not report.ok:
        detail = " | ".join(report.errors)
        log.error("AUDIO_QA_GATE_FAILED: %s", detail)
        raise AudioQAGateError(f"AUDIO_QA_GATE_FAILED: {detail}")

    log.info(
        "Audio QA Gate OK (%d escena(s), pico máx=%.2f dBFS, warnings=%d).",
        len(report.scenes),
        max((s.peak_dbfs for s in report.scenes), default=-120.0),
        len(report.warnings),
    )
    return report


def run_pre_render_audio_qa_gate(
    script: ScriptDocument,
    audio_manifest: AudioManifest,
    master_audio_path: Path,
    *,
    channel_cfg: ChannelConfig,
    max_peak_dbfs: float = DEFAULT_MAX_PEAK_DBFS,
    hard_clip_peak_dbfs: float = DEFAULT_HARD_CLIP_PEAK_DBFS,
    safe_peak_ceiling_dbfs: float = DEFAULT_SAFE_PEAK_CEILING_DBFS,
    min_consecutive_clipped_samples: int = DEFAULT_MIN_CONSECUTIVE_CLIPPED_SAMPLES,
    max_clipped_sample_ratio: float = DEFAULT_MAX_CLIPPED_SAMPLE_RATIO,
    test_mode: bool = False,
    logger: Any = None,
) -> AudioQAReport:
    """Audio QA Gate pre-render en `03_video.py` sobre `03_master.wav` y `scene_timings`."""
    log = logger or get_logger(__name__)
    report = AudioQAReport()
    if not master_audio_path.is_file() or master_audio_path.stat().st_size <= 44:
        err = f"Audio master inexistente o vacío: `{master_audio_path}`."
        report.errors.append(err)
        raise AudioQAGateError(f"AUDIO_QA_GATE_FAILED: {err}")

    try:
        dur_sec, peak_dbfs, rms_dbfs, max_consec_clipped, clipped_ratio = measure_wav_clipping_details(master_audio_path)
    except Exception as exc:
        err = f"Audio master corrupto `{master_audio_path.name}`: {exc}"
        report.errors.append(err)
        raise AudioQAGateError(f"AUDIO_QA_GATE_FAILED: {err}") from exc

    if dur_sec <= 0.15:
        report.errors.append(f"Audio master con duración anómala ({dur_sec:.2f}s).")
    if rms_dbfs <= -65.0:
        if test_mode:
            report.warnings.append(f"Audio master mudo en test_mode (RMS={rms_dbfs:.1f} dBFS).")
            log.warning("Audio QA WARN (pre-render test_mode): Audio master mudo (RMS=%.1f dBFS).", rms_dbfs)
        else:
            report.errors.append(f"Audio master mudo (RMS={rms_dbfs:.1f} dBFS).")
    is_severe_master_clipping = (
        max_consec_clipped >= min_consecutive_clipped_samples
        or clipped_ratio > max_clipped_sample_ratio
    )
    if is_severe_master_clipping:
        report.errors.append(
            f"Clipping digital real en `{master_audio_path.name}` "
            f"(pico={peak_dbfs:.2f} dBFS, "
            f"muestras_clipeadas_consecutivas={max_consec_clipped}, "
            f"saturadas={clipped_ratio * 100.0:.2f}%)."
        )
    elif peak_dbfs > max_peak_dbfs:
        peak_before = peak_dbfs
        consec_before = max_consec_clipped
        normalize_wav_peak_ceiling(
            master_audio_path,
            target_ceiling_dbfs=safe_peak_ceiling_dbfs,
            skip_if_consecutive_clipped=False,
            logger=log,
        )
        _, peak_dbfs, _, post_consec, post_ratio = measure_wav_clipping_details(master_audio_path)
        if post_consec >= min_consecutive_clipped_samples or post_ratio > max_clipped_sample_ratio:
            report.errors.append(
                f"Clipping digital real persistente en `{master_audio_path.name}` "
                f"(pico={peak_dbfs:.2f} dBFS, muestras_clipeadas_consecutivas={post_consec}, "
                f"saturadas={post_ratio * 100.0:.2f}%)."
            )
        else:
            warn_msg = (
                f"Audio master `{master_audio_path.name}` con pico elevado ({peak_before:.2f} dBFS, "
                f"muestras_clipeadas_consecutivas={consec_before}); "
                f"normalizado automáticamente a {peak_dbfs:.2f} dBFS."
            )
            report.warnings.append(warn_msg)
            log.warning("Audio QA WARN (pre-render): %s", warn_msg)

    # Validar tiempos por escena vs palabras del guion
    min_wpm, max_wpm = resolve_wpm_bounds(channel_cfg.channel_mode)
    scene_by_id = {sc.scene_id: sc for sc in script.scenes}
    for timing in audio_manifest.scene_timings:
        sc = scene_by_id.get(timing.scene_id)
        sc_dur = max(0.0, (timing.end_ms - timing.start_ms) / 1000.0)
        if sc_dur <= 0.15:
            report.errors.append(f"Escena {timing.scene_id}: duración anómala en `scene_timings` ({sc_dur:.2f}s).")
            continue
        if sc is not None:
            words = len(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+", sc.narration_text or ""))
            wpm = (words / (sc_dur / 60.0)) if sc_dur > 0.0 else 0.0
            if words >= 20 and not test_mode and (wpm < min_wpm * 0.85 or wpm > max_wpm * 1.15):
                report.warnings.append(
                    f"Escena {timing.scene_id}: WPM en master={wpm:.1f} (esperado {min_wpm:.0f}–{max_wpm:.0f})."
                )

    if not report.ok:
        detail = " | ".join(report.errors)
        log.error("AUDIO_QA_GATE_FAILED (pre-render): %s", detail)
        raise AudioQAGateError(f"AUDIO_QA_GATE_FAILED: {detail}")

    log.info(
        "Audio QA Gate (pre-render) OK: `%s` (dur=%.2fs, pico=%.2f dBFS, RMS=%.1f dBFS).",
        master_audio_path.name,
        dur_sec,
        peak_dbfs,
        rms_dbfs,
    )
    return report


# ---------------------------------------------------------------------------
# Subtitles QA Gate (post-Whisper / pre-render)
# ---------------------------------------------------------------------------


def _parse_ass_ms(ts: str) -> int:
    m = _ASS_TIME_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Timestamp ASS inválido: {ts!r}")
    h, mn, s, cs = (int(m.group(i)) for i in range(1, 5))
    return ((h * 3600 + mn * 60 + s) * 1000) + cs * 10


def _parse_srt_ms(ts: str) -> int:
    m = _SRT_TIME_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Timestamp SRT inválido: {ts!r}")
    h, mn, s, ms = (int(m.group(i)) for i in range(1, 5))
    return ((h * 3600 + mn * 60 + s) * 1000) + ms


def parse_subtitle_cues(path: Path) -> list[SubtitleCue]:
    """Parsea un archivo `.ass` o `.srt` preservando saltos de línea visibles por cue."""
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    cues: list[SubtitleCue] = []

    if suffix == ".ass":
        idx = 0
        for line in raw.splitlines():
            if not line.startswith("Dialogue:"):
                continue
            parts = line.split(",", 9)
            if len(parts) < 10:
                continue
            idx += 1
            start_ms = _parse_ass_ms(parts[1])
            end_ms = _parse_ass_ms(parts[2])
            body = _ASS_OVERRIDE_TAG_RE.sub("", parts[9])
            visual_lines = [ln.strip() for ln in re.split(r"\\[Nn]", body)]
            cues.append(SubtitleCue(index=idx, start_ms=start_ms, end_ms=end_ms, lines=visual_lines))
        return cues

    if suffix == ".srt":
        blocks = re.split(r"\r?\n\r?\n+", raw.strip())
        idx = 0
        for blk in blocks:
            blk_lines = [ln.rstrip("\r") for ln in blk.splitlines() if ln.strip() != ""]
            if len(blk_lines) < 3 or "-->" not in blk_lines[1]:
                continue
            idx += 1
            ts_parts = blk_lines[1].split("-->")
            start_ms = _parse_srt_ms(ts_parts[0])
            end_ms = _parse_srt_ms(ts_parts[1])
            visual_lines = [ln.strip() for ln in blk_lines[2:]]
            cues.append(SubtitleCue(index=idx, start_ms=start_ms, end_ms=end_ms, lines=visual_lines))
        return cues

    raise ValueError(f"Formato de subtítulos no soportado: {path}")


def _validate_single_subtitle_file(
    path: Path,
    *,
    audio_path: Path | None = None,
    max_lines: int = DEFAULT_SUBTITLE_MAX_LINES,
    max_chars_per_line: int = DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
    hard_max_chars_per_line: int = DEFAULT_SUBTITLE_HARD_MAX_CHARS_PER_LINE,
    max_speech_gap_sec: float = DEFAULT_SUBTITLE_MAX_SPEECH_GAP_SEC,
    active_audio_threshold_db: float = DEFAULT_ACTIVE_AUDIO_THRESHOLD_DBFS,
    check_audio_gaps: bool = True,
    uncaptioned_range_sec: tuple[float, float] | None = None,
    auto_repair: bool = True,
    logger: Any = None,
) -> tuple[int, list[str], list[str]]:
    log = logger or get_logger(__name__)
    errors: list[str] = []
    warnings: list[str] = []
    if not path.is_file() or path.stat().st_size == 0:
        return 0, [f"`{path.name}` no existe o está vacío."], []

    if auto_repair:
        try:
            repaired, repaired_count = normalize_subtitle_file(
                path,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_repairable_line_chars=hard_max_chars_per_line,
                skip_over_max_lines=True,
            )
            if repaired and repaired_count > 0:
                warn_msg = (
                    f"`{path.name}`: auto-reparados {repaired_count} cue(s) con línea > {max_chars_per_line} caracteres "
                    f"(re-wrap/split balanceado previo al QA Gate)."
                )
                warnings.append(warn_msg)
                log.warning("Subtitles QA WARN: %s", warn_msg)
        except Exception as exc:
            log.warning("Subtitles QA: no se pudo auto-reparar `%s` (%s).", path.name, exc)

    try:
        cues = parse_subtitle_cues(path)
    except Exception as exc:
        return 0, [f"`{path.name}` corrupto o malformado: {exc}"], warnings

    if not cues:
        return 0, [f"`{path.name}` no contiene ningún bloque de diálogo."], warnings

    is_srt = path.suffix.lower() == ".srt"
    prev_end_ms = -1
    for cue in cues:
        if cue.end_ms <= cue.start_ms:
            errors.append(
                f"`{path.name}` cue #{cue.index}: timestamp invertido o nulo ({cue.start_ms}ms -> {cue.end_ms}ms)."
            )
        if prev_end_ms > 0 and cue.start_ms < prev_end_ms:
            errors.append(
                f"`{path.name}` cue #{cue.index}: timestamp solapado ({cue.start_ms}ms < fin anterior {prev_end_ms}ms)."
            )
        prev_end_ms = max(prev_end_ms, cue.end_ms)

        non_empty_lines = [ln for ln in cue.lines if ln]
        if len(non_empty_lines) > max_lines:
            errors.append(
                f"`{path.name}` cue #{cue.index}: excede máximo de {max_lines} líneas ({len(non_empty_lines)} líneas)."
            )

        for ln_idx, ln in enumerate(non_empty_lines, start=1):
            if len(ln) > hard_max_chars_per_line and " " in ln:
                errors.append(
                    f"`{path.name}` cue #{cue.index} línea {ln_idx}: línea sin envolver excede "
                    f"{hard_max_chars_per_line} caracteres (límite {max_chars_per_line} caracteres, "
                    f"actual {len(ln)} chars: {ln[:48]!r})."
                )
            elif len(ln) > max_chars_per_line:
                warn_msg = (
                    f"`{path.name}` cue #{cue.index} línea {ln_idx}: desborde leve de longitud "
                    f"({len(ln)} chars > {max_chars_per_line}: {ln[:48]!r})."
                )
                warnings.append(warn_msg)
                log.warning("Subtitles QA WARN: %s", warn_msg)

        joined = " ".join(non_empty_lines)
        noise_hit = _SUB_NOISE_TAG_RE.search(joined)
        if noise_hit:
            errors.append(
                f"`{path.name}` cue #{cue.index}: contiene token sucio/etiqueta prohibida ({noise_hit.group(0)!r})."
            )
        punct_hit = _SUB_FORBIDDEN_PUNCT_RE.search(joined)
        if punct_hit:
            errors.append(
                f"`{path.name}` cue #{cue.index}: contiene signo prohibido ({punct_hit.group(0)!r}) en {joined[:48]!r}."
            )
        if is_srt and _SRT_RAW_ASS_TAG_RE.search(joined):
            errors.append(
                f"`{path.name}` cue #{cue.index}: contiene markup ASS crudo/roto en {joined[:48]!r}."
            )
        elif _SUB_BROKEN_MARKUP_RE.search(joined):
            errors.append(
                f"`{path.name}` cue #{cue.index}: contiene markup roto en {joined[:48]!r}."
            )
        md_hits = detect_markdown_syntax(joined)
        if md_hits:
            errors.append(
                f"`{path.name}` cue #{cue.index}: contiene Markdown residual ({', '.join(md_hits[:3])})."
            )

    # Cobertura vs señal activa de audio (huecos > 2.5s con señal > -35 dBFS)
    if check_audio_gaps and audio_path is not None and audio_path.is_file():
        try:
            audio_dur_sec, _, _ = measure_wav_stats(audio_path)
        except Exception:
            audio_dur_sec = 0.0

        if audio_dur_sec > 0.0:
            gaps: list[tuple[float, float]] = []
            first_start_s = cues[0].start_ms / 1000.0
            # El título/CTA inicial se lee sobre la tarjeta y no forma parte del guion: medir desde su fin.
            speech_start_s = uncaptioned_range_sec[1] if uncaptioned_range_sec is not None else 0.0
            if first_start_s - speech_start_s > max_speech_gap_sec:
                gaps.append((speech_start_s, first_start_s))
            for i in range(1, len(cues)):
                prev_e = cues[i - 1].end_ms / 1000.0
                curr_s = cues[i].start_ms / 1000.0
                if curr_s - prev_e > max_speech_gap_sec:
                    gaps.append((prev_e, curr_s))
            last_end_s = cues[-1].end_ms / 1000.0
            if audio_dur_sec - last_end_s > max_speech_gap_sec:
                gaps.append((last_end_s, audio_dur_sec))

            for g_start, g_end in gaps:
                seg_rms = measure_wav_segment_rms_dbfs(audio_path, g_start, g_end)
                if seg_rms > active_audio_threshold_db:
                    errors.append(
                        f"`{path.name}`: hueco sin subtítulos de {g_end - g_start:.2f}s "
                        f"({g_start:.2f}s–{g_end:.2f}s) con señal de audio activa ({seg_rms:.1f} dBFS > {active_audio_threshold_db:.1f} dBFS)."
                    )

    return len(cues), errors, warnings


def run_subtitles_qa_gate(
    subtitles_ass_path: str | Path | None,
    captions_srt_path: str | Path | None = None,
    *,
    audio_path: str | Path | None = None,
    max_lines: int = DEFAULT_SUBTITLE_MAX_LINES,
    max_chars_per_line: int = DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
    hard_max_chars_per_line: int = DEFAULT_SUBTITLE_HARD_MAX_CHARS_PER_LINE,
    max_speech_gap_sec: float = DEFAULT_SUBTITLE_MAX_SPEECH_GAP_SEC,
    active_audio_threshold_db: float = DEFAULT_ACTIVE_AUDIO_THRESHOLD_DBFS,
    check_audio_gaps: bool = True,
    uncaptioned_range_sec: tuple[float, float] | None = None,
    auto_repair: bool = True,
    logger: Any = None,
) -> SubtitleQAReport:
    """Subtitles QA Gate post-Whisper / pre-render para canales con subtítulos activos.

    Auto-repara primero cualquier cue de 1-2 líneas que exceda `max_chars_per_line` (42),
    emite `WARNING` ante desbordes leves residuales (43–65 chars o palabra suelta larga)
    y reserva `HARD_FAIL` únicamente para errores estructurales graves: archivo vacío,
    timestamps invertidos/solapados, cues con >= 3 líneas, líneas sin envolver > 65 chars,
    huecos activos sin subtítulos o basura cruda (`[Music]`, Markdown, `;`, `—`, markup roto).

    `uncaptioned_range_sec` es el tramo inicial con título/CTA hablados, sin texto en el guion.
    """
    log = logger or get_logger(__name__)
    report = SubtitleQAReport()
    wav_path = Path(audio_path) if audio_path is not None else None

    targets: list[Path] = []
    if subtitles_ass_path is not None:
        targets.append(Path(subtitles_ass_path))
    if captions_srt_path is not None:
        targets.append(Path(captions_srt_path))

    if not targets:
        report.errors.append("No se proporcionó ningún archivo `.ass` o `.srt` para el Subtitles QA Gate.")
        raise SubtitlesQAGateError("SUBTITLES_QA_GATE_FAILED: " + " | ".join(report.errors))

    total_cues = 0
    for idx, target in enumerate(targets):
        report.subtitle_files.append(str(target))
        cues_n, errs, warns = _validate_single_subtitle_file(
            target,
            audio_path=wav_path,
            max_lines=max_lines,
            max_chars_per_line=max_chars_per_line,
            hard_max_chars_per_line=hard_max_chars_per_line,
            max_speech_gap_sec=max_speech_gap_sec,
            active_audio_threshold_db=active_audio_threshold_db,
            # Verificar cobertura contra audio una sola vez (en el primer archivo) para evitar duplicar alertas
            check_audio_gaps=check_audio_gaps and (idx == 0),
            uncaptioned_range_sec=uncaptioned_range_sec,
            auto_repair=auto_repair,
            logger=log,
        )
        total_cues = max(total_cues, cues_n)
        report.errors.extend(errs)
        report.warnings.extend(warns)

    report.cue_count = total_cues
    if not report.ok:
        detail = " | ".join(report.errors[:10])
        log.error("SUBTITLES_QA_GATE_FAILED: %s", detail)
        raise SubtitlesQAGateError(f"SUBTITLES_QA_GATE_FAILED: {detail}")

    log.info(
        "Subtitles QA Gate OK (%d cue(s) validados en %s, warnings=%d).",
        report.cue_count,
        ", ".join(Path(f).name for f in report.subtitle_files),
        len(report.warnings),
    )
    return report
