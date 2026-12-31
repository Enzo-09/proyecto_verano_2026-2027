"""Motor de audio (Etapa 02): silencios, fades, concatenación, mezcla ambiente y normalización.

Todas las invocaciones a `ffmpeg` y `ffprobe` se ejecutan mediante `run_cmd()`
de `src/utils.py` para garantizar el logging literal previo a la ejecución.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import uuid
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
from src.tts_text_normalizer import (
    PreTTSSanitizationError,
    clean_single_newlines,
    count_alnum_chars,
    normalize_tts_punctuation,
    sanitize_pre_tts_text,
    sanitize_text_for_tts,
    split_sentences_safe,
)
from src.utils import get_logger, run_cmd

VOICE_CLEAN_FILENAME = "03_voice_clean.wav"
MASTER_AUDIO_FILENAME = "03_master.wav"
DEFAULT_AMBIENT_DIR = Path("assets/music")
DEFAULT_DEMO_AMBIENT_FILENAME = "demo_ambient.wav"

DEFAULT_FADE_MS = 20
DEFAULT_TARGET_LUFS = -14.0
DEFAULT_TARGET_LRA = 11.0
DEFAULT_TARGET_TP = -1.5
DEFAULT_AMBIENT_DB = -24.0
DEFAULT_AMBIENT_BED_DB = -26.0
DEFAULT_AMBIENT_FADE_SEC = 2.0
DEFAULT_AMBIENT_BED_CROSSFADE_SEC = 2.0
DEFAULT_DUCKING_ATTACK_MS = 30.0
DEFAULT_DUCKING_RELEASE_MS = 500.0
DEFAULT_DUCKING_THRESHOLD = 0.015
DEFAULT_DUCKING_RATIO = 8.0
DEFAULT_AMBIENT_BED_DUCKING_ATTACK_MS = 80.0
DEFAULT_AMBIENT_BED_DUCKING_RELEASE_MS = 700.0
DEFAULT_AMBIENT_BED_DUCKING_THRESHOLD = 0.025
DEFAULT_AMBIENT_BED_DUCKING_RATIO = 2.5
DEFAULT_LIMITER_CEILING = 0.89125  # -1.0 dBFS

SLEEP_SENTENCE_PAUSE_MS = (850, 1200)
SLEEP_PARAGRAPH_PAUSE_MS = (1800, 2500)
SLEEP_SCENE_PAUSE_MS = (1800, 2500)

DOC_CLAUSE_PAUSE_MS = (180, 320)
DOC_SHORT_SENTENCE_PAUSE_MS = (320, 480)
DOC_SENTENCE_PAUSE_MS = (420, 680)
DOC_QUESTION_PAUSE_MS = (650, 900)
DOC_QUOTE_PAUSE_MS = (850, 1200)
DOC_PARAGRAPH_PAUSE_MS = (900, 1350)
DOC_SCENE_PAUSE_MS = (600, 900)
DOC_CHAPTER_SCENE_PAUSE_MS = (750, 900)

AMBIENT_BED_PRESETS: dict[str, str] = {
    # Calibrados alrededor de -12 a -13 LUFS previos a `volume={ambient_bed_db}dB` con recorte
    # de subgraves (`highpass`) para que suenen cálidos y suaves (brisa/oleaje) y nunca como drone oscuro.
    "wind": "anoisesrc=c=brown:r={sample_rate}:a=0.45,highpass=f=120:p=1,bandpass=f=240:width_type=q:w=0.65,lowpass=f=650:p=1,volume=+15dB",
    "rain": "anoisesrc=c=pink:r={sample_rate}:a=0.45,highpass=f=220:p=1,lowpass=f=1800:p=1,highshelf=f=1400:t=q:w=0.7:g=-3.0,volume=+16dB",
    "night": "anoisesrc=c=brown:r={sample_rate}:a=0.45,highpass=f=130:p=1,lowpass=f=520:p=1,equalizer=f=90:t=q:w=1.2:g=-5.0,volume=+14dB",
    "fireplace": "anoisesrc=c=brown:r={sample_rate}:a=0.45,highpass=f=110:p=1,lowpass=f=380:p=1,tremolo=f=0.35:d=0.3,volume=+14dB",
    "hum": "anoisesrc=c=brown:r={sample_rate}:a=0.50,highpass=f=90:p=1,lowpass=f=320:p=1,equalizer=f=120:t=q:w=1.8:g=2.5,volume=+12dB",
    "white_noise": "anoisesrc=c=pink:r={sample_rate}:a=0.40,highpass=f=140:p=1,lowpass=f=2200:p=1,highshelf=f=1500:t=q:w=0.7:g=-3.5,volume=+16dB",
    "ocean": "anoisesrc=c=brown:r={sample_rate}:a=0.48,highpass=f=120:p=1,lowpass=f=920:p=1,tremolo=f=0.12:d=0.45,volume=+15dB",
    "room_tone": "anoisesrc=c=brown:r={sample_rate}:a=0.35,highpass=f=130:p=1,lowpass=f=420:p=1,volume=+13dB",
}

CONFESIONES_MAX_SILENCE_SEC = 0.7
RELATOS_MAX_INTRA_SCENE_SILENCE_SEC = 0.85
SLEEP_CONTINUOUS_BED_TARGET_LUFS = -32.0

_ENVIRONMENT_TO_AMBIENT_BED: dict[str, str] = {
    "space_station": "hum",
    "rain_cabin": "rain",
    "night_window": "rain",
    "ocean_night": "ocean",
    "cabin_woods": "fireplace",
    "interior_apothecary": "fireplace",
    "medieval_town": "fireplace",
    "great_lakes_storm": "rain",
    "open_water": "ocean",
    "ancient_harbor": "ocean",
    "renaissance_city": "rain",
    "snow_mountains": "wind",
    "arctic_ice": "wind",
    "desert": "wind",
    "forest": "wind",
    "volcanic_climate": "wind",
    "aviation_ocean": "wind",
    "ancient_city": "night",
}

_AMBIENT_BED_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "hum",
        (
            "space station",
            "spacecraft",
            "starship",
            "spaceship",
            "orbital",
            "airlock",
            "viewport",
            "low hum",
            "ambient hum",
            "engine hum",
            "ventilation hum",
            "humming",
            "hum",
            "submarine",
            "reactor",
            "estación",
            "tren",
            "andén",
            "zumbido",
            "estática",
        ),
    ),
    (
        "white_noise",
        (
            "white noise",
            "pink noise",
            "brown noise",
            "soft static",
            "gentle static",
            "steady hiss",
            "ambient noise",
        ),
    ),
    (
        "rain",
        (
            "rain",
            "drizzle",
            "downpour",
            "storm",
            "thunder",
            "monsoon",
            "cobblestone",
            "wet street",
            "umbrella",
            "lluvia",
            "llovizna",
            "tormenta",
            "trueno",
            "aguacero",
        ),
    ),
    (
        "fireplace",
        (
            "fireplace",
            "hearth",
            "chimney",
            "cabin",
            "cottage",
            "embers",
            "crackling fire",
            "woodstove",
            "tavern",
            "inn",
            "candlelight",
            "study",
            "monastery",
            "apothecary",
            "chimenea",
            "cabaña",
            "fogón",
            "brasas",
        ),
    ),
    (
        "ocean",
        (
            "ocean",
            "waves",
            "surf",
            "shoreline",
            "seaside",
            "lighthouse",
            "tide",
            "deep sea",
            "coastline",
            "harbor",
            "harbour",
            "océano",
            "olas",
            "faro",
            "costa",
            "acantilado",
        ),
    ),
    (
        "wind",
        (
            "wind",
            "blizzard",
            "snow",
            "mountain",
            "alpine",
            "glacier",
            "pine",
            "forest",
            "valley",
            "desert",
            "ridge",
            "breeze",
            "viento",
            "monte",
            "bosque",
            "niebla",
            "ruta",
            "carretera",
            "otoño",
            "pampa",
        ),
    ),
)

_SENTENCE_BOUNDARY_RE = re.compile(r'(?:(?<=[.!?…]["”’\'\)\]])|(?<=[.!?…]))\s+')
_PARAGRAPH_BOUNDARY_RE = re.compile(r"\n\n+")
_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[;:,—])\s+")
_QUOTE_ENDINGS = ('"', "”", ".'", "?'", "!'", "’")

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
    """Aplica micro fade-in y fade-out (15–30 ms, por defecto 20 ms) en los bordes del clip para evitar clicks."""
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


def resolve_pacing_profile(
    pacing_profile: str | None,
    channel_mode: str | None = None,
) -> str:
    """Resuelve el perfil de pausas efectivo (`sleep_history`, `archive_documentary` o `uniform`)."""
    if pacing_profile in {"sleep_history", "archive_documentary", "uniform"}:
        return pacing_profile
    if channel_mode == "sleep_history":
        return "sleep_history"
    if channel_mode == "archive_documentary":
        return "archive_documentary"
    return "uniform"


EDGE_BROADCAST_VOICE_EQ_FILTER = (
    "highpass=f=80,"
    "equalizer=f=180:t=q:w=1.2:g=2,"
    "equalizer=f=3500:t=q:w=1.5:g=1.5,"
    "acompressor=threshold=-18dB:ratio=2.5:attack=20:release=200:knee=4:makeup=1"
)
EDGE_BROADCAST_LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


def resolve_voice_postprocess_profile(
    profile: str | None,
    channel_mode: str | None = None,
) -> str:
    """Resuelve el perfil de post-procesamiento FFmpeg de voz."""
    if profile in {"sleep_warm", "documentary_clear", "edge_broadcast", "none"}:
        return profile
    if channel_mode == "sleep_history":
        return "sleep_warm"
    if channel_mode == "archive_documentary":
        return "documentary_clear"
    return "none"


def resolve_flatten_music_dynamics(
    flatten_music_dynamics: bool | None,
    channel_mode: str | None = None,
) -> bool:
    """Resuelve si la música de fondo debe aplanarse con compresión/limitador."""
    if flatten_music_dynamics is not None:
        return bool(flatten_music_dynamics)
    return channel_mode == "sleep_history"


def _deterministic_pause_in_range(low: int, high: int, seed_text: str) -> int:
    if high <= low:
        return max(0, low)
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:4], "big")
    span = high - low + 1
    return low + (raw % span)


def _split_long_documentary_sentence(sentence: str) -> list[str]:
    """Divide oraciones documentales largas en cláusulas para pausas breves por puntuación."""
    if len(sentence) <= 130:
        return [sentence]
    parts = [p.strip() for p in _CLAUSE_BOUNDARY_RE.split(sentence) if p.strip()]
    if len(parts) <= 1:
        return [sentence]

    grouped: list[str] = []
    buf = ""
    for part in parts:
        if not buf:
            buf = part
        elif len(buf) < 45:
            buf = f"{buf} {part}"
        else:
            grouped.append(buf)
            buf = part
    if buf:
        if grouped and len(buf) < 35:
            grouped[-1] = f"{grouped[-1]} {buf}"
        else:
            grouped.append(buf)
    return grouped if len(grouped) > 1 else [sentence]


def segment_narration_for_pauses(
    text: str,
    *,
    pacing_profile: str = "archive_documentary",
    sentence_pause_ms_range: tuple[int, int] | None = None,
    paragraph_pause_ms_range: tuple[int, int] | None = None,
    seed_key: str = "",
) -> list[tuple[str, int]]:
    """Segmenta un texto narrado en `(fragmento, pausa_posterior_ms)` según perfil.

    - `uniform`: devuelve un único fragmento sin pausas internas.
    - `sleep_history`: pausas largas y orgánicas entre oraciones (1.0–1.4s) y párrafos (2.0–2.8s).
    - `archive_documentary`: pausas variables según puntuación (cláusulas/comas breves,
      oraciones normales, preguntas/elipsis, citas más largas y saltos de párrafo).
    """
    sanitized = sanitize_text_for_tts(text)
    cleaned = normalize_tts_punctuation(clean_single_newlines(sanitized))
    if not cleaned or count_alnum_chars(cleaned) == 0:
        return []
    if pacing_profile == "uniform":
        return [(cleaned, 0)]

    paragraphs = [p.strip() for p in _PARAGRAPH_BOUNDARY_RE.split(cleaned) if p.strip()]
    if not paragraphs:
        return [(cleaned, 0)]

    # Construir lista plana de (texto, tipo_de_pausa) solo en límites de oración completa (sin partir en Dr./Mr./U.S.)
    raw_items: list[tuple[str, str]] = []
    for p_idx, paragraph in enumerate(paragraphs):
        sentences = split_sentences_safe(paragraph)
        if not sentences:
            continue
        is_last_para = p_idx == len(paragraphs) - 1
        for s_idx, sentence in enumerate(sentences):
            is_last_sent = s_idx == len(sentences) - 1
            if is_last_sent and not is_last_para:
                kind = "paragraph"
            elif is_last_sent and is_last_para:
                kind = "end"
            else:
                kind = "sentence"
            raw_items.append((sentence, kind))

    if len(raw_items) <= 1:
        return [(cleaned, 0)]

    result: list[tuple[str, int]] = []
    for idx, (seg_text, kind) in enumerate(raw_items):
        if kind == "end" or idx == len(raw_items) - 1:
            result.append((seg_text, 0))
            continue

        seed = f"{seed_key}:{idx}:{seg_text[-32:]}"
        if pacing_profile == "sleep_history":
            if kind == "paragraph":
                low, high = paragraph_pause_ms_range or SLEEP_PARAGRAPH_PAUSE_MS
            else:
                low, high = sentence_pause_ms_range or SLEEP_SENTENCE_PAUSE_MS
            pause_ms = _deterministic_pause_in_range(low, high, seed)
        else:
            # archive_documentary: pausas variables según puntuación
            if kind == "paragraph":
                low, high = paragraph_pause_ms_range or DOC_PARAGRAPH_PAUSE_MS
            elif kind == "clause":
                low, high = DOC_CLAUSE_PAUSE_MS
            else:
                stripped = seg_text.rstrip()
                word_count = len(stripped.split())
                if sentence_pause_ms_range is not None:
                    s_low, s_high = sentence_pause_ms_range
                    if stripped.endswith(_QUOTE_ENDINGS):
                        low, high = s_low, min(DOC_QUOTE_PAUSE_MS[1], s_high + 180)
                    elif stripped.endswith(("?", "…", "...", "—")):
                        low, high = s_low, min(DOC_QUESTION_PAUSE_MS[1], s_high + 120)
                    elif word_count <= 6:
                        low, high = max(200, s_low - 60), s_high
                    else:
                        low, high = s_low, s_high
                elif stripped.endswith(_QUOTE_ENDINGS):
                    low, high = DOC_QUOTE_PAUSE_MS
                elif stripped.endswith(("?", "…", "...", "—")):
                    low, high = DOC_QUESTION_PAUSE_MS
                elif word_count <= 6:
                    low, high = DOC_SHORT_SENTENCE_PAUSE_MS
                else:
                    low, high = DOC_SENTENCE_PAUSE_MS
            pause_ms = _deterministic_pause_in_range(low, high, seed)

        result.append((seg_text, pause_ms))
    return result


def resolve_scene_pause_ms(
    scene: Scene,
    *,
    is_last: bool,
    next_scene: Scene | None = None,
    pacing_profile: str = "uniform",
    scene_pause_ms_range: tuple[int, int] | None = None,
) -> int:
    """Calcula la pausa posterior de una escena respetando el perfil de ritmo del canal."""
    if pacing_profile == "uniform" or is_last:
        return scene.pause_after_ms

    seed = f"scene:{scene.scene_id}:{scene.narration_text[-32:]}"
    if pacing_profile == "sleep_history":
        low, high = scene_pause_ms_range or SLEEP_SCENE_PAUSE_MS
        return _deterministic_pause_in_range(low, high, seed)

    # archive_documentary: pausas sutiles (~0.6s–0.9s) entre secciones/escenas
    if next_scene is not None and next_scene.chapter_title:
        low, high = DOC_CHAPTER_SCENE_PAUSE_MS
        return _deterministic_pause_in_range(low, high, seed)
    if scene_pause_ms_range is not None:
        low, high = scene_pause_ms_range
        return _deterministic_pause_in_range(low, high, seed)
    low, high = DOC_SCENE_PAUSE_MS
    return _deterministic_pause_in_range(low, high, seed)


def _synthesize_segmented_scene(
    segments: list[tuple[str, int]],
    tts: TTSProvider,
    voice: str,
    clip_path: Path,
    *,
    speed: float,
    fade_ms: int = DEFAULT_FADE_MS,
    scene_id: int | None = None,
    logger: Any = None,
) -> None:
    """Sintetiza múltiples segmentos con pausas orgánicas intercaladas y concatena en `clip_path`."""
    log = logger or get_logger(__name__)
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    had_scene_attr = hasattr(tts, "_current_scene_id")
    prev_scene_id = getattr(tts, "_current_scene_id", None) if had_scene_attr else None
    if had_scene_attr:
        setattr(tts, "_current_scene_id", scene_id)
    try:
        if len(segments) == 1:
            tts.synthesize(segments[0][0], voice, clip_path, speed=speed)
            return

        with tempfile.TemporaryDirectory(prefix="scene_seg_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            ordered_parts: list[Path] = []
            for idx, (seg_text, pause_ms) in enumerate(segments):
                if count_alnum_chars(seg_text) == 0:
                    log.warning(
                        "Escena %s: omitiendo segmento vacío/no pronunciable idx=%d (%r).",
                        scene_id,
                        idx,
                        seg_text,
                    )
                    continue
                raw_part = tmp_dir / f"seg_{idx:03d}_raw.wav"
                faded_part = tmp_dir / f"seg_{idx:03d}.wav"
                tts.synthesize(seg_text, voice, raw_part, speed=speed)
                apply_edge_fades(raw_part, faded_part, fade_ms=fade_ms, logger=log)
                ordered_parts.append(faded_part)
                if pause_ms > 0:
                    sil_part = tmp_dir / f"sil_{idx:03d}.wav"
                    generate_silence_wav(pause_ms, sil_part, logger=log)
                    ordered_parts.append(sil_part)

            if not ordered_parts:
                raise PreTTSSanitizationError(
                    f"Escena {scene_id}: ningún segmento produjo texto pronunciable para TTS."
                )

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
                str(clip_path),
            ]
            run_cmd(cmd, logger=log)
    finally:
        if had_scene_attr:
            setattr(tts, "_current_scene_id", prev_scene_id)


def synthesize_script_scenes(
    scenes: list[Scene],
    tts: TTSProvider,
    voice: str,
    output_dir: str | Path,
    *,
    speed: float = 1.0,
    force: bool = False,
    pacing_profile: str = "uniform",
    sentence_pause_ms_range: tuple[int, int] | None = None,
    paragraph_pause_ms_range: tuple[int, int] | None = None,
    scene_pause_ms_range: tuple[int, int] | None = None,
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

    for idx, scene in enumerate(scenes):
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
            tts_lang = str(getattr(tts, "language", "en") or "en")
            sanitized_scene_text = sanitize_pre_tts_text(
                scene.narration_text,
                language=tts_lang,
                strict=False,
            )
            alnum_count = count_alnum_chars(sanitized_scene_text)
            if not sanitized_scene_text or alnum_count < 3:
                log.error(
                    "Escena %d: texto vacío o insuficiente tras sanitización pre-TTS "
                    "(alnum=%d < 3). original=%r | sanitizado=%r",
                    scene.scene_id,
                    alnum_count,
                    scene.narration_text,
                    sanitized_scene_text,
                )
                raise PreTTSSanitizationError(
                    f"Escena {scene.scene_id}: el texto tras sanitizar quedó vacío o con < 3 "
                    f"caracteres alfanuméricos (alnum={alnum_count})."
                )
            segments = segment_narration_for_pauses(
                scene.narration_text,
                pacing_profile=pacing_profile,
                sentence_pause_ms_range=sentence_pause_ms_range,
                paragraph_pause_ms_range=paragraph_pause_ms_range,
                seed_key=f"scene_{scene.scene_id}",
            )
            if not segments:
                log.error(
                    "Escena %d: segmentación pre-TTS no produjo fragmentos válidos. "
                    "original=%r | sanitizado=%r",
                    scene.scene_id,
                    scene.narration_text,
                    sanitized_scene_text,
                )
                raise PreTTSSanitizationError(
                    f"Escena {scene.scene_id}: la segmentación pre-TTS no produjo fragmentos válidos."
                )
            _synthesize_segmented_scene(
                segments,
                tts,
                voice,
                clip_path,
                speed=speed,
                scene_id=scene.scene_id,
                logger=log,
            )

        is_last = idx == len(scenes) - 1
        next_scene = None if is_last else scenes[idx + 1]
        effective_pause_ms = resolve_scene_pause_ms(
            scene,
            is_last=is_last,
            next_scene=next_scene,
            pacing_profile=pacing_profile,
            scene_pause_ms_range=scene_pause_ms_range,
        )

        clips.append(
            SceneAudioClip(
                scene_id=scene.scene_id,
                wav_path=clip_path,
                pause_after_ms=effective_pause_ms,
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


def build_voice_postprocess_filter(profile: str) -> str | None:
    """Devuelve la cadena de filtros FFmpeg para post-procesar la voz según el perfil."""
    if profile == "sleep_warm":
        # Cadena cálida nocturna anti-fatiga para modo sleep:
        # - highpass 65 Hz: limpia retumbe sub-grave
        # - equalizer 180 Hz +2.0 dB: calidez suave
        # - equalizer 4200 Hz -3.0 dB + equalizer 5800 Hz -2.5 dB: de-esser / suavizado de sibilancia
        # - highshelf 6.5 kHz -4.5 dB + lowpass 6.5 kHz: atenuación suave por encima de 6.5 kHz
        # - acompressor suave: nivela dinámicas sin sonar agresivo
        return (
            "highpass=f=65:p=1,"
            "equalizer=f=180:t=q:w=1.0:g=2.0,"
            "equalizer=f=4200:t=q:w=1.2:g=-3.0,"
            "equalizer=f=5800:t=q:w=1.5:g=-2.5,"
            "highshelf=f=6500:t=q:w=0.7:g=-4.5,"
            "lowpass=f=6500:p=1,"
            "acompressor=threshold=-20dB:ratio=2.0:attack=30:release=250:knee=6:makeup=1"
        )
    if profile in {"documentary_clear", "edge_broadcast"}:
        # Cadena liviana tipo Edge/broadcast (antes de loudnorm y mezcla con música):
        # - highpass=f=80: limpia retumbe sub-grave
        # - equalizer 180 Hz +2 dB: calidez/cuerpo en graves
        # - equalizer 3500 Hz +1.5 dB: aire/claridad sutil
        # - acompressor suave: presencia uniforme sin bombeo
        return EDGE_BROADCAST_VOICE_EQ_FILTER
    if profile == "none":
        return None
    raise ValueError(f"Perfil de post-procesamiento de voz no soportado: {profile!r}")


def apply_edge_broadcast_voice_chain(
    input_wav: str | Path,
    output_wav: str | Path,
    *,
    target_lufs: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    include_loudnorm: bool = True,
    logger: Any = None,
) -> Path:
    """Aplica la cadena completa de post-procesado Edge/broadcast (EQ + compresión + loudnorm) a una pista de voz."""
    log = logger or get_logger(__name__)
    src = Path(input_wav)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    af = EDGE_BROADCAST_VOICE_EQ_FILTER
    if include_loudnorm:
        af = f"{af},loudnorm=I={target_lufs:g}:TP={target_tp:g}:LRA={target_lra:g}"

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


def apply_voice_postprocess(
    input_wav: str | Path,
    output_wav: str | Path,
    *,
    profile: str = "none",
    logger: Any = None,
) -> Path:
    """Aplica la cadena de post-procesamiento FFmpeg sobre la pista de voz limpia."""
    log = logger or get_logger(__name__)
    src = Path(input_wav)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    af = build_voice_postprocess_filter(profile)
    if not af:
        shutil.copy2(src, dst)
        return dst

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


def _matches_ambient_keywords(text: str, keywords: tuple[str, ...]) -> bool:
    normalized = re.sub(r"[_-]+", " ", text)
    for kw in keywords:
        if re.search(rf"\b{re.escape(kw)}\b", normalized):
            return True
    return False


def trim_dead_silences_wav(
    input_wav: str | Path,
    output_wav: str | Path | None = None,
    *,
    max_silence_sec: float = CONFESIONES_MAX_SILENCE_SEC,
    threshold_db: float = -45.0,
    logger: Any = None,
) -> Path:
    """Recorta silencios muertos > `max_silence_sec` entre segmentos TTS usando FFmpeg `silenceremove`.

    Si `output_wav` es `None`, opera in-place de forma atómica usando un archivo temporal.
    """
    log = logger or get_logger(__name__)
    src = Path(input_wav)
    dst = Path(output_wav) if output_wav is not None else src
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex}.trim.wav")
    af = (
        f"silenceremove=stop_periods=-1:stop_duration={max_silence_sec:.2f}:"
        f"stop_threshold={threshold_db:.1f}dB:stop_silence={min(0.35, max_silence_sec * 0.5):.2f}"
    )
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
        "1",
        "-c:a",
        TTS_CODEC,
        str(tmp_out),
    ]
    try:
        run_cmd(cmd, logger=log)
        if tmp_out.is_file() and tmp_out.stat().st_size > 44:
            tmp_out.replace(dst)
        elif src != dst:
            shutil.copy2(src, dst)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
    return dst


def resolve_scene_ambient_bed(
    ambient_bed_track: str | Path | None,
    *,
    environment: str | None = None,
    text_hint: str | None = None,
    channel_mode: str | None = None,
    weather_hint: str | None = None,
    ambient_sound_profile: str | None = None,
) -> str | None:
    """Resuelve el lecho ambiental coherente con la escena cuando se configura `"auto"`.

    Prioriza `ambient_sound_profile` y `weather_hint` (provenientes de `environment_lock`),
    luego menciones explícitas de lluvia/zumbido/ruido blanco en `text_hint`,
    luego `environment` y finalmente palabras clave restantes en `text_hint`.
    En `sleep_history`, si `ambient_bed_track` es `None`, cae a `"room_tone"` para evitar
    silencio digital absoluto entre frases del TTS.
    """
    if ambient_bed_track is None:
        return "room_tone" if channel_mode == "sleep_history" else None
    raw = str(ambient_bed_track).strip()
    if not raw:
        return None
    if raw.lower() != "auto":
        return raw

    lock_hint = " ".join(part for part in (ambient_sound_profile, weather_hint) if part).lower()
    if lock_hint:
        for preset, keywords in _AMBIENT_BED_KEYWORDS:
            if _matches_ambient_keywords(lock_hint, keywords):
                return preset

    lowered_hint = text_hint.lower() if text_hint else ""
    if lowered_hint:
        for preset, keywords in _AMBIENT_BED_KEYWORDS:
            if preset in {"hum", "white_noise", "rain"} and _matches_ambient_keywords(lowered_hint, keywords):
                return preset

    if environment:
        mapped = _ENVIRONMENT_TO_AMBIENT_BED.get(environment.strip().lower())
        if mapped:
            return mapped

    if lowered_hint:
        for preset, keywords in _AMBIENT_BED_KEYWORDS:
            if _matches_ambient_keywords(lowered_hint, keywords):
                return preset

    return "night" if channel_mode == "sleep_history" else "wind"


def _resolve_ambient_bed(
    ambient_bed_track: str | Path | None,
    ambient_dir: Path,
) -> tuple[str | None, Path | None]:
    """Resuelve el lecho ambiental continuo: archivo en `assets/ambient/` o preset procedural."""
    if ambient_bed_track is None:
        return None, None
    raw = str(ambient_bed_track).strip()
    if not raw:
        return None, None

    lowered = raw.lower()
    if lowered in AMBIENT_BED_PRESETS:
        # Si el usuario colocó un archivo real (ej. assets/ambient/fireplace.wav), preferirlo
        for base_dir in (Path("assets/ambient"), ambient_dir):
            if base_dir.is_dir():
                for ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
                    candidate = base_dir / f"{lowered}{ext}"
                    if candidate.is_file():
                        return "file", candidate
        return lowered, None

    direct = Path(raw)
    if direct.is_file():
        return "file", direct

    for base_dir in (ambient_dir, Path("assets/ambient")):
        candidate = base_dir / raw
        if candidate.is_file():
            return "file", candidate

    return None, None


def build_crossfaded_loop_tile(
    input_audio: str | Path,
    output_wav: str | Path,
    *,
    crossfade_sec: float = DEFAULT_AMBIENT_BED_CROSSFADE_SEC,
    sample_rate: int = TTS_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
    logger: Any = None,
) -> Path:
    """Crea un tile WAV con crossfade en el empalme para loopeo continuo sin clicks."""
    log = logger or get_logger(__name__)
    src = Path(input_audio)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    clip_dur = get_audio_duration_sec(src, logger=log)
    xfade = min(max(0.0, crossfade_sec), clip_dur / 3.0)
    channel_layout = "mono" if channels == 1 else "stereo"

    if xfade < 0.05 or clip_dur <= 2.0 * xfade + 0.05:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            TTS_CODEC,
            str(dst),
        ]
        run_cmd(cmd, logger=log)
        return dst

    tail_start = clip_dur - xfade
    filter_complex = (
        f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},asplit=3[a_head][a_mid][a_tail];"
        f"[a_head]atrim=start=0:end={xfade:.6f},asetpts=PTS-STARTPTS[head];"
        f"[a_mid]atrim=start={xfade:.6f}:end={tail_start:.6f},asetpts=PTS-STARTPTS[mid];"
        f"[a_tail]atrim=start={tail_start:.6f}:end={clip_dur:.6f},asetpts=PTS-STARTPTS[tail];"
        f"[tail][head]acrossfade=d={xfade:.6f}:c1=tri:c2=tri[seam];"
        f"[mid][seam]concat=n=2:v=0:a=1[tile]"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-filter_complex",
        filter_complex,
        "-map",
        "[tile]",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        TTS_CODEC,
        str(dst),
    ]
    run_cmd(cmd, logger=log)
    return dst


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
    has_music: bool = True,
    flatten_music_dynamics: bool = False,
    ambient_bed_preset: str | None = None,
    has_ambient_bed_file: bool = False,
    ambient_bed_db: float = DEFAULT_AMBIENT_BED_DB,
    ambient_bed_target_lufs: float | None = None,
    soften_ambient_bed: bool = False,
    enable_ambient_bed_ducking: bool = False,
    ambient_bed_ducking_attack_ms: float = DEFAULT_AMBIENT_BED_DUCKING_ATTACK_MS,
    ambient_bed_ducking_release_ms: float = DEFAULT_AMBIENT_BED_DUCKING_RELEASE_MS,
    ambient_bed_ducking_threshold: float = DEFAULT_AMBIENT_BED_DUCKING_THRESHOLD,
    ambient_bed_ducking_ratio: float = DEFAULT_AMBIENT_BED_DUCKING_RATIO,
) -> str:
    """Construye el grafo de filtros FFmpeg para mezclar voz + música + lecho ambiental opcional."""
    channel_layout = "mono" if channels == 1 else "stereo"
    clamped_fade = min(max(0.0, fade_sec), voice_duration / 2.0)
    fade_out_start = max(0.0, voice_duration - clamped_fade)
    limiter = f"alimiter=limit={limiter_ceiling}:attack=5:release=50:level=disabled"

    parts: list[str] = []
    mix_inputs: list[str] = ["[voice_mix]"]

    has_bed_layer = has_ambient_bed_file or (ambient_bed_preset is not None)
    use_ducking = has_music and enable_ducking
    use_bed_ducking = has_bed_layer and enable_ambient_bed_ducking
    voice_splits: list[str] = ["[voice_mix]"]
    if use_ducking:
        voice_splits.append("[voice_sc]")
    if use_bed_ducking:
        voice_splits.append("[voice_bed_sc]")

    if len(voice_splits) > 1:
        parts.append(
            f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
            f"asplit={len(voice_splits)}{''.join(voice_splits)}"
        )
    else:
        parts.append(
            f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout}[voice_mix]"
        )

    if has_music:
        dynamics_prefix = ""
        if flatten_music_dynamics:
            # Aplana crescendos y filtra subgraves oscuros para que la cama suene cálida y suave
            dynamics_prefix = (
                "highpass=f=110:p=1,equalizer=f=85:t=q:w=1.2:g=-4.5,"
                "acompressor=threshold=-22dB:ratio=6:attack=15:release=300:knee=6:makeup=1,"
                "alimiter=limit=0.35:attack=5:release=120:level=disabled,"
            )
        parts.append(
            f"[1:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
            f"atrim=0:{voice_duration:.6f},asetpts=PTS-STARTPTS,"
            f"{dynamics_prefix}"
            f"volume={music_gain_db}dB,"
            f"afade=t=in:st=0:d={clamped_fade:.6f},"
            f"afade=t=out:st={fade_out_start:.6f}:d={clamped_fade:.6f}[amb_bed]"
        )
        if use_ducking:
            parts.append(
                f"[amb_bed][voice_sc]sidechaincompress="
                f"threshold={ducking_threshold}:ratio={ducking_ratio}:"
                f"attack={ducking_attack_ms}:release={ducking_release_ms}:makeup=1:knee=3[amb_ducked]"
            )
            mix_inputs.append("[amb_ducked]")
        else:
            mix_inputs.append("[amb_bed]")

    bed_level_filter = (
        f"loudnorm=I={ambient_bed_target_lufs:.1f}:TP=-3.0:LRA=7"
        if ambient_bed_target_lufs is not None
        else f"volume={ambient_bed_db}dB"
    )
    if has_ambient_bed_file:
        bed_input_idx = 2 if has_music else 1
        bed_soften_prefix = (
            "highpass=f=130:p=1,lowpass=f=1800:p=1,highshelf=f=1400:t=q:w=0.7:g=-3.0,"
            if soften_ambient_bed
            else ""
        )
        parts.append(
            f"[{bed_input_idx}:a]aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
            f"atrim=0:{voice_duration:.6f},asetpts=PTS-STARTPTS,"
            f"{bed_soften_prefix}"
            f"{bed_level_filter},"
            f"afade=t=in:st=0:d={clamped_fade:.6f},"
            f"afade=t=out:st={fade_out_start:.6f}:d={clamped_fade:.6f}[bed_layer]"
        )
        if use_bed_ducking:
            parts.append(
                f"[bed_layer][voice_bed_sc]sidechaincompress="
                f"threshold={ambient_bed_ducking_threshold}:ratio={ambient_bed_ducking_ratio}:"
                f"attack={ambient_bed_ducking_attack_ms}:release={ambient_bed_ducking_release_ms}:"
                f"makeup=1:knee=6[bed_ducked]"
            )
            mix_inputs.append("[bed_ducked]")
        else:
            mix_inputs.append("[bed_layer]")
    elif ambient_bed_preset is not None:
        if ambient_bed_preset not in AMBIENT_BED_PRESETS:
            raise ValueError(f"Preset de lecho ambiental no soportado: {ambient_bed_preset!r}")
        if ambient_bed_preset == "fireplace":
            parts.append(
                f"anoisesrc=c=brown:r={sample_rate}:a=0.45,"
                f"lowpass=f=350:p=1,tremolo=f=0.35:d=0.3,volume=+14dB[bed_fire_low]"
            )
            parts.append(
                f"anoisesrc=c=pink:r={sample_rate}:a=0.14,"
                f"bandpass=f=2400:width_type=q:w=1.8,tremolo=f=6.5:d=0.85,volume=+7dB[bed_fire_crackle]"
            )
            parts.append(
                f"[bed_fire_low][bed_fire_crackle]amix=inputs=2:duration=shortest:normalize=0,"
                f"aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
                f"atrim=0:{voice_duration:.6f},asetpts=PTS-STARTPTS,"
                f"{bed_level_filter},"
                f"afade=t=in:st=0:d={clamped_fade:.6f},"
                f"afade=t=out:st={fade_out_start:.6f}:d={clamped_fade:.6f}[bed_layer]"
            )
        else:
            preset_chain = AMBIENT_BED_PRESETS[ambient_bed_preset].format(sample_rate=sample_rate)
            preset_soften_prefix = (
                "highpass=f=130:p=1,lowpass=f=1800:p=1,"
                if soften_ambient_bed
                else ""
            )
            parts.append(
                f"{preset_chain},"
                f"{preset_soften_prefix}"
                f"aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
                f"atrim=0:{voice_duration:.6f},asetpts=PTS-STARTPTS,"
                f"{bed_level_filter},"
                f"afade=t=in:st=0:d={clamped_fade:.6f},"
                f"afade=t=out:st={fade_out_start:.6f}:d={clamped_fade:.6f}[bed_layer]"
            )
        if use_bed_ducking:
            parts.append(
                f"[bed_layer][voice_bed_sc]sidechaincompress="
                f"threshold={ambient_bed_ducking_threshold}:ratio={ambient_bed_ducking_ratio}:"
                f"attack={ambient_bed_ducking_attack_ms}:release={ambient_bed_ducking_release_ms}:"
                f"makeup=1:knee=6[bed_ducked]"
            )
            mix_inputs.append("[bed_ducked]")
        else:
            mix_inputs.append("[bed_layer]")

    mix_labels = "".join(mix_inputs)
    parts.append(
        f"{mix_labels}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,"
        f"{limiter}[out]"
    )
    return ";".join(parts)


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
    ducking_threshold: float = DEFAULT_DUCKING_THRESHOLD,
    ducking_ratio: float = DEFAULT_DUCKING_RATIO,
    ambient_dir: str | Path = DEFAULT_AMBIENT_DIR,
    ambient_fade_sec: float = DEFAULT_AMBIENT_FADE_SEC,
    voice_postprocess_profile: str = "none",
    flatten_music_dynamics: bool = False,
    ambient_bed_track: str | Path | None = None,
    ambient_bed_db: float = DEFAULT_AMBIENT_BED_DB,
    ambient_bed_target_lufs: float | None = None,
    ambient_bed_crossfade_sec: float = DEFAULT_AMBIENT_BED_CROSSFADE_SEC,
    enable_ambient_bed_ducking: bool | None = None,
    two_pass: bool = True,
    logger: Any = None,
) -> MasterResult:
    """Post-procesa y normaliza la voz, y mezcla música y/o lecho ambiental hacia `03_master.wav`."""
    effective_voice_lufs = target_voice_lufs if target_voice_lufs is not None else target_lufs
    effective_music_db = music_gain_db_under_voice if music_gain_db_under_voice is not None else ambient_db

    if effective_voice_lufs > 0.0:
        raise ValueError("`target_lufs`/`target_voice_lufs` debe ser menor o igual a 0.0.")
    if effective_music_db > 0.0:
        raise ValueError("`ambient_db`/`music_gain_db_under_voice` debe ser menor o igual a 0.0.")
    if ambient_bed_db > 0.0:
        raise ValueError("`ambient_bed_db` debe ser menor o igual a 0.0.")

    log = logger or get_logger(__name__)
    voice_path = Path(voice_clean_wav)
    if not voice_path.is_file():
        raise FileNotFoundError(f"Archivo de voz no encontrado: {voice_path}")

    master_path = Path(output_master_wav)
    master_path.parent.mkdir(parents=True, exist_ok=True)
    amb_dir = Path(ambient_dir)

    with tempfile.TemporaryDirectory(prefix="audio_master_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        voice_for_norm = voice_path
        if voice_postprocess_profile and voice_postprocess_profile != "none":
            processed_wav = tmp_dir / "voice_postprocessed.wav"
            voice_for_norm = apply_voice_postprocess(
                voice_path,
                processed_wav,
                profile=voice_postprocess_profile,
                logger=log,
            )

        normalized_wav = tmp_dir / "voice_normalized.wav"
        lufs_measured = _normalize_voice_wav(
            voice_for_norm,
            normalized_wav,
            target_lufs=effective_voice_lufs,
            two_pass=two_pass,
            logger=log,
        )

        ambient_path = _resolve_ambient_path(ambient_track, amb_dir)
        bed_kind, bed_path = _resolve_ambient_bed(ambient_bed_track, amb_dir)
        if ambient_bed_track and bed_kind is None:
            log.warning(
                "Lecho ambiental `%s` no encontrado ni reconocido como preset (`fireplace`/`wind`/`rain`/`night`/`hum`/`white_noise`/`ocean`); se omite.",
                ambient_bed_track,
            )

        has_music = ambient_path is not None
        has_bed = bed_kind is not None

        if not has_music and not has_bed:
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

        if ambient_track and not has_music:
            log.warning(
                "Pista musical `%s` no encontrada en `%s`; se mezclará solo el lecho ambiental.",
                ambient_track,
                amb_dir,
            )

        voice_duration = get_audio_duration_sec(normalized_wav, logger=log)
        effective_bed_input = bed_path
        if bed_kind == "file" and bed_path is not None:
            bed_dur = get_audio_duration_sec(bed_path, logger=log)
            if bed_dur < voice_duration and ambient_bed_crossfade_sec > 0:
                effective_bed_input = build_crossfaded_loop_tile(
                    bed_path,
                    tmp_dir / "ambient_bed_loop_tile.wav",
                    crossfade_sec=ambient_bed_crossfade_sec,
                    logger=log,
                )

        filter_complex = build_master_mix_filter(
            voice_duration=voice_duration,
            music_gain_db=effective_music_db,
            fade_sec=ambient_fade_sec,
            enable_ducking=enable_ducking,
            ducking_attack_ms=ducking_attack_ms,
            ducking_release_ms=ducking_release_ms,
            ducking_threshold=ducking_threshold,
            ducking_ratio=ducking_ratio,
            has_music=has_music,
            flatten_music_dynamics=flatten_music_dynamics,
            ambient_bed_preset=bed_kind if bed_kind in AMBIENT_BED_PRESETS else None,
            has_ambient_bed_file=bed_kind == "file",
            ambient_bed_db=ambient_bed_db,
            ambient_bed_target_lufs=ambient_bed_target_lufs,
            soften_ambient_bed=(
                voice_postprocess_profile == "sleep_warm"
                or (bed_path is not None and "rain" in bed_path.name.lower())
            ),
            enable_ambient_bed_ducking=(
                enable_ambient_bed_ducking
                if enable_ambient_bed_ducking is not None
                else (voice_postprocess_profile == "sleep_warm")
            ),
        )

        cmd = ["ffmpeg", "-y", "-i", str(normalized_wav)]
        if has_music:
            assert ambient_path is not None
            cmd.extend(["-stream_loop", "-1", "-i", str(ambient_path)])
        if bed_kind == "file":
            assert effective_bed_input is not None
            cmd.extend(["-stream_loop", "-1", "-i", str(effective_bed_input)])

        cmd.extend(
            [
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
        )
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
