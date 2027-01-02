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
import wave
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.dialogue_voices import DialogueCue
from src.models import Scene, SceneTiming
from src.providers.tts import (
    TTS_CHANNELS,
    TTS_CODEC,
    TTS_SAMPLE_RATE,
    TTSProvider,
    get_audio_duration_sec,
)
from src.tts_text_normalizer import (
    DIALOGUE_VOICE_TAG_RE,
    PreTTSSanitizationError,
    clean_single_newlines,
    count_alnum_chars,
    normalize_tts_punctuation,
    protect_dialogue_voice_tags,
    restore_dialogue_voice_tags,
    sanitize_pre_tts_text,
    sanitize_text_for_tts,
    split_sentences_safe,
)
from src.utils import get_logger, run_cmd

# Frecuencia nativa de YouTube para `03_master.wav`. La voz limpia que alinea Whisper sigue en `TTS_SAMPLE_RATE`.
MASTER_SAMPLE_RATE = 48000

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
    # `wind` filtra ráfagas agudas (> 480 Hz) para ser apto para sueño.
    "wind": "anoisesrc=c=brown:r={sample_rate}:a=0.42,highpass=f=110:p=1,bandpass=f=210:width_type=q:w=0.60,lowpass=f=480:p=1,volume=+14dB",
    "rain": "anoisesrc=c=pink:r={sample_rate}:a=0.45,highpass=f=220:p=1,lowpass=f=1800:p=1,highshelf=f=1400:t=q:w=0.7:g=-3.0,volume=+16dB",
    "night": "anoisesrc=c=brown:r={sample_rate}:a=0.45,highpass=f=130:p=1,lowpass=f=520:p=1,equalizer=f=90:t=q:w=1.2:g=-5.0,volume=+14dB",
    "fireplace": "anoisesrc=c=brown:r={sample_rate}:a=0.45,highpass=f=110:p=1,lowpass=f=380:p=1,tremolo=f=0.35:d=0.3,volume=+14dB",
    "hum": "anoisesrc=c=brown:r={sample_rate}:a=0.50,highpass=f=90:p=1,lowpass=f=320:p=1,equalizer=f=120:t=q:w=1.8:g=2.5,volume=+12dB",
    "white_noise": "anoisesrc=c=pink:r={sample_rate}:a=0.40,highpass=f=140:p=1,lowpass=f=2200:p=1,highshelf=f=1500:t=q:w=0.7:g=-3.5,volume=+16dB",
    "ocean": "anoisesrc=c=brown:r={sample_rate}:a=0.48,highpass=f=120:p=1,lowpass=f=920:p=1,tremolo=f=0.12:d=0.45,volume=+15dB",
    "room_tone": "anoisesrc=c=brown:r={sample_rate}:a=0.35,highpass=f=130:p=1,lowpass=f=420:p=1,volume=+13dB",
    # Bed específico para Relatos Nocturnos: noche rural sutil + sub-drone oscuro controlado (-28 a -32 dB bajo voz)
    "relatos_nocturnos": "anoisesrc=c=brown:r={sample_rate}:a=0.44,highpass=f=55:p=1,lowpass=f=460:p=1,equalizer=f=72:t=q:w=1.6:g=3.5,tremolo=f=0.12:d=0.22,volume=+13dB",
}

TREMOLO_MIN_FREQ_HZ = 0.1
TREMOLO_MAX_FREQ_HZ = 20000.0
_TREMOLO_FREQ_RE = re.compile(r"(tremolo=[^,;]*?\bf=)(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def clamp_tremolo_freq(freq: float) -> float:
    """Clampea la frecuencia de FFmpeg `tremolo` al rango válido [0.1, 20000.0] Hz."""
    return max(TREMOLO_MIN_FREQ_HZ, min(TREMOLO_MAX_FREQ_HZ, float(freq)))


def sanitize_tremolo_filters(filter_str: str) -> str:
    """Aplica clamp defensivo [0.1, 20000.0] a todo parámetro `tremolo=f=...` en una cadena FFmpeg."""
    if not filter_str or "tremolo=" not in filter_str.lower():
        return filter_str

    def _repl(match: re.Match[str]) -> str:
        prefix, raw_val = match.group(1), match.group(2)
        clamped = clamp_tremolo_freq(float(raw_val))
        return f"{prefix}{clamped:g}"

    return _TREMOLO_FREQ_RE.sub(_repl, filter_str)

CONFESIONES_MAX_SILENCE_SEC = 0.38
RELATOS_MAX_INTRA_SCENE_SILENCE_SEC = 0.85
SLEEP_CONTINUOUS_BED_TARGET_LUFS = -32.0
CHANNEL_MUSIC_EXTENSIONS: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac")


def list_channel_music_tracks(music_dir: str | Path | None) -> list[Path]:
    """Lista pistas musicales válidas dentro de una carpeta de música por canal (ej. `assets/music/confesiones/`)."""
    if not music_dir:
        return []
    folder = Path(music_dir)
    if not folder.is_dir():
        return []
    tracks = [
        p
        for p in sorted(folder.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() in CHANNEL_MUSIC_EXTENSIONS
    ]
    return tracks


def resolve_channel_ambient_track(
    ambient_track: str | None,
    *,
    music_dir: str | None = None,
    seed: str | None = None,
) -> tuple[str | None, bool]:
    """Resuelve la pista de música de fondo priorizando `music_dir` del canal si tiene pistas cargadas.

    Devuelve `(ruta_pista, viene_de_music_dir)`.
    """
    tracks = list_channel_music_tracks(music_dir)
    if tracks:
        if seed:
            idx = sum(ord(ch) for ch in seed) % len(tracks)
            return str(tracks[idx]), True
        import random
        return str(random.choice(tracks)), True
    return ambient_track, False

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
    """Resuelve el perfil de pausas efectivo (`sleep_history`, `archive_documentary`, `audiobook` o `uniform`)."""
    if pacing_profile in {"sleep_history", "archive_documentary", "audiobook", "uniform"}:
        return pacing_profile
    if channel_mode == "sleep_history":
        return "sleep_history"
    if channel_mode == "confesiones_venganza":
        return "audiobook"
    if channel_mode == "archive_documentary":
        return "archive_documentary"
    return "uniform"


EDGE_BROADCAST_VOICE_EQ_FILTER = (
    "highpass=f=80,"
    "equalizer=f=180:t=q:w=1.2:g=2,"
    "equalizer=f=3500:t=q:w=1.5:g=1.5,"
    "acompressor=threshold=-18dB:ratio=2.5:attack=20:release=200:knee=4:makeup=1"
)
AUDIOBOOK_VOICE_EQ_FILTER = (
    "highpass=f=80,"
    "equalizer=f=6500:t=q:w=1.8:g=-3.0,"
    "acompressor=threshold=-18dB:ratio=3:attack=20:release=200:knee=4:makeup=1"
)
EDGE_BROADCAST_LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"

AUDIOBOOK_CLAUSE_PAUSE_MS: int = 250
AUDIOBOOK_SENTENCE_PAUSE_MS: tuple[int, int] = (250, 250)
AUDIOBOOK_PARAGRAPH_PAUSE_MS: tuple[int, int] = (500, 500)
# Pausa dramática antes de una Actualización; es la única que puede superar el techo intra-escena.
AUDIOBOOK_UPDATE_PAUSE_MS: int = 700
AUDIOBOOK_UPDATE_SFX_MS: int = 380
# Techo duro de silencio dentro de una escena y margen que se conserva en los bordes de cada fragmento TTS
AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS: int = 700
AUDIOBOOK_EDGE_PAD_MS: int = 25
# Micro-fade de cada fragmento (10–15 ms): cae sobre el margen de silencio, no sobre la voz
AUDIOBOOK_CHUNK_FADE_MS: int = 12
# Cortes dentro de una misma oración (solo con `chunk_words_range`): respiro en la coma y casi nada en la conjunción
AUDIOBOOK_COMMA_CHUNK_PAUSE_MS: tuple[int, int] = (120, 160)
AUDIOBOOK_BREATH_CHUNK_PAUSE_MS: int = 60
CONFESIONES_TITLE_PAUSE_MS: int = 450
CONFESIONES_CTA_PAUSE_MS: int = 350
DEFAULT_INTRO_CTA_TEXT = "Antes de empezar, suscríbete para nuevas historias todos los días."

LOFI_DUCKING_ATTACK_MS: float = 40.0
LOFI_DUCKING_RELEASE_MS: float = 600.0
LOFI_DUCKING_THRESHOLD: float = 0.05
LOFI_DUCKING_RATIO: float = 2.0
# -1.5 dBFS por muestra: deja margen para que el true peak entre muestras no pase de -1.0 dBFS
LOFI_LIMITER_CEILING: float = 0.8414
# Corrección máxima al igualar la sonoridad de la pista con la voz (evita amplificar pistas casi mudas)
MAX_MUSIC_LOUDNESS_OFFSET_DB: float = 12.0

# Pausa entre una réplica con segunda voz y su acotación ("...", me dijo)
DIALOGUE_INLINE_PAUSE_MS: int = 120
# Lo mismo tras una réplica fuerte: la frase queda en el aire antes de `me dijo Ana con una sonrisa burlona`
STRONG_DIALOGUE_INLINE_PAUSE_MS: int = 350
# Remate: última oración de un párrafo, corta y aislada (`El silencio se hizo eterno.`)
PUNCHLINE_MAX_WORDS: int = 8
# Entrada y salida de la tarjeta inicial. La entrada suena sola: la voz arranca `CARD_SFX_LEAD_IN_MS` después.
CARD_SFX_IN_MS: int = 320
CARD_SFX_OUT_MS: int = 300
CARD_SFX_LEAD_IN_MS: int = 250
_DIALOGUE_PITCH_SHIFT_MAP: dict[str, float] = {
    "VOZ_FEMENINA": 1.035,
    "VOZ_MASCULINA": 0.965,
    "ANTAGONISTA": 0.97,
    "VOZ_SECUNDARIA": 1.025,
}
_AUDIOBOOK_UPDATE_START_RE = re.compile(
    r"^\s*(?:(?:primera|segunda|tercera|[uú]ltima|nueva)\s+actualizaci[oó]n|actualizaci[oó]n\s+final|actualizaci[oó]n\b)",
    re.IGNORECASE,
)


def _apply_subtle_voice_shift_wav(
    input_wav: str | Path,
    output_wav: str | Path,
    *,
    pitch_factor: float,
    sample_rate: int = TTS_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
    logger: Any = None,
) -> Path:
    """Aplica un micro-ajuste sutil de tono sin alterar la duración perceptible (vía FFmpeg `asetrate`+`atempo`)."""
    log = logger or get_logger(__name__)
    src = Path(input_wav)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    clamped = max(0.92, min(1.08, float(pitch_factor)))
    shifted_rate = max(8000, int(round(sample_rate * clamped)))
    tempo_comp = round(1.0 / clamped, 4)
    af = f"asetrate={shifted_rate},aresample={sample_rate},atempo={tempo_comp}"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-af",
        af,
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


def parse_dialogue_voice_segments(text: str) -> list[tuple[str, str | None]]:
    """Separa bloques con etiquetas de voz secundaria (`[VOZ_FEMENINA]`, `[ANTAGONISTA]`, etc.) sin filtrarlos al TTS.

    Devuelve una lista de `(texto_limpio, etiqueta_en_mayusculas | None)`.
    """
    if not text or not DIALOGUE_VOICE_TAG_RE.search(text):
        cleaned = (text or "").strip()
        return [(cleaned, None)] if cleaned else []

    segments: list[tuple[str, str | None]] = []

    def _add_narration(raw: str) -> None:
        # La puntuación que cerraba la cita (`"...", me dijo` / `"...".`) no se sintetiza sola.
        chunk = raw.strip()
        if segments and segments[-1][1] is not None:
            chunk = re.sub(r"^[\s,.;:…]+", "", chunk)
        if count_alnum_chars(chunk) > 0:
            segments.append((chunk, None))

    pos = 0
    for match in DIALOGUE_VOICE_TAG_RE.finditer(text):
        if match.start() < pos:
            continue  # etiqueta repetida dentro de un tramo ya asignado
        _add_narration(text[pos : match.start()])
        tag = match.group(1).upper().replace(" ", "_")
        rest = text[match.end() :]
        # Capturar hasta el cierre de cita (`"` / `”` / `»`) o fin de oración/línea
        quote_m = re.match(r'^\s*("[^"\n]+"|“[^”\n]+”|«[^»\n]+»)', rest)
        if quote_m:
            seg_text = quote_m.group(1).strip()
            pos = match.end() + quote_m.end()
        else:
            sent_m = re.match(r"^\s*[^\n.!?]+[.!?]?", rest)
            seg_text = sent_m.group(0).strip() if sent_m else rest.strip()
            pos = match.end() + (sent_m.end() if sent_m else len(rest))
        seg_text = DIALOGUE_VOICE_TAG_RE.sub("", seg_text)
        if count_alnum_chars(seg_text) > 0:
            segments.append((seg_text, tag))

    _add_narration(text[pos:])
    return segments


def _split_tagged_paragraph(paragraph: str) -> list[tuple[str, str]]:
    """Divide un párrafo con etiquetas de voz en `(fragmento, tipo_de_pausa)`.

    Cada réplica etiquetada queda entera, aunque tenga varias oraciones, para que no vuelva a la voz del narrador
    a mitad de la cita. Entre la réplica y su acotación la pausa es `inline`.
    """
    units: list[tuple[str, str]] = []
    parts = parse_dialogue_voice_segments(paragraph)
    for idx, (part, tag) in enumerate(parts):
        following = parts[idx + 1][0] if idx + 1 < len(parts) else ""
        if tag is not None:
            units.append((f"[{tag}]{part}", "inline" if following[:1].islower() else "sentence"))
            continue
        sentences = split_sentences_safe(part)
        units.extend((sentence, "sentence") for sentence in sentences)
        if sentences and following and not re.search(r"[.!?…][\"”»]?$", part):
            units[-1] = (units[-1][0], "inline")
    return units


_CHUNK_STRONG_BREAK_RE = re.compile(r"[;:—…][\"”»]?$")
_CHUNK_COMMA_BREAK_RE = re.compile(r",[\"”»]?$|[\"”»],$")
_CHUNK_CONJUNCTIONS = frozenset(
    "y e o u ni pero porque que cuando mientras aunque como donde sino pues para hasta desde sin".split()
)
# Giros de la historia: llevan un respiro más largo antes y después
_STORY_TWIST_RE = re.compile(
    r"^[¡¿\"“«\s]*(?:pero entonces|entonces lo (?:vi|entendí|supe)|fue entonces|fue ahí|ahí fue cuando|hasta que|"
    r"de repente|de pronto|resulta que|resultó que|lo que (?:\w+ ){1,3}no sab[íi]an?|lo peor|"
    r"y ahí (?:lo )?(?:entendí|supe|vi)|en ese momento|esa misma (?:tarde|noche))\b",
    re.IGNORECASE,
)


def split_sentence_into_chunks(sentence: str, words_range: tuple[int, int]) -> list[tuple[str, str]]:
    """Divide una oración en fragmentos de síntesis de `words_range` palabras: `(fragmento, tipo_de_corte)`.

    Solo corta en `;`, `:`, `—`, `…`, en comas o, si no hay, antes de una conjunción (`comma` / `breath`); sin un
    corte natural deja la oración entera. No cambia ninguna palabra: en un corte sin puntuación agrega una coma,
    que solo oye el motor, para que no cierre la entonación como si terminara la frase. El último tipo es `end`.
    """
    min_words, max_words = words_range
    words = sentence.split()
    total = len(words)
    if total <= max_words:
        return [(sentence, "end")]

    break_costs: dict[int, float] = {0: 0.0, total: 0.0}
    for idx in range(1, total):
        prev_word, next_word = words[idx - 1], words[idx]
        if prev_word.lower().rstrip(",") in _CHUNK_CONJUNCTIONS:
            continue  # "...durante meses y, / en la reunión" dejaría la conjunción colgada
        if _CHUNK_STRONG_BREAK_RE.search(prev_word):
            break_costs[idx] = 0.5
        elif _CHUNK_COMMA_BREAK_RE.search(prev_word):
            break_costs[idx] = 1.0
        elif next_word.lower().rstrip(",") in _CHUNK_CONJUNCTIONS:
            # "Sánchez y Asociados" no se parte
            following = words[idx + 1] if idx + 1 < total else ""
            if not (prev_word[:1].isupper() and following[:1].isupper()):
                break_costs[idx] = 4.0

    def _length_cost(length: int) -> float:
        return 3.0 * max(0, length - max_words) + 1.0 * max(0, min_words - length)

    # Partición de costo mínimo entre los cortes posibles
    best: dict[int, tuple[float, int]] = {0: (0.0, 0)}
    positions = sorted(break_costs)
    for end in positions[1:]:
        best[end] = min(
            (best[start][0] + _length_cost(end - start) + break_costs[end], start)
            for start in positions
            if start < end
        )
    cuts = [total]
    while cuts[-1] > 0:
        cuts.append(best[cuts[-1]][1])
    cuts.reverse()

    chunks: list[tuple[str, str]] = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        text = " ".join(words[start:end])
        if end == total:
            chunks.append((text, "end"))
        elif break_costs[end] >= 4.0:
            chunks.append((f"{text},", "breath"))
        else:
            chunks.append((text, "comma"))
    return chunks


@dataclass(slots=True, frozen=True)
class _DialogueSpan:
    """Relación de un fragmento con los diálogos: si arranca en uno, si contiene uno y si es mayormente cita.

    Una palabra entre comillas en medio de la narración (las llamadas "urgentes") no es diálogo.
    """

    starts_quoted: bool
    has_dialogue: bool
    mostly_quoted: bool


def _dialogue_spans(fragments: list[str]) -> list[_DialogueSpan]:
    """Sigue las comillas a lo largo de fragmentos consecutivos: una cita puede abarcar varios."""
    spans: list[_DialogueSpan] = []
    inside = False
    for fragment in fragments:
        text = DIALOGUE_VOICE_TAG_RE.sub("", fragment).strip()
        starts = inside or text[:1] in tuple("\"“«")
        introduces = re.search(r":\s*[\"“«]", text) is not None
        quoted_chars = spoken_chars = 0
        for ch in text:
            if ch == '"':
                inside = not inside
            elif ch in "“«":
                inside = True
            elif ch in "”»":
                inside = False
            elif ch.isalnum():
                spoken_chars += 1
                quoted_chars += inside
        mostly = quoted_chars * 2 >= max(1, spoken_chars)
        spans.append(_DialogueSpan(starts, starts or introduces or mostly, mostly))
    return spans


def _chunk_break_pause_ms(kind: str, seed: str) -> int:
    if kind == "breath":
        return AUDIOBOOK_BREATH_CHUNK_PAUSE_MS
    return _deterministic_pause_in_range(*AUDIOBOOK_COMMA_CHUNK_PAUSE_MS, seed)


def generate_update_transition_sfx_wav(
    output_wav: str | Path,
    *,
    duration_ms: int = AUDIOBOOK_UPDATE_SFX_MS,
    sample_rate: int = TTS_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
    logger: Any = None,
) -> Path:
    """Genera un SFX sutil procedural (chime/swoosh suave) para transiciones de 'Actualización' vía FFmpeg."""
    log = logger or get_logger(__name__)
    target = Path(output_wav)
    target.parent.mkdir(parents=True, exist_ok=True)
    dur_sec = max(0.15, duration_ms / 1000.0)
    fade_out_st = max(0.05, dur_sec - 0.22)
    expr = "0.09*sin(2*PI*528*t)+0.045*sin(2*PI*792*t)"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"aevalsrc='{expr}':s={sample_rate}:d={dur_sec:.3f}",
        "-af",
        f"afade=t=in:st=0:d=0.04,afade=t=out:st={fade_out_st:.3f}:d=0.22,volume=-14dB",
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


def generate_card_sfx_wav(
    output_wav: str | Path,
    *,
    entering: bool,
    sample_rate: int = MASTER_SAMPLE_RATE,
    logger: Any = None,
) -> Path:
    """Soplo suave de la tarjeta inicial: sube y queda más brillante al entrar; baja y más grave al salir."""
    target = Path(output_wav)
    target.parent.mkdir(parents=True, exist_ok=True)
    dur_sec = (CARD_SFX_IN_MS if entering else CARD_SFX_OUT_MS) / 1000.0
    rise = dur_sec * (0.6 if entering else 0.25)
    center_hz = 1500 if entering else 900
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anoisesrc=c=pink:r={sample_rate}:a=0.5:d={dur_sec:.3f}:seed=7",
        "-af",
        f"bandpass=f={center_hz}:width_type=q:w=0.8,"
        f"afade=t=in:st=0:d={rise:.3f}:curve=qsin,afade=t=out:st={rise:.3f}:d={dur_sec - rise:.3f}:curve=qsin,volume=-12dB",
        "-ar",
        str(sample_rate),
        "-ac",
        str(TTS_CHANNELS),
        "-c:a",
        TTS_CODEC,
        str(target),
    ]
    run_cmd(cmd, logger=logger or get_logger(__name__))
    return target


def overlay_card_sfx(
    voice_wav: str | Path,
    output_wav: str | Path,
    *,
    card_out_ms: int,
    logger: Any = None,
) -> Path:
    """Suma la entrada (0 ms) y la salida (`card_out_ms`) de la tarjeta a la voz ya normalizada, sin cambiar su duración."""
    target = Path(output_wav)
    sfx_in = generate_card_sfx_wav(target.with_name("card_in.wav"), entering=True, logger=logger)
    sfx_out = generate_card_sfx_wav(target.with_name("card_out.wav"), entering=False, logger=logger)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(voice_wav),
        "-i",
        str(sfx_in),
        "-i",
        str(sfx_out),
        "-filter_complex",
        f"[2:a]adelay={card_out_ms}:all=1[out_sfx];[0:a][1:a][out_sfx]amix=inputs=3:duration=first:normalize=0[out]",
        "-map",
        "[out]",
        "-ar",
        str(MASTER_SAMPLE_RATE),
        "-ac",
        str(TTS_CHANNELS),
        "-c:a",
        TTS_CODEC,
        str(target),
    ]
    run_cmd(cmd, logger=logger or get_logger(__name__))
    return target


def build_crossfaded_music_loop_wav(
    input_music: str | Path,
    output_wav: str | Path,
    *,
    target_duration_sec: float,
    crossfade_sec: float = 3.0,
    sample_rate: int = MASTER_SAMPLE_RATE,
    channels: int = TTS_CHANNELS,
    logger: Any = None,
) -> Path:
    """Crea un loop limpio de música Lo-Fi con crossfade suave (`acrossfade`) hasta cubrir `target_duration_sec`."""
    log = logger or get_logger(__name__)
    src = Path(input_music)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    track_dur = max(1.0, get_audio_duration_sec(src, logger=log))
    effective_xfade = min(max(0.0, crossfade_sec), track_dur * 0.25)

    if track_dur >= target_duration_sec or effective_xfade < 0.2:
        cmd = [
            "ffmpeg",
            "-y",
            "-stream_loop",
            "-1",
            "-i",
            str(src),
            "-t",
            f"{target_duration_sec:.3f}",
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

    effective_step = max(1.0, track_dur - effective_xfade)
    repeats = min(40, max(2, int(target_duration_sec / effective_step) + 2))
    cmd = ["ffmpeg", "-y"]
    for _ in range(repeats):
        cmd.extend(["-i", str(src)])
    filter_parts: list[str] = []
    prev = "[0:a]"
    for idx in range(1, repeats):
        out_lbl = f"[m{idx}]"
        filter_parts.append(f"{prev}[{idx}:a]acrossfade=d={effective_xfade:.3f}:c1=tri:c2=tri{out_lbl}")
        prev = out_lbl
    filter_parts.append(f"{prev}atrim=0:{target_duration_sec:.3f},asetpts=PTS-STARTPTS[mout]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[mout]",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            TTS_CODEC,
            str(dst),
        ]
    )
    run_cmd(cmd, logger=log)
    return dst


def resolve_voice_postprocess_profile(
    profile: str | None,
    channel_mode: str | None = None,
) -> str:
    """Resuelve el perfil de post-procesamiento FFmpeg de voz."""
    if profile in {"sleep_warm", "documentary_clear", "edge_broadcast", "audiobook_clean", "none"}:
        return profile
    if channel_mode == "sleep_history":
        return "sleep_warm"
    if channel_mode == "confesiones_venganza":
        return "audiobook_clean"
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
    emphasis_pause_ms_range: tuple[int, int] | None = None,
    update_pause_ms_range: tuple[int, int] | None = None,
    chunk_words_range: tuple[int, int] | None = None,
    punchline_pause_ms_range: tuple[int, int] | None = None,
    strong_tags: frozenset[str] = frozenset(),
    seed_key: str = "",
) -> list[tuple[str, int]]:
    """Segmenta un texto narrado en `(fragmento, pausa_posterior_ms)` según perfil.

    - `uniform`: devuelve un único fragmento sin pausas internas.
    - `sleep_history`: pausas largas y orgánicas entre oraciones (1.0–1.4s) y párrafos (2.0–2.8s).
    - `audiobook`: pausas controladas (250 ms en coma/oración, 500 ms en párrafo, 900 ms antes de "Actualización").
      Con `chunk_words_range` divide las oraciones largas en fragmentos de esa cantidad de palabras, y con
      `emphasis_pause_ms_range` alarga la pausa al entrar o salir de un diálogo y alrededor de un giro.
      Con `punchline_pause_ms_range`, los giros, los remates de párrafo y las réplicas de `strong_tags` llevan esa
      pausa, más larga, antes y después.
    - `archive_documentary`: pausas variables según puntuación (cláusulas/comas breves,
      oraciones normales, preguntas/elipsis, citas más largas y saltos de párrafo).
    """
    protected_text, voice_tags = protect_dialogue_voice_tags(text)
    sanitized = sanitize_text_for_tts(protected_text)
    cleaned = restore_dialogue_voice_tags(
        normalize_tts_punctuation(clean_single_newlines(sanitized)),
        voice_tags,
    )
    if not cleaned or count_alnum_chars(DIALOGUE_VOICE_TAG_RE.sub("", cleaned)) == 0:
        return []
    if pacing_profile == "uniform":
        return [(cleaned, 0)]

    paragraphs = [p.strip() for p in _PARAGRAPH_BOUNDARY_RE.split(cleaned) if p.strip()]
    if not paragraphs:
        return [(cleaned, 0)]

    # Construir lista plana de (texto, tipo_de_pausa) solo en límites de oración completa (sin partir en Dr./Mr./U.S.)
    raw_items: list[tuple[str, str]] = []
    for p_idx, paragraph in enumerate(paragraphs):
        sentences = (
            _split_tagged_paragraph(paragraph)
            if DIALOGUE_VOICE_TAG_RE.search(paragraph)
            else [(sentence, "sentence") for sentence in split_sentences_safe(paragraph)]
        )
        if not sentences:
            continue
        is_last_para = p_idx == len(paragraphs) - 1
        for s_idx, (sentence, inner_kind) in enumerate(sentences):
            is_last_sent = s_idx == len(sentences) - 1
            if is_last_sent and not is_last_para:
                final_kind = "paragraph"
            elif is_last_sent and is_last_para:
                final_kind = "end"
            else:
                final_kind = inner_kind

            is_tagged = DIALOGUE_VOICE_TAG_RE.search(sentence) is not None
            if pacing_profile == "audiobook" and chunk_words_range is not None and not is_tagged:
                for chunk, cut in split_sentence_into_chunks(sentence, chunk_words_range):
                    raw_items.append((chunk, final_kind if cut == "end" else cut))
            elif pacing_profile == "audiobook" and len(sentence) > 110 and not DIALOGUE_VOICE_TAG_RE.search(sentence):
                clauses = _split_long_documentary_sentence(sentence)
                for c_idx, clause in enumerate(clauses):
                    c_kind = final_kind if c_idx == len(clauses) - 1 else "clause"
                    raw_items.append((clause, c_kind))
            else:
                raw_items.append((sentence, final_kind))

    if len(raw_items) <= 1:
        return [(cleaned, 0)]

    spans = _dialogue_spans([text for text, _ in raw_items])
    # Un giro puede ocupar varios fragmentos: se marca la oración completa
    twists: list[bool] = []
    for idx, (seg_text, _kind) in enumerate(raw_items):
        continues = idx > 0 and raw_items[idx - 1][1] in {"comma", "breath", "clause", "inline"}
        twists.append(twists[-1] if continues else _STORY_TWIST_RE.search(seg_text) is not None)

    dramatic = pacing_profile == "audiobook" and punchline_pause_ms_range is not None
    strong = [
        (match := DIALOGUE_VOICE_TAG_RE.match(seg_text)) is not None and match.group(1).upper() in strong_tags
        for seg_text, _kind in raw_items
    ]
    # La acotación de una réplica fuerte (`me dijo Ana con una sonrisa burlona`) cierra con la misma pausa que ella
    closes_strong: list[bool] = []
    for idx, is_strong in enumerate(strong):
        continues = idx > 0 and raw_items[idx - 1][1] in {"inline", "comma", "breath", "clause"}
        closes_strong.append(is_strong or (continues and closes_strong[-1]))
    punchlines = [
        idx > 1
        and kind in {"paragraph", "end"}
        and raw_items[idx - 1][1] == raw_items[idx - 2][1] == "sentence"
        and len(seg_text.split()) <= PUNCHLINE_MAX_WORDS
        for idx, (seg_text, kind) in enumerate(raw_items)
    ]

    result: list[tuple[str, int]] = []
    for idx, (seg_text, kind) in enumerate(raw_items):
        if kind == "end" or idx == len(raw_items) - 1:
            result.append((seg_text, 0))
            continue

        seed = f"{seed_key}:{idx}:{seg_text[-32:]}"
        if kind == "inline":
            pause_ms = DIALOGUE_INLINE_PAUSE_MS
            if dramatic and strong[idx]:
                pause_ms = STRONG_DIALOGUE_INLINE_PAUSE_MS
            elif dramatic and strong[idx + 1]:
                pause_ms = _deterministic_pause_in_range(*punchline_pause_ms_range, seed)
            elif dramatic and emphasis_pause_ms_range and seg_text.endswith(":"):
                pause_ms = _deterministic_pause_in_range(*emphasis_pause_ms_range, seed)
            result.append((seg_text, pause_ms))
            continue

        if pacing_profile == "sleep_history":
            if kind == "paragraph":
                low, high = paragraph_pause_ms_range or SLEEP_PARAGRAPH_PAUSE_MS
            else:
                low, high = sentence_pause_ms_range or SLEEP_SENTENCE_PAUSE_MS
            pause_ms = _deterministic_pause_in_range(low, high, seed)
        elif pacing_profile == "audiobook":
            next_text = raw_items[idx + 1][0] if idx + 1 < len(raw_items) else ""
            if _AUDIOBOOK_UPDATE_START_RE.search(next_text):
                pause_ms = resolve_update_pause_ms(update_pause_ms_range, seed)
            elif (
                dramatic
                and kind in {"sentence", "paragraph"}
                and (closes_strong[idx] or strong[idx + 1] or twists[idx] or twists[idx + 1] or punchlines[idx + 1])
            ):
                pause_ms = min(
                    AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS,
                    _deterministic_pause_in_range(*punchline_pause_ms_range, seed),
                )
            elif kind == "comma" and emphasis_pause_ms_range and seg_text.endswith(":") and spans[idx + 1].starts_quoted:
                # `...y añadió en voz baja:` / `"No me digas..."`
                pause_ms = _deterministic_pause_in_range(*emphasis_pause_ms_range, seed)
            elif kind in {"comma", "breath"}:
                pause_ms = _chunk_break_pause_ms(kind, seed)
            elif kind == "clause":
                pause_ms = AUDIOBOOK_CLAUSE_PAUSE_MS
            elif kind == "paragraph":
                low, high = paragraph_pause_ms_range or AUDIOBOOK_PARAGRAPH_PAUSE_MS
                pause_ms = min(AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS, _deterministic_pause_in_range(low, high, seed))
            else:
                # Entre réplicas de un mismo diálogo la pausa es la normal: solo pesa entrar y salir de la cita.
                is_emphasis = (
                    spans[idx].has_dialogue != spans[idx + 1].starts_quoted or twists[idx] or twists[idx + 1]
                )
                low, high = (
                    emphasis_pause_ms_range
                    if emphasis_pause_ms_range is not None and is_emphasis
                    else sentence_pause_ms_range or AUDIOBOOK_SENTENCE_PAUSE_MS
                )
                pause_ms = min(AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS, _deterministic_pause_in_range(low, high, seed))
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


def resolve_update_pause_ms(update_pause_ms_range: tuple[int, int] | None, seed: str) -> int:
    """Silencio antes de una Actualización: el rango del canal o la pausa dramática por defecto."""
    if update_pause_ms_range is None:
        return AUDIOBOOK_UPDATE_PAUSE_MS
    return _deterministic_pause_in_range(*update_pause_ms_range, seed)


def resolve_scene_pause_ms(
    scene: Scene,
    *,
    is_last: bool,
    next_scene: Scene | None = None,
    pacing_profile: str = "uniform",
    scene_pause_ms_range: tuple[int, int] | None = None,
    update_pause_ms_range: tuple[int, int] | None = None,
) -> int:
    """Calcula la pausa posterior de una escena respetando el perfil de ritmo del canal."""
    if pacing_profile == "uniform" or is_last:
        return scene.pause_after_ms

    seed = f"scene:{scene.scene_id}:{scene.narration_text[-32:]}"
    if pacing_profile == "sleep_history":
        low, high = scene_pause_ms_range or SLEEP_SCENE_PAUSE_MS
        return _deterministic_pause_in_range(low, high, seed)

    if pacing_profile == "audiobook":
        if next_scene is not None and (
            _AUDIOBOOK_UPDATE_START_RE.search(next_scene.chapter_title or "")
            or _AUDIOBOOK_UPDATE_START_RE.search(next_scene.narration_text or "")
        ):
            return resolve_update_pause_ms(update_pause_ms_range, seed)
        low, high = scene_pause_ms_range or AUDIOBOOK_PARAGRAPH_PAUSE_MS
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


def resolve_audiobook_sentence_pause_ms(sentence_pause_ms_range: tuple[int, int] | None) -> int:
    """Silencio objetivo entre frases del canal (ms), acotado por el techo intra-escena."""
    _low, high = sentence_pause_ms_range or AUDIOBOOK_SENTENCE_PAUSE_MS
    return min(AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS, int(high))


def scene_opens_with_update(scene: Scene) -> bool:
    """Indica si la transición a una Actualización ocurre al inicio de la escena.

    Manda la narración; el título del capítulo solo cuenta si la escena no anuncia ninguna en voz alta.
    """
    if _AUDIOBOOK_UPDATE_START_RE.search(scene.narration_text or ""):
        return True
    if not _AUDIOBOOK_UPDATE_START_RE.search(scene.chapter_title or ""):
        return False
    return not any(_AUDIOBOOK_UPDATE_START_RE.search(s) for s in split_sentences_safe(scene.narration_text))


def tighten_speech_silences_wav(
    wav_path: str | Path,
    *,
    max_silence_ms: int,
    target_silence_ms: int,
    edge_pad_ms: int = AUDIOBOOK_EDGE_PAD_MS,
    threshold_db: float = -50.0,
    fade_ms: int = 5,
    fill_edge_pad: bool = False,
    logger: Any = None,
) -> bool:
    """Ajusta in-place los silencios de un WAV PCM16: bordes a `edge_pad_ms` y huecos internos
    > `max_silence_ms` exactamente a `target_silence_ms`.

    A diferencia de `trim_dead_silences_wav`, no usa `silenceremove`, que deja
    `stop_duration + stop_silence` y por eso no puede bajar de su propio umbral. Con `fill_edge_pad` completa con
    silencio los bordes que tengan menos de `edge_pad_ms` (Kokoro entrega la voz pegada al corte). Un WAV sin voz
    detectable o en otro formato queda intacto. Devuelve `True` si modificó el archivo.
    """
    log = logger or get_logger(__name__)
    src = Path(wav_path)
    try:
        with wave.open(str(src), "rb") as wf:
            params = wf.getparams()
            raw = wf.readframes(params.nframes)
    except (OSError, EOFError, wave.Error) as exc:
        log.warning("No se pudieron ajustar silencios de `%s`: %s", src.name, exc)
        return False
    if params.sampwidth != 2:
        log.warning("No se ajustan silencios de `%s`: se esperaba PCM 16-bit.", src.name)
        return False

    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, params.nchannels)
    rate = params.framerate
    hop = max(1, rate // 100)  # ventanas de 10 ms
    n_frames = len(samples) // hop
    frames = samples[: n_frames * hop].astype(np.float64).reshape(n_frames, -1) / 32768.0
    levels_db = 10.0 * np.log10(np.mean(frames * frames, axis=1) + 1e-12) if n_frames else np.zeros(0)
    voiced = np.flatnonzero(levels_db >= threshold_db)
    if voiced.size == 0:
        return False

    def _samples(ms: float) -> int:
        return int(round(ms * rate / 1000.0))

    # Tramos a conservar: desde el primer al último frame con voz, abriendo un corte por hueco excesivo.
    pad, half_target = _samples(edge_pad_ms), _samples(target_silence_ms / 2.0)
    starts = [max(0, int(voiced[0]) * hop - pad)]
    ends: list[int] = []
    for prev_f, next_f in zip(voiced[:-1], voiced[1:]):
        gap_start, gap_end = (int(prev_f) + 1) * hop, int(next_f) * hop
        if gap_end - gap_start > max(_samples(max_silence_ms), 2 * half_target):
            ends.append(gap_start + half_target)
            starts.append(gap_end - half_target)
    ends.append(min(len(samples), (int(voiced[-1]) + 1) * hop + pad))

    kept = sum(e - s for s, e in zip(starts, ends))
    head_fill = max(0, pad - int(voiced[0]) * hop) if fill_edge_pad else 0
    tail_fill = max(0, pad - (len(samples) - (int(voiced[-1]) + 1) * hop)) if fill_edge_pad else 0
    if kept == len(samples) and not head_fill and not tail_fill:
        return False
    kept += head_fill + tail_fill
    fade = _samples(fade_ms)
    pieces: list[np.ndarray] = []
    for s, e in zip(starts, ends):
        piece = samples[s:e].astype(np.float64)
        n_fade = min(fade, len(piece) // 2)
        if n_fade > 0:
            ramp = np.linspace(0.0, 1.0, n_fade)[:, None]
            piece[:n_fade] *= ramp
            piece[-n_fade:] *= ramp[::-1]
        pieces.append(piece)
    pieces.insert(0, np.zeros((head_fill, params.nchannels)))
    pieces.append(np.zeros((tail_fill, params.nchannels)))
    out = np.round(np.concatenate(pieces)).astype("<i2")

    tmp_out = src.with_name(f".{src.stem}.{uuid.uuid4().hex}.tight.wav")
    try:
        with wave.open(str(tmp_out), "wb") as wf:
            wf.setnchannels(params.nchannels)
            wf.setsampwidth(params.sampwidth)
            wf.setframerate(rate)
            wf.writeframes(out.tobytes())
        tmp_out.replace(src)
    finally:
        tmp_out.unlink(missing_ok=True)
    log.debug("Silencios de `%s`: %.2fs -> %.2fs.", src.name, len(samples) / rate, kept / rate)
    return True


def _synthesize_segmented_scene(
    segments: list[tuple[str, int]],
    tts: TTSProvider,
    voice: str,
    clip_path: Path,
    *,
    speed: float,
    secondary_voice: str | None = None,
    dialogue_voice_shift: bool = False,
    enable_update_sfx: bool = False,
    fade_ms: int = DEFAULT_FADE_MS,
    scene_id: int | None = None,
    tight_silence_ms: int | None = None,
    chunk_words_range: tuple[int, int] | None = None,
    dialogue_speed_factor: float = 1.0,
    dialogue_cues: Mapping[str, DialogueCue] | None = None,
    logger: Any = None,
) -> None:
    """Sintetiza múltiples segmentos con pausas orgánicas y soporte opcional de voz secundaria en citas.

    Con `tight_silence_ms` se quita el silencio que el motor TTS agrega en los bordes de cada fragmento
    (Edge TTS: ~0.2s al inicio y ~0.86s al final), de modo que la pausa real sea la configurada.
    `dialogue_speed_factor` multiplica la velocidad de los fragmentos que son mayormente cita.
    `dialogue_cues` da la voz y la prosodia de cada etiqueta `[REPLICA_n]`; reemplaza a `secondary_voice`.
    """
    log = logger or get_logger(__name__)

    def _tighten(path: Path) -> None:
        if tight_silence_ms is not None:
            tighten_speech_silences_wav(
                path,
                max_silence_ms=AUDIOBOOK_MAX_INTRA_SCENE_SILENCE_MS,
                target_silence_ms=tight_silence_ms,
                fade_ms=AUDIOBOOK_CHUNK_FADE_MS,
                fill_edge_pad=True,
                logger=log,
            )

    clip_path.parent.mkdir(parents=True, exist_ok=True)
    had_scene_attr = hasattr(tts, "_current_scene_id")
    prev_scene_id = getattr(tts, "_current_scene_id", None) if had_scene_attr else None
    if had_scene_attr:
        setattr(tts, "_current_scene_id", scene_id)
    try:
        # Expandir etiquetas de voz secundaria (`[VOZ_FEMENINA]`, `[ANTAGONISTA]`, etc.)
        expanded_segments: list[tuple[str, int, str | None]] = []
        for seg_text, pause_ms in segments:
            sub_parts = parse_dialogue_voice_segments(seg_text)
            if not sub_parts:
                continue
            for sub_idx, (sub_text, speaker_tag) in enumerate(sub_parts):
                sub_pause = pause_ms if sub_idx == len(sub_parts) - 1 else DIALOGUE_INLINE_PAUSE_MS
                if speaker_tag is None or chunk_words_range is None or len(sub_text.split()) <= chunk_words_range[1]:
                    expanded_segments.append((sub_text, sub_pause, speaker_tag))
                    continue
                # Una réplica con segunda voz queda entera salvo que supere el máximo; nunca vuelve al narrador
                for sentence in (sentences := split_sentences_safe(sub_text)):
                    chunks = split_sentence_into_chunks(sentence, chunk_words_range)
                    for chunk, cut in chunks:
                        if cut != "end":
                            chunk_pause = _chunk_break_pause_ms(cut, chunk)
                        elif sentence is not sentences[-1]:
                            chunk_pause = tight_silence_ms or AUDIOBOOK_SENTENCE_PAUSE_MS[0]
                        else:
                            chunk_pause = sub_pause
                        expanded_segments.append((chunk, chunk_pause, speaker_tag))

        spans = _dialogue_spans([text for text, _, _ in expanded_segments])

        def _speed_for(idx: int) -> float:
            is_dialogue = expanded_segments[idx][2] is not None or spans[idx].mostly_quoted
            return round(speed * dialogue_speed_factor, 4) if is_dialogue else speed

        if len(expanded_segments) == 1 and expanded_segments[0][2] is None:
            tts.synthesize(expanded_segments[0][0], voice, clip_path, speed=_speed_for(0))
            _tighten(clip_path)
            return

        use_shift = bool(dialogue_voice_shift or secondary_voice)
        with tempfile.TemporaryDirectory(prefix="scene_seg_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            ordered_parts: list[Path] = []
            for idx, (seg_text, pause_ms, speaker_tag) in enumerate(expanded_segments):
                if count_alnum_chars(seg_text) == 0:
                    log.warning(
                        "Escena %s: omitiendo segmento vacío/no pronunciable idx=%d (%r).",
                        scene_id,
                        idx,
                        seg_text,
                    )
                    continue
                if enable_update_sfx and idx > 0 and _AUDIOBOOK_UPDATE_START_RE.search(seg_text):
                    sfx_part = tmp_dir / f"intra_update_sfx_{idx:03d}.wav"
                    generate_update_transition_sfx_wav(sfx_part, logger=log)
                    ordered_parts.append(sfx_part)
                raw_part = tmp_dir / f"seg_{idx:03d}_raw.wav"
                faded_part = tmp_dir / f"seg_{idx:03d}.wav"
                cue = (dialogue_cues or {}).get(speaker_tag or "")
                prosody: dict[str, int] = {}
                if cue is not None:
                    use_voice = cue.voice
                    use_speed = round(_speed_for(idx) * cue.speed_factor, 4)
                    if getattr(tts, "supports_prosody", False) and (cue.pitch_hz or cue.volume_pct):
                        prosody = {"pitch_hz": cue.pitch_hz, "volume_pct": cue.volume_pct}
                elif speaker_tag is not None and use_shift:
                    use_voice = secondary_voice or voice
                    use_speed = (
                        _speed_for(idx)
                        if secondary_voice or dialogue_speed_factor != 1.0
                        else min(4.0, round(speed * 1.02, 3))
                    )
                else:
                    use_voice = voice
                    use_speed = _speed_for(idx)
                tts.synthesize(seg_text, use_voice, raw_part, speed=use_speed, **prosody)
                _tighten(raw_part)
                source_for_fade = raw_part
                if speaker_tag is not None and cue is None and use_shift and not secondary_voice:
                    pitch_factor = _DIALOGUE_PITCH_SHIFT_MAP.get(speaker_tag.upper(), 1.025)
                    shifted_part = tmp_dir / f"seg_{idx:03d}_shifted.wav"
                    source_for_fade = _apply_subtle_voice_shift_wav(
                        raw_part,
                        shifted_part,
                        pitch_factor=pitch_factor,
                        logger=log,
                    )
                apply_edge_fades(
                    source_for_fade,
                    faded_part,
                    fade_ms=fade_ms if tight_silence_ms is None else AUDIOBOOK_CHUNK_FADE_MS,
                    logger=log,
                )
                ordered_parts.append(faded_part)
                if tight_silence_ms is not None:
                    pause_ms -= 2 * AUDIOBOOK_EDGE_PAD_MS  # margen ya presente en ambos bordes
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
    secondary_voice: str | None = None,
    dialogue_voice_shift: bool = False,
    enable_update_sfx: bool = False,
    force: bool = False,
    pacing_profile: str = "uniform",
    sentence_pause_ms_range: tuple[int, int] | None = None,
    paragraph_pause_ms_range: tuple[int, int] | None = None,
    scene_pause_ms_range: tuple[int, int] | None = None,
    emphasis_pause_ms_range: tuple[int, int] | None = None,
    update_pause_ms_range: tuple[int, int] | None = None,
    chunk_words_range: tuple[int, int] | None = None,
    dialogue_speed_factor: float = 1.0,
    punchline_pause_ms_range: tuple[int, int] | None = None,
    dialogue_cues: Mapping[str, DialogueCue] | None = None,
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
                emphasis_pause_ms_range=emphasis_pause_ms_range,
                update_pause_ms_range=update_pause_ms_range,
                chunk_words_range=chunk_words_range,
                punchline_pause_ms_range=punchline_pause_ms_range,
                strong_tags=frozenset(tag for tag, cue in (dialogue_cues or {}).items() if cue.strong),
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
                secondary_voice=secondary_voice,
                dialogue_voice_shift=dialogue_voice_shift,
                enable_update_sfx=enable_update_sfx,
                scene_id=scene.scene_id,
                tight_silence_ms=(
                    resolve_audiobook_sentence_pause_ms(sentence_pause_ms_range)
                    if pacing_profile == "audiobook"
                    else None
                ),
                chunk_words_range=chunk_words_range,
                dialogue_speed_factor=dialogue_speed_factor,
                dialogue_cues=dialogue_cues,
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
            update_pause_ms_range=update_pause_ms_range,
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
    prefix_parts: list[Path] | None = None,
    update_scene_ids: set[int] | None = None,
    enable_update_sfx: bool = False,
    min_update_pause_ms: int = AUDIOBOOK_UPDATE_PAUSE_MS,
    logger: Any = None,
) -> tuple[list[SceneTiming], float]:
    """Concatena clips de escena con fades, prefijo introductorio opcional y silencios/SFX en `03_voice_clean.wav`.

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
    upd_ids = update_scene_ids or set()

    with tempfile.TemporaryDirectory(prefix="voice_clean_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for p_idx, part_path in enumerate(prefix_parts or []):
            faded_prefix = tmp_dir / f"prefix_{p_idx:03d}.wav"
            apply_edge_fades(part_path, faded_prefix, fade_ms=fade_ms, logger=log)
            part_dur = get_audio_duration_sec(faded_prefix, logger=log)
            ordered_parts.append(faded_prefix)
            cursor_sec += part_dur
            prev_end_ms = max(prev_end_ms, round(cursor_sec * 1000))

        for idx, clip in enumerate(clips):
            if clip.pause_after_ms < 0:
                raise ValueError(f"Escena {clip.scene_id}: `pause_after_ms` no puede ser negativo.")

            if enable_update_sfx and clip.scene_id in upd_ids:
                sfx_path = tmp_dir / f"update_sfx_{idx:03d}.wav"
                generate_update_transition_sfx_wav(sfx_path, logger=log)
                sfx_dur = get_audio_duration_sec(sfx_path, logger=log)
                ordered_parts.append(sfx_path)
                cursor_sec += sfx_dur
                prev_end_ms = max(prev_end_ms, round(cursor_sec * 1000))

            faded_path = tmp_dir / f"clip_{idx:03d}.wav"
            apply_edge_fades(clip.wav_path, faded_path, fade_ms=fade_ms, logger=log)
            clip_dur = get_audio_duration_sec(faded_path, logger=log)

            start_ms = max(prev_end_ms, round(cursor_sec * 1000))
            end_ms = max(start_ms + 1, round((cursor_sec + clip_dur) * 1000))
            timings.append(SceneTiming(scene_id=clip.scene_id, start_ms=start_ms, end_ms=end_ms))

            ordered_parts.append(faded_path)
            cursor_sec += clip_dur
            prev_end_ms = end_ms

            next_is_update = (
                idx + 1 < len(clips) and clips[idx + 1].scene_id in upd_ids
            )
            effective_pause_ms = (
                max(clip.pause_after_ms, min_update_pause_ms)
                if next_is_update
                else clip.pause_after_ms
            )
            if effective_pause_ms > 0:
                silence_path = tmp_dir / f"silence_{idx:03d}.wav"
                generate_silence_wav(effective_pause_ms, silence_path, logger=log)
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
    """Normaliza la voz a `target_lufs` en `MASTER_SAMPLE_RATE` y devuelve el LUFS medido (`<= 0.0`)."""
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
        str(MASTER_SAMPLE_RATE),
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
    if profile == "audiobook_clean":
        # Cadena limpia de audiobook: pasa-altos 80 Hz, de-esser ligero 6.5 kHz, compresión suave 3:1
        return AUDIOBOOK_VOICE_EQ_FILTER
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
    sample_rate: int = MASTER_SAMPLE_RATE,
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
    sample_rate: int = MASTER_SAMPLE_RATE,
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
                f"anoisesrc=c=brown:r={TTS_SAMPLE_RATE}:a=0.45,"
                f"lowpass=f=350:p=1,tremolo=f=0.35:d=0.3,volume=+14dB[bed_fire_low]"
            )
            parts.append(
                f"anoisesrc=c=pink:r={TTS_SAMPLE_RATE}:a=0.14,"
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
            # El ruido se genera a la frecuencia del TTS: a 48 kHz la misma energía se reparte en más banda
            # y el lecho calibrado de los canales que lo usan sonaría más bajo.
            preset_chain = AMBIENT_BED_PRESETS[ambient_bed_preset].format(sample_rate=TTS_SAMPLE_RATE)
            preset_soften_prefix = (
                "highpass=f=120:p=1,lowpass=f=900:p=1,"
                if soften_ambient_bed
                else ""
            )
            bed_fade_in = max(clamped_fade, min(3.0, voice_duration * 0.25)) if soften_ambient_bed else clamped_fade
            parts.append(
                f"{preset_chain},"
                f"{preset_soften_prefix}"
                f"aformat=sample_rates={sample_rate}:channel_layouts={channel_layout},"
                f"atrim=0:{voice_duration:.6f},asetpts=PTS-STARTPTS,"
                f"{bed_level_filter},"
                f"afade=t=in:st=0:d={bed_fade_in:.6f},"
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
    return sanitize_tremolo_filters(";".join(parts))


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
    music_loop_crossfade_sec: float = 0.0,
    voice_postprocess_profile: str = "none",
    flatten_music_dynamics: bool = False,
    ambient_bed_track: str | Path | None = None,
    ambient_bed_db: float = DEFAULT_AMBIENT_BED_DB,
    ambient_bed_target_lufs: float | None = None,
    ambient_bed_crossfade_sec: float = DEFAULT_AMBIENT_BED_CROSSFADE_SEC,
    enable_ambient_bed_ducking: bool | None = None,
    match_music_to_voice_lufs: bool = False,
    limiter_ceiling: float = DEFAULT_LIMITER_CEILING,
    card_sfx_out_ms: int | None = None,
    two_pass: bool = True,
    logger: Any = None,
) -> MasterResult:
    """Post-procesa y normaliza la voz, y mezcla música y/o lecho ambiental hacia `03_master.wav` (48 kHz).

    Con `match_music_to_voice_lufs`, la ganancia de música es relativa a la sonoridad real de la pista: todas quedan
    a la misma distancia de la voz antes del ducking, aunque estén masterizadas a niveles distintos.
    `card_sfx_out_ms` agrega el SFX de la tarjeta inicial (entrada en 0 y salida en ese instante), solo en el máster.
    """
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

        if card_sfx_out_ms is not None:
            normalized_wav = overlay_card_sfx(
                normalized_wav, tmp_dir / "voice_with_card_sfx.wav", card_out_ms=card_sfx_out_ms, logger=log
            )

        ambient_path = _resolve_ambient_path(ambient_track, amb_dir)
        bed_kind, bed_path = _resolve_ambient_bed(ambient_bed_track, amb_dir)
        if ambient_path is not None and match_music_to_voice_lufs:
            track_lufs, _ = measure_ebur128(ambient_path, logger=log)
            if track_lufs is not None:
                offset_db = effective_voice_lufs - track_lufs
                offset_db = max(-MAX_MUSIC_LOUDNESS_OFFSET_DB, min(MAX_MUSIC_LOUDNESS_OFFSET_DB, offset_db))
                effective_music_db = round(effective_music_db + offset_db, 2)
                log.info(
                    "Música `%s` a %.1f LUFS: ganancia compensada a %.2f dB.",
                    ambient_path.name,
                    track_lufs,
                    effective_music_db,
                )
        if ambient_path is not None and music_loop_crossfade_sec > 0.0:
            voice_dur_est = get_audio_duration_sec(normalized_wav, logger=log)
            looped_music_wav = tmp_dir / "music_crossfaded_loop.wav"
            ambient_path = build_crossfaded_music_loop_wav(
                ambient_path,
                looped_music_wav,
                target_duration_sec=voice_dur_est + 1.0,
                crossfade_sec=music_loop_crossfade_sec,
                logger=log,
            )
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
            limiter_ceiling=limiter_ceiling,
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
                str(MASTER_SAMPLE_RATE),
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
