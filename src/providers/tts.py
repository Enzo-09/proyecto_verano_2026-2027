"""Interfaz y adaptadores para proveedores de síntesis de voz (TTS).

Normaliza toda salida de audio a un formato WAV consistente:
PCM 16-bit (`pcm_s16le`), 24000 Hz, mono.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import importlib.util
import os
import re
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from collections.abc import Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, TypeVar

import httpx
from dotenv import load_dotenv

from src.tts_text_normalizer import (
    apply_tts_phonetic_lexicon,
    clean_single_newlines,
    count_alnum_chars,
    load_global_pronunciation_overrides,
    load_pronunciation_lexicon,
    normalize_english_roman_numerals,
    normalize_text_for_tts,
    normalize_tts_punctuation,
    sanitize_ssml_unsafe_chars,
    sanitize_text_for_tts,
    split_sentences_safe,
)
from src.utils import get_logger, run_cmd

T = TypeVar("T")

TTS_SAMPLE_RATE = 24000
TTS_CHANNELS = 1
TTS_CODEC = "pcm_s16le"
TTS_FLOAT32_MAX_PEAK = 0.84  # ~ -1.51 dBFS de headroom antes de cuantizar a int16
TTS_DECODE_HEADROOM_FILTER = "volume=-1.5dB,alimiter=limit=0.841:level=disabled"
DEFAULT_MAX_CHARS = 350
DEFAULT_EDGE_MAX_CHARS = 800
DEFAULT_KOKORO_MAX_CHARS = 450
DEFAULT_CHUNK_FADE_MS = 20
DEFAULT_EDGE_MAX_RETRIES = 3
DEFAULT_EDGE_RETRY_BASE_DELAY_SEC = 2.0
DEFAULT_EDGE_CHUNK_DELAY_SEC = 0.5

DEFAULT_KOKORO_CACHE_DIR = Path("assets/tts/kokoro")
KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

_KOKORO_LANG_MAP: dict[str, str] = {
    "en": "en-us",
    "en-us": "en-us",
    "en-gb": "en-gb",
    "es": "es",
    "fr": "fr-fr",
    "fr-fr": "fr-fr",
    "it": "it",
    "pt": "pt-br",
    "pt-br": "pt-br",
    "ja": "ja",
    "hi": "hi",
    "zh": "cmn",
    "cmn": "cmn",
}

_SENTENCE_SPLIT_RE = re.compile(r'(?:(?<=[.!?]["”’\'\)\]])|(?<=[.!?]))\s+')
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\n+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """Divide una oración individual que excede `max_chars` en límites de cláusula o espacio sin perder texto."""
    if len(sentence) <= max_chars:
        return [sentence]
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    parts: list[str] = []
    current = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                parts.append(current)
                current = ""
            words = clause.split()
            word_buf = ""
            for word in words:
                if not word_buf:
                    word_buf = word
                elif len(word_buf) + 1 + len(word) <= max_chars:
                    word_buf = f"{word_buf} {word}"
                else:
                    parts.append(word_buf)
                    word_buf = word
            if word_buf:
                parts.append(word_buf)
            continue
        if not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current = f"{current} {clause}"
        else:
            parts.append(current)
            current = clause
    if current:
        parts.append(current)
    return [p for p in parts if count_alnum_chars(p) > 0]


def split_text_for_tts(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    split_long_sentences: bool = False,
) -> list[str]:
    """Divide texto en fragmentos para TTS cortando únicamente en límites de oración completa.

    Primero une saltos de línea simples dentro de un mismo párrafo (preservando párrafos
    separados por líneas en blanco) para evitar cortes en medio de una frase. Luego divide
    únicamente en finales de oración completa (`.`, `?`, `!`), nunca en medio de una cláusula.
    Si `split_long_sentences=True`, las oraciones individuales que excedan `max_chars` se
    subdividen en cláusulas (`,`, `;`, `:`) o espacios para respetar límites de fonemas/API.
    """
    if max_chars <= 0:
        raise ValueError("`max_chars` debe ser mayor a 0.")
    cleaned = clean_single_newlines(text)
    if not cleaned:
        return []

    units: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT_RE.split(cleaned):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in split_sentences_safe(paragraph):
            if not sentence or count_alnum_chars(sentence) == 0:
                continue
            if split_long_sentences and len(sentence) > max_chars:
                units.extend(_split_oversized_sentence(sentence, max_chars))
            else:
                units.append(sentence)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= max_chars:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            current = unit

    if current:
        chunks.append(current)
    return chunks


def _validate_synthesis_args(text: str, voice: str, speed: float) -> tuple[str, str]:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("El texto a sintetizar no puede estar vacío.")
    cleaned_voice = voice.strip()
    if not cleaned_voice:
        raise ValueError("La voz (`voice`) no puede estar vacía.")
    if not (0.25 < speed <= 4.0):
        raise ValueError("`speed` debe estar en el rango (0.25, 4.0].")
    return cleaned_text, cleaned_voice


def _raise_empty_tts_chunks_error(
    *,
    logger: Any,
    provider: str,
    voice: str,
    lang: str,
    raw_text: str,
    processed_text: str,
    scene_id: int | None = None,
) -> NoReturn:
    """Loguea diagnóstico completo antes de lanzar ValueError por fragmentos vacíos."""
    if not processed_text.strip():
        reason = (
            "el texto quedó vacío tras la sanitización/normalización pre-TTS "
            "(solo símbolos, acotaciones o caracteres invisibles Unicode)"
        )
    elif count_alnum_chars(processed_text) == 0:
        reason = (
            "el texto sanitizado/normalizado no contiene caracteres alfanuméricos "
            "pronunciables"
        )
    else:
        reason = "split_text_for_tts devolvió una lista vacía pese a texto normalizado no vacío"

    logger.error(
        "TTS sin fragmentos válidos | provider=%s voice=%s lang=%s scene_id=%s "
        "len(raw_text)=%d raw_text[:120]=%r reason=%s",
        provider,
        voice,
        lang,
        scene_id,
        len(raw_text),
        raw_text[:120],
        reason,
    )
    raise ValueError("El texto a sintetizar no produjo fragmentos válidos.")


def get_audio_duration_sec(audio_path: str | Path, *, logger: Any = None) -> float:
    """Devuelve la duración en segundos de un archivo de audio usando `ffprobe`."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Archivo de audio no encontrado: {path}")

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
    result = run_cmd(cmd, logger=logger)
    raw = result.stdout.strip()
    try:
        duration = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"No se pudo interpretar la duración devuelta por ffprobe: {raw!r}") from exc
    if duration <= 0:
        raise RuntimeError(f"El audio generado `{path}` tiene duración inválida: {duration}")
    return duration


def normalize_float32_audio_headroom(
    samples: Any,
    *,
    max_peak: float = TTS_FLOAT32_MAX_PEAK,
) -> Any:
    """Escala linealmente muestras `float32` si `max_abs > max_peak` (~-1.5 dBFS) antes de pasar a `int16`.

    Evita cualquier recorte digital al cuantizar salidas de TTS (`kokoro-onnx` / `kokoro`) a PCM 16-bit.
    """
    np = importlib.import_module("numpy")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > max_peak:
        arr = (arr * np.float32(max_peak / max_abs)).astype(np.float32)
    return arr


def _convert_to_standard_wav(
    input_path: Path,
    output_wav: Path,
    *,
    apply_headroom: bool = False,
    logger: Any = None,
) -> float:
    """Convierte cualquier audio soportado por FFmpeg a WAV PCM 16-bit, 24000 Hz, mono.

    Cuando `apply_headroom=True` (por ejemplo al decodificar MP3 de EdgeTTS), aplica
    headroom y limitación real en punto flotante (`volume=-1.5dB,alimiter=limit=0.841:level=disabled`)
    para impedir picos en `0.00 dBFS` al cuantizar a `pcm_s16le`.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
    ]
    if apply_headroom:
        cmd.extend(["-af", TTS_DECODE_HEADROOM_FILTER])
    cmd.extend(
        [
            "-ar",
            str(TTS_SAMPLE_RATE),
            "-ac",
            str(TTS_CHANNELS),
            "-c:a",
            TTS_CODEC,
            str(output_wav),
        ]
    )
    run_cmd(cmd, logger=logger)
    return get_audio_duration_sec(output_wav, logger=logger)


def _apply_wav_edge_fades(
    input_wav: Path,
    output_wav: Path,
    *,
    fade_ms: int = DEFAULT_CHUNK_FADE_MS,
    logger: Any = None,
) -> Path:
    """Aplica micro fade-in/fade-out (15–30 ms) a un chunk WAV con FFmpeg para evitar clics/cortes."""
    duration_sec = get_audio_duration_sec(input_wav, logger=logger)
    fade_sec = min(max(0, fade_ms) / 1000.0, duration_sec / 2.0)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if fade_sec <= 0:
        _convert_to_standard_wav(input_wav, output_wav, logger=logger)
        return output_wav

    fade_out_start = max(0.0, duration_sec - fade_sec)
    af = f"afade=t=in:st=0:d={fade_sec:.6f},afade=t=out:st={fade_out_start:.6f}:d={fade_sec:.6f}"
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
    run_cmd(cmd, logger=logger)
    return output_wav


def _apply_pcm_chunk_fade_and_trim(
    samples: Any,
    sample_rate: int,
    *,
    fade_ms: int = DEFAULT_CHUNK_FADE_MS,
    trim_silence: bool = True,
) -> Any:
    """Recorta silencio digital excedente (conservando margen seguro) y aplica micro fade-in/out."""
    np = importlib.import_module("numpy")
    arr = np.asarray(samples, dtype=np.float32).copy()
    if arr.size == 0 or sample_rate <= 0:
        return arr

    if trim_silence and arr.size > int(sample_rate * 0.06):
        non_silent = np.flatnonzero(np.abs(arr) > 1e-4)
        if non_silent.size > 0:
            margin = int(sample_rate * 0.025)
            start = max(0, int(non_silent[0]) - margin)
            end = min(arr.size, int(non_silent[-1]) + 1 + margin)
            if end > start:
                arr = arr[start:end]

    fade_samples = min(int(round(sample_rate * (max(0, fade_ms) / 1000.0))), arr.size // 2)
    if fade_samples > 1:
        ramp_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        ramp_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        arr[:fade_samples] *= ramp_in
        arr[-fade_samples:] *= ramp_out
    return arr


def _concat_wavs(
    wav_paths: list[Path],
    output_wav: Path,
    *,
    fade_ms: int = DEFAULT_CHUNK_FADE_MS,
    logger: Any = None,
) -> float:
    """Concatena uno o más WAV aplicando micro fade-in/fade-out por segmento y devuelve la duración."""
    if not wav_paths:
        raise ValueError("No hay archivos WAV para concatenar.")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if len(wav_paths) == 1:
        return _convert_to_standard_wav(wav_paths[0], output_wav, logger=logger)

    faded_paths: list[Path] = []
    for idx, wav_path in enumerate(wav_paths):
        faded = wav_path.parent / f"{wav_path.stem}_faded_{idx:03d}.wav"
        _apply_wav_edge_fades(wav_path, faded, fade_ms=fade_ms, logger=logger)
        faded_paths.append(faded)

    list_file = wav_paths[0].parent / "concat_list.txt"
    lines = []
    for wav_path in faded_paths:
        escaped = str(wav_path.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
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
        str(output_wav),
    ]
    run_cmd(cmd, logger=logger)
    return get_audio_duration_sec(output_wav, logger=logger)


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


@dataclass(slots=True)
class TTSSynthesisResult:
    """Resultado detallado de una síntesis TTS."""

    output_wav: Path
    duration_ms: int
    cost_usd: float = 0.0


def resolve_kokoro_lang(language: str | None) -> str:
    """Mapea el código de idioma del canal al identificador `lang` esperado por `kokoro-onnx`."""
    if not language or not language.strip():
        return "en-us"
    normalized = language.strip().lower().replace("_", "-")
    if normalized in _KOKORO_LANG_MAP:
        return _KOKORO_LANG_MAP[normalized]
    base = normalized.split("-", 1)[0]
    if base in _KOKORO_LANG_MAP:
        return _KOKORO_LANG_MAP[base]
    return normalized


class TTSProvider(ABC):
    """Interfaz base para proveedores de síntesis de voz."""

    # `True` si `synthesize` acepta `pitch_hz` y `volume_pct` por fragmento
    supports_prosody: bool = False

    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
    ) -> float:
        """Sintetiza `text` en `output_wav` (PCM 16-bit, 24000 Hz, mono).

        Devuelve la duración en segundos del archivo WAV generado.
        """


@dataclass(frozen=True, slots=True)
class KokoroVoicePreset:
    """Preset de voz blended para Kokoro ONNX inspirado en narradores de Edge."""

    name: str
    label: str
    components: tuple[tuple[str, float], ...]
    default_speed: float
    lang: str
    accent: str
    gender: str
    style: str
    edge_inspiration: str


@dataclass(frozen=True, slots=True)
class KokoroNarratorSettings:
    """Ajustes del narrador local de un canal (`tts.kokoro` en el YAML).

    El tono se aplica solo a `voice`, para no oscurecer también la segunda voz.
    `replaces_edge_voice` es la voz de Edge que este narrador sustituye en el fallback sin red.
    """

    voice: str
    pitch_semitones: float = 0.0
    lang_variant: str | None = None
    pronunciation_overrides: dict[str, str] = field(default_factory=dict)
    replaces_edge_voice: str | None = None


@dataclass(frozen=True, slots=True)
class VoiceFallback:
    """Reserva de una voz de Edge, para que un corte de red no le cambie el género ni la iguale al narrador."""

    edge_voice: str | None = None
    kokoro_voice: str | None = None


KOKORO_VOICE_PRESETS: dict[str, KokoroVoicePreset] = {
    "edge_like_doc_us": KokoroVoicePreset(
        name="edge_like_doc_us",
        label="Doc US (Edge-like)",
        components=(("am_onyx", 0.60), ("am_michael", 0.40)),
        default_speed=0.94,
        lang="en-us",
        accent="US",
        gender="male",
        style="Documental US / Blend Onyx+Michael (0.94x)",
        edge_inspiration="en-US-ChristopherNeural",
    ),
    "edge_like_doc_uk": KokoroVoicePreset(
        name="edge_like_doc_uk",
        label="Doc UK (Edge-like)",
        components=(("bm_george", 0.65), ("bm_daniel", 0.35)),
        default_speed=0.93,
        lang="en-gb",
        accent="UK",
        gender="male",
        style="Documental UK / Blend George+Daniel (0.93x)",
        edge_inspiration="en-GB-RyanNeural",
    ),
    "edge_like_calm": KokoroVoicePreset(
        name="edge_like_calm",
        label="Calm Narrator (Edge-like)",
        components=(("am_michael", 0.55), ("bm_lewis", 0.45)),
        default_speed=0.90,
        lang="en-us",
        accent="US/UK",
        gender="male",
        style="Narración Calma / Blend Michael+Lewis (0.90x)",
        edge_inspiration="en-US-AndrewNeural",
    ),
    "es_nocturno_grave": KokoroVoicePreset(
        name="es_nocturno_grave",
        label="Nocturno Grave ES (Kokoro)",
        components=(("em_santa", 0.70), ("em_alex", 0.30)),
        default_speed=0.90,
        lang="es",
        accent="ES",
        gender="male",
        style="Español Grave y Pausado / Blend Santa+Alex (0.90x)",
        edge_inspiration="es-MX-JorgeNeural",
    ),
}

EDGE_TO_KOKORO_FALLBACK_MAP: dict[str, tuple[str, float]] = {
    "en-us-christopherneural": ("edge_like_doc_us", 0.94),
    "en-us-guyneural": ("edge_like_doc_us", 0.94),
    "en-us-brianneural": ("edge_like_doc_us", 0.94),
    "en-gb-ryanneural": ("edge_like_doc_uk", 0.93),
    "en-gb-thomasneural": ("edge_like_doc_uk", 0.93),
    "en-au-williamneural": ("edge_like_doc_uk", 0.93),
    "en-us-andrewneural": ("edge_like_calm", 0.90),
    "en-us-andrewmultilingualneural": ("edge_like_calm", 0.90),
    "en-us-steffanneural": ("edge_like_calm", 0.90),
    "en-gb-sonianeural": ("bf_emma", 0.94),
    "en-us-avamultilingualneural": ("af_heart", 0.94),
    "es-es-elviraneural": ("ef_dora", 0.96),
    "es-mx-dalianeural": ("ef_dora", 0.98),
    "es-es-alvaroneural": ("em_alex", 0.96),
    "es-ar-tomasneural": ("em_alex", 0.96),
    "es-mx-jorgeneural": ("es_nocturno_grave", 0.90),
    "es-co-gonzaloneural": ("em_alex", 0.98),
}


def parse_kokoro_voice_blend(voice: str) -> tuple[tuple[str, float], ...] | None:
    """Interpreta un preset de Kokoro o una expresión de mezcla ponderada.

    Formatos soportados:
    - Nombre de preset en `KOKORO_VOICE_PRESETS` (ej. `"edge_like_doc_us"`).
    - Sintaxis inline `"blend:am_onyx=0.60,am_michael=0.40"` o `"am_onyx:0.60+am_michael:0.40"`.
    Devuelve `None` si corresponde a una voz simple.
    """
    cleaned = voice.strip()
    if cleaned in KOKORO_VOICE_PRESETS:
        return KOKORO_VOICE_PRESETS[cleaned].components

    spec: str | None = None
    sep_items = ","
    sep_kv = "="
    if cleaned.lower().startswith("blend:"):
        spec = cleaned[6:].strip()
    elif "+" in cleaned and (":" in cleaned or "=" in cleaned):
        spec = cleaned
        sep_items = "+"
        sep_kv = ":" if ":" in cleaned else "="

    if spec is None:
        return None

    parts = [p.strip() for p in spec.split(sep_items) if p.strip()]
    if len(parts) < 2:
        raise ValueError(
            f"La especificación de blend `{voice}` debe incluir al menos 2 voces con pesos positivos."
        )

    components: list[tuple[str, float]] = []
    for part in parts:
        if sep_kv not in part:
            raise ValueError(
                f"Componente de blend inválido `{part}` en `{voice}`. Usá formato `voz=peso`."
            )
        name_raw, weight_raw = part.split(sep_kv, 1)
        name = name_raw.strip()
        if not name:
            raise ValueError(f"Nombre de voz vacío en blend `{voice}`.")
        try:
            weight = float(weight_raw.strip())
        except ValueError as exc:
            raise ValueError(f"Peso inválido `{weight_raw}` en blend `{voice}`.") from exc
        if weight <= 0:
            raise ValueError(f"El peso de `{name}` en blend `{voice}` debe ser mayor a 0.")
        components.append((name, weight))

    return tuple(components)


EDGE_ALTERNATE_VOICE_MAP: dict[str, str] = {
    # Español (masculinas)
    "es-co-gonzaloneural": "es-MX-JorgeNeural",
    "es-mx-jorgeneural": "es-ES-AlvaroNeural",
    "es-es-alvaroneural": "es-MX-JorgeNeural",
    "es-ar-tomasneural": "es-MX-JorgeNeural",
    # Español (femeninas)
    "es-mx-dalianeural": "es-ES-ElviraNeural",
    "es-es-elviraneural": "es-MX-DaliaNeural",
    "es-ar-elenaneural": "es-MX-DaliaNeural",
    # Inglés (masculinas)
    "en-us-christopherneural": "en-US-AndrewMultilingualNeural",
    "en-us-guyneural": "en-US-ChristopherNeural",
    "en-us-brianneural": "en-US-ChristopherNeural",
    "en-us-andrewneural": "en-US-ChristopherNeural",
    "en-us-andrewmultilingualneural": "en-US-ChristopherNeural",
    "en-us-steffanneural": "en-US-ChristopherNeural",
    "en-gb-ryanneural": "en-GB-ThomasNeural",
    "en-gb-thomasneural": "en-GB-RyanNeural",
    "en-au-williamneural": "en-GB-RyanNeural",
    # Inglés (femeninas)
    "en-us-avamultilingualneural": "en-GB-SoniaNeural",
    "en-gb-sonianeural": "en-US-AvaMultilingualNeural",
}


# Voces de Edge en español usadas por los canales. Edge no informa el género en el nombre.
_FEMALE_EDGE_VOICE_RE = re.compile(
    r"(?:andrea|belkys|camila|catalina|dalia|elena|elvira|karina|karla|lorena|margarita|maria|marta|paloma|paola|ramona|"
    r"salome|sofia|tania|teresa|valentina|ximena|yolanda)neural$"
)
_KOKORO_GENDER_RE = re.compile(r"\b[a-z]([fm])_")


def resolve_voice_gender(voice: str) -> str | None:
    """`F` o `M` de una voz en español de Edge o de Kokoro (en un blend, el de la primera voz)."""
    norm = voice.strip().lower()
    if norm.startswith("es-") and norm.endswith("neural"):
        return "F" if _FEMALE_EDGE_VOICE_RE.search(norm) else "M"
    preset = KOKORO_VOICE_PRESETS.get(norm)
    match = _KOKORO_GENDER_RE.search(preset.components[0][0] if preset is not None else norm)
    return match.group(1).upper() if match else None


def resolve_edge_alternate_voice(
    edge_voice: str,
    *,
    language: str = "en",
) -> str | None:
    """Devuelve 1 voz alternativa de EdgeTTS del mismo idioma para reintentar antes del fallback local."""
    norm = edge_voice.strip().lower()
    if norm in EDGE_ALTERNATE_VOICE_MAP:
        candidate = EDGE_ALTERNATE_VOICE_MAP[norm]
        return candidate if candidate.lower() != norm else None

    lang_base = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
    if norm.startswith("es-") or lang_base == "es":
        if any(token in norm for token in ("elvira", "elena", "dalia", "paloma", "salome")):
            candidate = "es-ES-ElviraNeural" if "elvira" not in norm else "es-MX-DaliaNeural"
        else:
            candidate = "es-MX-JorgeNeural" if "jorge" not in norm else "es-ES-AlvaroNeural"
        return candidate if candidate.lower() != norm else None

    if norm.startswith("en-") or lang_base == "en":
        if any(token in norm for token in ("ava", "sonia", "jenny", "aria")):
            candidate = "en-GB-SoniaNeural" if "sonia" not in norm else "en-US-AvaMultilingualNeural"
        else:
            candidate = "en-US-AndrewMultilingualNeural" if "andrew" not in norm else "en-US-ChristopherNeural"
        return candidate if candidate.lower() != norm else None

    return None


def resolve_kokoro_fallback_for_edge_voice(
    edge_voice: str,
    *,
    language: str = "en",
) -> tuple[str, float]:
    """Devuelve `(kokoro_voice_or_preset, recommended_speed)` equivalente a una voz Edge."""
    norm = edge_voice.strip().lower()
    if norm in EDGE_TO_KOKORO_FALLBACK_MAP:
        return EDGE_TO_KOKORO_FALLBACK_MAP[norm]
    if norm.startswith("en-gb"):
        return ("edge_like_doc_uk", 0.93)
    if norm.startswith("en-"):
        return ("edge_like_doc_us", 0.94)
    if norm.startswith("es-"):
        if any(token in norm for token in ("elvira", "elena", "dalia", "paloma", "salome")):
            return ("ef_dora", 0.96)
        return ("em_alex", 0.96)

    lang_base = (language or "en").strip().lower().split("-", 1)[0]
    if lang_base == "es":
        return ("em_alex", 0.96)
    return ("edge_like_doc_us", 0.94)


def resolve_secondary_voice_for_provider(secondary_voice: str | None, provider_name: str) -> str | None:
    """Traduce una segunda voz de Edge a su equivalente local si el job usa Kokoro.

    `audio.secondary_voice` es un solo campo por canal; sin esto, cambiar el proveedor de un job haría fallar
    la primera réplica etiquetada.
    """
    is_edge_voice = bool(secondary_voice) and secondary_voice.strip().lower().endswith("neural")
    if is_edge_voice and provider_name.strip().lower().startswith("kokoro"):
        return resolve_kokoro_fallback_for_edge_voice(secondary_voice)[0]
    return secondary_voice


def _is_transient_edge_error(exc: Exception, edge_tts_mod: Any) -> bool:
    """Detecta errores de red, rate-limit o transitorios de `edge-tts` / WebSocket."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError, httpx.HTTPError)):
        return True
    if getattr(exc, "code", None) in {429, 1006} or getattr(exc, "status", None) == 429:
        return True
    msg = str(exc).lower()
    if any(
        marker in msg
        for marker in (
            "1006",
            "429",
            "too many requests",
            "rate limit",
            "rate-limit",
            "timed out",
            "timeout",
            "temporarily unavailable",
            "connection reset",
            "name or service not known",
            "nodename nor servname",
            "no audio was received",
        )
    ):
        return True

    transient_types: list[type[BaseException]] = []
    exc_mod = getattr(edge_tts_mod, "exceptions", None)
    for mod in (edge_tts_mod, exc_mod):
        for name in ("NoAudioReceived", "WebSocketError", "UnexpectedResponse"):
            candidate = getattr(mod, name, None)
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                transient_types.append(candidate)

    try:
        aiohttp_mod = importlib.import_module("aiohttp")
        client_err = getattr(aiohttp_mod, "ClientError", None)
        if isinstance(client_err, type) and issubclass(client_err, BaseException):
            transient_types.append(client_err)
    except ImportError:
        pass

    return bool(transient_types) and isinstance(exc, tuple(transient_types))


class EdgeTTSProvider(TTSProvider):
    """Proveedor gratuito y multilingüe basado en `edge-tts` + conversión FFmpeg.

    Si `fallback_to_kokoro=True` (por defecto), ante errores de red o rate-limit
    tras agotar los reintentos realiza fallback automático al preset equivalente
    de `kokoro-onnx` dejando un warning en los logs.
    """

    supports_prosody = True

    def __init__(
        self,
        *,
        language: str = "en",
        max_chars: int = DEFAULT_EDGE_MAX_CHARS,
        max_retries: int = DEFAULT_EDGE_MAX_RETRIES,
        retry_base_delay_sec: float = DEFAULT_EDGE_RETRY_BASE_DELAY_SEC,
        chunk_delay_sec: float = DEFAULT_EDGE_CHUNK_DELAY_SEC,
        fallback_to_kokoro: bool = True,
        kokoro_fallback: KokoroTTSProvider | None = None,
        pronunciation_overrides: dict[str, str] | None = None,
        job_dir: str | Path | None = None,
        pitch: str | None = None,
        narrator: KokoroNarratorSettings | None = None,
        voice_fallbacks: dict[str, VoiceFallback] | None = None,
    ) -> None:
        self.language = language
        self.voice_fallbacks = dict(voice_fallbacks or {})
        self.narrator = narrator
        self.max_chars = max_chars
        self.max_retries = max(0, max_retries)
        self.retry_base_delay_sec = max(0.0, retry_base_delay_sec)
        self.chunk_delay_sec = max(0.0, chunk_delay_sec)
        self.fallback_to_kokoro = fallback_to_kokoro
        self._kokoro_fallback = kokoro_fallback
        self.pronunciation_overrides = dict(pronunciation_overrides or {})
        self.job_dir = Path(job_dir) if job_dir is not None else None
        self.pitch = pitch.strip() if isinstance(pitch, str) and pitch.strip() else None
        self._current_scene_id: int | None = None
        self._logger = get_logger(__name__)

    def _resolve_pronunciation_overrides(self) -> dict[str, str]:
        return load_pronunciation_lexicon(
            self.language,
            job_dir=self.job_dir,
            extra_overrides=self.pronunciation_overrides or None,
        )

    @staticmethod
    def _format_rate(speed: float) -> str:
        pct = round((speed - 1.0) * 100)
        return f"{pct:+d}%"

    def _get_kokoro_fallback(self, *, voice_hint: str | None = None) -> KokoroTTSProvider:
        effective_lang = self.language
        if voice_hint and voice_hint.strip().lower().startswith("es-"):
            effective_lang = "es"
        if self._kokoro_fallback is None:
            kokoro_max_chars = min(self.max_chars, DEFAULT_KOKORO_MAX_CHARS)
            self._kokoro_fallback = KokoroTTSProvider(
                language=effective_lang,
                max_chars=kokoro_max_chars,
                pronunciation_overrides=self.pronunciation_overrides,
                job_dir=self.job_dir,
                narrator=self.narrator,
            )
        self._kokoro_fallback._current_scene_id = self._current_scene_id
        return self._kokoro_fallback

    def synthesize(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
        *,
        pitch_hz: int = 0,
        volume_pct: int = 0,
    ) -> float:
        cleaned_text, cleaned_voice = _validate_synthesis_args(text, voice, speed)
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                "Falta la dependencia `edge-tts`. Instalala con `uv add edge-tts`."
            ) from exc

        overrides = self._resolve_pronunciation_overrides()
        lang_norm = self.language.strip().lower()
        effective_lang = "es" if cleaned_voice.lower().startswith("es-") else self.language
        if lang_norm.startswith("es") or effective_lang.startswith("es"):
            sanitized_text = normalize_text_for_tts(
                cleaned_text,
                language=effective_lang,
                phonetic_lexicon=overrides or None,
            )
        else:
            sanitized_text = sanitize_ssml_unsafe_chars(
                normalize_tts_punctuation(clean_single_newlines(sanitize_text_for_tts(cleaned_text))),
                language=effective_lang,
            )
            if lang_norm.startswith("en"):
                sanitized_text = normalize_english_roman_numerals(sanitized_text)
            if overrides:
                sanitized_text = apply_tts_phonetic_lexicon(
                    sanitized_text,
                    language=effective_lang,
                    custom_lexicon=overrides,
                )
        sanitized_text = sanitize_ssml_unsafe_chars(sanitized_text, language=effective_lang).strip()
        chunks = split_text_for_tts(
            sanitized_text,
            max_chars=self.max_chars,
            split_long_sentences=True,
        )
        if not chunks:
            _raise_empty_tts_chunks_error(
                logger=self._logger,
                provider="edge",
                voice=cleaned_voice,
                lang=effective_lang,
                raw_text=text,
                processed_text=sanitized_text,
                scene_id=self._current_scene_id,
            )

        rate = self._format_rate(speed)
        target_wav = Path(output_wav)
        max_attempts = self.max_retries + 1

        async def _save_chunk(chunk_text: str, active_voice: str, dest_mp3: Path) -> None:
            comm_kwargs: dict[str, Any] = {
                "text": chunk_text,
                "voice": active_voice,
                "rate": rate,
            }
            if pitch_hz:
                comm_kwargs["pitch"] = f"{pitch_hz:+d}Hz"
            elif self.pitch:
                comm_kwargs["pitch"] = self.pitch
            if volume_pct:
                comm_kwargs["volume"] = f"{volume_pct:+d}%"
            communicate = edge_tts.Communicate(**comm_kwargs)
            await communicate.save(str(dest_mp3))

        def _save_chunk_with_retry(
            chunk_text: str,
            active_voice: str,
            dest_mp3: Path,
            *,
            chunk_idx: int,
            total_chunks: int,
            attempts_limit: int,
        ) -> None:
            preview = chunk_text[:80]
            for attempt in range(1, attempts_limit + 1):
                try:
                    _run_async(_save_chunk(chunk_text, active_voice, dest_mp3))
                    return
                except Exception as exc:
                    is_transient = _is_transient_edge_error(exc, edge_tts)
                    if attempt >= attempts_limit or not is_transient:
                        self._logger.warning(
                            "EdgeTTS falló definitivamente (scene_id=%s, chunk_idx=%d/%d, len=%d, "
                            "voice=%s, preview=%r): %s",
                            self._current_scene_id,
                            chunk_idx,
                            total_chunks,
                            len(chunk_text),
                            active_voice,
                            preview,
                            exc,
                        )
                        raise
                    delay = self.retry_base_delay_sec * (2 ** (attempt - 1))
                    self._logger.warning(
                        "EdgeTTS falló (intento %d/%d, scene_id=%s, chunk_idx=%d/%d, len=%d, "
                        "voice=%s, preview=%r): %s; reintentando en %.1fs...",
                        attempt,
                        attempts_limit,
                        self._current_scene_id,
                        chunk_idx,
                        total_chunks,
                        len(chunk_text),
                        active_voice,
                        preview,
                        exc,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)

        def _synthesize_all_chunks(active_voice: str, *, attempts_limit: int) -> float:
            with tempfile.TemporaryDirectory(prefix="edge_tts_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                if len(chunks) == 1:
                    raw_mp3 = tmp_dir / "chunk_000.mp3"
                    _save_chunk_with_retry(
                        chunks[0],
                        active_voice,
                        raw_mp3,
                        chunk_idx=0,
                        total_chunks=1,
                        attempts_limit=attempts_limit,
                    )
                    return _convert_to_standard_wav(
                        raw_mp3,
                        target_wav,
                        apply_headroom=True,
                        logger=self._logger,
                    )

                wav_parts: list[Path] = []
                for idx, chunk in enumerate(chunks):
                    raw_mp3 = tmp_dir / f"chunk_{idx:03d}.mp3"
                    part_wav = tmp_dir / f"chunk_{idx:03d}.wav"
                    _save_chunk_with_retry(
                        chunk,
                        active_voice,
                        raw_mp3,
                        chunk_idx=idx,
                        total_chunks=len(chunks),
                        attempts_limit=attempts_limit,
                    )
                    _convert_to_standard_wav(
                        raw_mp3,
                        part_wav,
                        apply_headroom=True,
                        logger=self._logger,
                    )
                    wav_parts.append(part_wav)
                    if idx < len(chunks) - 1 and self.chunk_delay_sec > 0:
                        time.sleep(self.chunk_delay_sec)

                return _concat_wavs(wav_parts, target_wav, logger=self._logger)

        try:
            return _synthesize_all_chunks(cleaned_voice, attempts_limit=max_attempts)
        except Exception as primary_exc:
            if not _is_transient_edge_error(primary_exc, edge_tts):
                raise

            own_fallback = self.voice_fallbacks.get(cleaned_voice.lower())
            alt_voice = (own_fallback.edge_voice if own_fallback else None) or resolve_edge_alternate_voice(
                cleaned_voice, language=effective_lang
            )
            final_exc: Exception = primary_exc
            if alt_voice is not None:
                self._logger.warning(
                    "EdgeTTS falló con voz primaria `%s` (scene_id=%s): %s; "
                    "probando voz alternativa EdgeTTS `%s` antes del fallback local...",
                    cleaned_voice,
                    self._current_scene_id,
                    primary_exc,
                    alt_voice,
                )
                try:
                    return _synthesize_all_chunks(alt_voice, attempts_limit=min(2, max_attempts))
                except Exception as alt_exc:
                    if not _is_transient_edge_error(alt_exc, edge_tts):
                        raise
                    final_exc = alt_exc

            if not self.fallback_to_kokoro:
                raise final_exc

            fallback_voice, fallback_default_speed = resolve_kokoro_fallback_for_edge_voice(
                cleaned_voice,
                language=effective_lang,
            )
            if (
                self.narrator is not None
                and (self.narrator.replaces_edge_voice or "").lower() == cleaned_voice.lower()
            ):
                fallback_voice = self.narrator.voice
            elif own_fallback is not None and own_fallback.kokoro_voice:
                fallback_voice = own_fallback.kokoro_voice
            fallback_speed = fallback_default_speed if speed == 1.0 else speed
            self._logger.warning(
                "EdgeTTS falló por red/rate-limit (%s) usando voz `%s` (scene_id=%s); "
                "haciendo fallback automático a Kokoro ONNX preset `%s` (speed=%.2f).",
                final_exc,
                cleaned_voice,
                self._current_scene_id,
                fallback_voice,
                fallback_speed,
            )
            return self._get_kokoro_fallback(voice_hint=cleaned_voice).synthesize(
                cleaned_text,
                fallback_voice,
                target_wav,
                speed=fallback_speed,
                **({"pitch_hz": pitch_hz, "volume_pct": volume_pct} if pitch_hz or volume_pct else {}),
            )


class KokoroLocalProvider(TTSProvider):
    """Proveedor Kokoro local vía endpoint HTTP OpenAI-compatible o librería `kokoro`."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        lang_code: str | None = None,
        timeout: float = 120.0,
        max_chars: int = DEFAULT_MAX_CHARS,
        pronunciation_overrides: dict[str, str] | None = None,
        job_dir: str | Path | None = None,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url if base_url is not None else os.getenv("KOKORO_BASE_URL")) or None
        self.api_key = (api_key if api_key is not None else os.getenv("KOKORO_API_KEY")) or "kokoro"
        self.model = model or (os.getenv("KOKORO_MODEL") or "").strip() or "kokoro"
        self.lang_code = lang_code or (os.getenv("KOKORO_LANG_CODE") or "").strip() or "a"
        self.timeout = timeout
        self.max_chars = max_chars
        self.pronunciation_overrides = dict(pronunciation_overrides or {})
        self.job_dir = Path(job_dir) if job_dir is not None else None
        self._logger = get_logger(__name__)

    @staticmethod
    def _lang_code_to_iso(lang_code: str) -> str:
        mapping = {
            "a": "en",
            "b": "en",
            "e": "es",
            "f": "fr",
            "h": "hi",
            "i": "it",
            "j": "ja",
            "p": "pt",
            "z": "zh",
        }
        key = (lang_code or "a").strip().lower()
        return mapping.get(key, key)

    def _resolve_pronunciation_overrides(self) -> dict[str, str]:
        lang_hint = self._lang_code_to_iso(self.lang_code)
        return load_pronunciation_lexicon(
            lang_hint,
            job_dir=self.job_dir,
            extra_overrides=self.pronunciation_overrides or None,
        )

    def _synthesize_via_http(self, chunks: list[str], voice: str, speed: float, target_wav: Path) -> float:
        assert self.base_url is not None
        endpoint = f"{self.base_url.rstrip('/')}/audio/speech"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        with tempfile.TemporaryDirectory(prefix="kokoro_http_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            wav_parts: list[Path] = []
            for idx, chunk in enumerate(chunks):
                payload = {
                    "model": self.model,
                    "input": chunk,
                    "voice": voice,
                    "speed": speed,
                    "response_format": "wav",
                }
                response = httpx.post(endpoint, json=payload, headers=headers, timeout=self.timeout)
                response.raise_for_status()
                raw_path = tmp_dir / f"raw_{idx:03d}.wav"
                raw_path.write_bytes(response.content)
                if len(chunks) == 1:
                    return _convert_to_standard_wav(
                        raw_path,
                        target_wav,
                        apply_headroom=True,
                        logger=self._logger,
                    )
                part_wav = tmp_dir / f"part_{idx:03d}.wav"
                _convert_to_standard_wav(
                    raw_path,
                    part_wav,
                    apply_headroom=True,
                    logger=self._logger,
                )
                wav_parts.append(part_wav)

            return _concat_wavs(wav_parts, target_wav, logger=self._logger)

    def _synthesize_via_library(self, chunks: list[str], voice: str, speed: float, target_wav: Path) -> float:
        try:
            kokoro_mod = importlib.import_module("kokoro")
            np = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "Kokoro no está disponible. Configurá `KOKORO_BASE_URL` en `.env` "
                "(por ejemplo, Kokoro-FastAPI en `http://localhost:8880/v1`) o instalá "
                "la dependencia local con `uv add kokoro soundfile` (requiere `espeak-ng` "
                "instalado en el sistema)."
            ) from exc

        pipeline = kokoro_mod.KPipeline(lang_code=self.lang_code)
        samples_list: list[Any] = []
        for chunk in chunks:
            for _gs, _ps, audio in pipeline(chunk, voice=voice, speed=speed):
                if audio is not None and len(audio) > 0:
                    samples_list.append(np.asarray(audio, dtype=np.float32))

        if not samples_list:
            raise RuntimeError("Kokoro no devolvió muestras de audio para el texto provisto.")

        merged = np.concatenate(samples_list)
        merged = normalize_float32_audio_headroom(merged)
        pcm16 = (np.clip(merged, -1.0, 1.0) * 32767.0).astype("<i2")

        with tempfile.TemporaryDirectory(prefix="kokoro_lib_") as tmp_dir_str:
            raw_wav = Path(tmp_dir_str) / "raw.wav"
            with wave.open(str(raw_wav), "wb") as wf:
                wf.setnchannels(TTS_CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(TTS_SAMPLE_RATE)
                wf.writeframes(pcm16.tobytes())
            return _convert_to_standard_wav(raw_wav, target_wav, logger=self._logger)

    def synthesize(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
    ) -> float:
        cleaned_text, cleaned_voice = _validate_synthesis_args(text, voice, speed)
        lang_hint = self._lang_code_to_iso(self.lang_code)
        normalized_text = normalize_text_for_tts(
            cleaned_text,
            language=lang_hint,
            phonetic_lexicon=self._resolve_pronunciation_overrides(),
        )
        chunks = split_text_for_tts(
            normalized_text,
            max_chars=self.max_chars,
            split_long_sentences=True,
        )
        if not chunks:
            _raise_empty_tts_chunks_error(
                logger=self._logger,
                provider="kokoro_local",
                voice=cleaned_voice,
                lang=lang_hint,
                raw_text=text,
                processed_text=normalized_text,
            )
        target_wav = Path(output_wav)
        if self.base_url:
            return self._synthesize_via_http(chunks, cleaned_voice, speed, target_wav)
        return self._synthesize_via_library(chunks, cleaned_voice, speed, target_wav)


class ElevenLabsProvider(TTSProvider):
    """Stub listo para futura integración con ElevenLabs API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_id: str = "eleven_multilingual_v2",
        timeout: float = 120.0,
    ) -> None:
        load_dotenv()
        self.api_key = (api_key if api_key is not None else os.getenv("ELEVENLABS_API_KEY")) or None
        self.model_id = model_id
        self.timeout = timeout
        self._logger = get_logger(__name__)

    def synthesize(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
    ) -> float:
        _validate_synthesis_args(text, voice, speed)
        if not self.api_key:
            raise ValueError("Falta configurar `ELEVENLABS_API_KEY` en `.env`.")
        raise NotImplementedError(
            "ElevenLabsProvider aún no está implementado; usá `EdgeTTSProvider` o `KokoroTTSProvider`."
        )


class KokoroTTSProvider(TTSProvider):
    """Proveedor TTS 100% local basado en `kokoro-onnx` + `soundfile`.

    Descarga y cachea automáticamente `kokoro-v1.0.onnx` y `voices-v1.0.bin`
    en `assets/tts/kokoro/` la primera vez que se utiliza.
    """

    supports_prosody = True

    def __init__(
        self,
        *,
        language: str = "en",
        cache_dir: str | Path = DEFAULT_KOKORO_CACHE_DIR,
        max_chars: int = DEFAULT_KOKORO_MAX_CHARS,
        download_timeout: float = 300.0,
        model_url: str = KOKORO_MODEL_URL,
        voices_url: str = KOKORO_VOICES_URL,
        pronunciation_overrides: dict[str, str] | None = None,
        job_dir: str | Path | None = None,
        narrator: KokoroNarratorSettings | None = None,
    ) -> None:
        self.language = language
        self.narrator = narrator
        self.lang = resolve_kokoro_lang(language)
        self.cache_dir = Path(cache_dir)
        self.max_chars = max_chars
        self.download_timeout = download_timeout
        self.model_url = model_url
        self.voices_url = voices_url
        self.pronunciation_overrides = dict(pronunciation_overrides or {})
        self.job_dir = Path(job_dir) if job_dir is not None else None
        self._kokoro: Any = None
        self._blended_style_cache: dict[str, Any] = {}
        self._current_scene_id: int | None = None
        self._logger = get_logger(__name__)
        self.last_duration_ms: int = 0
        self.last_cost_usd: float = 0.0

    def _resolve_pronunciation_overrides(self) -> dict[str, str]:
        return load_pronunciation_lexicon(
            self.language,
            job_dir=self.job_dir,
            extra_overrides={
                **self.pronunciation_overrides,
                **(self.narrator.pronunciation_overrides if self.narrator is not None else {}),
            },
        )

    def _resolve_engine_lang(self, effective_lang: str) -> str:
        """Variante de fonemas para espeak: `es` cecea como en España; `es-419` sesea como en Latinoamérica."""
        if effective_lang == "es" and self.narrator is not None and self.narrator.lang_variant:
            return self.narrator.lang_variant
        return effective_lang

    @staticmethod
    def _prosody_pitch_ratio(voice: str, pitch_hz: int) -> float:
        """Kokoro no entiende Hz: se pasa a proporción sobre la frecuencia media medida de sus voces en español."""
        base_hz = 185.0 if resolve_voice_gender(voice) == "F" else 125.0
        return 1.0 + pitch_hz / base_hz

    def _resolve_pitch_ratio(self, voice: str) -> float:
        if self.narrator is None or voice != self.narrator.voice:
            return 1.0
        return 2.0 ** (self.narrator.pitch_semitones / 12.0)

    @property
    def model_path(self) -> Path:
        return self.cache_dir / KOKORO_MODEL_FILENAME

    @property
    def voices_path(self) -> Path:
        return self.cache_dir / KOKORO_VOICES_FILENAME

    def _download_file(self, url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        self._logger.info("Descargando recurso Kokoro `%s` desde %s...", dest.name, url)
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=self.download_timeout) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in response.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
            tmp_path.replace(dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        self._logger.info("Recurso Kokoro guardado en `%s` (%d bytes).", dest, dest.stat().st_size)
        return dest

    def ensure_model_files(self) -> tuple[Path, Path]:
        """Asegura que `kokoro-v1.0.onnx` y `voices-v1.0.bin` existan en caché local."""
        model = self.model_path
        voices = self.voices_path

        if not (model.is_file() and model.stat().st_size > 0):
            self._download_file(self.model_url, model)
        if not (voices.is_file() and voices.stat().st_size > 0):
            self._download_file(self.voices_url, voices)

        return model, voices

    def _get_engine(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro

        try:
            kokoro_onnx = importlib.import_module("kokoro_onnx")
        except ImportError as exc:
            raise RuntimeError(
                "Falta la dependencia `kokoro-onnx`. Instalala con `uv add kokoro-onnx soundfile`."
            ) from exc

        model_path, voices_path = self.ensure_model_files()
        self._kokoro = kokoro_onnx.Kokoro(str(model_path), str(voices_path))
        return self._kokoro

    def build_blended_style(
        self,
        components: tuple[tuple[str, float], ...] | list[tuple[str, float]],
        *,
        engine: Any | None = None,
    ) -> Any:
        """Combina linealmente 2 o más embeddings de `voices-v1.0.bin` mediante `get_voice_style`."""
        if len(components) < 2:
            raise ValueError("El voice blending requiere al menos 2 voces con pesos positivos.")
        np = importlib.import_module("numpy")
        eng = engine or self._get_engine()

        total_weight = sum(weight for _, weight in components)
        if total_weight <= 0:
            raise ValueError("La suma de pesos del blend debe ser mayor a 0.")

        blended: Any = None
        for voice_name, weight in components:
            if weight <= 0:
                raise ValueError(f"Peso inválido para `{voice_name}`: {weight}")
            norm_weight = weight / total_weight
            style_vec = np.asarray(eng.get_voice_style(voice_name), dtype=np.float32)
            contribution = style_vec * np.float32(norm_weight)
            blended = contribution if blended is None else (blended + contribution)

        assert blended is not None
        return np.asarray(blended, dtype=np.float32)

    def resolve_voice_and_lang(
        self,
        voice: str,
        *,
        engine: Any | None = None,
    ) -> tuple[str | Any, str]:
        """Resuelve un ID de voz simple, preset o blend a `(voice_arg_para_create, lang)`."""
        cleaned = voice.strip()
        blend_components = parse_kokoro_voice_blend(cleaned)
        preset = KOKORO_VOICE_PRESETS.get(cleaned)
        if preset is not None:
            effective_lang = preset.lang
        elif cleaned.lower().startswith(("em_", "ef_")):
            effective_lang = "es"
        elif blend_components is not None and all(
            comp_name.lower().startswith(("em_", "ef_")) for comp_name, _ in blend_components
        ):
            effective_lang = "es"
        else:
            effective_lang = self.lang

        if blend_components is None:
            return cleaned, effective_lang

        cache_key = cleaned
        if cache_key not in self._blended_style_cache:
            self._blended_style_cache[cache_key] = self.build_blended_style(
                blend_components,
                engine=engine,
            )
        return self._blended_style_cache[cache_key], effective_lang

    def synthesize_with_metadata(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
        *,
        pitch_hz: int = 0,
        volume_pct: int = 0,
    ) -> TTSSynthesisResult:
        """Sintetiza `text` con Kokoro ONNX y devuelve `(output_wav, duration_ms, cost_usd=0.0)`."""
        cleaned_text, cleaned_voice = _validate_synthesis_args(text, voice, speed)
        try:
            np = importlib.import_module("numpy")
            sf = importlib.import_module("soundfile")
        except ImportError as exc:
            raise RuntimeError(
                "Faltan dependencias de audio para Kokoro (`numpy`, `soundfile`). "
                "Instalalas con `uv add kokoro-onnx soundfile`."
            ) from exc

        engine = self._get_engine()
        resolved_voice, effective_lang = self.resolve_voice_and_lang(cleaned_voice, engine=engine)
        norm_lang = "es" if effective_lang == "es" else self.language
        engine_lang = self._resolve_engine_lang(effective_lang)
        # Tono: se sintetiza más rápido (o lento) y se remuestrea en la misma proporción. Cambia tono y timbre sin
        # estirar el tiempo, que es lo que mete artefactos, y la duración final respeta `speed`.
        pitch_ratio = self._resolve_pitch_ratio(cleaned_voice) * self._prosody_pitch_ratio(cleaned_voice, pitch_hz)
        engine_speed = speed if pitch_ratio == 1.0 else min(2.0, max(0.5, speed / pitch_ratio))
        normalized_text = normalize_text_for_tts(
            cleaned_text,
            language=norm_lang,
            phonetic_lexicon=self._resolve_pronunciation_overrides(),
        )
        chunks = split_text_for_tts(
            normalized_text,
            max_chars=self.max_chars,
            split_long_sentences=True,
        )
        if not chunks:
            _raise_empty_tts_chunks_error(
                logger=self._logger,
                provider="kokoro",
                voice=cleaned_voice,
                lang=effective_lang,
                raw_text=text,
                processed_text=normalized_text,
                scene_id=self._current_scene_id,
            )

        audio_parts: list[Any] = []
        sample_rate: int | None = None

        for chunk_idx, chunk in enumerate(chunks):
            try:
                samples, sr = engine.create(chunk, voice=resolved_voice, speed=engine_speed, lang=engine_lang)
            except Exception as exc:
                self._logger.error(
                    "Kokoro ONNX falló en scene_id=%s chunk_idx=%d/%d (voice=%s, lang=%s, len=%d): %s | texto=%r",
                    self._current_scene_id,
                    chunk_idx,
                    len(chunks),
                    cleaned_voice,
                    effective_lang,
                    len(chunk),
                    exc,
                    chunk,
                )
                raise RuntimeError(
                    f"Kokoro ONNX falló en fragmento {chunk_idx + 1}/{len(chunks)} "
                    f"(scene_id={self._current_scene_id}, lang={effective_lang}): {exc}"
                ) from exc
            arr = np.asarray(samples, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1).astype(np.float32)
            if arr.size == 0:
                self._logger.warning(
                    "Kokoro ONNX devolvió 0 muestras en scene_id=%s chunk_idx=%d/%d (lang=%s): texto=%r",
                    self._current_scene_id,
                    chunk_idx,
                    len(chunks),
                    effective_lang,
                    chunk,
                )
                continue
            if sample_rate is None:
                sample_rate = int(sr)
            elif int(sr) != sample_rate:
                raise RuntimeError(
                    f"Kokoro devolvió frecuencias de muestreo inconsistentes ({sample_rate} vs {sr})."
                )
            audio_parts.append(arr)

        if not audio_parts or sample_rate is None or sample_rate <= 0:
            self._logger.error(
                "Kokoro ONNX no devolvió muestras de audio (scene_id=%s, voice=%s, lang=%s, chunks=%d): textos=%r",
                self._current_scene_id,
                cleaned_voice,
                effective_lang,
                len(chunks),
                chunks,
            )
            raise RuntimeError("Kokoro ONNX no devolvió muestras de audio para el texto provisto.")

        if len(audio_parts) > 1:
            audio_parts = [
                _apply_pcm_chunk_fade_and_trim(part, sample_rate, fade_ms=DEFAULT_CHUNK_FADE_MS)
                for part in audio_parts
            ]
        sample_rate = round(sample_rate * pitch_ratio)
        merged = np.concatenate(audio_parts)
        merged = normalize_float32_audio_headroom(merged * (1.0 + volume_pct / 100.0))
        merged = np.clip(merged, -1.0, 1.0)
        target_wav = Path(output_wav)
        target_wav.parent.mkdir(parents=True, exist_ok=True)

        if sample_rate == TTS_SAMPLE_RATE:
            sf.write(str(target_wav), merged, TTS_SAMPLE_RATE, subtype="PCM_16", format="WAV")
            duration_ms = max(1, round((len(merged) / TTS_SAMPLE_RATE) * 1000))
        else:
            with tempfile.TemporaryDirectory(prefix="kokoro_onnx_") as tmp_dir_str:
                raw_wav = Path(tmp_dir_str) / "raw.wav"
                sf.write(str(raw_wav), merged, sample_rate, subtype="PCM_16", format="WAV")
                duration_sec = _convert_to_standard_wav(raw_wav, target_wav, logger=self._logger)
                duration_ms = max(1, round(duration_sec * 1000))

        self.last_duration_ms = duration_ms
        self.last_cost_usd = 0.0
        return TTSSynthesisResult(output_wav=target_wav, duration_ms=duration_ms, cost_usd=0.0)

    def synthesize(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
        *,
        pitch_hz: int = 0,
        volume_pct: int = 0,
    ) -> float:
        result = self.synthesize_with_metadata(
            text, voice, output_wav, speed=speed, pitch_hz=pitch_hz, volume_pct=volume_pct
        )
        return result.duration_ms / 1000.0


def build_tts_provider(
    provider_name: str,
    *,
    language: str = "en",
    pronunciation_overrides: dict[str, str] | None = None,
    job_dir: str | Path | None = None,
    pitch: str | None = None,
    narrator: KokoroNarratorSettings | None = None,
    voice_fallbacks: dict[str, VoiceFallback] | None = None,
) -> TTSProvider:
    """Factory centralizada para instanciar el proveedor TTS configurado en un canal."""
    normalized = provider_name.strip().lower()
    if normalized in {"edge", "edge_tts", "edge-tts"}:
        return EdgeTTSProvider(
            language=language,
            fallback_to_kokoro=True,
            pronunciation_overrides=pronunciation_overrides,
            job_dir=job_dir,
            pitch=pitch,
            narrator=narrator,
            voice_fallbacks=voice_fallbacks,
        )
    if normalized == "kokoro":
        return KokoroTTSProvider(
            language=language,
            pronunciation_overrides=pronunciation_overrides,
            job_dir=job_dir,
            narrator=narrator,
        )
    if normalized in {"kokoro_local", "kokoro-local"}:
        return KokoroLocalProvider(
            pronunciation_overrides=pronunciation_overrides,
            job_dir=job_dir,
        )
    if normalized == "elevenlabs":
        return ElevenLabsProvider()
    raise ValueError(
        f"Proveedor TTS no soportado: {provider_name!r}. Usá 'edge', 'kokoro' o 'elevenlabs'."
    )


_CURATED_TTS_VOICES: tuple[dict[str, str], ...] = (
    # Microsoft Edge TTS — English
    {
        "id": "en-US-ChristopherNeural",
        "label": "Christopher",
        "provider": "edge",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Grave / Misterio",
    },
    {
        "id": "en-US-AndrewMultilingualNeural",
        "label": "Andrew Multilingual",
        "provider": "edge",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Cálido / Narrativo",
    },
    {
        "id": "en-US-AndrewNeural",
        "label": "Andrew",
        "provider": "edge",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Natural / Calmo",
    },
    {
        "id": "en-US-SteffanNeural",
        "label": "Steffan",
        "provider": "edge",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Maduro / Documental",
    },
    {
        "id": "en-GB-RyanNeural",
        "label": "Ryan",
        "provider": "edge",
        "language": "en",
        "accent": "UK",
        "gender": "male",
        "style": "Británico / Historia",
    },
    {
        "id": "en-GB-ThomasNeural",
        "label": "Thomas",
        "provider": "edge",
        "language": "en",
        "accent": "UK",
        "gender": "male",
        "style": "Británico / Sueño",
    },
    {
        "id": "en-AU-WilliamNeural",
        "label": "William",
        "provider": "edge",
        "language": "en",
        "accent": "AU",
        "gender": "male",
        "style": "Australiano / Crónica",
    },
    {
        "id": "en-US-AvaMultilingualNeural",
        "label": "Ava Multilingual",
        "provider": "edge",
        "language": "en",
        "accent": "US",
        "gender": "female",
        "style": "Femenina / Calma",
    },
    {
        "id": "en-GB-SoniaNeural",
        "label": "Sonia",
        "provider": "edge",
        "language": "en",
        "accent": "UK",
        "gender": "female",
        "style": "Británica Femenina / Relajante",
    },
    {
        "id": "en-US-BrianNeural",
        "label": "Brian",
        "provider": "edge",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Locutor / Neutro",
    },
    # Microsoft Edge TTS — Español
    {
        "id": "es-ES-AlvaroNeural",
        "label": "Álvaro",
        "provider": "edge",
        "language": "es",
        "accent": "ES",
        "gender": "male",
        "style": "Español / Documental",
    },
    {
        "id": "es-AR-TomasNeural",
        "label": "Tomás",
        "provider": "edge",
        "language": "es",
        "accent": "AR",
        "gender": "male",
        "style": "Argentino / Narrativo",
    },
    {
        "id": "es-MX-JorgeNeural",
        "label": "Jorge",
        "provider": "edge",
        "language": "es",
        "accent": "MX",
        "gender": "male",
        "style": "Mexicano / Grave y pausado",
    },
    {
        "id": "es-MX-DaliaNeural",
        "label": "Dalia",
        "provider": "edge",
        "language": "es",
        "accent": "MX",
        "gender": "female",
        "style": "Mexicana / Conversacional",
    },
    {
        "id": "es-CO-GonzaloNeural",
        "label": "Gonzalo",
        "provider": "edge",
        "language": "es",
        "accent": "CO",
        "gender": "male",
        "style": "Colombiano / Neutro",
    },
    {
        "id": "es-ES-ElviraNeural",
        "label": "Elvira",
        "provider": "edge",
        "language": "es",
        "accent": "ES",
        "gender": "female",
        "style": "Femenina / Misterio",
    },
    # Kokoro ONNX (Local) — English (Blended Edge-like presets primero)
    {
        "id": "edge_like_doc_us",
        "label": "Doc US (Edge-like)",
        "provider": "kokoro",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Documental US / Blend Onyx+Michael (speed 0.94)",
    },
    {
        "id": "edge_like_doc_uk",
        "label": "Doc UK (Edge-like)",
        "provider": "kokoro",
        "language": "en",
        "accent": "UK",
        "gender": "male",
        "style": "Documental UK / Blend George+Daniel (speed 0.93)",
    },
    {
        "id": "edge_like_calm",
        "label": "Calm Narrator (Edge-like)",
        "provider": "kokoro",
        "language": "en",
        "accent": "US/UK",
        "gender": "male",
        "style": "Narración Calma / Blend Michael+Lewis (speed 0.90)",
    },
    # Kokoro ONNX (Local) — English (Voces individuales)
    {
        "id": "bm_george",
        "label": "George",
        "provider": "kokoro",
        "language": "en",
        "accent": "UK",
        "gender": "male",
        "style": "Británico / Historia",
    },
    {
        "id": "bm_lewis",
        "label": "Lewis",
        "provider": "kokoro",
        "language": "en",
        "accent": "UK",
        "gender": "male",
        "style": "Británico / Sueño",
    },
    {
        "id": "am_michael",
        "label": "Michael",
        "provider": "kokoro",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Grave / Misterio",
    },
    {
        "id": "am_adam",
        "label": "Adam",
        "provider": "kokoro",
        "language": "en",
        "accent": "US",
        "gender": "male",
        "style": "Narrativo / Neutro",
    },
    {
        "id": "af_heart",
        "label": "Heart",
        "provider": "kokoro",
        "language": "en",
        "accent": "US",
        "gender": "female",
        "style": "Femenina / Suave",
    },
    {
        "id": "bf_emma",
        "label": "Emma",
        "provider": "kokoro",
        "language": "en",
        "accent": "UK",
        "gender": "female",
        "style": "Británica Femenina / Calma",
    },
    # Kokoro ONNX (Local) — Español
    {
        "id": "es_nocturno_grave",
        "label": "Nocturno Grave (Kokoro Blend)",
        "provider": "kokoro",
        "language": "es",
        "accent": "ES",
        "gender": "male",
        "style": "Grave y pausado / Blend Santa+Alex (speed 0.90)",
    },
    {
        "id": "em_santa",
        "label": "Santa",
        "provider": "kokoro",
        "language": "es",
        "accent": "ES",
        "gender": "male",
        "style": "Español / Grave y profundo",
    },
    {
        "id": "em_alex",
        "label": "Alex",
        "provider": "kokoro",
        "language": "es",
        "accent": "ES",
        "gender": "male",
        "style": "Español / Narrativo y ágil",
    },
    {
        "id": "ef_dora",
        "label": "Dora",
        "provider": "kokoro",
        "language": "es",
        "accent": "ES",
        "gender": "female",
        "style": "Femenina / Expresiva",
    },
)

_KOKORO_VOICES_CACHE: tuple[Path, float, frozenset[str]] | None = None


def get_installed_kokoro_voices(
    cache_dir: str | Path = DEFAULT_KOKORO_CACHE_DIR,
) -> frozenset[str] | None:
    """Devuelve el conjunto de IDs presentes en `voices-v1.0.bin` si existe localmente."""
    global _KOKORO_VOICES_CACHE
    voices_path = Path(cache_dir) / KOKORO_VOICES_FILENAME
    if not voices_path.is_file():
        return None
    try:
        mtime = voices_path.stat().st_mtime
        if _KOKORO_VOICES_CACHE is not None:
            cached_path, cached_mtime, cached_voices = _KOKORO_VOICES_CACHE
            if cached_path == voices_path and cached_mtime == mtime:
                return cached_voices
        np = importlib.import_module("numpy")
        with np.load(voices_path) as data:
            voices = frozenset(str(key) for key in data.files)
        _KOKORO_VOICES_CACHE = (voices_path, mtime, voices)
        return voices
    except Exception:
        return None


def get_curated_tts_voices(
    *,
    provider: str | None = None,
    language: str | None = None,
    kokoro_cache_dir: str | Path = DEFAULT_KOKORO_CACHE_DIR,
) -> list[dict[str, str]]:
    """Devuelve el catálogo curado de voces TTS filtrable por proveedor e idioma.

    Valida las voces de `kokoro` contra `voices-v1.0.bin` cuando está disponible localmente
    para garantizar que no se listen IDs inexistentes.
    """
    norm_provider = provider.strip().lower() if provider and provider.strip() else None
    norm_lang = (
        language.strip().lower().replace("_", "-").split("-", 1)[0]
        if language and language.strip()
        else None
    )

    installed_kokoro: frozenset[str] | None = None
    if norm_provider is None or norm_provider == "kokoro":
        installed_kokoro = get_installed_kokoro_voices(kokoro_cache_dir)

    result: list[dict[str, str]] = []
    for entry in _CURATED_TTS_VOICES:
        if norm_provider is not None and entry["provider"] != norm_provider:
            continue
        if norm_lang is not None and entry["language"] != norm_lang:
            continue
        if entry["provider"] == "kokoro" and installed_kokoro is not None:
            preset = KOKORO_VOICE_PRESETS.get(entry["id"])
            if preset is not None:
                if not all(comp_name in installed_kokoro for comp_name, _ in preset.components):
                    continue
            elif entry["id"] not in installed_kokoro:
                continue
        result.append(dict(entry))
    return result


def get_tts_providers_catalog(
    *,
    kokoro_cache_dir: str | Path = DEFAULT_KOKORO_CACHE_DIR,
) -> dict[str, dict[str, Any]]:
    """Devuelve el catálogo dinámico de proveedores TTS detectados y sus voces por idioma."""
    kokoro_available = importlib.util.find_spec("kokoro_onnx") is not None
    edge_available = importlib.util.find_spec("edge_tts") is not None
    elevenlabs_configured = bool((os.getenv("ELEVENLABS_API_KEY") or "").strip())

    def _group_by_lang(prov: str) -> dict[str, list[dict[str, str]]]:
        grouped: dict[str, list[dict[str, str]]] = {"en": [], "es": []}
        for item in get_curated_tts_voices(provider=prov, kokoro_cache_dir=kokoro_cache_dir):
            grouped.setdefault(item["language"], []).append(item)
        return grouped

    return {
        "kokoro": {
            "label": "Kokoro ONNX (Local)",
            "local": True,
            "available": kokoro_available,
            "voices": _group_by_lang("kokoro"),
        },
        "edge": {
            "label": "Microsoft Edge TTS",
            "local": False,
            "available": edge_available,
            "voices": _group_by_lang("edge"),
        },
        "elevenlabs": {
            "label": "ElevenLabs (Stub)",
            "local": False,
            "available": elevenlabs_configured,
            "voices": {
                "en": [],
                "es": [],
            },
        },
    }
