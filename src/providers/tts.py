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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import httpx
from dotenv import load_dotenv

from src.tts_text_normalizer import (
    apply_tts_phonetic_lexicon,
    clean_single_newlines,
    load_global_pronunciation_overrides,
    load_pronunciation_lexicon,
    normalize_english_roman_numerals,
    normalize_text_for_tts,
    normalize_tts_punctuation,
    sanitize_text_for_tts,
    split_sentences_safe,
)
from src.utils import get_logger, run_cmd

T = TypeVar("T")

TTS_SAMPLE_RATE = 24000
TTS_CHANNELS = 1
TTS_CODEC = "pcm_s16le"
DEFAULT_MAX_CHARS = 350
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


def split_text_for_tts(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Divide texto en fragmentos para TTS cortando únicamente en límites de oración completa.

    Primero une saltos de línea simples dentro de un mismo párrafo (preservando párrafos
    separados por líneas en blanco) para evitar cortes en medio de una frase. Luego divide
    únicamente en finales de oración completa (`.`, `?`, `!`), nunca en medio de una cláusula.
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
            if sentence:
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


def _convert_to_standard_wav(input_path: Path, output_wav: Path, *, logger: Any = None) -> float:
    """Convierte cualquier audio soportado por FFmpeg a WAV PCM 16-bit, 24000 Hz, mono."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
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

    def __init__(
        self,
        *,
        language: str = "en",
        max_chars: int = DEFAULT_MAX_CHARS,
        max_retries: int = DEFAULT_EDGE_MAX_RETRIES,
        retry_base_delay_sec: float = DEFAULT_EDGE_RETRY_BASE_DELAY_SEC,
        chunk_delay_sec: float = DEFAULT_EDGE_CHUNK_DELAY_SEC,
        fallback_to_kokoro: bool = True,
        kokoro_fallback: KokoroTTSProvider | None = None,
        pronunciation_overrides: dict[str, str] | None = None,
        job_dir: str | Path | None = None,
        pitch: str | None = None,
    ) -> None:
        self.language = language
        self.max_chars = max_chars
        self.max_retries = max(0, max_retries)
        self.retry_base_delay_sec = max(0.0, retry_base_delay_sec)
        self.chunk_delay_sec = max(0.0, chunk_delay_sec)
        self.fallback_to_kokoro = fallback_to_kokoro
        self._kokoro_fallback = kokoro_fallback
        self.pronunciation_overrides = dict(pronunciation_overrides or {})
        self.job_dir = Path(job_dir) if job_dir is not None else None
        self.pitch = pitch.strip() if isinstance(pitch, str) and pitch.strip() else None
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

    def _get_kokoro_fallback(self) -> KokoroTTSProvider:
        if self._kokoro_fallback is None:
            self._kokoro_fallback = KokoroTTSProvider(
                language=self.language,
                max_chars=self.max_chars,
                pronunciation_overrides=self.pronunciation_overrides,
                job_dir=self.job_dir,
            )
        return self._kokoro_fallback

    def synthesize(
        self,
        text: str,
        voice: str,
        output_wav: Path,
        speed: float = 1.0,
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
        if lang_norm.startswith("es"):
            sanitized_text = normalize_text_for_tts(
                cleaned_text,
                language=self.language,
                phonetic_lexicon=overrides or None,
            ) or cleaned_text
        else:
            sanitized_text = normalize_tts_punctuation(clean_single_newlines(sanitize_text_for_tts(cleaned_text))) or cleaned_text
            if lang_norm.startswith("en"):
                sanitized_text = normalize_english_roman_numerals(sanitized_text)
            if overrides:
                sanitized_text = apply_tts_phonetic_lexicon(
                    sanitized_text,
                    language=self.language,
                    custom_lexicon=overrides,
                )
        chunks = split_text_for_tts(sanitized_text, max_chars=self.max_chars)
        rate = self._format_rate(speed)
        target_wav = Path(output_wav)
        max_attempts = self.max_retries + 1

        async def _save_chunk(chunk_text: str, dest_mp3: Path) -> None:
            comm_kwargs: dict[str, Any] = {
                "text": chunk_text,
                "voice": cleaned_voice,
                "rate": rate,
            }
            if self.pitch:
                comm_kwargs["pitch"] = self.pitch
            communicate = edge_tts.Communicate(**comm_kwargs)
            await communicate.save(str(dest_mp3))

        def _save_chunk_with_retry(chunk_text: str, dest_mp3: Path) -> None:
            for attempt in range(1, max_attempts + 1):
                try:
                    _run_async(_save_chunk(chunk_text, dest_mp3))
                    return
                except Exception as exc:
                    if attempt >= max_attempts or not _is_transient_edge_error(exc, edge_tts):
                        raise
                    delay = self.retry_base_delay_sec * (2 ** (attempt - 1))
                    self._logger.warning(
                        "EdgeTTS falló (intento %d/%d): %s; reintentando en %.1fs...",
                        attempt,
                        max_attempts,
                        exc,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)

        try:
            with tempfile.TemporaryDirectory(prefix="edge_tts_") as tmp_dir_str:
                tmp_dir = Path(tmp_dir_str)
                if len(chunks) == 1:
                    raw_mp3 = tmp_dir / "chunk_000.mp3"
                    _save_chunk_with_retry(chunks[0], raw_mp3)
                    return _convert_to_standard_wav(raw_mp3, target_wav, logger=self._logger)

                wav_parts: list[Path] = []
                for idx, chunk in enumerate(chunks):
                    raw_mp3 = tmp_dir / f"chunk_{idx:03d}.mp3"
                    part_wav = tmp_dir / f"chunk_{idx:03d}.wav"
                    _save_chunk_with_retry(chunk, raw_mp3)
                    _convert_to_standard_wav(raw_mp3, part_wav, logger=self._logger)
                    wav_parts.append(part_wav)
                    if idx < len(chunks) - 1 and self.chunk_delay_sec > 0:
                        time.sleep(self.chunk_delay_sec)

                return _concat_wavs(wav_parts, target_wav, logger=self._logger)
        except Exception as exc:
            if not self.fallback_to_kokoro or not _is_transient_edge_error(exc, edge_tts):
                raise
            fallback_voice, fallback_default_speed = resolve_kokoro_fallback_for_edge_voice(
                cleaned_voice,
                language=self.language,
            )
            fallback_speed = fallback_default_speed if speed == 1.0 else speed
            self._logger.warning(
                "EdgeTTS falló por red/rate-limit (%s) usando voz `%s`; "
                "haciendo fallback automático a Kokoro ONNX preset `%s` (speed=%.2f).",
                exc,
                cleaned_voice,
                fallback_voice,
                fallback_speed,
            )
            return self._get_kokoro_fallback().synthesize(
                cleaned_text,
                fallback_voice,
                target_wav,
                speed=fallback_speed,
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
                    return _convert_to_standard_wav(raw_path, target_wav, logger=self._logger)
                part_wav = tmp_dir / f"part_{idx:03d}.wav"
                _convert_to_standard_wav(raw_path, part_wav, logger=self._logger)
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
        chunks = split_text_for_tts(normalized_text, max_chars=self.max_chars)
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

    def __init__(
        self,
        *,
        language: str = "en",
        cache_dir: str | Path = DEFAULT_KOKORO_CACHE_DIR,
        max_chars: int = DEFAULT_MAX_CHARS,
        download_timeout: float = 300.0,
        model_url: str = KOKORO_MODEL_URL,
        voices_url: str = KOKORO_VOICES_URL,
        pronunciation_overrides: dict[str, str] | None = None,
        job_dir: str | Path | None = None,
    ) -> None:
        self.language = language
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
        self._logger = get_logger(__name__)
        self.last_duration_ms: int = 0
        self.last_cost_usd: float = 0.0

    def _resolve_pronunciation_overrides(self) -> dict[str, str]:
        return load_pronunciation_lexicon(
            self.language,
            job_dir=self.job_dir,
            extra_overrides=self.pronunciation_overrides or None,
        )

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
        preset = KOKORO_VOICE_PRESETS.get(cleaned)
        effective_lang = preset.lang if preset is not None else self.lang

        blend_components = parse_kokoro_voice_blend(cleaned)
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
        normalized_text = normalize_text_for_tts(
            cleaned_text,
            language=self.language,
            phonetic_lexicon=self._resolve_pronunciation_overrides(),
        )
        chunks = split_text_for_tts(normalized_text, max_chars=self.max_chars)
        if not chunks:
            raise ValueError("El texto a sintetizar no produjo fragmentos válidos.")

        audio_parts: list[Any] = []
        sample_rate: int | None = None

        for chunk in chunks:
            samples, sr = engine.create(chunk, voice=resolved_voice, speed=speed, lang=effective_lang)
            arr = np.asarray(samples, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1).astype(np.float32)
            if arr.size == 0:
                continue
            if sample_rate is None:
                sample_rate = int(sr)
            elif int(sr) != sample_rate:
                raise RuntimeError(
                    f"Kokoro devolvió frecuencias de muestreo inconsistentes ({sample_rate} vs {sr})."
                )
            audio_parts.append(arr)

        if not audio_parts or sample_rate is None or sample_rate <= 0:
            raise RuntimeError("Kokoro ONNX no devolvió muestras de audio para el texto provisto.")

        if len(audio_parts) > 1:
            audio_parts = [
                _apply_pcm_chunk_fade_and_trim(part, sample_rate, fade_ms=DEFAULT_CHUNK_FADE_MS)
                for part in audio_parts
            ]
        merged = np.concatenate(audio_parts)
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
    ) -> float:
        result = self.synthesize_with_metadata(text, voice, output_wav, speed=speed)
        return result.duration_ms / 1000.0


def build_tts_provider(
    provider_name: str,
    *,
    language: str = "en",
    pronunciation_overrides: dict[str, str] | None = None,
    job_dir: str | Path | None = None,
    pitch: str | None = None,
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
        )
    if normalized == "kokoro":
        return KokoroTTSProvider(
            language=language,
            pronunciation_overrides=pronunciation_overrides,
            job_dir=job_dir,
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
