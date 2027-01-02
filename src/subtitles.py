"""Alineación palabra por palabra (faster-whisper), alineación léxica con guion y compilación ASS/SRT."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import importlib
import inspect
import os
import re
import tempfile
import wave
from pathlib import Path
from typing import Any, Sequence, TypeVar

import numpy as np
from dotenv import load_dotenv

from src.i18n import normalize_language_code
from src.models import AudioManifest, SceneTiming, ScriptDocument, TimestampsDocument, WordTimestamp, save_json_model
from src.tts_text_normalizer import (
    detect_markdown_syntax,
    sanitize_display_text,
    sanitize_unicode_and_symbols_common,
    strip_markdown_formatting,
)
from src.utils import get_logger, run_cmd

# Alias compatible con el contrato `TimestampsDocument` de `src/models.py` y `CONTRACTS.md`.
WordTimestamps = TimestampsDocument

TIMESTAMPS_FILENAME = "04_timestamps.json"
SUBTITLES_FILENAME = "04_subtitles.ass"
CAPTIONS_SRT_FILENAME = "05_captions.srt"

DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_TEST_MODEL = "tiny"

DEFAULT_PLAY_RES_X = 1920
DEFAULT_PLAY_RES_Y = 1080
DEFAULT_MAX_WORDS_PER_LINE = 5
DEFAULT_MAX_CHARS_PER_LINE = 32
DEFAULT_DOC_MAX_CHARS_PER_LINE = 36
DEFAULT_DOC_MAX_LINES = 2
DEFAULT_PAUSE_BREAK_MS = 400
DEFAULT_SRT_MAX_WORDS = 10
DEFAULT_SRT_MAX_CHARS = 42
DEFAULT_SUBTITLE_HARD_MAX_CHARS = 65
DEFAULT_SRT_PAUSE_BREAK_MS = 500
DEFAULT_MAX_CUE_DURATION_MS = 4500
DEFAULT_SUBTITLE_MIN_CUE_GAP_MS = 10
DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS = 80
DEFAULT_ACTIVE_GAP_RECOVERY_SEC = 2.0
DEFAULT_ACTIVE_AUDIO_DBFS = -35.0
DEFAULT_LEXICAL_MIN_SIMILARITY = 0.72
# Alineación por escena: mínimos por palabra y umbrales del fallback determinista
MIN_INTERPOLATED_WORD_MS = 60
MIN_WORD_DURATION_MS = 20
IMPLAUSIBLE_WORD_RATE_MS = 120
MAX_LOCAL_STRETCH_MS_PER_WORD = 900
SCENE_MAX_LOST_WORD_RATIO = 0.25
SCENE_MIN_EQUAL_WORD_RATIO = 0.40
FIRST_SCENE_LEAD_TOLERANCE_MS = 250
DEFAULT_SUBTITLE_MAX_MISSING_RATIO = 0.02
DEFAULT_SUBTITLE_MAX_CONSECUTIVE_MISSING = 3

_CuePayloadT = TypeVar("_CuePayloadT")

_ALIGNMENT_COMPOUND_SPLIT_RE = re.compile(r"[—–\-/]+")
_SRT_TIMING_LINE_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})"
)

_EDGE_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_ASS_DIALOGUE_LINE_RE = re.compile(
    r"^Dialogue:\s*\d+,([^,]+),([^,]+),[^,]*,[^,]*,[^,]*,[^,]*,[^,]*,[^,]*,(.*)$"
)
_DASH_COMPOUND_TRAILING_RE = re.compile(r"^(.+[—–])([¿¡]?[A-Za-zÀ-ÿáéíóúüñÁÉÍÓÚÜÑ]+)$")
_TERMINAL_SENTENCE_PUNCT_RE = re.compile(r'[.!?…]["”’\'\)\]»]*$')

# Artículos, preposiciones y determinantes que NO deben quedar huérfanos al final de un cue de subtítulo.
_ORPHAN_CUE_TRAILING_WORDS: frozenset[str] = frozenset(
    {
        # Inglés
        "the", "a", "an",
        "of", "in", "on", "at", "to", "for", "from", "with", "by",
        "into", "onto", "through", "over", "under", "between", "among", "about",
        "as", "and", "or", "but", "nor", "than", "that",
        "their", "his", "her", "its", "our", "your", "my", "this", "these", "those",
        # Español
        "el", "la", "los", "las", "un", "una", "unos", "unas",
        "de", "del", "al", "en", "con", "por", "para", "sin",
        "hacia", "entre", "sobre", "tras", "ante", "bajo", "desde", "hasta",
        "y", "e", "o", "u", "ni", "pero", "que",
        "su", "sus", "mi", "mis", "tu", "tus",
    }
)


def _is_orphan_cue_word(token: str) -> bool:
    """Devuelve True si `token` es un artículo/preposición huérfano sin puntuación final de oración."""
    stripped = (token or "").strip()
    if not stripped or _TERMINAL_SENTENCE_PUNCT_RE.search(stripped):
        return False
    norm = _EDGE_PUNCT_RE.sub("", stripped).casefold()
    return norm in _ORPHAN_CUE_TRAILING_WORDS


def _rebalance_orphan_cue_endings(groups: list[list[WordTimestamp]]) -> list[list[WordTimestamp]]:
    """Rebalancea cortes de cues para no dejar artículos/preposiciones huérfanos al final de un bloque.

    Soporta tanto palabras sueltas (`"pleas for"` -> mueve `"for"` al cue siguiente) como
    compuestos con raya (`"two merchant vessels—the"` -> `"two merchant vessels—"` + `"the ..."`).
    """
    if len(groups) < 2:
        return groups

    rebalanced: list[list[WordTimestamp]] = [list(g) for g in groups]

    for idx in range(len(rebalanced) - 1):
        curr = rebalanced[idx]
        nxt = rebalanced[idx + 1]
        if not curr or not nxt:
            continue

        # Hasta 2 movimientos por frontera (ej. "in the") sin vaciar jamás el cue actual
        for _ in range(2):
            if not curr:
                break
            last = curr[-1]
            last_text = last.word.strip()

            # Caso 1: compuesto con em-dash/en-dash acabado en artículo/preposición (ej. "vessels—the")
            dash_match = _DASH_COMPOUND_TRAILING_RE.match(last_text)
            if dash_match and _is_orphan_cue_word(dash_match.group(2)):
                left_tok = dash_match.group(1)
                right_tok = dash_match.group(2)
                total_len = max(1, len(left_tok) + len(right_tok))
                dur = max(0, last.end_ms - last.start_ms)
                split_ms = last.start_ms + round(dur * (len(left_tok) / total_len))
                split_ms = max(last.start_ms, min(last.end_ms, split_ms))
                curr[-1] = WordTimestamp(
                    word=left_tok,
                    start_ms=last.start_ms,
                    end_ms=split_ms,
                    probability=last.probability,
                )
                nxt.insert(
                    0,
                    WordTimestamp(
                        word=right_tok,
                        start_ms=split_ms,
                        end_ms=last.end_ms,
                        probability=last.probability,
                    ),
                )
                break

            # Caso 2: última palabra suelta es artículo/preposición huérfano y el cue tiene >= 2 palabras
            if len(curr) >= 2 and _is_orphan_cue_word(last_text):
                moved = curr.pop()
                nxt.insert(0, moved)
                continue

            break

    return [g for g in rebalanced if g]


def check_subtitles_file_for_markdown(path: str | Path) -> list[str]:
    """Escanea un archivo `.ass` o `.srt` y devuelve cualquier sintaxis Markdown remanente."""
    file_path = Path(path)
    if not file_path.is_file():
        return []
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    suffix = file_path.suffix.lower()
    if suffix == ".ass":
        dialogue_texts: list[str] = []
        for line in raw.splitlines():
            match = _ASS_DIALOGUE_LINE_RE.match(line.strip())
            if not match:
                continue
            cleaned = _ASS_TAG_RE.sub("", match.group(3)).replace(r"\N", " ").replace(r"\n", " ").strip()
            if cleaned:
                dialogue_texts.append(cleaned)
        return detect_markdown_syntax("\n".join(dialogue_texts))

    # SRT: inspeccionar solo líneas de texto (no índices ni líneas `HH:MM:SS,mmm --> ...`)
    text_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.isdigit() or "-->" in stripped:
            continue
        text_lines.append(stripped)
    return detect_markdown_syntax("\n".join(text_lines))

DEFAULT_STYLE: dict[str, Any] = {
    "style_name": "Default",
    "font_name": "Liberation Sans",
    "font_size": 68,
    # En ASS el formato es &HAABBGGRR. Con \kf, SecondaryColour es el estado inicial y PrimaryColour el resaltado.
    "primary_color": "&H0000FFFF",
    "secondary_color": "&H00FFFFFF",
    "outline_color": "&H00000000",
    "back_color": "&H80000000",
    "bold": -1,
    "italic": 0,
    "border_style": 1,
    "outline": 4,
    "shadow": 2,
    "alignment": 2,
    "margin_l": 120,
    "margin_r": 120,
    "margin_v": 110,
    "karaoke": True,
}

# Estilo documental sobrio (canal oscuro/ámbar):
# - Fuente sans-serif limpia en negrita (`Liberation Sans`)
# - Blanco cálido `#F5F5F5` (`&H00F5F5F5` en formato ASS AABBGGRR)
# - Contorno oscuro nítido (`Outline=2`) + sombra semitransparente sutil para legibilidad sobre agua/mapas
# - Centrado en el tercio inferior con `MarginV=96` (sin colisión con `ARCHIVE LOG` en esquina superior izquierda)
# - Máximo 1-2 líneas cortas (32-40 caracteres por línea) sin flash karaoke
DOCUMENTARY_SUBTITLE_STYLE: dict[str, Any] = {
    "style_name": "Default",
    "font_name": "Liberation Sans",
    "font_size": 54,
    "primary_color": "&H00F5F5F5",
    "secondary_color": "&H00F5F5F5",
    "outline_color": "&H000B0F14",
    "back_color": "&H880A0E16",
    "bold": -1,
    "italic": 0,
    "border_style": 1,
    "outline": 2,
    "shadow": 2,
    "alignment": 2,
    "margin_l": 140,
    "margin_r": 140,
    "margin_v": 96,
    "karaoke": False,
    "max_chars": DEFAULT_DOC_MAX_CHARS_PER_LINE,
    "max_lines": DEFAULT_DOC_MAX_LINES,
    "max_words": 14,
    "pause_break_ms": 450,
}


def resolve_dastories_font_name() -> str:
    """Detecta la mejor fuente sans condensada bold instalada (Anton / Impact / Condensed) con fallback Linux."""
    candidates = (
        "Anton",
        "Impact",
        "Barlow Condensed",
        "Roboto Condensed",
        "Liberation Sans Narrow",
        "DejaVu Sans Condensed",
        "Montserrat ExtraBold",
        "Montserrat",
        "DejaVu Sans",
        "Liberation Sans",
    )
    try:
        proc = subprocess.run(
            ["fc-list", ":", "family"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        installed_raw = (proc.stdout or "").casefold()
        for font in candidates:
            if font.casefold() in installed_raw:
                return font
    except Exception:
        pass
    return "Liberation Sans"


DASTORIES_SUBTITLE_STYLE: dict[str, Any] = {
    "style_name": "Default",
    "font_name": "Liberation Sans",
    "font_size": 62,
    "primary_color": "&H00FFFFFF",
    "secondary_color": "&H00FFFFFF",
    "outline_color": "&H00000000",
    "back_color": "&H80000000",
    "bold": -1,
    "italic": -1,
    "border_style": 1,
    "outline": 5,
    "shadow": 2,
    "alignment": 2,
    "margin_l": 110,
    "margin_r": 110,
    "margin_v": 120,
    "karaoke": False,
    "uppercase": True,
    "pop_in": True,
    "max_chars": 28,
    "max_lines": 2,
    "max_words": 5,
    "pause_break_ms": 340,
}

PRESET_DASTORIES_SUBTITLE_STYLE: dict[str, Any] = dict(DASTORIES_SUBTITLE_STYLE)

DASTORIES_CLEAN_SUBTITLE_STYLE: dict[str, Any] = {
    "style_name": "Default",
    "font_name": "Liberation Sans",
    "font_size": 62,
    "primary_color": "&H00FFFFFF",
    "secondary_color": "&H00FFFFFF",
    "outline_color": "&H00000000",
    "back_color": "&H80000000",
    "bold": -1,
    "italic": 0,
    "border_style": 1,
    "outline": 5,
    "shadow": 2,
    "alignment": 2,
    "margin_l": 180,
    "margin_r": 180,
    "margin_v": 135,
    "karaoke": False,
    "uppercase": False,
    "pop_in": False,
    "highlight_active_word": True,
    "max_chars": 34,
    "max_lines": 1,
    "max_words": 5,
    "pause_break_ms": 340,
}

ACTIVE_WORD_COLOR = "&H000AD6FF&"  # #FFD60A en BGR ASS: habla quien narra
SECONDARY_ACTIVE_WORD_COLOR = "&H00FFE14D&"  # #4DE1FF (cian): habla otro personaje


class SubtitleWord(WordTimestamp):
    """Palabra de pantalla. No se guarda en `04_timestamps.json`: solo existe mientras se compilan los subtítulos."""

    secondary: bool = False


def _highlight_active_word_ass(
    line_text: str,
    group: Sequence[WordTimestamp],
    *,
    cue_start_ms: int,
    base_color: str,
) -> str:
    """Pinta solo la palabra que se está diciendo, con los timestamps de la alineación.

    Va en amarillo si habla quien narra y en cian si la dice otro personaje. Cada palabra queda activa hasta que empieza la siguiente: en todo momento del cue hay exactamente una resaltada.
    """
    owners = [idx for idx, w in enumerate(group) for _ in w.word.split()]
    starts = [max(0, w.start_ms - cue_start_ms) for w in group]
    starts[0] = 0
    base = f"{base_color}&"
    out: list[str] = []
    token_idx = 0
    for part in re.split(r"(\\N| )", line_text):
        if part in ("", " ", "\\N"):
            out.append(part)
            continue
        idx = owners[min(token_idx, len(owners) - 1)]
        token_idx += 1
        active = SECONDARY_ACTIVE_WORD_COLOR if getattr(group[idx], "secondary", False) else ACTIVE_WORD_COLOR
        if starts[idx] == 0:
            tags = f"\\c{active}"
        else:
            tags = f"\\c{base}\\t({starts[idx]},{starts[idx] + 1},\\c{active})"
        if idx + 1 < len(group):
            end = max(starts[idx] + 1, starts[idx + 1])
            tags += f"\\t({end},{end + 1},\\c{base})"
        out.append(f"{{{tags}}}{part}")
    return "".join(out)


def _suppress_intro_words(
    words: list[WordTimestamp],
    suppress_before_ms: int | None,
) -> list[WordTimestamp]:
    """Omite las palabras leídas mientras la tarjeta inicial (con el título impreso) está en pantalla.

    Es la única supresión existente: la placa `ACTUALIZACIÓN` convive con los subtítulos y nunca los recorta.
    """
    if not suppress_before_ms or suppress_before_ms <= 0:
        return list(words)
    kept = [
        w.model_copy(update={"start_ms": suppress_before_ms}) if w.start_ms < suppress_before_ms else w
        for w in words
        if w.end_ms > suppress_before_ms
    ]
    return kept or list(words)


def resolve_intro_suppression_ms(manifest: AudioManifest, *, intro_card_enabled: bool) -> int | None:
    """Fin de la tarjeta inicial en ms si durante ella se lee el título, o `None` si no hay nada que omitir.

    Sin título hablado (`title_intro_end_ms=None`, `enable_title_intro: false`), la tarjeta acompaña el gancho de la Escena 1: esas palabras
    son parte del guion y llevan subtítulo, que va debajo de la tarjeta.
    Nunca pasa del inicio de la primera escena: si la tarjeta tarda un poco más en irse, la historia igual lleva subtítulo.
    """
    if not intro_card_enabled or not manifest.title_intro_end_ms:
        return None
    card_end_ms = max(manifest.title_intro_end_ms, round((manifest.hook_end_sec or 0.0) * 1000))
    return min([card_end_ms, *(t.start_ms for t in manifest.scene_timings)]) or None


def resolve_title_intro_range_sec(manifest: AudioManifest) -> tuple[float, float] | None:
    """Rango `[0, inicio de la primera escena]` con título/CTA hablados que no pertenecen al guion."""
    if not manifest.title_intro_end_ms or not manifest.scene_timings:
        return None
    return 0.0, min(t.start_ms for t in manifest.scene_timings) / 1000.0


PRESET_TK_SUBTITLE_STYLE: dict[str, Any] = {
    "style_name": "Default",
    "font_name": "Liberation Sans",
    "font_size": 60,
    "primary_color": "&H00111111",
    "secondary_color": "&H00111111",
    "outline_color": "&H0000E6FF",  # #FFE600 en BGR ASS (&H00BBGGRR)
    "back_color": "&H0000E6FF",
    "bold": -1,
    "italic": -1,
    "border_style": 3,
    "outline": 10,
    "shadow": 0,
    "alignment": 5,
    "margin_l": 120,
    "margin_r": 120,
    "margin_v": 40,
    "karaoke": False,
    "uppercase": False,
    "pop_in": True,
    "soft_edge": True,
    "max_chars": 26,
    "max_lines": 2,
    "max_words": 5,
    "pause_break_ms": 320,
}


def resolve_subtitle_style(
    subtitle_style: str | None = None,
    channel_mode: str | None = None,
) -> dict[str, Any]:
    """Resuelve el diccionario de estilo ASS según el canal y `subtitle_style`."""
    style_key = (subtitle_style or "").strip().lower()
    if style_key == "dastories_clean":
        resolved = dict(DASTORIES_CLEAN_SUBTITLE_STYLE)
        resolved["font_name"] = resolve_dastories_font_name()
        return resolved
    if style_key in {"preset_dastories", "dastories_bold", "dastories"}:
        resolved = dict(PRESET_DASTORIES_SUBTITLE_STYLE)
        resolved["font_name"] = resolve_dastories_font_name()
        return resolved
    if style_key in {"preset_tk", "tk", "tk_stories"}:
        resolved = dict(PRESET_TK_SUBTITLE_STYLE)
        resolved["font_name"] = resolve_dastories_font_name()
        return resolved
    if channel_mode == "archive_documentary" or style_key in {"clean_bottom", "documentary", "archive_documentary"}:
        return dict(DOCUMENTARY_SUBTITLE_STYLE)
    if style_key == "subtle_bottom":
        return {
            **DOCUMENTARY_SUBTITLE_STYLE,
            "font_size": 48,
            "margin_v": 84,
        }
    return dict(DEFAULT_STYLE)


def _detect_whisper_device() -> tuple[str, str]:
    """Detecta dispositivo y tipo de cómputo (`cuda`/`float16` o fallback `cpu`/`int8`)."""
    env_device = (os.getenv("WHISPER_DEVICE") or "").strip().lower()
    env_compute = (os.getenv("WHISPER_COMPUTE_TYPE") or "").strip().lower()
    if env_device:
        default_compute = "float16" if env_device == "cuda" else "int8"
        return env_device, env_compute or default_compute

    try:
        ct2 = importlib.import_module("ctranslate2")
        if ct2.get_cuda_device_count() > 0:
            return "cuda", env_compute or "float16"
    except Exception:
        pass

    return "cpu", env_compute or "int8"


def _select_whisper_model(test_mode: bool, model_name: str | None = None) -> str:
    if model_name and model_name.strip():
        return model_name.strip()
    if test_mode:
        return (os.getenv("WHISPER_TEST_MODEL") or "").strip() or DEFAULT_WHISPER_TEST_MODEL
    return (os.getenv("WHISPER_MODEL") or "").strip() or DEFAULT_WHISPER_MODEL


WHISPER_SAMPLE_RATE = 16000


def _load_audio_16k_mono(wav_path: Path, *, logger: Any = None) -> np.ndarray:
    """Convierte `wav_path` a PCM float32 (16 kHz, mono) usando FFmpeg, evitando PyAV."""
    with tempfile.TemporaryDirectory(prefix="whisper_audio_") as tmp_dir:
        raw_path = Path(tmp_dir) / "audio.f32"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-ar",
            str(WHISPER_SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            str(raw_path),
        ]
        run_cmd(cmd, logger=logger)
        audio = np.fromfile(raw_path, dtype="<f4").astype(np.float32, copy=False)
    if audio.size == 0:
        raise RuntimeError(f"El audio convertido desde `{wav_path}` está vacío.")
    return audio


def _detect_whisper_cpu_threads() -> int:
    raw = (os.getenv("WHISPER_CPU_THREADS") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 0


def _run_whisper_transcribe(
    fw_mod: Any,
    model_size: str,
    device: str,
    compute_type: str,
    audio_array: np.ndarray,
    whisper_lang: str,
    *,
    cpu_threads: int = 0,
    condition_on_previous_text: bool = False,
    no_speech_threshold: float = 0.85,
) -> list[Any]:
    kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
    if device == "cpu" and cpu_threads > 0:
        kwargs["cpu_threads"] = cpu_threads
    model = fw_mod.WhisperModel(model_size, **kwargs)
    transcribe_kwargs: dict[str, Any] = {
        "language": whisper_lang,
        "word_timestamps": True,
        "vad_filter": False,
    }
    try:
        sig = inspect.signature(model.transcribe)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw or "condition_on_previous_text" in sig.parameters:
            transcribe_kwargs["condition_on_previous_text"] = condition_on_previous_text
        if has_var_kw or "no_speech_threshold" in sig.parameters:
            transcribe_kwargs["no_speech_threshold"] = no_speech_threshold
    except (TypeError, ValueError):
        pass
    segments, _info = model.transcribe(audio_array, **transcribe_kwargs)
    return list(segments)


def align_audio_with_whisper(
    voice_clean_path: Path,
    language: str,
    test_mode: bool = False,
    *,
    output_json: Path | None = None,
    model_name: str | None = None,
) -> TimestampsDocument:
    """Alinea `03_voice_clean.wav` palabra por palabra usando `faster-whisper`.

    Siempre debe ejecutarse sobre la voz limpia (antes de mezclar música ambiente).
    Guarda `04_timestamps.json` validado con Pydantic y devuelve `TimestampsDocument`.
    """
    load_dotenv()
    logger = get_logger(__name__)
    voice_path = Path(voice_clean_path)
    if not voice_path.is_file():
        raise FileNotFoundError(f"Archivo de voz limpia no encontrado: {voice_path}")

    try:
        fw_mod = importlib.import_module("faster_whisper")
    except ImportError as exc:
        raise RuntimeError(
            "Falta la dependencia `faster-whisper`. Instalala con `uv add faster-whisper`."
        ) from exc

    audio_array = _load_audio_16k_mono(voice_path, logger=logger)
    if not language or not language.strip():
        raise ValueError(
            "El parámetro `language` es obligatorio para faster-whisper (no se permite autodetección)."
        )
    whisper_lang = normalize_language_code(language)

    resolved_model = _select_whisper_model(test_mode, model_name=model_name)
    device, compute_type = _detect_whisper_device()
    cpu_threads = _detect_whisper_cpu_threads()
    logger.info(
        "Cargando faster-whisper (model=%s, language=%s, device=%s, compute_type=%s, cpu_threads=%s)...",
        resolved_model,
        whisper_lang,
        device,
        compute_type,
        cpu_threads if (device == "cpu" and cpu_threads > 0) else "auto",
    )

    try:
        segments = _run_whisper_transcribe(
            fw_mod,
            resolved_model,
            device,
            compute_type,
            audio_array,
            whisper_lang,
            cpu_threads=cpu_threads,
        )
    except Exception as exc:
        if device == "cuda":
            logger.warning(
                "Falló Whisper en CUDA durante carga/transcripción (%s); usando fallback cpu/int8.",
                exc,
            )
            segments = _run_whisper_transcribe(
                fw_mod,
                resolved_model,
                "cpu",
                "int8",
                audio_array,
                whisper_lang,
                cpu_threads=cpu_threads,
            )
        else:
            raise

    words: list[WordTimestamp] = []
    prev_start_ms = 0
    for segment in segments:
        seg_words = getattr(segment, "words", None) or []
        for item in seg_words:
            token = (getattr(item, "word", "") or "").strip()
            if not token:
                continue
            start_ms = max(prev_start_ms, round(float(item.start) * 1000))
            end_ms = max(start_ms, round(float(item.end) * 1000))
            raw_prob = getattr(item, "probability", 1.0)
            prob = min(1.0, max(0.0, float(raw_prob if raw_prob is not None else 1.0)))
            words.append(
                WordTimestamp(
                    word=token,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    probability=prob,
                )
            )
            prev_start_ms = start_ms

    if not words:
        raise RuntimeError(f"faster-whisper no detectó palabras en `{voice_path}`.")

    doc = TimestampsDocument(language=language, words=words)
    target_json = Path(output_json) if output_json is not None else voice_path.parent / TIMESTAMPS_FILENAME
    save_json_model(doc, target_json)
    return doc


def format_ass_timestamp(ms: int) -> str:
    """Convierte milisegundos al formato ASS `H:MM:SS.cc`."""
    total_cs = max(0, round(ms / 10))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    seconds, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def group_words_for_subtitles(
    words: list[WordTimestamp],
    *,
    max_words: int = DEFAULT_MAX_WORDS_PER_LINE,
    max_chars: int = DEFAULT_MAX_CHARS_PER_LINE,
    pause_break_ms: int = DEFAULT_PAUSE_BREAK_MS,
    max_duration_ms: int = DEFAULT_MAX_CUE_DURATION_MS,
) -> list[list[WordTimestamp]]:
    """Agrupa palabras en bloques legibles cortando por cantidad, longitud, duración máxima o pausas largas."""
    if not words:
        return []
    if max_words <= 0:
        raise ValueError("`max_words` debe ser mayor a 0.")
    if max_chars <= 0:
        raise ValueError("`max_chars` debe ser mayor a 0.")

    groups: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    current_len = 0

    for word in words:
        token_len = len(word.word)
        if not current:
            current = [word]
            current_len = token_len
            continue

        gap_ms = word.start_ms - current[-1].end_ms
        too_many_words = len(current) >= max_words
        too_long = (current_len + 1 + token_len) > max_chars
        long_pause = gap_ms > pause_break_ms
        too_slow = max_duration_ms > 0 and (word.end_ms - current[0].start_ms) > max_duration_ms

        if too_many_words or too_long or long_pause or too_slow:
            groups.append(current)
            current = [word]
            current_len = token_len
        else:
            current.append(word)
            current_len += 1 + token_len

    if current:
        groups.append(current)
    rebalanced = _rebalance_orphan_cue_endings(groups)
    final_groups: list[list[WordTimestamp]] = []
    for grp in rebalanced:
        final_groups.extend(
            split_words_into_balanced_cue_chunks(
                grp,
                max_chars_per_line=max_chars,
                max_lines=1,
            )
        )
    return final_groups


def _build_karaoke_line(group: list[WordTimestamp]) -> tuple[str, str, str]:
    """Construye `(start_ts, end_ts, karaoke_text)` sincronizado en centisegundos."""
    line_start_cs = max(0, round(group[0].start_ms / 10))
    cursor_cs = line_start_cs
    parts: list[str] = []

    for idx, word in enumerate(group):
        w_start_cs = max(cursor_cs, round(word.start_ms / 10))
        gap_cs = w_start_cs - cursor_cs
        if idx > 0:
            if gap_cs > 0:
                parts.append(f"{{\\kf{gap_cs}}} ")
                cursor_cs += gap_cs
            else:
                parts.append(" ")
        elif gap_cs > 0:
            parts.append(f"{{\\kf{gap_cs}}}")
            cursor_cs += gap_cs

        w_end_cs = max(cursor_cs + 1, round(word.end_ms / 10))
        dur_cs = w_end_cs - cursor_cs
        clean_word = strip_markdown_formatting(word.word, drop_heading_lines=False) or word.word
        parts.append(f"{{\\kf{dur_cs}}}{_escape_ass_text(clean_word)}")
        cursor_cs = w_end_cs

    line_end_cs = max(cursor_cs, round(group[-1].end_ms / 10))
    start_ts = format_ass_timestamp(line_start_cs * 10)
    end_ts = format_ass_timestamp(line_end_cs * 10)
    return start_ts, end_ts, "".join(parts)


def _can_fit_words_in_lines(
    word_strs: list[str],
    max_chars_per_line: int,
    max_lines: int = 2,
) -> bool:
    """Devuelve True si `word_strs` puede envolverse en `<= max_lines` líneas de `<= max_chars_per_line`.

    Una palabra individual indivisible más larga que `max_chars_per_line` se tolera sola en su línea.
    """
    tokens = [w.strip() for w in word_strs if w and w.strip()]
    if len(tokens) <= 1:
        return True
    if max_lines <= 1:
        return len(" ".join(tokens)) <= max_chars_per_line
    if len(" ".join(tokens)) <= max_chars_per_line:
        return True

    if max_lines == 2:
        for idx in range(1, len(tokens)):
            left_tokens = tokens[:idx]
            right_tokens = tokens[idx:]
            left_ok = len(left_tokens) == 1 or len(" ".join(left_tokens)) <= max_chars_per_line
            right_ok = len(right_tokens) == 1 or len(" ".join(right_tokens)) <= max_chars_per_line
            if left_ok and right_ok:
                return True
        return False

    # Caso general (>2 líneas): empaquetado greedy
    lines_used = 1
    current_len = len(tokens[0])
    for tok in tokens[1:]:
        if current_len + 1 + len(tok) <= max_chars_per_line:
            current_len += 1 + len(tok)
        else:
            lines_used += 1
            current_len = len(tok)
            if lines_used > max_lines:
                return False
    return True


_SUBTITLE_DANGLING_TAIL_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from", "into", "their", "his", "her", "our", "your",
        "el", "la", "los", "las", "un", "una", "de", "del", "en", "al", "por", "para", "con", "su", "sus", "mi", "mis",
    }
)
_SUBTITLE_CLAUSE_LEAD_WORDS: frozenset[str] = frozenset(
    {
        "and", "but", "which", "while", "where", "when", "because", "although", "though", "until", "before", "after", "that", "who",
        "pero", "porque", "mientras", "donde", "cuando", "aunque", "hasta", "antes", "después", "que", "quien",
    }
)


def _is_capitalized_proper_token(token: str) -> bool:
    stripped = token.strip("\"'“”«»()[].,;:!?—–-")
    return bool(stripped) and stripped[0].isupper() and any(ch.islower() for ch in stripped[1:])


def _subtitle_split_syntax_cost(left_words: Sequence[str], right_words: Sequence[str]) -> float:
    """Calcula costo/bonificación sintáctica de un corte entre `left_words` y `right_words`.

    - Prioriza cortes en puntuación (`, ; : . ! ? —`) y límites de cláusula.
    - Penaliza fuerte cortar en medio de un nombre propio multi-palabra (`Northern Lighthouse | Board`)
      o dejar un artículo/preposición colgando al final de la línea (`The`, `of`, `de`).
    """
    if not left_words or not right_words:
        return 0.0
    prev_raw = left_words[-1].strip()
    next_raw = right_words[0].strip()
    prev_clean = prev_raw.strip("\"'“”«»()[].,;:!?—–-").lower()
    next_clean = next_raw.strip("\"'“”«»()[].,;:!?—–-").lower()

    cost = 0.0
    if prev_raw.endswith((".", "?", "!")):
        cost -= 16.0
    elif prev_raw.endswith((",", ";", ":", "—", "–")):
        cost -= 14.0
    else:
        if prev_clean in _SUBTITLE_DANGLING_TAIL_WORDS or _is_orphan_cue_word(prev_raw):
            cost += 14.0
        # Penalizar cortar un nombre propio multi-palabra (ej. "The Northern Lighthouse" | "Board,")
        if _is_capitalized_proper_token(prev_raw) and _is_capitalized_proper_token(next_raw):
            cost += 16.0
        elif next_clean in _SUBTITLE_CLAUSE_LEAD_WORDS and prev_clean not in _SUBTITLE_DANGLING_TAIL_WORDS:
            cost -= 6.0
    return cost


def _choose_balanced_word_split_index(word_strs: list[str]) -> int:
    """Elige el índice `k` en `1..len-1` que mejor balancea las mitades respetando puntuación y nombres propios."""
    best_idx = max(1, len(word_strs) // 2)
    best_score: float | None = None
    for idx in range(1, len(word_strs)):
        left_words = word_strs[:idx]
        right_words = word_strs[idx:]
        left_len = len(" ".join(left_words))
        right_len = len(" ".join(right_words))
        score = float(abs(left_len - right_len)) + _subtitle_split_syntax_cost(left_words, right_words)
        if best_score is None or score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def split_words_into_balanced_cue_chunks(
    group: list[WordTimestamp],
    *,
    max_chars_per_line: int = DEFAULT_SRT_MAX_CHARS,
    max_lines: int = 2,
) -> list[list[WordTimestamp]]:
    """Divide recursivamente un grupo de palabras en 1 o más cues secuenciales que quepan en `max_lines x max_chars_per_line`.

    Preserva los timestamps reales de palabra (word-level alignment de Whisper) en cada sub-cue.
    """
    if len(group) <= 1:
        return [group] if group else []
    word_strs = [w.word.strip() for w in group if w.word.strip()]
    if _can_fit_words_in_lines(word_strs, max_chars_per_line=max_chars_per_line, max_lines=max_lines):
        return [group]

    split_idx = _choose_balanced_word_split_index([w.word for w in group])
    left = group[:split_idx]
    right = group[split_idx:]
    return (
        split_words_into_balanced_cue_chunks(
            left,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
        + split_words_into_balanced_cue_chunks(
            right,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
    )


def wrap_text_balanced_lines(
    text: str,
    max_chars_per_line: int = DEFAULT_DOC_MAX_CHARS_PER_LINE,
) -> list[str]:
    """Envuelve `text` en 1 o 2 líneas lo más parejas posible sin superar `max_chars_per_line`."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars_per_line or " " not in cleaned:
        return [cleaned]

    words = cleaned.split(" ")
    best_valid: tuple[float, str, str] | None = None
    best_fallback: tuple[int, float, str, str] | None = None
    for idx in range(1, len(words)):
        left_words = words[:idx]
        right_words = words[idx:]
        left = " ".join(left_words)
        right = " ".join(right_words)
        diff = float(abs(len(left) - len(right)))
        syntax_cost = _subtitle_split_syntax_cost(left_words, right_words)
        left_ok = len(left_words) == 1 or len(left) <= max_chars_per_line
        right_ok = len(right_words) == 1 or len(right) <= max_chars_per_line
        if left_ok and right_ok:
            score = diff + syntax_cost
            if best_valid is None or score < best_valid[0]:
                best_valid = (score, left, right)
        else:
            # Fallback balanceado por longitud máxima de línea (nunca volcar palabras sobrantes en línea 2)
            fb_score = (max(len(left), len(right)), diff + syntax_cost)
            if best_fallback is None or fb_score < (best_fallback[0], best_fallback[1]):
                best_fallback = (fb_score[0], fb_score[1], left, right)

    if best_valid is not None:
        return [best_valid[1], best_valid[2]]
    assert best_fallback is not None
    return [best_fallback[2], best_fallback[3]]


def _wrap_two_balanced_lines(text: str, max_chars_per_line: int = DEFAULT_DOC_MAX_CHARS_PER_LINE) -> str:
    """Divide `text` en 1 o 2 líneas equilibradas (<= max_chars_per_line por línea) usando `\\N`."""
    return "\\N".join(wrap_text_balanced_lines(text, max_chars_per_line=max_chars_per_line))


def split_text_into_balanced_cues(
    text: str,
    *,
    max_chars_per_line: int = DEFAULT_SRT_MAX_CHARS,
    max_lines: int = 2,
) -> list[list[str]]:
    """Divide `text` en 1 o más cues secuenciales, cada uno envuelto en `<= max_lines` líneas parejas `<= max_chars_per_line`."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    words = cleaned.split(" ")
    if _can_fit_words_in_lines(words, max_chars_per_line=max_chars_per_line, max_lines=max_lines):
        if max_lines <= 1:
            return [[cleaned]]
        return [wrap_text_balanced_lines(cleaned, max_chars_per_line=max_chars_per_line)]

    split_idx = _choose_balanced_word_split_index(words)
    left_text = " ".join(words[:split_idx])
    right_text = " ".join(words[split_idx:])
    return (
        split_text_into_balanced_cues(
            left_text,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
        + split_text_into_balanced_cues(
            right_text,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
        )
    )


def _interpolate_cue_time_spans(
    start_ms: int,
    end_ms: int,
    cue_lines_list: list[list[str]],
    *,
    min_step_ms: int = 10,
) -> list[tuple[int, int]]:
    """Interpola `[start_ms, end_ms]` proporcionalmente al número de caracteres de cada sub-cue."""
    n = len(cue_lines_list)
    if n <= 1 or end_ms <= start_ms:
        return [(start_ms, end_ms)] * max(1, n)

    total_ms = end_ms - start_ms
    weights = [max(1, len(" ".join(lines))) for lines in cue_lines_list]
    total_weight = sum(weights)

    spans: list[tuple[int, int]] = []
    cursor = start_ms
    acc_weight = 0
    for idx, weight in enumerate(weights):
        acc_weight += weight
        if idx == n - 1:
            sub_end = end_ms
        else:
            remaining = n - 1 - idx
            raw_end = start_ms + round(total_ms * (acc_weight / total_weight))
            min_allowed = cursor + min_step_ms
            max_allowed = end_ms - (remaining * min_step_ms)
            if max_allowed >= min_allowed:
                sub_end = max(min_allowed, min(max_allowed, raw_end))
            else:
                sub_end = max(cursor, min(end_ms, raw_end))
        spans.append((cursor, sub_end))
        cursor = sub_end
    return spans


def _rebalance_short_orphan_cues(
    groups: list[list[WordTimestamp]],
    *,
    max_chars_per_line: int,
    max_lines: int,
    max_pause_gap_ms: int = 450,
    max_duration_ms: int = DEFAULT_MAX_CUE_DURATION_MS,
) -> list[list[WordTimestamp]]:
    """Evita cues huérfanos de 1–2 palabras (ej. `"of Fundy."`) redistribuyendo con el cue anterior."""
    if len(groups) < 2:
        return groups
    result: list[list[WordTimestamp]] = [list(groups[0])]
    for raw_cur in groups[1:]:
        cur = list(raw_cur)
        prev = result[-1]
        if 1 <= len(cur) <= 2 and len(prev) >= 3:
            gap_ms = cur[0].start_ms - prev[-1].end_ms
            prev_ends_sentence = prev[-1].word.rstrip().endswith((".", "?", "!"))
            if gap_ms <= max_pause_gap_ms and not prev_ends_sentence:
                combined = prev + cur
                combined_words = [w.word.strip() for w in combined if w.word.strip()]
                combined_dur = combined[-1].end_ms - combined[0].start_ms
                # Opción A: fusionar si cabe completo en `max_lines x max_chars_per_line` y dentro de `max_duration_ms`
                if (
                    (max_duration_ms <= 0 or combined_dur <= max_duration_ms)
                    and _can_fit_words_in_lines(
                        combined_words,
                        max_chars_per_line=max_chars_per_line,
                        max_lines=max(1, max_lines),
                    )
                ):
                    result[-1] = combined
                    continue
                # Opción B: redistribuir tomando palabras del final de `prev` para que ambos cues tengan >= 3 palabras
                if len(combined) >= 6:
                    split_idx = _choose_balanced_word_split_index([w.word for w in combined])
                    left = combined[:split_idx]
                    right = combined[split_idx:]
                    if (
                        len(left) >= 3
                        and len(right) >= 3
                        and _can_fit_words_in_lines(
                            [w.word.strip() for w in left if w.word.strip()],
                            max_chars_per_line=max_chars_per_line,
                            max_lines=max(1, max_lines),
                        )
                        and _can_fit_words_in_lines(
                            [w.word.strip() for w in right if w.word.strip()],
                            max_chars_per_line=max_chars_per_line,
                            max_lines=max(1, max_lines),
                        )
                    ):
                        result[-1] = left
                        result.append(right)
                        continue
        result.append(cur)
    return result


def group_words_for_documentary_ass(
    words: list[WordTimestamp],
    *,
    max_chars_per_line: int = DEFAULT_DOC_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_DOC_MAX_LINES,
    max_words: int = 14,
    pause_break_ms: int = 450,
    max_duration_ms: int = DEFAULT_MAX_CUE_DURATION_MS,
) -> list[list[WordTimestamp]]:
    """Agrupa palabras en bloques documentales de 1 a 2 líneas cortas (<=42 chars/línea y <=4.5s)."""
    if not words:
        return []
    max_total_chars = max_chars_per_line * max(1, max_lines)
    groups: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    current_len = 0

    for word in words:
        token_len = len(word.word)
        if not current:
            current = [word]
            current_len = token_len
            continue

        gap_ms = word.start_ms - current[-1].end_ms
        prev_ended_sentence = current[-1].word.rstrip().endswith((".", "?", "!")) and len(current) >= 3
        too_many_words = len(current) >= max_words
        too_long = (current_len + 1 + token_len) > max_total_chars or not _can_fit_words_in_lines(
            [w.word for w in current] + [word.word],
            max_chars_per_line=max_chars_per_line,
            max_lines=max(1, max_lines),
        )
        long_pause = gap_ms > pause_break_ms
        too_slow = max_duration_ms > 0 and (word.end_ms - current[0].start_ms) > max_duration_ms

        if prev_ended_sentence or too_many_words or too_long or long_pause or too_slow:
            groups.append(current)
            current = [word]
            current_len = token_len
        else:
            current.append(word)
            current_len += 1 + token_len

    if current:
        groups.append(current)
    rebalanced = _rebalance_orphan_cue_endings(groups)
    final_groups: list[list[WordTimestamp]] = []
    for grp in rebalanced:
        final_groups.extend(
            split_words_into_balanced_cue_chunks(
                grp,
                max_chars_per_line=max_chars_per_line,
                max_lines=max(1, max_lines),
            )
        )
    return _rebalance_short_orphan_cues(
        final_groups,
        max_chars_per_line=max_chars_per_line,
        max_lines=max(1, max_lines),
        max_pause_gap_ms=pause_break_ms,
        max_duration_ms=max_duration_ms,
    )


CONFESIONES_SUBTITLE_END_PADDING_MS = 150
# Con un silencio más largo nunca se unen palabras de los dos lados
CONFESIONES_MAX_INNER_PAUSE_MS = 900
# Además de artículos y preposiciones, no conviene cerrar un subtítulo con estas palabras
_CONFESIONES_WEAK_TAIL_WORDS = frozenset(
    "y o e u ni que si no yo tú me te se le les nos lo he ha han había como más muy tan casi incluso algunos algunas "
    "porque cuando donde qué cada otro otra este esta ese esa sin sobre entre hasta desde".split()
)
_DAY_PERIOD_RE = re.compile(r"[ap]\.\s?m\.\W*$", re.IGNORECASE)


def _ends_sentence(words: Sequence[WordTimestamp], idx: int) -> bool:
    """Fin de oración tras `words[idx]`. El punto de `3:00 a.m.` solo cuenta si lo que sigue empieza en mayúscula."""
    token = words[idx].word.strip()
    if not _TERMINAL_SENTENCE_PUNCT_RE.search(token):
        return False
    following = words[idx + 1].word.lstrip("\"¿¡") if idx + 1 < len(words) else ""
    return not _DAY_PERIOD_RE.search(token) or not following or following[0].isupper()


def group_words_for_confession(
    words: list[WordTimestamp],
    *,
    max_words: int,
    max_chars: int,
    max_lines: int = 1,
    pause_break_ms: int = DEFAULT_PAUSE_BREAK_MS,
    max_duration_ms: int = DEFAULT_MAX_CUE_DURATION_MS,
) -> list[list[WordTimestamp]]:
    """Reparte las palabras en subtítulos eligiendo el conjunto de cortes de menor costo.

    Prefiere cortar en pausas, fines de oración y comienzos de diálogo. Una palabra sola (`lejos.`) es lo más caro: se
    une al subtítulo vecino o se reparten las palabras entre los dos. Para lograrlo admite una palabra más que `max_words`.
    """
    # Lugar para las comillas que `balance_cue_quotes` agrega en los extremos
    chars = max_chars - 2
    breaks = [0]
    for idx in range(1, len(words)):
        if words[idx].start_ms - words[idx - 1].end_ms > CONFESIONES_MAX_INNER_PAUSE_MS:
            breaks.append(idx)
    breaks.append(len(words))

    tokens = [w.word.strip() for w in words]
    inner = [0.0] * len(words)  # costo de NO cortar antes de la palabra
    outer = [0.0] * len(words)  # costo de cortar ahí
    for idx in range(1, len(words)):
        if words[idx].start_ms - words[idx - 1].end_ms > pause_break_ms:
            inner[idx] += 20
        else:
            outer[idx] += max(-8.0, _subtitle_split_syntax_cost(tokens[idx - 1 : idx], tokens[idx : idx + 1]))
            if tokens[idx - 1].casefold() in _CONFESIONES_WEAK_TAIL_WORDS:
                outer[idx] += 10
        if _ends_sentence(words, idx - 1):
            inner[idx] += 14
        elif _DAY_PERIOD_RE.search(tokens[idx - 1]) or re.search(r"\d$", tokens[idx - 1]):
            outer[idx] += 14  # `28 | años`, `3:00 | a.m.`
        if tokens[idx].startswith('"'):
            inner[idx] += 14

    def _size_cost(count: int) -> float:
        return {1: 90.0, 2: 14.0, 3: 4.0}.get(count, 0.0) + (8.0 if count > max_words else 0.0) + 5.0

    groups: list[list[WordTimestamp]] = []
    for lo, hi in zip(breaks, breaks[1:]):
        best = [0.0] + [float("inf")] * (hi - lo)
        origin = [0] * (hi - lo + 1)
        for end in range(1, hi - lo + 1):
            inner_cost = 0.0
            for start in range(end - 1, max(-1, end - max_words - 2), -1):
                if start + 1 < end:
                    inner_cost += inner[lo + start + 1]
                span = words[lo + start : lo + end]
                if len(span) > 1 and not _can_fit_words_in_lines(
                    tokens[lo + start : lo + end], max_chars_per_line=chars, max_lines=max(1, max_lines)
                ):
                    break
                cost = best[start] + inner_cost + _size_cost(len(span)) + (outer[lo + start] if start else 0.0)
                if max_duration_ms > 0 and span[-1].end_ms - span[0].start_ms > max_duration_ms:
                    cost += 60
                if cost < best[end]:
                    best[end], origin[end] = cost, start
        cuts = [hi - lo]
        while cuts[-1] > 0:
            cuts.append(origin[cuts[-1]])
        cuts.reverse()
        groups += [words[lo + a : lo + b] for a, b in zip(cuts, cuts[1:])]
    return groups


def balance_cue_quotes(groups: Sequence[list[WordTimestamp]]) -> list[list[WordTimestamp]]:
    """Abre y cierra las comillas en cada subtítulo cuando un diálogo ocupa varios seguidos."""
    balanced: list[list[WordTimestamp]] = []
    inside = False
    for group in groups:
        cue = list(group)
        if inside and cue:
            first = cue[0].word.strip()
            if first.startswith('"'):
                inside = False  # comilla sin cerrar en el subtítulo anterior: esta abre otro diálogo
            else:
                cue[0] = cue[0].model_copy(update={"word": f'"{first}'})
        inside ^= sum(w.word.count('"') for w in group) % 2 == 1
        if inside and cue:
            cue[-1] = cue[-1].model_copy(update={"word": f'{cue[-1].word.strip()}"'})
        balanced.append(cue)
    return balanced


def sanitize_cue_timings_monotonic(
    cues: Sequence[tuple[int, int, _CuePayloadT]],
    *,
    min_gap_ms: int = DEFAULT_SUBTITLE_MIN_CUE_GAP_MS,
    min_duration_ms: int = DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS,
    quantize_ms: int = 1,
) -> list[tuple[int, int, _CuePayloadT]]:
    """Pasada final obligatoria de sanitización monotónica sobre cues de `.ass` o `.srt`.

    - Ordena de forma estable por `start_ms`.
    - Garantiza duración positiva (`end_ms >= start_ms + min_duration_ms`).
    - Garantiza estrictamente `cue[i].end_ms + min_gap_ms <= cue[i+1].start_ms` sin solapamientos
      (incluyendo redondeo a centisegundos cuando `quantize_ms=10` para `.ass`).
    """
    if not cues:
        return []

    step = max(1, int(quantize_ms))

    def _quant(ms: int) -> int:
        val = max(0, int(ms))
        return int(round(val / step)) * step if step > 1 else val

    eff_gap = max(step, _quant(min_gap_ms)) if min_gap_ms > 0 else 0
    eff_min_dur = max(step, _quant(min_duration_ms))

    indexed = sorted(enumerate(cues), key=lambda item: (max(0, int(item[1][0])), item[0]))
    out: list[tuple[int, int, _CuePayloadT]] = []

    for _, (raw_start, raw_end, payload) in indexed:
        s_ms = _quant(raw_start)
        e_ms = max(s_ms + eff_min_dur, _quant(raw_end))

        if out:
            prev_s, prev_e, prev_payload = out[-1]
            if prev_e + eff_gap > s_ms:
                clamped_prev_e = s_ms - eff_gap
                if clamped_prev_e >= prev_s + eff_min_dur:
                    out[-1] = (prev_s, clamped_prev_e, prev_payload)
                else:
                    # Sin espacio previo suficiente (p. ej. cues colapsados al mismo start_ms):
                    # recortar el exceso de cola del cue anterior y avanzar el inicio del actual.
                    tight_prev_e = max(prev_s + eff_min_dur, min(prev_e, s_ms))
                    out[-1] = (prev_s, tight_prev_e, prev_payload)
                    s_ms = tight_prev_e + eff_gap
                    e_ms = max(e_ms, s_ms + eff_min_dur)

        out.append((s_ms, e_ms, payload))

    return out


def _build_clean_dialogue_line(
    group: list[WordTimestamp],
    *,
    max_chars_per_line: int = DEFAULT_DOC_MAX_CHARS_PER_LINE,
    end_padding_ms: int = 0,
    next_start_ms: int | None = None,
) -> tuple[int, int, str]:
    """Construye `(start_ms, end_ms, clean_text)` en 1-2 líneas cortas sin flash karaoke."""
    start_ms = max(0, group[0].start_ms)
    end_ms = max(start_ms + 100, group[-1].end_ms + max(0, end_padding_ms))
    if next_start_ms is not None and next_start_ms > start_ms + DEFAULT_SUBTITLE_MIN_CUE_GAP_MS:
        end_ms = min(end_ms, next_start_ms - DEFAULT_SUBTITLE_MIN_CUE_GAP_MS)
    raw_text = " ".join(w.word.strip() for w in group if w.word.strip())
    raw_text = strip_markdown_formatting(raw_text, drop_heading_lines=False)
    escaped = _escape_ass_text(raw_text)
    wrapped = _wrap_two_balanced_lines(escaped, max_chars_per_line=max_chars_per_line)
    return start_ms, end_ms, wrapped


def normalize_conversational_subtitle_punctuation(text: str) -> str:
    """Reemplaza `;` y `—`/`–` por pausas conversacionales naturales (`,` o `.`) para canales de confesión."""
    if not text:
        return ""
    cleaned = text
    # `;` seguido de mayúscula -> `. `; en otro caso -> `, `
    cleaned = re.sub(r"\s*;\s*(?=[A-ZÁÉÍÓÚÑ¿¡])", ". ", cleaned)
    cleaned = re.sub(r"\s*;\s*", ", ", cleaned)
    # Rayas literarias `—` o `–` -> `, ` (o `. ` si abre oración en mayúscula)
    cleaned = re.sub(r"\s*[—–]+\s*(?=[A-ZÁÉÍÓÚÑ¿¡])", ". ", cleaned)
    cleaned = re.sub(r"\s*[—–]+\s*", ", ", cleaned)
    # Limpiar duplicados de puntuación y espacios sobrantes
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r",\s*\.", ".", cleaned)
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def apply_conversational_subtitle_punctuation(timestamps: TimestampsDocument) -> TimestampsDocument:
    """Normaliza puntuación literaria (`;`, `—`) a pausas conversacionales (`,`, `.`) en `TimestampsDocument`."""
    updated_words: list[WordTimestamp] = []
    for idx, wt in enumerate(timestamps.words):
        raw = wt.word.strip()
        if not raw:
            continue
        if re.fullmatch(r"[;—–]+", raw):
            if updated_words:
                prev = updated_words[-1]
                prev_word = prev.word.rstrip(",;.!?")
                sep = "." if (idx + 1 < len(timestamps.words) and timestamps.words[idx + 1].word[:1].isupper()) else ","
                updated_words[-1] = prev.model_copy(update={"word": f"{prev_word}{sep}"})
            continue
        norm = normalize_conversational_subtitle_punctuation(raw)
        if not norm:
            continue
        updated_words.append(wt.model_copy(update={"word": norm}))
    if not updated_words:
        return timestamps
    return timestamps.model_copy(update={"words": updated_words})


_SUBTITLE_NOISE_TOKEN_RE = re.compile(
    r"\[(?:music|m[uú]sica|applause|aplausos|laughter|risas|silence|silencio|inaudible|blank_audio|sound|sfx)[^\]]*\]"
    r"|\((?:music|m[uú]sica|applause|laughter|silence)\)"
    r"|<unk>|\ufffd",
    re.IGNORECASE,
)


def sanitize_subtitle_timestamps(timestamps: TimestampsDocument) -> TimestampsDocument:
    """Limpia tokens sucios (`[Music]`, `<unk>`), `;` y `—` antes de compilar `.ass`/`.srt`."""
    cleaned = apply_conversational_subtitle_punctuation(timestamps)
    kept: list[WordTimestamp] = []
    for wt in cleaned.words:
        txt = _SUBTITLE_NOISE_TOKEN_RE.sub("", wt.word).strip()
        txt = strip_markdown_formatting(txt, drop_heading_lines=False).strip()
        txt = sanitize_unicode_and_symbols_common(txt).strip()
        if not txt:
            continue
        kept.append(wt.model_copy(update={"word": txt}))
    if not kept:
        return cleaned
    return cleaned.model_copy(update={"words": kept})


def compile_ass_subtitles(
    timestamps: TimestampsDocument,
    style_cfg: dict[str, Any] | None,
    output_ass: Path,
    *,
    channel_mode: str | None = None,
    suppress_before_ms: int | None = None,
) -> Path:
    """Compila `TimestampsDocument` en un archivo `04_subtitles.ass` (karaoke `\\kf`, documental o presets Dastories/TK)."""
    timestamps = sanitize_subtitle_timestamps(timestamps)
    cfg = {**DEFAULT_STYLE, **(style_cfg or {})}
    use_karaoke = bool(cfg.get("karaoke", True))
    use_uppercase = bool(cfg.get("uppercase", False))
    use_pop_in = bool(cfg.get("pop_in", False))
    use_soft_edge = bool(cfg.get("soft_edge", False))
    use_active_highlight = bool(cfg.get("highlight_active_word", False)) and not use_karaoke
    max_words = int(cfg.get("max_words", DEFAULT_MAX_WORDS_PER_LINE if use_karaoke else 14))
    max_chars = int(cfg.get("max_chars", DEFAULT_MAX_CHARS_PER_LINE if use_karaoke else DEFAULT_DOC_MAX_CHARS_PER_LINE))
    max_lines = int(cfg.get("max_lines", 1 if use_karaoke else DEFAULT_DOC_MAX_LINES))
    pause_break_ms = int(cfg.get("pause_break_ms", DEFAULT_PAUSE_BREAK_MS))
    border_style = int(cfg.get("border_style", 1))
    style_name = str(cfg["style_name"])

    active_words = _suppress_intro_words(list(timestamps.words), suppress_before_ms)
    is_confesiones = (channel_mode or "").strip().lower() == "confesiones_venganza"

    if use_karaoke:
        groups = group_words_for_subtitles(
            active_words,
            max_words=max_words,
            max_chars=max_chars,
            pause_break_ms=pause_break_ms,
        )
    elif is_confesiones:
        groups = balance_cue_quotes(
            group_words_for_confession(
                active_words,
                max_words=max_words,
                max_chars=max_chars,
                max_lines=max_lines,
                pause_break_ms=pause_break_ms,
            )
        )
    else:
        groups = group_words_for_documentary_ass(
            active_words,
            max_chars_per_line=max_chars,
            max_lines=max_lines,
            max_words=max_words,
            pause_break_ms=pause_break_ms,
        )

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {DEFAULT_PLAY_RES_X}",
        f"PlayResY: {DEFAULT_PLAY_RES_Y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: {style_name},{cfg['font_name']},{int(cfg['font_size'])},"
            f"{cfg['primary_color']},{cfg['secondary_color']},{cfg['outline_color']},{cfg['back_color']},"
            f"{int(cfg['bold'])},{int(cfg['italic'])},0,0,100,100,0,0,{border_style},"
            f"{cfg['outline']},{cfg['shadow']},{int(cfg['alignment'])},"
            f"{int(cfg['margin_l'])},{int(cfg['margin_r'])},{int(cfg['margin_v'])},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    end_pad_ms = CONFESIONES_SUBTITLE_END_PADDING_MS if is_confesiones else 0
    raw_ass_cues: list[tuple[int, int, tuple[str, str, list[WordTimestamp]]]] = []
    for idx_g, group in enumerate(groups):
        next_start = groups[idx_g + 1][0].start_ms if idx_g + 1 < len(groups) else None
        fx_prefix = ""
        if use_karaoke:
            start_ts, end_ts, line_text = _build_karaoke_line(group)
            cue_start_ms = _parse_ass_ts_to_ms(start_ts)
            cue_end_ms = _parse_ass_ts_to_ms(end_ts)
            if end_pad_ms > 0:
                padded_end_ms = max(cue_end_ms, group[-1].end_ms + end_pad_ms)
                if next_start is not None and next_start > cue_start_ms + DEFAULT_SUBTITLE_MIN_CUE_GAP_MS:
                    padded_end_ms = min(padded_end_ms, next_start - DEFAULT_SUBTITLE_MIN_CUE_GAP_MS)
                cue_end_ms = max(cue_start_ms + 100, padded_end_ms)
        else:
            cue_start_ms, cue_end_ms, line_text = _build_clean_dialogue_line(
                group,
                max_chars_per_line=max_chars,
                end_padding_ms=end_pad_ms,
                next_start_ms=next_start,
            )
            if use_uppercase:
                line_text = "\\N".join(part.upper() for part in line_text.split("\\N"))
            if use_pop_in or use_soft_edge:
                fx_tags = ""
                if use_soft_edge:
                    fx_tags += "\\blur1.2"
                if use_pop_in:
                    fx_tags += "\\fscx92\\fscy92\\t(0,80,\\fscx100\\fscy100)"
                fx_prefix = f"{{{fx_tags}}}"
        raw_ass_cues.append((cue_start_ms, cue_end_ms, (fx_prefix, line_text, group)))

    sanitized_ass_cues = sanitize_cue_timings_monotonic(
        raw_ass_cues,
        min_gap_ms=DEFAULT_SUBTITLE_MIN_CUE_GAP_MS,
        min_duration_ms=DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS,
        quantize_ms=10,
    )
    force_uppercase = bool(cfg.get("uppercase", False))
    for cue_start_ms, cue_end_ms, (fx_prefix, line_text, group) in sanitized_ass_cues:
        if use_active_highlight:
            # Después de sanear los tiempos: los `\\t` son relativos al inicio definitivo del cue.
            line_text = _highlight_active_word_ass(
                line_text, group, cue_start_ms=cue_start_ms, base_color=str(cfg["primary_color"])
            )
        line_text = f"{fx_prefix}{line_text}"
        start_ts = format_ass_timestamp(cue_start_ms)
        end_ts = format_ass_timestamp(cue_end_ms)
        final_text = (
            re.sub(r"(\\N|\\n|\{[^}]*\})|([^\\{]+)", lambda m: m.group(1) if m.group(1) else m.group(2).upper(), line_text)
            if force_uppercase
            else line_text
        )
        lines.append(f"Dialogue: 0,{start_ts},{end_ts},{style_name},,0,0,0,,{final_text}")

    target = Path(output_ass)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def count_ass_dialogue_lines(ass_path: str | Path) -> int:
    """Cuenta las líneas `Dialogue:` con texto no vacío dentro de un archivo `.ass`."""
    path = Path(ass_path)
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _ASS_DIALOGUE_LINE_RE.match(line.strip())
        if not match:
            continue
        cleaned = _ASS_TAG_RE.sub("", match.group(3)).replace(r"\N", " ").replace(r"\n", " ").strip()
        if cleaned:
            count += 1
    return count


def count_srt_cue_blocks(srt_path: str | Path) -> int:
    """Cuenta los bloques de subtítulos válidos (con flecha `-->` y texto) en un archivo `.srt`."""
    path = Path(srt_path)
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return 0
    count = 0
    for block in re.split(r"\r?\n\r?\n+", raw):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            count += 1
    return count


def _parse_ass_ts_to_ms(ts: str) -> int:
    parts = ts.strip().split(":")
    if len(parts) != 3:
        return 0
    hours = int(parts[0])
    minutes = int(parts[1])
    sec_parts = parts[2].split(".")
    seconds = int(sec_parts[0])
    cs = int(sec_parts[1][:2].ljust(2, "0")) if len(sec_parts) > 1 else 0
    return ((hours * 3600 + minutes * 60 + seconds) * 1000) + cs * 10


def export_srt_from_ass(ass_path: str | Path, output_srt: str | Path) -> Path:
    """Deriva un archivo `.srt` limpio desde un `.ass` existente cuando no hay `04_timestamps.json`."""
    src = Path(ass_path)
    raw_cues: list[tuple[int, int, str]] = []
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _ASS_DIALOGUE_LINE_RE.match(line.strip())
        if not match:
            continue
        start_ms = _parse_ass_ts_to_ms(match.group(1))
        end_ms = max(start_ms + 100, _parse_ass_ts_to_ms(match.group(2)))
        text = _ASS_TAG_RE.sub("", match.group(3)).replace(r"\N", "\n").replace(r"\n", "\n").strip()
        if not text:
            continue
        raw_cues.append((start_ms, end_ms, text))
    sanitized = sanitize_cue_timings_monotonic(
        raw_cues,
        min_gap_ms=DEFAULT_SUBTITLE_MIN_CUE_GAP_MS,
        min_duration_ms=DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS,
        quantize_ms=1,
    )
    blocks = [
        f"{idx}\n{format_srt_timestamp(s_ms)} --> {format_srt_timestamp(e_ms)}\n{text}"
        for idx, (s_ms, e_ms, text) in enumerate(sanitized, start=1)
    ]
    target = Path(output_srt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return target


def _normalize_lexical_token(token: str) -> str:
    cleaned = _EDGE_PUNCT_RE.sub("", token.strip().lower())
    return cleaned.replace("’", "'")


def _token_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _distribute_span_to_script_tokens(
    whisper_span: list[WordTimestamp],
    script_tokens: list[str],
) -> list[WordTimestamp]:
    start_ms = whisper_span[0].start_ms
    end_ms = max(start_ms, whisper_span[-1].end_ms)
    total_ms = end_ms - start_ms
    avg_prob = sum(w.probability for w in whisper_span) / len(whisper_span)

    weights = [max(1, len(_normalize_lexical_token(tok)) or len(tok)) for tok in script_tokens]
    total_weight = sum(weights)

    result: list[WordTimestamp] = []
    cursor = start_ms
    acc_weight = 0
    for idx, (tok, weight) in enumerate(zip(script_tokens, weights)):
        acc_weight += weight
        if idx == len(script_tokens) - 1:
            tok_end = end_ms
        else:
            tok_end = max(cursor, start_ms + round(total_ms * (acc_weight / total_weight)))
        result.append(
            WordTimestamp(
                word=tok,
                start_ms=cursor,
                end_ms=tok_end,
                probability=min(1.0, max(0.0, avg_prob)),
            )
        )
        cursor = tok_end
    return result


def _align_replace_span(
    whisper_span: list[WordTimestamp],
    script_span: list[str],
    *,
    min_similarity: float,
    prev_end_ms: int | None = None,
) -> list[WordTimestamp]:
    """Alinea forzosamente un bloque `replace` al texto real del guion usando los timestamps de Whisper.

    Nunca devuelve texto ASR crudo (ej. "light" en vez de "lead"): preserva los timestamps
    exactos de Whisper palabra por palabra o distribuidos proporcionalmente sobre el span.
    """
    if not script_span or not whisper_span:
        return []

    w_norms = [_normalize_lexical_token(w.word) for w in whisper_span]
    s_norms = [_normalize_lexical_token(s) for s in script_span]

    # Caso 1: misma cantidad de tokens -> asignación 1-a-1 directa del texto del guion.
    if len(whisper_span) == len(script_span):
        return [
            WordTimestamp(
                word=s,
                start_ms=w.start_ms,
                end_ms=w.end_ms,
                probability=w.probability,
            )
            for w, s in zip(whisper_span, script_span)
        ]

    # Caso 2: sub-spans locales de alta similitud (ej. "Fitz James" -> "Fitzjames") +
    # distribución forzada del remanente al guion (sin emitir texto ASR crudo).
    if len(whisper_span) <= 12 and len(script_span) <= 12:
        out: list[WordTimestamp] = []
        wi = 0
        si = 0
        while wi < len(whisper_span) and si < len(script_span):
            best: tuple[float, int, int] | None = None
            for w_len in (1, 2, 3):
                if wi + w_len > len(whisper_span):
                    continue
                w_sub = "".join(w_norms[wi : wi + w_len])
                for s_len in (1, 2):
                    if si + s_len > len(script_span):
                        continue
                    s_sub = "".join(s_norms[si : si + s_len])
                    sim = _token_similarity(w_sub, s_sub)
                    if sim >= min_similarity and (best is None or sim > best[0]):
                        best = (sim, w_len, s_len)

            if best is not None:
                _, w_len, s_len = best
                out.extend(
                    _distribute_span_to_script_tokens(
                        whisper_span[wi : wi + w_len],
                        script_span[si : si + s_len],
                    )
                )
                wi += w_len
                si += s_len
                continue

            next_anchor: tuple[int, int] | None = None
            for w_off in range(wi, len(whisper_span)):
                for s_off in range(si, len(script_span)):
                    if w_off == wi and s_off == si:
                        continue
                    if _token_similarity(w_norms[w_off], s_norms[s_off]) >= min_similarity:
                        next_anchor = (w_off, s_off)
                        break
                if next_anchor is not None:
                    break

            if next_anchor is not None:
                w_end, s_end = next_anchor
                if w_end > wi and s_end > si:
                    out.extend(
                        _distribute_span_to_script_tokens(
                            whisper_span[wi:w_end],
                            script_span[si:s_end],
                        )
                    )
                elif s_end > si:
                    anchor_ts = whisper_span[min(wi, len(whisper_span) - 1)]
                    span_start_ms = (
                        prev_end_ms
                        if (wi == 0 and prev_end_ms is not None and prev_end_ms < anchor_ts.start_ms)
                        else (out[-1].end_ms if out and out[-1].end_ms < anchor_ts.start_ms else anchor_ts.start_ms)
                    )
                    out.extend(
                        _distribute_span_to_script_tokens(
                            [WordTimestamp(word=anchor_ts.word, start_ms=span_start_ms, end_ms=anchor_ts.start_ms, probability=anchor_ts.probability)],
                            script_span[si:s_end],
                        )
                    )
                wi, si = w_end, s_end
            else:
                out.extend(
                    _distribute_span_to_script_tokens(
                        whisper_span[wi:],
                        script_span[si:],
                    )
                )
                wi = len(whisper_span)
                si = len(script_span)

        if si < len(script_span):
            last_ts = whisper_span[-1]
            out.extend(
                _distribute_span_to_script_tokens(
                    [WordTimestamp(word=last_ts.word, start_ms=last_ts.end_ms, end_ms=last_ts.end_ms, probability=last_ts.probability)],
                    script_span[si:],
                )
            )
        return out

    return _distribute_span_to_script_tokens(whisper_span, script_span)


def _expand_script_tokens_for_alignment(
    script_tokens: list[str],
) -> tuple[list[str], list[str], list[int]]:
    """Expande tokens compuestos con raya/guion (`tie—an`, `post-war`) para alineación 1-a-1 con Whisper.

    Devuelve `(expanded_display_parts, expanded_norms, orig_token_indices)` manteniendo el mapeo
    exacto a cada índice de `script_tokens` para que ninguna palabra se pierda ni colapse.
    """
    parts: list[str] = []
    norms: list[str] = []
    orig_indices: list[int] = []
    for idx, tok in enumerate(script_tokens):
        raw_pieces = [p for p in _ALIGNMENT_COMPOUND_SPLIT_RE.split(tok) if _normalize_lexical_token(p)]
        if len(raw_pieces) > 1:
            for piece in raw_pieces:
                parts.append(piece)
                norms.append(_normalize_lexical_token(piece))
                orig_indices.append(idx)
        else:
            parts.append(tok)
            norms.append(_normalize_lexical_token(tok))
            orig_indices.append(idx)
    return parts, norms, orig_indices


def _merge_adjacent_delete_insert_opcodes(
    opcodes: list[tuple[str, int, int, int, int]],
) -> list[tuple[str, int, int, int, int]]:
    """Fusiona opcodes adyacentes `delete`+`insert` (o `insert`+`delete`) en un único `replace`.

    Evita que `SequenceMatcher` descarte palabras del guion o estire el cue anterior sobre
    un bloque desalineado (ej. tras un em-dash `tie—an`).
    """
    merged: list[tuple[str, int, int, int, int]] = []
    idx = 0
    while idx < len(opcodes):
        tag, i1, i2, j1, j2 = opcodes[idx]
        if idx + 1 < len(opcodes):
            ntag, ni1, ni2, nj1, nj2 = opcodes[idx + 1]
            if (tag == "delete" and ntag == "insert") or (tag == "insert" and ntag == "delete"):
                merged.append(("replace", min(i1, ni1), max(i2, ni2), min(j1, nj1), max(j2, nj2)))
                idx += 2
                continue
        merged.append((tag, i1, i2, j1, j2))
        idx += 1
    return merged


def _layout_tokens_in_span(
    tokens: Sequence[str],
    start_ms: int,
    end_ms: int,
    *,
    probability: float = 0.8,
    min_word_ms: int = MIN_INTERPOLATED_WORD_MS,
) -> list[WordTimestamp]:
    """Reparte `tokens` de forma contigua en `[start_ms, end_ms]`: piso por palabra + resto proporcional al largo."""
    if not tokens:
        return []
    total_ms = max(0, end_ms - start_ms)
    floor_ms = min(float(min_word_ms), total_ms / len(tokens))
    spare_ms = total_ms - floor_ms * len(tokens)
    weights = [max(1, len(_normalize_lexical_token(tok))) for tok in tokens]
    total_weight = sum(weights)
    out: list[WordTimestamp] = []
    cursor = start_ms
    acc = 0.0
    for tok, weight in zip(tokens, weights):
        acc += floor_ms + spare_ms * weight / total_weight
        tok_end = max(cursor, min(start_ms + total_ms, start_ms + round(acc)))
        out.append(WordTimestamp(word=tok, start_ms=cursor, end_ms=tok_end, probability=probability))
        cursor = tok_end
    return out


def _detect_voice_intervals_ms(
    audio_path: str | Path | None,
    start_ms: int,
    end_ms: int,
    *,
    frame_ms: int = 20,
    merge_gap_ms: int = 200,
    min_interval_ms: int = 80,
) -> list[tuple[int, int]]:
    """Intervalos con voz activa dentro de `[start_ms, end_ms]` según la envolvente RMS del WAV.

    Si no hay audio legible o no se detecta voz devuelve el rango completo.
    """
    full = [(start_ms, end_ms)]
    if audio_path is None or end_ms <= start_ms or not Path(audio_path).is_file():
        return full
    try:
        samples, rate = _read_wav_slice_mono(Path(audio_path), start_ms / 1000.0, end_ms / 1000.0)
    except (OSError, EOFError, wave.Error):
        return full
    hop = rate * frame_ms // 1000
    n_frames = samples.size // hop if hop > 0 else 0
    if n_frames == 0:
        return full
    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    levels_db = 10.0 * np.log10(np.mean(frames * frames, axis=1) + 1e-12)
    threshold_db = max(-50.0, float(np.percentile(levels_db, 90)) - 25.0)

    intervals: list[tuple[int, int]] = []
    for idx in np.flatnonzero(levels_db > threshold_db):
        f_start = start_ms + int(idx) * frame_ms
        f_end = min(end_ms, f_start + frame_ms)
        if intervals and f_start - intervals[-1][1] <= merge_gap_ms:
            intervals[-1] = (intervals[-1][0], f_end)
        else:
            intervals.append((f_start, f_end))
    return [iv for iv in intervals if iv[1] - iv[0] >= min_interval_ms] or full


def _layout_tokens_over_voice(
    tokens: Sequence[str],
    start_ms: int,
    end_ms: int,
    audio_path: str | Path | None,
) -> list[WordTimestamp]:
    """Reparte `tokens` proporcionalmente al largo, ocupando solo los tramos con voz activa del WAV."""
    intervals = _detect_voice_intervals_ms(audio_path, start_ms, end_ms)
    voiced_ms = sum(e - s for s, e in intervals)
    virtual = _layout_tokens_in_span(tokens, 0, voiced_ms)
    out: list[WordTimestamp] = []
    offset = 0
    pos = 0
    for iv_idx, (iv_start, iv_end) in enumerate(intervals):
        offset += iv_end - iv_start
        stop = pos
        while stop < len(virtual) and (
            iv_idx == len(intervals) - 1 or (virtual[stop].start_ms + virtual[stop].end_ms) / 2 < offset
        ):
            stop += 1
        out.extend(_layout_tokens_in_span(tokens[pos:stop], iv_start, iv_end))
        pos = stop
    return out


def _expand_compressed_runs(
    words: list[WordTimestamp],
    interpolated: list[bool],
    *,
    lo_ms: int | None = None,
    hi_ms: int | None = None,
    max_neighbors: int = 16,
) -> list[WordTimestamp]:
    """Da aire a las palabras interpoladas que quedaron con < `MIN_INTERPOLATED_WORD_MS` promedio.

    Usa primero el margen libre hasta los vecinos y, si no alcanza, absorbe de a una las palabras
    vecinas con más holgura y reparte el tramo conjunto, por lo que nunca genera solapamientos.
    """
    out = list(words)
    n = len(out)
    i = 0
    while i < n:
        if not interpolated[i]:
            i += 1
            continue
        j = i
        while j < n and interpolated[j]:
            j += 1
        if out[j - 1].end_ms - out[i].start_ms >= MIN_INTERPOLATED_WORD_MS * (j - i):
            i = j
            continue

        def _left_edge(a: int) -> int:
            if a > 0:
                return out[a - 1].end_ms
            return out[0].start_ms if lo_ms is None else lo_ms

        def _right_edge(b: int) -> int:
            if b < n:
                return out[b].start_ms
            return out[-1].end_ms if hi_ms is None else hi_ms

        a, b = i, j
        while (
            _right_edge(b) - _left_edge(a) < MIN_INTERPOLATED_WORD_MS * (b - a)
            and (b - a) - (j - i) < max_neighbors
        ):
            left_gain = _left_edge(a) - _left_edge(a - 1) if a > 0 else -1
            right_gain = _right_edge(b + 1) - _right_edge(b) if b < n else -1
            if left_gain < 0 and right_gain < 0:
                break
            if left_gain >= right_gain:
                a -= 1
            else:
                b += 1
        left, right = _left_edge(a), _right_edge(b)
        if right > left:
            laid = _layout_tokens_in_span([w.word for w in out[a:b]], left, right)
            out[a:b] = [
                new.model_copy(update={"probability": old.probability}) for new, old in zip(laid, out[a:b])
            ]
        i = max(b, j)
    return out


def _finalize_word_timings(words: Sequence[WordTimestamp]) -> list[WordTimestamp]:
    """Garantiza `start < end` y `end[i] <= start[i+1]` sin descartar ninguna palabra."""
    out: list[WordTimestamp] = []
    prev_end = 0
    for idx, w in enumerate(words):
        start_ms = max(prev_end, w.start_ms)
        end_ms = max(w.end_ms, start_ms + MIN_WORD_DURATION_MS)
        if idx + 1 < len(words):
            end_ms = min(end_ms, max(words[idx + 1].start_ms, start_ms + MIN_WORD_DURATION_MS))
        out.append(w.model_copy(update={"start_ms": start_ms, "end_ms": end_ms}))
        prev_end = end_ms
    return out


@dataclass
class _TokenAlignment:
    """Resultado de alinear una lista de tokens del guion contra palabras de Whisper."""

    words: list[WordTimestamp]
    lost_count: int
    equal_count: int


def _align_tokens_with_whisper(
    whisper_words: Sequence[WordTimestamp],
    script_tokens: list[str],
    *,
    min_similarity: float,
    span_start_ms: int | None = None,
    span_end_ms: int | None = None,
) -> _TokenAlignment:
    """Alinea `script_tokens` contra `whisper_words` devolviendo exactamente una entrada por token del guion.

    `span_start_ms`/`span_end_ms` son los límites reales de la escena (si se conocen) y acotan la
    interpolación de palabras omitidas al inicio o al final.
    """
    whisper_norms = [_normalize_lexical_token(w.word) for w in whisper_words]
    expanded_parts, expanded_norms, expanded_orig_idx = _expand_script_tokens_for_alignment(script_tokens)

    matcher = SequenceMatcher(None, whisper_norms, expanded_norms, autojunk=False)
    opcodes = _merge_adjacent_delete_insert_opcodes(list(matcher.get_opcodes()))
    aligned_expanded: list[tuple[int, WordTimestamp]] = []
    interpolated_orig: set[int] = set()
    lost_orig: set[int] = set()
    equal_orig: set[int] = set()

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            equal_orig.update(expanded_orig_idx[j1:j2])
            for w, part, orig_i in zip(
                whisper_words[i1:i2],
                expanded_parts[j1:j2],
                expanded_orig_idx[j1:j2],
            ):
                aligned_expanded.append(
                    (
                        orig_i,
                        WordTimestamp(
                            word=part,
                            start_ms=w.start_ms,
                            end_ms=w.end_ms,
                            probability=w.probability,
                        ),
                    )
                )
        elif tag == "replace":
            prev_end_before_replace = aligned_expanded[-1][1].end_ms if aligned_expanded else span_start_ms
            rep_ts = _align_replace_span(
                whisper_words[i1:i2],
                expanded_parts[j1:j2],
                min_similarity=min_similarity,
                prev_end_ms=prev_end_before_replace,
            )
            n_script, n_whisper = j2 - j1, i2 - i1
            if n_script != n_whisper:
                interpolated_orig.update(expanded_orig_idx[j1:j2])
            if n_script > n_whisper:
                lost_orig.update(expanded_orig_idx[j1 + n_whisper : j2])
                # Whisper oyó solo una parte del tramo: usar todo el hueco entre las anclas vecinas.
                span_ms = whisper_words[i2 - 1].end_ms - whisper_words[i1].start_ms
                if span_ms < IMPLAUSIBLE_WORD_RATE_MS * n_script:
                    left = whisper_words[i1].start_ms if prev_end_before_replace is None else prev_end_before_replace
                    if i2 < len(whisper_words):
                        right = whisper_words[i2].start_ms
                    else:
                        right = whisper_words[i2 - 1].end_ms if span_end_ms is None else span_end_ms
                    if right - left > span_ms:
                        rep_ts = _layout_tokens_in_span(expanded_parts[j1:j2], left, right)
            for orig_i, wt in zip(expanded_orig_idx[j1:j2], rep_ts):
                aligned_expanded.append((orig_i, wt))
        elif tag == "delete":
            # Extensión acotada (máx. 400ms) para nunca congelar un cue varios segundos por ruido ASR extra.
            if aligned_expanded and i2 > i1:
                extra_end = whisper_words[i2 - 1].end_ms
                prev_orig, prev = aligned_expanded[-1]
                capped_end = min(extra_end, prev.end_ms + 400)
                if capped_end > prev.end_ms:
                    aligned_expanded[-1] = (
                        prev_orig,
                        WordTimestamp(
                            word=prev.word,
                            start_ms=prev.start_ms,
                            end_ms=capped_end,
                            probability=prev.probability,
                        ),
                    )
            continue
        elif tag == "insert":
            # Nunca descartar tokens del guion (sin importar cuántos sean): distribuir en el hueco temporal.
            ins_parts = expanded_parts[j1:j2]
            ins_origs = expanded_orig_idx[j1:j2]
            interpolated_orig.update(ins_origs)
            lost_orig.update(ins_origs)
            next_start = whisper_words[i1].start_ms if i1 < len(whisper_words) else span_end_ms
            if aligned_expanded:
                prev_end = aligned_expanded[-1][1].end_ms
            elif span_start_ms is not None:
                prev_end = span_start_ms
            else:
                prev_end = next_start or 0
            if next_start is None:
                next_start = prev_end
            ins_ts = _layout_tokens_in_span(ins_parts, min(prev_end, next_start), max(prev_end, next_start))
            for orig_i, wt in zip(ins_origs, ins_ts):
                aligned_expanded.append((orig_i, wt))
            continue

    # Recombinar sub-tokens expandidos (ej. `tie—an`) a los tokens exactos de `script_tokens` sin perder ninguno.
    buckets: dict[int, list[WordTimestamp]] = {}
    for orig_i, wt in aligned_expanded:
        buckets.setdefault(orig_i, []).append(wt)

    collapsed: list[WordTimestamp] = []
    last_end_ms = 0
    for idx, tok in enumerate(script_tokens):
        items = buckets.get(idx)
        if items:
            s_ms = min(it.start_ms for it in items)
            e_ms = max(it.end_ms for it in items)
            prob = sum(it.probability for it in items) / len(items)
            collapsed.append(
                WordTimestamp(
                    word=tok,
                    start_ms=s_ms,
                    end_ms=max(s_ms, e_ms),
                    probability=min(1.0, max(0.0, prob)),
                )
            )
            last_end_ms = max(last_end_ms, e_ms)
        else:
            interpolated_orig.add(idx)
            lost_orig.add(idx)
            collapsed.append(
                WordTimestamp(
                    word=tok,
                    start_ms=last_end_ms,
                    end_ms=last_end_ms,
                    probability=0.8,
                )
            )

    interpolated = [
        idx in interpolated_orig or w.end_ms - w.start_ms < MIN_WORD_DURATION_MS for idx, w in enumerate(collapsed)
    ]
    collapsed = _expand_compressed_runs(collapsed, interpolated, lo_ms=span_start_ms, hi_ms=span_end_ms)
    return _TokenAlignment(
        words=collapsed,
        lost_count=len(lost_orig),
        equal_count=len(equal_orig),
    )


def _align_script_by_scene(
    timestamps: TimestampsDocument,
    script: ScriptDocument,
    scene_timings: Sequence[SceneTiming],
    *,
    min_similarity: float,
    audio_path: str | Path | None,
    logger: Any = None,
) -> TimestampsDocument | None:
    """Alinea cada escena solo contra las palabras de Whisper de su ventana real en el audio ensamblado.

    Devuelve `None` si falta el timing de alguna escena (el llamador usa la alineación global).
    """
    log = logger or get_logger(__name__)
    timing_by_id = {t.scene_id: t for t in scene_timings}
    if any(scene.scene_id not in timing_by_id for scene in script.scenes):
        return None
    scenes = sorted(script.scenes, key=lambda sc: timing_by_id[sc.scene_id].start_ms)
    windows = [timing_by_id[sc.scene_id] for sc in scenes]

    out: list[WordTimestamp] = []
    for idx, (scene, window) in enumerate(zip(scenes, windows)):
        tokens = sanitize_display_text(
            scene.narration_text, language=script.language, drop_heading_lines=True
        ).split()
        if not tokens:
            continue
        lo, hi = window.start_ms, window.end_ms
        # Frontera entre escenas = centro del silencio que las separa (Whisper suele adelantar el ataque).
        cut_lo = (windows[idx - 1].end_ms + lo) / 2 if idx > 0 else lo - FIRST_SCENE_LEAD_TOLERANCE_MS
        cut_hi = (hi + windows[idx + 1].start_ms) / 2 if idx + 1 < len(windows) else float("inf")
        scene_words = [
            w.model_copy(
                update={"start_ms": min(hi, max(lo, w.start_ms)), "end_ms": min(hi, max(lo, w.end_ms))}
            )
            for w in timestamps.words
            if cut_lo <= (w.start_ms + w.end_ms) / 2 < cut_hi
        ]

        result = (
            _align_tokens_with_whisper(
                scene_words,
                tokens,
                min_similarity=min_similarity,
                span_start_ms=lo,
                span_end_ms=hi,
            )
            if scene_words
            else None
        )
        if (
            result is None
            or result.lost_count > SCENE_MAX_LOST_WORD_RATIO * len(tokens)
            or result.equal_count < SCENE_MIN_EQUAL_WORD_RATIO * len(tokens)
        ):
            log.warning(
                "Alineación de subtítulos: escena %d con anclas insuficientes (%d/%d palabras omitidas por "
                "Whisper, %d exactas); se usa reparto determinista sobre voz activa (%.2fs–%.2fs).",
                scene.scene_id,
                len(tokens) if result is None else result.lost_count,
                len(tokens),
                0 if result is None else result.equal_count,
                lo / 1000.0,
                hi / 1000.0,
            )
            out.extend(_layout_tokens_over_voice(tokens, lo, hi, audio_path))
        else:
            out.extend(result.words)

    if not out:
        return None
    return TimestampsDocument(language=timestamps.language, words=_finalize_word_timings(out))


def align_timestamps_with_script(
    timestamps: TimestampsDocument,
    script: ScriptDocument | str,
    *,
    min_similarity: float = DEFAULT_LEXICAL_MIN_SIMILARITY,
    scene_timings: Sequence[SceneTiming] | None = None,
    audio_path: str | Path | None = None,
    logger: Any = None,
) -> TimestampsDocument:
    """Alinea forzosamente los timestamps de Whisper contra el texto normalizado de `02_script.json`.

    El guion es la fuente de verdad y Whisper solo aporta anclas temporales. Garantiza que:
    - Ninguna palabra del guion se descarte ni colapse (incluso en spans largos o con em-dashes `—`).
    - El texto impreso respete siempre el guion real (nunca errores ASR crudos).
    - Los timestamps sean estrictamente monótonos, con `start < end` y sin solapamientos.

    Con `scene_timings` la alineación se restringe a la ventana de cada escena y, si Whisper perdió
    demasiadas palabras en una, esa escena usa un reparto determinista sobre la voz activa de `audio_path`.
    """
    if not timestamps.words:
        return timestamps
    if isinstance(script, ScriptDocument):
        if scene_timings:
            by_scene = _align_script_by_scene(
                timestamps,
                script,
                scene_timings,
                min_similarity=min_similarity,
                audio_path=audio_path,
                logger=logger,
            )
            if by_scene is not None:
                return by_scene
        script_text = " ".join(
            sanitize_display_text(scene.narration_text, language=script.language, drop_heading_lines=True)
            for scene in script.scenes
        )
    else:
        script_text = sanitize_display_text(
            str(script),
            language=timestamps.language,
            drop_heading_lines=True,
        )

    script_tokens = script_text.split()
    if not script_tokens:
        return timestamps
    result = _align_tokens_with_whisper(timestamps.words, script_tokens, min_similarity=min_similarity)
    return TimestampsDocument(language=timestamps.language, words=_finalize_word_timings(result.words))


def format_srt_timestamp(ms: int) -> str:
    """Convierte milisegundos al formato SubRip SRT `HH:MM:SS,mmm`."""
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def group_words_for_srt(
    words: list[WordTimestamp],
    *,
    max_words: int = DEFAULT_SRT_MAX_WORDS,
    max_chars: int = DEFAULT_SRT_MAX_CHARS,
    pause_break_ms: int = DEFAULT_SRT_PAUSE_BREAK_MS,
    max_duration_ms: int = DEFAULT_MAX_CUE_DURATION_MS,
) -> list[list[WordTimestamp]]:
    """Agrupa palabras en bloques SRT limpios, respetando pausas, duración máxima y puntuación final."""
    if not words:
        return []
    groups: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    current_len = 0

    for word in words:
        token_len = len(word.word)
        if not current:
            current = [word]
            current_len = token_len
            continue

        gap_ms = word.start_ms - current[-1].end_ms
        prev_ended_sentence = current[-1].word.rstrip().endswith((".", "?", "!")) and len(current) >= 4
        too_many_words = len(current) >= max_words
        too_long = (current_len + 1 + token_len) > max_chars
        long_pause = gap_ms > pause_break_ms
        too_slow = max_duration_ms > 0 and (word.end_ms - current[0].start_ms) > max_duration_ms

        if prev_ended_sentence or too_many_words or too_long or long_pause or too_slow:
            groups.append(current)
            current = [word]
            current_len = token_len
        else:
            current.append(word)
            current_len += 1 + token_len

    if current:
        groups.append(current)
    rebalanced = _rebalance_orphan_cue_endings(groups)
    final_groups: list[list[WordTimestamp]] = []
    for grp in rebalanced:
        final_groups.extend(
            split_words_into_balanced_cue_chunks(
                grp,
                max_chars_per_line=max_chars,
                max_lines=2,
            )
        )
    return _rebalance_short_orphan_cues(
        final_groups,
        max_chars_per_line=max_chars,
        max_lines=2,
        max_pause_gap_ms=pause_break_ms,
        max_duration_ms=max_duration_ms,
    )


def compile_srt_captions(
    timestamps: TimestampsDocument,
    output_srt: str | Path,
    *,
    max_words: int = DEFAULT_SRT_MAX_WORDS,
    max_chars: int = DEFAULT_SRT_MAX_CHARS,
    pause_break_ms: int = DEFAULT_SRT_PAUSE_BREAK_MS,
    channel_mode: str | None = None,
    suppress_before_ms: int | None = None,
) -> Path:
    """Exporta un archivo `05_captions.srt` limpio sin estilos ni karaoke (máx. 2 líneas <= 42 chars)."""
    timestamps = sanitize_subtitle_timestamps(timestamps)
    active_words = _suppress_intro_words(list(timestamps.words), suppress_before_ms)
    is_confesiones_srt = (channel_mode or "").strip().lower() == "confesiones_venganza"
    if is_confesiones_srt:
        groups = balance_cue_quotes(
            group_words_for_confession(
                active_words, max_words=max_words, max_chars=max_chars, pause_break_ms=pause_break_ms
            )
        )
    else:
        groups = group_words_for_srt(
            active_words,
            max_words=max_words,
            max_chars=max_chars,
            pause_break_ms=pause_break_ms,
        )

    srt_pad_ms = CONFESIONES_SUBTITLE_END_PADDING_MS if is_confesiones_srt else 0
    raw_srt_cues: list[tuple[int, int, str]] = []
    for idx, group in enumerate(groups, start=1):
        start_ms = group[0].start_ms
        end_ms = max(start_ms + 100, group[-1].end_ms + srt_pad_ms)
        if idx < len(groups):
            next_start = groups[idx][0].start_ms
            if next_start > start_ms + DEFAULT_SUBTITLE_MIN_CUE_GAP_MS:
                end_ms = min(end_ms, next_start - DEFAULT_SUBTITLE_MIN_CUE_GAP_MS)
        text = " ".join(w.word.strip() for w in group if w.word.strip())
        text = strip_markdown_formatting(text, drop_heading_lines=False).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = _wrap_two_balanced_lines(text, max_chars_per_line=max_chars).replace("\\N", "\n")
        raw_srt_cues.append((start_ms, end_ms, text))

    sanitized_srt_cues = sanitize_cue_timings_monotonic(
        raw_srt_cues,
        min_gap_ms=DEFAULT_SUBTITLE_MIN_CUE_GAP_MS,
        min_duration_ms=DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS,
        quantize_ms=1,
    )
    blocks = [
        f"{idx}\n{format_srt_timestamp(s_ms)} --> {format_srt_timestamp(e_ms)}\n{text}"
        for idx, (s_ms, e_ms, text) in enumerate(sanitized_srt_cues, start=1)
    ]

    target = Path(output_srt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return target


def _write_text_atomic(path: Path, content: str) -> None:
    """Escribe texto UTF-8 de forma atómica en `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _cue_lines_need_rewrap(
    visual_lines: list[str],
    *,
    max_chars_per_line: int,
    max_lines: int,
    max_repairable_line_chars: int | None = None,
    skip_over_max_lines: bool = False,
) -> bool:
    """Determina si un cue existente necesita re-wrap / split automático."""
    non_empty = [ln.strip() for ln in visual_lines if ln.strip()]
    if not non_empty:
        return False
    if len(non_empty) > max_lines:
        if skip_over_max_lines:
            return False
        return True
    has_overflow = False
    for ln in non_empty:
        if len(ln) > max_chars_per_line and " " in ln:
            if max_repairable_line_chars is not None and len(ln) > max_repairable_line_chars:
                return False
            has_overflow = True
    return has_overflow


def subtitle_file_needs_rewrap(
    path: str | Path,
    *,
    max_chars_per_line: int = DEFAULT_SRT_MAX_CHARS,
    max_lines: int = 2,
    max_repairable_line_chars: int | None = None,
    skip_over_max_lines: bool = False,
) -> bool:
    """Devuelve True si algún cue de un `.ass` o `.srt` existente excede `max_chars_per_line` o `max_lines`."""
    file_path = Path(path)
    if not file_path.is_file() or file_path.stat().st_size == 0:
        return False
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    suffix = file_path.suffix.lower()

    if suffix == ".ass":
        for line in raw.splitlines():
            if not line.startswith("Dialogue:"):
                continue
            parts = line.split(",", 9)
            if len(parts) < 10:
                continue
            body = _ASS_TAG_RE.sub("", parts[9])
            visual_lines = [ln.strip() for ln in re.split(r"\\[Nn]", body)]
            if _cue_lines_need_rewrap(
                visual_lines,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_repairable_line_chars=max_repairable_line_chars,
                skip_over_max_lines=skip_over_max_lines,
            ):
                return True
        return False

    if suffix == ".srt":
        for blk in re.split(r"\r?\n\r?\n+", raw.strip()):
            blk_lines = [ln.rstrip("\r") for ln in blk.splitlines() if ln.strip() != ""]
            if len(blk_lines) < 3 or "-->" not in blk_lines[1]:
                continue
            if _cue_lines_need_rewrap(
                blk_lines[2:],
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_repairable_line_chars=max_repairable_line_chars,
                skip_over_max_lines=skip_over_max_lines,
            ):
                return True
        return False

    return False


def normalize_subtitle_file(
    path: str | Path,
    *,
    max_chars_per_line: int = DEFAULT_SRT_MAX_CHARS,
    max_lines: int = 2,
    max_repairable_line_chars: int | None = None,
    skip_over_max_lines: bool = False,
    repair_timing_overlaps: bool = False,
) -> tuple[bool, int]:
    """Normaliza/re-envuelve cues que excedan `max_chars_per_line` en un `.ass` o `.srt` existente.

    Si un cue requiere > `max_lines` líneas, lo divide en 2 (o más) cues secuenciales
    interpolando el tiempo proporcionalmente al número de caracteres.
    Devuelve `(was_modified, repaired_cues_count)`.
    """
    file_path = Path(path)
    if not file_path.is_file() or file_path.stat().st_size == 0:
        return False, 0

    raw = file_path.read_text(encoding="utf-8", errors="replace")
    suffix = file_path.suffix.lower()
    repaired_cues = 0

    if suffix == ".ass":
        header_lines: list[str] = []
        raw_dialogue_cues: list[tuple[int, int, list[str]]] = []
        for line in raw.splitlines():
            if not line.startswith("Dialogue:"):
                header_lines.append(line)
                continue
            parts = line.split(",", 9)
            if len(parts) < 10:
                header_lines.append(line)
                continue
            start_ms = _parse_ass_ts_to_ms(parts[1])
            end_ms = _parse_ass_ts_to_ms(parts[2])
            raw_body = parts[9]
            plain_body = _ASS_TAG_RE.sub("", raw_body)
            visual_lines = [ln.strip() for ln in re.split(r"\\[Nn]", plain_body)]
            if not _cue_lines_need_rewrap(
                visual_lines,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_repairable_line_chars=max_repairable_line_chars,
                skip_over_max_lines=skip_over_max_lines,
            ):
                raw_dialogue_cues.append((start_ms, end_ms, parts))
                continue

            joined_plain = " ".join(ln for ln in visual_lines if ln)
            split_cues = split_text_into_balanced_cues(
                joined_plain,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
            )
            if not split_cues:
                raw_dialogue_cues.append((start_ms, end_ms, parts))
                continue

            if len(split_cues) == 1 or end_ms <= start_ms:
                new_parts = list(parts)
                new_parts[9] = "\\N".join(split_cues[0])
                raw_dialogue_cues.append((start_ms, end_ms, new_parts))
            else:
                spans = _interpolate_cue_time_spans(start_ms, end_ms, split_cues, min_step_ms=10)
                for (sub_s, sub_e), cue_lines in zip(spans, split_cues):
                    sub_parts = list(parts)
                    sub_parts[9] = "\\N".join(cue_lines)
                    raw_dialogue_cues.append((sub_s, sub_e, sub_parts))
            repaired_cues += 1

        has_timing_issue = False
        if repair_timing_overlaps:
            prev_e_chk = -1
            for s_chk, e_chk, _ in raw_dialogue_cues:
                if e_chk <= s_chk or (prev_e_chk > 0 and s_chk < prev_e_chk):
                    has_timing_issue = True
                    break
                prev_e_chk = max(prev_e_chk, e_chk)

        if repaired_cues > 0 or has_timing_issue:
            sanitized_dialogues = sanitize_cue_timings_monotonic(
                raw_dialogue_cues,
                min_gap_ms=DEFAULT_SUBTITLE_MIN_CUE_GAP_MS,
                min_duration_ms=DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS,
                quantize_ms=10,
            )
            out_lines = list(header_lines)
            for s_ms, e_ms, parts in sanitized_dialogues:
                final_parts = list(parts)
                final_parts[1] = format_ass_timestamp(s_ms)
                final_parts[2] = format_ass_timestamp(e_ms)
                out_lines.append(",".join(final_parts))
            _write_text_atomic(file_path, "\n".join(out_lines) + "\n")
            return True, max(repaired_cues, 1 if has_timing_issue else 0)
        return False, 0

    if suffix == ".srt":
        blocks = re.split(r"\r?\n\r?\n+", raw.strip())
        rebuilt_blocks: list[tuple[int, int, list[str]]] = []
        for blk in blocks:
            blk_lines = [ln.rstrip("\r") for ln in blk.splitlines() if ln.strip() != ""]
            if len(blk_lines) < 3 or "-->" not in blk_lines[1]:
                continue
            timing_line = blk_lines[1].strip()
            tm = _SRT_TIMING_LINE_RE.match(timing_line)
            if not tm:
                continue
            start_str, end_str = tm.group(1), tm.group(2)
            start_ms = _parse_srt_ts_to_ms(start_str)
            end_ms = _parse_srt_ts_to_ms(end_str)
            visual_lines = [ln.strip() for ln in blk_lines[2:]]
            if not _cue_lines_need_rewrap(
                visual_lines,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_repairable_line_chars=max_repairable_line_chars,
                skip_over_max_lines=skip_over_max_lines,
            ):
                rebuilt_blocks.append((start_ms, end_ms, visual_lines))
                continue

            joined_plain = " ".join(ln for ln in visual_lines if ln)
            split_cues = split_text_into_balanced_cues(
                joined_plain,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
            )
            if not split_cues:
                rebuilt_blocks.append((start_ms, end_ms, visual_lines))
                continue

            if len(split_cues) == 1 or end_ms <= start_ms:
                rebuilt_blocks.append((start_ms, end_ms, split_cues[0]))
            else:
                spans = _interpolate_cue_time_spans(start_ms, end_ms, split_cues, min_step_ms=1)
                for (sub_s, sub_e), cue_lines in zip(spans, split_cues):
                    rebuilt_blocks.append((sub_s, sub_e, cue_lines))
            repaired_cues += 1

        has_srt_timing_issue = False
        if repair_timing_overlaps:
            prev_e_chk = -1
            for s_chk, e_chk, _ in rebuilt_blocks:
                if e_chk <= s_chk or (prev_e_chk > 0 and s_chk < prev_e_chk):
                    has_srt_timing_issue = True
                    break
                prev_e_chk = max(prev_e_chk, e_chk)

        if repaired_cues > 0 or has_srt_timing_issue:
            sanitized_blocks = sanitize_cue_timings_monotonic(
                rebuilt_blocks,
                min_gap_ms=DEFAULT_SUBTITLE_MIN_CUE_GAP_MS,
                min_duration_ms=DEFAULT_SUBTITLE_MIN_CUE_DURATION_MS,
                quantize_ms=1,
            )
            formatted: list[str] = []
            for idx, (s_ms, e_ms, lines_list) in enumerate(sanitized_blocks, start=1):
                formatted.append(
                    f"{idx}\n{format_srt_timestamp(s_ms)} --> {format_srt_timestamp(e_ms)}\n"
                    + "\n".join(lines_list)
                )
            _write_text_atomic(file_path, "\n\n".join(formatted) + "\n")
            return True, max(repaired_cues, 1 if has_srt_timing_issue else 0)
        return False, 0

    return False, 0


class SubtitleCoverageError(RuntimeError):
    """Error lanzado cuando los subtítulos generados omiten demasiados tokens del guion TTS o tienen saltos consecutivos."""


@dataclass
class SubtitleCoverageReport:
    """Resultado de la auditoría post-generación/post-render de cobertura de tokens y duración de cues."""

    subtitle_path: str
    script_token_count: int
    subtitle_token_count: int
    missing_token_count: int
    missing_ratio: float
    max_consecutive_missing: int
    missing_spans: list[str] = field(default_factory=list)
    max_cue_duration_ms: int = 0
    overlong_cues: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _parse_srt_ts_to_ms(ts: str) -> int:
    hours, mins, rest = ts.strip().split(":")
    secs, millis = rest.split(",")
    return int(hours) * 3_600_000 + int(mins) * 60_000 + int(secs) * 1000 + int(millis)


def _extract_subtitle_cues(subtitle_path: Path) -> list[tuple[int, int, str]]:
    """Extrae `(start_ms, end_ms, plain_text)` de un archivo `.ass` o `.srt`."""
    content = subtitle_path.read_text(encoding="utf-8")
    suffix = subtitle_path.suffix.lower()
    cues: list[tuple[int, int, str]] = []

    if suffix == ".ass":
        for line in content.splitlines():
            m = _ASS_DIALOGUE_LINE_RE.match(line)
            if not m:
                continue
            start_ms = _parse_ass_ts_to_ms(m.group(1))
            end_ms = _parse_ass_ts_to_ms(m.group(2))
            plain = _ASS_TAG_RE.sub("", m.group(3)).replace("\\N", " ").replace("\\n", " ")
            plain = " ".join(plain.split())
            if plain:
                cues.append((start_ms, end_ms, plain))
    else:
        for block in re.split(r"\r?\n\s*\r?\n", content.strip()):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            timing_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
            if timing_idx is None:
                continue
            tm = _SRT_TIMING_LINE_RE.match(lines[timing_idx])
            if not tm:
                continue
            start_ms = _parse_srt_ts_to_ms(tm.group(1))
            end_ms = _parse_srt_ts_to_ms(tm.group(2))
            plain = " ".join(lines[timing_idx + 1 :])
            plain = " ".join(plain.split())
            if plain:
                cues.append((start_ms, end_ms, plain))

    return cues


def _tokenize_for_coverage(text: str) -> list[str]:
    """Tokeniza `text` separando compuestos con raya/guion para comparar cobertura real palabra por palabra."""
    out: list[str] = []
    for raw_tok in text.split():
        pieces = _ALIGNMENT_COMPOUND_SPLIT_RE.split(raw_tok)
        for piece in pieces:
            norm = _normalize_lexical_token(piece)
            if norm:
                out.append(norm)
    return out


def validate_subtitle_token_coverage(
    script: ScriptDocument | str,
    subtitle_path: str | Path,
    *,
    max_missing_ratio: float = DEFAULT_SUBTITLE_MAX_MISSING_RATIO,
    max_consecutive_missing: int = DEFAULT_SUBTITLE_MAX_CONSECUTIVE_MISSING,
    max_cue_duration_ms: int = 5500,
    language: str = "en",
    raise_on_error: bool = False,
) -> SubtitleCoverageReport:
    """Valida cobertura de tokens entre el guion TTS y los subtítulos generados (`.ass`/`.srt`).

    Detecta:
    - Pérdida de tokens > `max_missing_ratio` (2% por defecto).
    - Saltos consecutivos de >= `max_consecutive_missing` palabras omitidas (ej. cláusulas enteras
      descartadas tras un em-dash).
    - Cues congelados por encima de `max_cue_duration_ms` (salvo silencio).
    """
    sub_file = Path(subtitle_path)
    if isinstance(script, ScriptDocument):
        script_text = " ".join(
            sanitize_display_text(scene.narration_text, language=script.language, drop_heading_lines=True)
            for scene in script.scenes
        )
    else:
        script_text = sanitize_display_text(str(script), language=language, drop_heading_lines=True)

    script_tokens = _tokenize_for_coverage(script_text)
    cues = _extract_subtitle_cues(sub_file) if sub_file.is_file() else []
    sub_text = " ".join(text for _, _, text in cues)
    subtitle_tokens = _tokenize_for_coverage(sub_text)

    max_dur = 0
    overlong: list[str] = []
    for s_ms, e_ms, txt in cues:
        dur = max(0, e_ms - s_ms)
        if dur > max_dur:
            max_dur = dur
        if max_cue_duration_ms > 0 and dur > max_cue_duration_ms and len(txt.split()) >= 2:
            overlong.append(f"{dur / 1000.0:.2f}s: {txt[:60]!r}")

    matcher = SequenceMatcher(None, script_tokens, subtitle_tokens, autojunk=False)
    missing_count = 0
    max_consec = 0
    missing_spans: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            span_len = i2 - i1
            if tag == "replace":
                # Si Whisper/subtítulo tuvo menos tokens en un replace, contar la diferencia real faltante
                # y si el contenido es completamente distinto, contar los tokens no cubiertos.
                sub_set = set(subtitle_tokens[j1:j2])
                uncovered = [tok for tok in script_tokens[i1:i2] if tok not in sub_set]
                miss_here = len(uncovered)
            else:
                uncovered = script_tokens[i1:i2]
                miss_here = span_len
            if miss_here > 0:
                missing_count += miss_here
                if miss_here > max_consec:
                    max_consec = miss_here
                if miss_here >= max_consecutive_missing:
                    missing_spans.append(" ".join(uncovered[:16]))

    missing_ratio = (missing_count / float(len(script_tokens))) if script_tokens else 0.0
    errors: list[str] = []
    if script_tokens and missing_ratio > max_missing_ratio:
        errors.append(
            f"SUBTITLE_TOKEN_COVERAGE_LOW ({sub_file.name}): faltan {missing_count}/{len(script_tokens)} "
            f"tokens ({missing_ratio * 100:.2f}% > {max_missing_ratio * 100:.1f}%)"
        )
    if max_consec >= max_consecutive_missing:
        sample_str = "; ".join(f"'{s}'" for s in missing_spans[:3])
        errors.append(
            f"SUBTITLE_CONSECUTIVE_SKIP ({sub_file.name}): salto consecutivo de {max_consec} palabras "
            f"(>= {max_consecutive_missing}): {sample_str}"
        )

    report = SubtitleCoverageReport(
        subtitle_path=str(sub_file),
        script_token_count=len(script_tokens),
        subtitle_token_count=len(subtitle_tokens),
        missing_token_count=missing_count,
        missing_ratio=missing_ratio,
        max_consecutive_missing=max_consec,
        missing_spans=missing_spans,
        max_cue_duration_ms=max_dur,
        overlong_cues=overlong,
        errors=errors,
    )
    if raise_on_error and not report.ok:
        raise SubtitleCoverageError(" | ".join(report.errors))
    return report


def _measure_wav_duration_sec(audio_path: Path) -> float:
    """Devuelve la duración en segundos de un WAV PCM sin invocar subprocesos."""
    with wave.open(str(audio_path), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.getnframes()
        return (frames / float(rate)) if rate > 0 else 0.0


def _read_wav_slice_mono(audio_path: Path, start_sec: float, end_sec: float) -> tuple[np.ndarray, int]:
    """Lee `[start_sec, end_sec]` de un WAV PCM como mono `float64` en `[-1, 1]`; devuelve `(samples, rate)`."""
    empty = np.zeros(0, dtype=np.float64)
    with wave.open(str(audio_path), "rb") as wf:
        rate = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()
        if rate <= 0 or total_frames <= 0:
            return empty, rate
        s_frame = max(0, min(total_frames, int(round(start_sec * rate))))
        e_frame = max(s_frame, min(total_frames, int(round(end_sec * rate))))
        wf.setpos(s_frame)
        raw = wf.readframes(e_frame - s_frame)

    if sw == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif sw == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        return empty, rate
    if nch > 1 and samples.size >= nch:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples, rate


def _measure_wav_slice_rms_dbfs(audio_path: Path, start_sec: float, end_sec: float) -> float:
    """Mide el RMS en dBFS de un rango `[start_sec, end_sec]` de un WAV PCM."""
    if end_sec <= start_sec:
        return -120.0
    samples, _rate = _read_wav_slice_mono(audio_path, start_sec, end_sec)
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(rms))


def find_active_audio_subtitle_gaps(
    words: Sequence[WordTimestamp],
    audio_path: str | Path,
    *,
    min_gap_sec: float = DEFAULT_ACTIVE_GAP_RECOVERY_SEC,
    active_audio_threshold_db: float = DEFAULT_ACTIVE_AUDIO_DBFS,
    scene_timings: Sequence[SceneTiming] | None = None,
) -> list[tuple[float, float, float]]:
    """Detecta huecos sin subtítulos > `min_gap_sec` donde el WAV tiene voz activa (> `active_audio_threshold_db`).

    Con `scene_timings`, solo cuenta la parte del hueco dentro de una escena: el título/CTA inicial y los
    SFX entre escenas suenan pero no tienen texto en el guion.

    Devuelve lista de `(gap_start_sec, gap_end_sec, rms_dbfs)`.
    """
    wav_path = Path(audio_path)
    if not wav_path.is_file() or not words:
        return []
    try:
        audio_dur_sec = _measure_wav_duration_sec(wav_path)
    except Exception:
        return []
    if audio_dur_sec <= 0.0:
        return []

    candidate_gaps: list[tuple[float, float]] = []
    first_start_s = words[0].start_ms / 1000.0
    if first_start_s > min_gap_sec:
        candidate_gaps.append((0.0, first_start_s))

    for i in range(1, len(words)):
        prev_e = words[i - 1].end_ms / 1000.0
        curr_s = words[i].start_ms / 1000.0
        if curr_s - prev_e > min_gap_sec:
            candidate_gaps.append((prev_e, curr_s))

    last_end_s = words[-1].end_ms / 1000.0
    if audio_dur_sec - last_end_s > min_gap_sec:
        candidate_gaps.append((last_end_s, audio_dur_sec))

    if scene_timings:
        candidate_gaps = [
            (max(g_start, st.start_ms / 1000.0), min(g_end, st.end_ms / 1000.0))
            for g_start, g_end in candidate_gaps
            for st in scene_timings
            if min(g_end, st.end_ms / 1000.0) - max(g_start, st.start_ms / 1000.0) > min_gap_sec
        ]

    active_gaps: list[tuple[float, float, float]] = []
    for g_start, g_end in candidate_gaps:
        rms_db = _measure_wav_slice_rms_dbfs(wav_path, g_start, g_end)
        if rms_db > active_audio_threshold_db:
            active_gaps.append((g_start, g_end, rms_db))
    return active_gaps


def _transcribe_wav_slice_with_whisper(
    voice_clean_path: Path,
    slice_start_sec: float,
    slice_end_sec: float,
    language: str,
    *,
    test_mode: bool = False,
    model_name: str | None = None,
    logger: Any = None,
) -> list[WordTimestamp]:
    """Re-transcribe únicamente un rango `[slice_start_sec, slice_end_sec]` sin VAD agresivo."""
    log = logger or get_logger(__name__)
    audio_16k = _load_audio_16k_mono(voice_clean_path, logger=log)
    s_idx = max(0, int(round(slice_start_sec * WHISPER_SAMPLE_RATE)))
    e_idx = min(audio_16k.size, int(round(slice_end_sec * WHISPER_SAMPLE_RATE)))
    if e_idx <= s_idx:
        return []
    sub_audio = audio_16k[s_idx:e_idx]
    fw_mod = importlib.import_module("faster_whisper")
    device, compute_type = _detect_whisper_device()
    model_size = _select_whisper_model(test_mode=test_mode, model_name=model_name)
    whisper_lang = normalize_language_code(language)
    cpu_threads = _detect_whisper_cpu_threads()
    segments = _run_whisper_transcribe(
        fw_mod,
        model_size,
        device,
        compute_type,
        sub_audio,
        whisper_lang,
        cpu_threads=cpu_threads,
        condition_on_previous_text=False,
        no_speech_threshold=0.95,
    )
    offset_ms = int(round(slice_start_sec * 1000))
    recovered: list[WordTimestamp] = []
    for seg in segments:
        seg_words = getattr(seg, "words", None) or []
        for w in seg_words:
            text = str(getattr(w, "word", "") or "").strip()
            if not text:
                continue
            w_s = max(0, offset_ms + int(round(float(getattr(w, "start", 0.0) or 0.0) * 1000)))
            w_e = max(w_s + 20, offset_ms + int(round(float(getattr(w, "end", 0.0) or 0.0) * 1000)))
            prob = float(getattr(w, "probability", 0.8) or 0.8)
            recovered.append(
                WordTimestamp(
                    word=text,
                    start_ms=w_s,
                    end_ms=w_e,
                    probability=min(1.0, max(0.0, prob)),
                )
            )
    return recovered


def _redistribute_words_across_active_gap(
    words: list[WordTimestamp],
    gap_start_ms: int,
    gap_end_ms: int,
    *,
    scene_timings: Sequence[SceneTiming] | None = None,
    audio_path: str | Path | None = None,
    min_gap_sec: float = DEFAULT_ACTIVE_GAP_RECOVERY_SEC,
    active_audio_threshold_db: float = DEFAULT_ACTIVE_AUDIO_DBFS,
) -> list[WordTimestamp]:
    """Cubre `[gap_start_ms, gap_end_ms]` redistribuyendo solo las palabras colapsadas en su borde o, si no
    las hay, las pocas palabras vecinas de la misma escena. El resto conserva sus anclas de Whisper."""
    if not words or gap_end_ms <= gap_start_ms:
        return words

    updated = list(words)
    mid_ms = (gap_start_ms + gap_end_ms) / 2
    scene = next((st for st in scene_timings or [] if st.start_ms <= mid_ms <= st.end_ms), None)
    first_i, stop_i = 0, len(updated)
    if scene is not None:
        first_i = next((i for i, w in enumerate(updated) if w.start_ms >= scene.start_ms), len(updated))
        stop_i = next((i for i, w in enumerate(updated) if w.start_ms >= scene.end_ms), len(updated))

    # 1) Detectar palabras amontonadas / colapsadas al borde derecho del hueco (ej. start_ms == gap_end_ms)
    right_idx = next((i for i in range(first_i, stop_i) if updated[i].start_ms >= gap_end_ms - 50), stop_i)
    if right_idx < stop_i:
        bunch_end = right_idx
        while bunch_end < stop_i:
            w = updated[bunch_end]
            is_bunched = (
                w.start_ms <= gap_end_ms + 250
                and (w.end_ms - w.start_ms <= 80 or w.start_ms == updated[right_idx].start_ms)
            )
            if not is_bunched:
                break
            bunch_end += 1

        if bunch_end - right_idx >= 2:
            span_end_ms = max(gap_end_ms, updated[bunch_end - 1].end_ms)
            if bunch_end < len(updated):
                span_end_ms = min(span_end_ms, max(gap_end_ms, updated[bunch_end].start_ms - 20))
            redist = _distribute_span_to_script_tokens(
                [WordTimestamp(word="x", start_ms=gap_start_ms + 40, end_ms=max(gap_start_ms + 200, span_end_ms), probability=0.8)],
                [w.word for w in updated[right_idx:bunch_end]],
            )
            updated[right_idx:bunch_end] = redist
            return updated

    # 2) Sin palabras colapsadas: estirar la menor cantidad posible de vecinas de la misma escena
    a = b = right_idx
    span_start, span_end = gap_start_ms, gap_end_ms
    for reach in (2, 4, 8):
        a = max(first_i, right_idx - reach)
        b = min(stop_i, right_idx + reach)
        if b <= a:
            return updated
        span_start = min(gap_start_ms, updated[a].start_ms)
        span_end = max(gap_end_ms, updated[b - 1].end_ms)
        if span_end - span_start <= MAX_LOCAL_STRETCH_MS_PER_WORD * (b - a):
            break
    tokens = [w.word for w in updated[a:b]]
    candidate = updated[:a] + _layout_tokens_over_voice(tokens, span_start, span_end, audio_path) + updated[b:]
    if audio_path is not None and any(
        g_start * 1000 < span_end and g_end * 1000 > span_start
        for g_start, g_end, _ in find_active_audio_subtitle_gaps(
            candidate,
            audio_path,
            min_gap_sec=min_gap_sec,
            active_audio_threshold_db=active_audio_threshold_db,
            scene_timings=scene_timings,
        )
    ):
        candidate[a:b] = _layout_tokens_in_span(tokens, span_start, span_end)
    return candidate


def recover_active_audio_subtitle_gaps(
    timestamps: TimestampsDocument,
    script: ScriptDocument,
    voice_clean_path: str | Path,
    language: str,
    *,
    raw_timestamps: TimestampsDocument | None = None,
    scene_timings: Sequence[SceneTiming] | None = None,
    test_mode: bool = False,
    min_gap_sec: float = DEFAULT_ACTIVE_GAP_RECOVERY_SEC,
    active_audio_threshold_db: float = DEFAULT_ACTIVE_AUDIO_DBFS,
    retranscribe_slice_fn: Any | None = None,
    logger: Any = None,
) -> TimestampsDocument:
    """Detecta huecos > `min_gap_sec` con voz activa (> `active_audio_threshold_db`) y los recupera
    antes de escribir `04_subtitles.ass` y `05_captions.srt`:
    1. Re-transcribe solo el rango de audio del hueco sin VAD agresivo y re-alinea contra el guion.
    2. Si el hueco persiste (ej. palabras colapsadas en el borde o audio suave), redistribuye las
       palabras colapsadas o las vecinas inmediatas sobre el rango activo, sin tocar el resto de la escena.
    """
    log = logger or get_logger(__name__)
    wav_path = Path(voice_clean_path)
    gaps = find_active_audio_subtitle_gaps(
        timestamps.words,
        wav_path,
        min_gap_sec=min_gap_sec,
        active_audio_threshold_db=active_audio_threshold_db,
        scene_timings=scene_timings,
    )
    if not gaps:
        return timestamps

    log.warning(
        "Subtitles gap recovery: detectado(s) %d hueco(s) > %.1fs con audio activo (> %.1f dBFS) en %s; iniciando recuperación...",
        len(gaps),
        min_gap_sec,
        active_audio_threshold_db,
        wav_path.name,
    )

    current = timestamps
    base_raw = raw_timestamps or timestamps
    slice_fn = retranscribe_slice_fn or _transcribe_wav_slice_with_whisper
    recovered_raw_words: list[WordTimestamp] = []

    for g_start_s, g_end_s, rms_db in gaps:
        slice_start = max(0.0, g_start_s - 0.25)
        slice_end = g_end_s + 0.25
        try:
            if retranscribe_slice_fn is not None:
                slice_words = list(slice_fn(wav_path, slice_start, slice_end, language))
            else:
                slice_words = _transcribe_wav_slice_with_whisper(
                    wav_path,
                    slice_start,
                    slice_end,
                    language,
                    test_mode=test_mode,
                    logger=log,
                )
            # El rango re-transcrito tiene margen extra: descartar duplicados de las palabras vecinas ya ancladas.
            slice_words = [
                w for w in slice_words if g_start_s * 1000 < (w.start_ms + w.end_ms) / 2 < g_end_s * 1000
            ]
            if slice_words:
                log.info(
                    "Subtitles gap recovery: re-transcripción del rango %.2fs–%.2fs (%.1f dBFS) recuperó %d palabra(s).",
                    g_start_s,
                    g_end_s,
                    rms_db,
                    len(slice_words),
                )
                recovered_raw_words.extend(slice_words)
        except Exception as exc:
            log.warning(
                "Subtitles gap recovery: re-transcripción del rango %.2fs–%.2fs falló (%s); usando fallback de re-alineación.",
                g_start_s,
                g_end_s,
                exc,
            )

    if recovered_raw_words:
        # Fusionar las palabras recuperadas en los huecos con el raw original y re-alinear al guion
        gap_intervals_ms = [(int(round(gs * 1000)), int(round(ge * 1000))) for gs, ge, _ in gaps]
        kept_raw = [
            w
            for w in base_raw.words
            if not any(gs < (w.start_ms + w.end_ms) / 2 < ge for gs, ge in gap_intervals_ms)
        ]
        merged_words = sorted(kept_raw + recovered_raw_words, key=lambda w: (w.start_ms, w.end_ms))
        # Asegurar start_ms monótono para el contrato TimestampsDocument
        mono_raw: list[WordTimestamp] = []
        prev_s = 0
        for w in merged_words:
            s_ms = max(prev_s, w.start_ms)
            e_ms = max(s_ms, w.end_ms)
            mono_raw.append(w.model_copy(update={"start_ms": s_ms, "end_ms": e_ms}))
            prev_s = s_ms
        current = align_timestamps_with_script(
            TimestampsDocument(language=base_raw.language, words=mono_raw),
            script,
            scene_timings=scene_timings,
            audio_path=wav_path,
            logger=log,
        )

    # Re-verificar si todavía quedan huecos activos -> redistribución determinística de palabras colapsadas/escena
    remaining_gaps = find_active_audio_subtitle_gaps(
        current.words,
        wav_path,
        min_gap_sec=min_gap_sec,
        active_audio_threshold_db=active_audio_threshold_db,
        scene_timings=scene_timings,
    )
    if remaining_gaps:
        words_mut = list(current.words)
        for g_start_s, g_end_s, rms_db in remaining_gaps:
            log.info(
                "Subtitles gap recovery (fallback): re-alineando palabras sobre hueco activo %.2fs–%.2fs (%.1f dBFS).",
                g_start_s,
                g_end_s,
                rms_db,
            )
            words_mut = _redistribute_words_across_active_gap(
                words_mut,
                int(round(g_start_s * 1000)),
                int(round(g_end_s * 1000)),
                scene_timings=scene_timings,
                audio_path=wav_path,
                min_gap_sec=min_gap_sec,
                active_audio_threshold_db=active_audio_threshold_db,
            )
        current = TimestampsDocument(language=current.language, words=_finalize_word_timings(words_mut))

    return current
