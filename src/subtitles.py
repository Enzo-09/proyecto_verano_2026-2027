"""Alineación palabra por palabra (faster-whisper), alineación léxica con guion y compilación ASS/SRT."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import importlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from src.i18n import normalize_language_code
from src.models import ScriptDocument, TimestampsDocument, WordTimestamp, save_json_model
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
DEFAULT_LEXICAL_MIN_SIMILARITY = 0.72
DEFAULT_SUBTITLE_MAX_MISSING_RATIO = 0.02
DEFAULT_SUBTITLE_MAX_CONSECUTIVE_MISSING = 3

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


def resolve_subtitle_style(
    subtitle_style: str | None = None,
    channel_mode: str | None = None,
) -> dict[str, Any]:
    """Resuelve el diccionario de estilo ASS según el canal y `subtitle_style`."""
    style_key = (subtitle_style or "").strip().lower()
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
) -> list[Any]:
    kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
    if device == "cpu" and cpu_threads > 0:
        kwargs["cpu_threads"] = cpu_threads
    model = fw_mod.WhisperModel(model_size, **kwargs)
    segments, _info = model.transcribe(
        audio_array,
        language=whisper_lang,
        word_timestamps=True,
        vad_filter=False,
    )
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


def _choose_balanced_word_split_index(word_strs: list[str]) -> int:
    """Elige el índice `k` en `1..len-1` que mejor balancea las mitades en caracteres."""
    best_idx = max(1, len(word_strs) // 2)
    best_score: float | None = None
    for idx in range(1, len(word_strs)):
        left_len = len(" ".join(word_strs[:idx]))
        right_len = len(" ".join(word_strs[idx:]))
        score = float(abs(left_len - right_len))
        prev_tok = word_strs[idx - 1].rstrip()
        if prev_tok.endswith((".", "?", "!", ",", ":")):
            score -= 6.0
        elif _is_orphan_cue_word(prev_tok):
            score += 4.0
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
    best_valid: tuple[int, str, str] | None = None
    best_fallback: tuple[int, int, str, str] | None = None
    for idx in range(1, len(words)):
        left_words = words[:idx]
        right_words = words[idx:]
        left = " ".join(left_words)
        right = " ".join(right_words)
        diff = abs(len(left) - len(right))
        orphan_penalty = 4 if _is_orphan_cue_word(words[idx - 1]) else 0
        left_ok = len(left_words) == 1 or len(left) <= max_chars_per_line
        right_ok = len(right_words) == 1 or len(right) <= max_chars_per_line
        if left_ok and right_ok:
            score = diff + orphan_penalty
            if best_valid is None or score < best_valid[0]:
                best_valid = (score, left, right)
        else:
            # Fallback balanceado por longitud máxima de línea (nunca volcar palabras sobrantes en línea 2)
            fb_score = (max(len(left), len(right)), diff + orphan_penalty)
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


def _build_clean_dialogue_line(
    group: list[WordTimestamp],
    *,
    max_chars_per_line: int = DEFAULT_DOC_MAX_CHARS_PER_LINE,
    end_padding_ms: int = 0,
    next_start_ms: int | None = None,
) -> tuple[str, str, str]:
    """Construye `(start_ts, end_ts, clean_text)` en 1-2 líneas cortas sin flash karaoke."""
    start_ms = max(0, group[0].start_ms)
    end_ms = max(start_ms + 100, group[-1].end_ms + max(0, end_padding_ms))
    if next_start_ms is not None and next_start_ms > start_ms:
        end_ms = min(end_ms, next_start_ms)
    raw_text = " ".join(w.word.strip() for w in group if w.word.strip())
    raw_text = strip_markdown_formatting(raw_text, drop_heading_lines=False)
    escaped = _escape_ass_text(raw_text)
    wrapped = _wrap_two_balanced_lines(escaped, max_chars_per_line=max_chars_per_line)
    return format_ass_timestamp(start_ms), format_ass_timestamp(end_ms), wrapped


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
) -> Path:
    """Compila `TimestampsDocument` en un archivo `04_subtitles.ass` (karaoke `\\kf` o limpio documental)."""
    timestamps = sanitize_subtitle_timestamps(timestamps)
    cfg = {**DEFAULT_STYLE, **(style_cfg or {})}
    use_karaoke = bool(cfg.get("karaoke", True))
    max_words = int(cfg.get("max_words", DEFAULT_MAX_WORDS_PER_LINE if use_karaoke else 14))
    max_chars = int(cfg.get("max_chars", DEFAULT_MAX_CHARS_PER_LINE if use_karaoke else DEFAULT_DOC_MAX_CHARS_PER_LINE))
    max_lines = int(cfg.get("max_lines", 1 if use_karaoke else DEFAULT_DOC_MAX_LINES))
    pause_break_ms = int(cfg.get("pause_break_ms", DEFAULT_PAUSE_BREAK_MS))
    border_style = int(cfg.get("border_style", 1))
    style_name = str(cfg["style_name"])

    if use_karaoke:
        groups = group_words_for_subtitles(
            timestamps.words,
            max_words=max_words,
            max_chars=max_chars,
            pause_break_ms=pause_break_ms,
        )
    else:
        groups = group_words_for_documentary_ass(
            timestamps.words,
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

    is_confesiones = (channel_mode or "").strip().lower() == "confesiones_venganza"
    end_pad_ms = CONFESIONES_SUBTITLE_END_PADDING_MS if is_confesiones else 0
    for idx_g, group in enumerate(groups):
        next_start = groups[idx_g + 1][0].start_ms if idx_g + 1 < len(groups) else None
        if use_karaoke:
            start_ts, end_ts, line_text = _build_karaoke_line(group)
            if end_pad_ms > 0:
                padded_end_ms = group[-1].end_ms + end_pad_ms
                if next_start is not None and next_start > group[0].start_ms + 100:
                    padded_end_ms = min(padded_end_ms, next_start)
                end_ts = format_ass_timestamp(max(group[0].start_ms + 100, padded_end_ms))
        else:
            start_ts, end_ts, line_text = _build_clean_dialogue_line(
                group,
                max_chars_per_line=max_chars,
                end_padding_ms=end_pad_ms,
                next_start_ms=next_start,
            )
        lines.append(f"Dialogue: 0,{start_ts},{end_ts},{style_name},,0,0,0,,{line_text}")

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
    blocks: list[str] = []
    idx = 0
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _ASS_DIALOGUE_LINE_RE.match(line.strip())
        if not match:
            continue
        start_ms = _parse_ass_ts_to_ms(match.group(1))
        end_ms = max(start_ms + 100, _parse_ass_ts_to_ms(match.group(2)))
        text = _ASS_TAG_RE.sub("", match.group(3)).replace(r"\N", "\n").replace(r"\n", "\n").strip()
        if not text:
            continue
        idx += 1
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(start_ms)} --> {format_srt_timestamp(end_ms)}\n"
            f"{text}"
        )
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
                    out.extend(
                        _distribute_span_to_script_tokens(
                            [WordTimestamp(word=anchor_ts.word, start_ms=anchor_ts.start_ms, end_ms=anchor_ts.start_ms, probability=anchor_ts.probability)],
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


def align_timestamps_with_script(
    timestamps: TimestampsDocument,
    script: ScriptDocument | str,
    *,
    min_similarity: float = DEFAULT_LEXICAL_MIN_SIMILARITY,
) -> TimestampsDocument:
    """Alinea forzosamente los timestamps de Whisper contra el texto normalizado de `02_script.json`.

    Garantiza que:
    - Ninguna palabra del guion se descarte ni colapse (incluso en spans largos o con em-dashes `—`).
    - El texto impreso respete siempre el guion real (nunca errores ASR crudos).
    - Los timestamps sean estrictamente monótonos y sin congelamientos artificiales de varios segundos.
    """
    if isinstance(script, ScriptDocument):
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
    if not script_tokens or not timestamps.words:
        return timestamps

    whisper_words = timestamps.words
    whisper_norms = [_normalize_lexical_token(w.word) for w in whisper_words]
    expanded_parts, expanded_norms, expanded_orig_idx = _expand_script_tokens_for_alignment(script_tokens)

    matcher = SequenceMatcher(None, whisper_norms, expanded_norms, autojunk=False)
    opcodes = _merge_adjacent_delete_insert_opcodes(list(matcher.get_opcodes()))
    aligned_expanded: list[tuple[int, WordTimestamp]] = []

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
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
            rep_ts = _align_replace_span(
                whisper_words[i1:i2],
                expanded_parts[j1:j2],
                min_similarity=min_similarity,
            )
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
            prev_end = (
                aligned_expanded[-1][1].end_ms
                if aligned_expanded
                else (whisper_words[i1].start_ms if i1 < len(whisper_words) else 0)
            )
            next_start = whisper_words[i1].start_ms if i1 < len(whisper_words) else prev_end
            span_start = min(prev_end, next_start)
            span_end = max(prev_end, next_start)
            ins_ts = _distribute_span_to_script_tokens(
                [WordTimestamp(word="x", start_ms=span_start, end_ms=span_end, probability=0.8)],
                ins_parts,
            )
            for orig_i, wt in zip(ins_origs, ins_ts):
                aligned_expanded.append((orig_i, wt))
            continue

    if not aligned_expanded:
        return timestamps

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
            collapsed.append(
                WordTimestamp(
                    word=tok,
                    start_ms=last_end_ms,
                    end_ms=last_end_ms,
                    probability=0.8,
                )
            )

    # Garantizar invariante monótona estricta del contrato TimestampsDocument.
    sanitized: list[WordTimestamp] = []
    prev_start = 0
    for item in collapsed:
        start_ms = max(prev_start, item.start_ms)
        end_ms = max(start_ms, item.end_ms)
        sanitized.append(
            WordTimestamp(
                word=item.word,
                start_ms=start_ms,
                end_ms=end_ms,
                probability=item.probability,
            )
        )
        prev_start = start_ms

    return TimestampsDocument(language=timestamps.language, words=sanitized)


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
) -> Path:
    """Exporta un archivo `05_captions.srt` limpio sin estilos ni karaoke (máx. 2 líneas <= 42 chars)."""
    timestamps = sanitize_subtitle_timestamps(timestamps)
    groups = group_words_for_srt(
        timestamps.words,
        max_words=max_words,
        max_chars=max_chars,
        pause_break_ms=pause_break_ms,
    )

    is_confesiones_srt = (channel_mode or "").strip().lower() == "confesiones_venganza"
    srt_pad_ms = CONFESIONES_SUBTITLE_END_PADDING_MS if is_confesiones_srt else 0
    blocks: list[str] = []
    for idx, group in enumerate(groups, start=1):
        start_ms = group[0].start_ms
        end_ms = max(start_ms + 100, group[-1].end_ms + srt_pad_ms)
        if idx < len(groups):
            next_start = groups[idx][0].start_ms
            if next_start > start_ms:
                end_ms = min(end_ms, next_start)
        text = " ".join(w.word.strip() for w in group if w.word.strip())
        text = strip_markdown_formatting(text, drop_heading_lines=False).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = _wrap_two_balanced_lines(text, max_chars_per_line=max_chars).replace("\\N", "\n")
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(start_ms)} --> {format_srt_timestamp(end_ms)}\n"
            f"{text}"
        )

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
        out_lines: list[str] = []
        for line in raw.splitlines():
            if not line.startswith("Dialogue:"):
                out_lines.append(line)
                continue
            parts = line.split(",", 9)
            if len(parts) < 10:
                out_lines.append(line)
                continue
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
                out_lines.append(line)
                continue

            joined_plain = " ".join(ln for ln in visual_lines if ln)
            split_cues = split_text_into_balanced_cues(
                joined_plain,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
            )
            if not split_cues:
                out_lines.append(line)
                continue

            start_ms = _parse_ass_ts_to_ms(parts[1])
            end_ms = _parse_ass_ts_to_ms(parts[2])
            if len(split_cues) == 1 or end_ms <= start_ms:
                new_body = "\\N".join(split_cues[0])
                parts[9] = new_body
                out_lines.append(",".join(parts))
            else:
                spans = _interpolate_cue_time_spans(start_ms, end_ms, split_cues, min_step_ms=10)
                for (sub_s, sub_e), cue_lines in zip(spans, split_cues):
                    sub_parts = list(parts)
                    sub_parts[1] = format_ass_timestamp(sub_s)
                    sub_parts[2] = format_ass_timestamp(sub_e)
                    sub_parts[9] = "\\N".join(cue_lines)
                    out_lines.append(",".join(sub_parts))
            repaired_cues += 1

        if repaired_cues > 0:
            _write_text_atomic(file_path, "\n".join(out_lines) + "\n")
            return True, repaired_cues
        return False, 0

    if suffix == ".srt":
        blocks = re.split(r"\r?\n\r?\n+", raw.strip())
        rebuilt_blocks: list[tuple[str, str, list[str]]] = []
        for blk in blocks:
            blk_lines = [ln.rstrip("\r") for ln in blk.splitlines() if ln.strip() != ""]
            if len(blk_lines) < 3 or "-->" not in blk_lines[1]:
                continue
            timing_line = blk_lines[1].strip()
            tm = _SRT_TIMING_LINE_RE.match(timing_line)
            if not tm:
                rebuilt_blocks.append((timing_line, "", blk_lines[2:]))
                continue
            start_str, end_str = tm.group(1), tm.group(2)
            visual_lines = [ln.strip() for ln in blk_lines[2:]]
            if not _cue_lines_need_rewrap(
                visual_lines,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
                max_repairable_line_chars=max_repairable_line_chars,
                skip_over_max_lines=skip_over_max_lines,
            ):
                rebuilt_blocks.append((start_str, end_str, visual_lines))
                continue

            joined_plain = " ".join(ln for ln in visual_lines if ln)
            split_cues = split_text_into_balanced_cues(
                joined_plain,
                max_chars_per_line=max_chars_per_line,
                max_lines=max_lines,
            )
            if not split_cues:
                rebuilt_blocks.append((start_str, end_str, visual_lines))
                continue

            start_ms = _parse_srt_ts_to_ms(start_str)
            end_ms = _parse_srt_ts_to_ms(end_str)
            if len(split_cues) == 1 or end_ms <= start_ms:
                rebuilt_blocks.append((start_str, end_str, split_cues[0]))
            else:
                spans = _interpolate_cue_time_spans(start_ms, end_ms, split_cues, min_step_ms=1)
                for (sub_s, sub_e), cue_lines in zip(spans, split_cues):
                    rebuilt_blocks.append(
                        (format_srt_timestamp(sub_s), format_srt_timestamp(sub_e), cue_lines)
                    )
            repaired_cues += 1

        if repaired_cues > 0:
            formatted: list[str] = []
            for idx, (s_str, e_str, lines_list) in enumerate(rebuilt_blocks, start=1):
                timing = f"{s_str} --> {e_str}" if e_str else s_str
                formatted.append(f"{idx}\n{timing}\n" + "\n".join(lines_list))
            _write_text_atomic(file_path, "\n\n".join(formatted) + "\n")
            return True, repaired_cues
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
