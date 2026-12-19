"""Alineación palabra por palabra (faster-whisper) y compilación de subtítulos ASS."""

from __future__ import annotations

import importlib
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from src.models import TimestampsDocument, WordTimestamp, save_json_model
from src.utils import get_logger, run_cmd

# Alias compatible con el contrato `TimestampsDocument` de `src/models.py` y `CONTRACTS.md`.
WordTimestamps = TimestampsDocument

TIMESTAMPS_FILENAME = "04_timestamps.json"
SUBTITLES_FILENAME = "04_subtitles.ass"

DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_TEST_MODEL = "tiny"

DEFAULT_PLAY_RES_X = 1920
DEFAULT_PLAY_RES_Y = 1080
DEFAULT_MAX_WORDS_PER_LINE = 5
DEFAULT_MAX_CHARS_PER_LINE = 32
DEFAULT_PAUSE_BREAK_MS = 400

DEFAULT_STYLE: dict[str, Any] = {
    "style_name": "Default",
    "font_name": "Arial",
    "font_size": 68,
    # En ASS el formato es &HAABBGGRR. Con \kf, SecondaryColour es el estado inicial y PrimaryColour el resaltado.
    "primary_color": "&H0000FFFF",
    "secondary_color": "&H00FFFFFF",
    "outline_color": "&H00000000",
    "back_color": "&H80000000",
    "bold": -1,
    "italic": 0,
    "outline": 4,
    "shadow": 2,
    "alignment": 2,
    "margin_l": 120,
    "margin_r": 120,
    "margin_v": 110,
}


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
    whisper_lang = language.split("-")[0].strip().lower()

    resolved_model = _select_whisper_model(test_mode, model_name=model_name)
    device, compute_type = _detect_whisper_device()
    cpu_threads = _detect_whisper_cpu_threads()
    logger.info(
        "Cargando faster-whisper (model=%s, device=%s, compute_type=%s, cpu_threads=%s)...",
        resolved_model,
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
) -> list[list[WordTimestamp]]:
    """Agrupa palabras en bloques legibles cortando por cantidad, longitud o pausas largas."""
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

        if too_many_words or too_long or long_pause:
            groups.append(current)
            current = [word]
            current_len = token_len
        else:
            current.append(word)
            current_len += 1 + token_len

    if current:
        groups.append(current)
    return groups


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
        parts.append(f"{{\\kf{dur_cs}}}{_escape_ass_text(word.word)}")
        cursor_cs = w_end_cs

    line_end_cs = max(cursor_cs, round(group[-1].end_ms / 10))
    start_ts = format_ass_timestamp(line_start_cs * 10)
    end_ts = format_ass_timestamp(line_end_cs * 10)
    return start_ts, end_ts, "".join(parts)


def compile_ass_subtitles(
    timestamps: TimestampsDocument,
    style_cfg: dict[str, Any] | None,
    output_ass: Path,
) -> Path:
    """Compila `TimestampsDocument` en un archivo `04_subtitles.ass` con karaoke `\\kf`."""
    cfg = {**DEFAULT_STYLE, **(style_cfg or {})}
    max_words = int(cfg.get("max_words", DEFAULT_MAX_WORDS_PER_LINE))
    max_chars = int(cfg.get("max_chars", DEFAULT_MAX_CHARS_PER_LINE))
    pause_break_ms = int(cfg.get("pause_break_ms", DEFAULT_PAUSE_BREAK_MS))
    style_name = str(cfg["style_name"])

    groups = group_words_for_subtitles(
        timestamps.words,
        max_words=max_words,
        max_chars=max_chars,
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
            f"{int(cfg['bold'])},{int(cfg['italic'])},0,0,100,100,0,0,1,"
            f"{cfg['outline']},{cfg['shadow']},{int(cfg['alignment'])},"
            f"{int(cfg['margin_l'])},{int(cfg['margin_r'])},{int(cfg['margin_v'])},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for group in groups:
        start_ts, end_ts, karaoke_text = _build_karaoke_line(group)
        lines.append(f"Dialogue: 0,{start_ts},{end_ts},{style_name},,0,0,0,,{karaoke_text}")

    target = Path(output_ass)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
