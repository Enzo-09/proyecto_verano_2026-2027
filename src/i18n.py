"""Localización (`i18n/en.json`, `i18n/es.json`), formato de fechas y WPM por idioma/voz."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

DEFAULT_I18N_DIR = Path(__file__).resolve().parent.parent / "i18n"

# Velocidad base real medida (palabras por minuto en voz continua a speed=1.0, antes de pausas entre bloques).
# En español, las palabras promedian ~15-20% más sílabas que en inglés, por lo que el caudal neto en WPM
# para la misma velocidad TTS es menor que en inglés (~135-146 WPM crudos en Kokoro ONNX y ~145-155 en Edge).
_BASE_SPEECH_WPM_BY_VOICE: dict[str, float] = {
    # Kokoro ONNX — Español (medido sobre kokoro-v1.0.onnx + voices-v1.0.bin)
    "em_alex": 143.6,
    "ef_dora": 145.6,
    "em_santa": 140.6,
    "es_nocturno_grave": 141.5,
    # Edge TTS — Español
    "es-mx-jorgeneural": 144.0,
    "es-co-gonzaloneural": 152.0,
    "es-mx-dalianeural": 150.0,
    "es-ar-tomasneural": 148.0,
    "es-es-alvaroneural": 148.0,
    "es-es-elviraneural": 146.0,
    # English defaults
    "edge_like_doc_us": 155.0,
    "edge_like_doc_uk": 152.0,
    "edge_like_calm": 142.0,
}

# Factor neto por pausas entre oraciones, párrafos y escenas según modo editorial.
_PACING_PAUSE_FACTOR_ES: dict[str, float] = {
    "sleep_history": 0.80,
    "relatos_nocturnos": 0.86,
    "archive_documentary": 0.90,
    "confesiones_venganza": 0.93,
}


def normalize_language_code(language: str | None) -> str:
    """Normaliza códigos como `es-419`, `es-AR`, `es_MX`, `en-US` a su idioma base (`es` o `en`)."""
    raw = (language or "").strip().lower().replace("_", "-")
    if not raw:
        return "en"
    base = raw.split("-", 1)[0]
    if base in {"es", "en"}:
        return base
    return base


def normalize_bcp47_language(language: str | None) -> str:
    """Normaliza un código BCP-47 para YouTube Data API (`es_AR` -> `es-AR`, `es` -> `es`)."""
    raw = (language or "").strip().replace("_", "-")
    if not raw:
        return "en"
    parts = [p for p in raw.split("-") if p]
    if not parts:
        return "en"
    head = parts[0].lower()
    if len(parts) == 1:
        return head
    tail = parts[1].upper() if len(parts[1]) == 2 and parts[1].isalpha() else parts[1]
    return f"{head}-{tail}"


def is_spanish_language(language: str | None) -> bool:
    return normalize_language_code(language) == "es"


def is_english_language(language: str | None) -> bool:
    return normalize_language_code(language) == "en"


@lru_cache(maxsize=16)
def load_locale(language: str | None = "en", i18n_dir: str | None = None) -> dict[str, Any]:
    """Carga el diccionario JSON de localización en UTF-8 estricto (con fallback a `en.json`)."""
    root = Path(i18n_dir) if i18n_dir else DEFAULT_I18N_DIR
    lang = normalize_language_code(language)
    target = root / f"{lang}.json"
    if not target.is_file():
        target = root / "en.json"
    return json.loads(target.read_text(encoding="utf-8"))


def t(key: str, language: str | None = "en", **kwargs: Any) -> str:
    """Resuelve una clave punteada (ej. `labels.archive_log`) para el idioma del canal."""
    locale = load_locale(language)
    node: Any = locale
    for part in key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            # Fallback determinista a inglés si la clave no existiera en el locale
            fallback_node: Any = load_locale("en")
            for fb_part in key.split("."):
                if isinstance(fallback_node, dict) and fb_part in fallback_node:
                    fallback_node = fallback_node[fb_part]
                else:
                    return key
            node = fallback_node
            break
    text = str(node)
    if kwargs:
        return text.format(**kwargs)
    return text


def get_month_name(
    month: int | str,
    *,
    language: str | None = "en",
    casing: str = "full",
) -> str:
    """Devuelve el nombre localizado del mes (`casing`: `'full'`, `'upper'` o `'title'`)."""
    try:
        m_int = int(str(month).strip())
    except ValueError:
        return str(month)
    if not (1 <= m_int <= 12):
        return str(month)
    m_key = f"{m_int:02d}"
    bucket = casing if casing in {"full", "upper", "title"} else "full"
    return t(f"months.{bucket}.{m_key}", language)


def format_localized_date(
    year: int | str,
    month: int | str | None = None,
    day: int | str | None = None,
    *,
    language: str | None = "en",
    uppercase: bool = False,
) -> str:
    """Formatea una fecha localizada (`1 de diciembre de 1948` / `December 1, 1948`)."""
    year_str = str(year).strip()
    if month is None:
        return year_str
    casing = "upper" if uppercase else "full"
    month_str = get_month_name(month, language=language, casing=casing)
    if day is not None:
        try:
            day_int = int(str(day).strip())
        except ValueError:
            day_int = None
        if day_int is not None and 1 <= day_int <= 31:
            formatted = t(
                "date_formats.full_date",
                language,
                day=day_int,
                month=month_str,
                year=year_str,
            )
            return formatted.upper() if uppercase else formatted
    formatted = t("date_formats.month_year", language, month=month_str, year=year_str)
    return formatted.upper() if uppercase else formatted


def estimate_effective_wpm(
    language: str | None = "en",
    *,
    tts_speed: float = 1.0,
    channel_mode: str | None = None,
    voice: str | None = None,
) -> float:
    """Calcula el WPM efectivo real considerando idioma, voz TTS elegida, velocidad y pausas del modo.

    - Inglés (`en`): conserva la referencia estándar de `150.0 WPM` (`2.5` pal/s) para compatibilidad
      con documentales y pipelines EN existentes (ajustando solo si se escala explícitamente `sleep_history`).
    - Español (`es`, `es-419`, `es-AR`): ajusta por la mayor longitud silábica del español (~15–20% más
      sílabas por idea que el inglés), la tasa medida de la voz TTS elegida (`kokoro` / `edge`), el factor
      de velocidad `tts_speed` y el perfil de pausas de `channel_mode`.
    """
    lang = normalize_language_code(language)
    speed = max(0.5, min(2.0, float(tts_speed or 1.0)))
    mode = (channel_mode or "").strip().lower()
    voice_key = (voice or "").strip().lower()

    if lang != "es":
        if mode == "sleep_history" and speed < 0.95:
            return round(max(95.0, min(145.0, 125.0 * (speed / 0.90))), 1)
        return 150.0

    # Español: caudal real de la voz elegida * ajuste de velocidad (no lineal suave en TTS) * factor de pausas
    base_raw_wpm = _BASE_SPEECH_WPM_BY_VOICE.get(voice_key, 145.0)
    # En TTS neuronal (Kokoro/Edge), un cambio de speed=0.90 vs 1.00 altera la duración ~70-85% del delta nominal
    effective_speed_factor = 1.0 + (speed - 1.0) * 0.85
    pause_factor = _PACING_PAUSE_FACTOR_ES.get(mode, 0.90)
    wpm = base_raw_wpm * effective_speed_factor * pause_factor
    return round(max(95.0, min(165.0, wpm)), 1)


def estimate_words_per_second(
    language: str | None = "en",
    *,
    tts_speed: float = 1.0,
    channel_mode: str | None = None,
    voice: str | None = None,
) -> float:
    """Devuelve palabras por segundo efectivas para estimación de duración y cálculo de bloques."""
    return estimate_effective_wpm(
        language,
        tts_speed=tts_speed,
        channel_mode=channel_mode,
        voice=voice,
    ) / 60.0
