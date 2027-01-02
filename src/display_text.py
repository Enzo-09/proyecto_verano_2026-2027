"""Texto de pantalla de `confesiones_venganza`: lo que se lee en los subtítulos y la tarjeta, separado de lo que dice la voz.

La voz sintetiza `build_spoken_script` (`veintiocho años`, `doscientos cincuenta mil dólares`) y de ahí salen los tiempos.
Acá se arma el texto original con cifras y símbolos (`28 años`, `$250,000`) y se le pasan esos tiempos.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

from src.dialogue_voices import assign_dialogue_voices
from src.models import ScriptDocument, TimestampsDocument, TTSConfig, WordTimestamp
from src.subtitles import SubtitleWord, _finalize_word_timings, _layout_tokens_in_span, _normalize_lexical_token
from src.tts_text_normalizer import (
    DIALOGUE_VOICE_TAG_RE,
    build_spoken_script,
    sanitize_display_text,
    strip_script_dialogue_voice_tags,
)

# --- Números en letras -> cifras ----------------------------------------------------------------------

_UNITS = {
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
}  # fmt: skip
_TEENS = {
    "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciséis": 16, "dieciseis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiún": 21, "veintiun": 21, "veintiuno": 21,
    "veintiuna": 21, "veintidós": 22, "veintidos": 22, "veintitrés": 23, "veintitres": 23, "veinticuatro": 24,
    "veinticinco": 25, "veintiséis": 26, "veintiseis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
}  # fmt: skip
_TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_HUNDREDS = {
    stem + ending: value
    for stem, value in {
        "doscient": 200, "trescient": 300, "cuatrocient": 400, "quinient": 500, "seiscient": 600, "setecient": 700,
        "ochocient": 800, "novecient": 900,
    }.items()
    for ending in ("os", "as")
} | {"ciento": 100, "cien": 100}  # fmt: skip
_VALUES = _UNITS | _TEENS | _TENS | _HUNDREDS


def _any(words: dict[str, int]) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


_N99 = rf"(?:(?:{_any(_TENS)})\s+y\s+(?:{_any(_UNITS)})|(?:{_any(_TENS | _TEENS | _UNITS)}))"
_N999 = rf"(?:(?:{_any(_HUNDREDS)})(?:\s+{_N99})?|{_N99})"
_WORDS = rf"(?:(?:{_N999}\s+)?mil(?:\s+{_N999})?|{_N999})"
_DIGITS = r"(?:\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d{1,2})?)"
_AMOUNT = rf"(?:{_DIGITS}\s+mil|{_DIGITS}|{_WORDS})"
_TIME_UNIT = r"(?:años?|mes(?:es)?|semanas?|días?|horas?|minutos?|segundos?)"
_HOUR = {k: v for k, v in (_UNITS | _TEENS).items() if v <= 12}

_CLOCK_RE = re.compile(
    rf"\b(?P<art>las?)\s+(?P<hour>{_any(_HOUR)}|\d{{1,2}})(?::(?P<minutes>\d{{2}}))?"
    rf"(?:\s+(?:en\s+punto|(?P<sign>y|menos)\s+(?P<part>media|cuarto|{_N99})))?"
    r"\s+(?:de\s+la\s+(?P<when>mañana|madrugada|tarde|noche)|del\s+(?P<noon>mediod[ií]a))\b"
    r"(?!\s+(?:siguiente|anterior)\b)(?P<dot>\.(?!\.))?",
    re.IGNORECASE,
)
_DOLLAR_SIGN_RE = re.compile(
    rf"\$\s?(?P<amount>{_DIGITS})(?P<scale>\s?k\b|\s+mil\b(?!\s+millones))?(?P<unit>\s+d[oó]lares\b)?", re.IGNORECASE
)
_MILLIONS_RE = re.compile(
    rf"(?P<sign>\$\s?)?(?<![\w.,])(?P<amount>{_AMOUNT})\s+(?P<scale>mill[oó]n|millones)(?P<unit>\s+de\s+d[oó]lares)?\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(rf"(?<![\w$.,])(?P<amount>{_AMOUNT})\s+(?P<unit>d[oó]lares|euros|pesos)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(rf"(?<![\w.,])(?P<amount>{_AMOUNT})\s+por\s+ciento\b", re.IGNORECASE)
_RANGE_RE = re.compile(rf"\b(?P<low>{_WORDS})\s+(?P<sep>[ouay])\s+(?P<high>{_WORDS})\s+(?={_TIME_UNIT}\b)", re.IGNORECASE)
_TIME_SPAN_RE = re.compile(rf"\b(?P<amount>{_WORDS})\s+(?={_TIME_UNIT}\b)", re.IGNORECASE)
_LARGE_RE = re.compile(rf"(?P<lead>\b(?:en|del?|desde|hasta|año)\s+)?\b(?P<amount>{_WORDS})\b", re.IGNORECASE)

# Por debajo, un número suelto se lee mejor en letras (`los tres hermanos`)
MIN_BARE_NUMBER = 11


def _words_to_int(text: str) -> int:
    total = current = 0
    for word in re.findall(r"\w+", text.casefold()):
        if word == "mil":
            total += (current or 1) * 1000
            current = 0
        elif word != "y":
            current += _VALUES[word]
    return total + current


def _format_amount(text: str) -> str:
    """`doscientos cincuenta mil`, `250 mil` y `250.000` -> `250,000`; los decimales quedan como estaban."""
    digits = re.match(rf"(?P<number>{_DIGITS})(?P<thousands>\s+mil)?$", text.strip(), re.IGNORECASE)
    if digits is None:
        return f"{_words_to_int(text):,}"
    number = digits["number"]
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+|\d+", number):
        return f"{int(re.sub(r'[.,]', '', number)) * (1000 if digits['thousands'] else 1):,}"
    if digits["thousands"]:
        return f"{round(float(number.replace(',', '.')) * 1000):,}"
    return number


def _clock(match: re.Match[str]) -> str:
    hour = _HOUR.get(match["hour"].casefold()) or int(re.sub(r"\D", "", match["hour"]) or 0)
    if not 1 <= hour <= 12:
        return match.group(0)
    minutes = int(match["minutes"] or 0)
    if match["part"]:
        part = {"media": 30, "cuarto": 15}.get(match["part"].casefold()) or _words_to_int(match["part"])
        minutes = part
        if match["sign"].casefold() == "menos":
            hour, minutes = (hour - 1) or 12, 60 - part
    if not 0 <= minutes < 60:
        return match.group(0)
    when = (match["when"] or "mediodía").casefold()
    if when == "noche":
        suffix = "a.m." if hour == 12 or hour < 5 else "p.m."
    elif when in ("mañana", "madrugada"):
        suffix = "p.m." if when == "mañana" and hour == 12 else "a.m."
    else:
        suffix = "p.m."
    article = ("La" if hour == 1 else "Las") if match["art"][0].isupper() else ("la" if hour == 1 else "las")
    return f"{article} {hour}:{minutes:02d} {suffix}"


def _dollars(match: re.Match[str]) -> str:
    amount = match["amount"]
    return f"${_format_amount(f'{amount} mil' if match['scale'] else amount)}"


def _millions(match: re.Match[str]) -> str:
    dollars = match["sign"] or match["unit"]
    return f"{'$' if dollars else ''}{_format_amount(match['amount'])} {match['scale']}"


def _currency(match: re.Match[str]) -> str:
    amount = _format_amount(match["amount"])
    return f"${amount}" if match["unit"][0] in "dD" else f"{amount} {match['unit']}"


def _time_span(match: re.Match[str]) -> str:
    if match["amount"].casefold() in ("un", "una", "uno"):
        return match.group(0)
    return f"{_words_to_int(match['amount']):,} "


def _range(match: re.Match[str]) -> str:
    if match["sep"].casefold() == "y" and match["low"].casefold() in _TENS:
        return match.group(0)  # `treinta y cinco` es un solo número
    return f"{_words_to_int(match['low'])} {match['sep']} {_words_to_int(match['high'])} "


def _large_number(match: re.Match[str]) -> str:
    words, lead = match["amount"], match["lead"] or ""
    value = _words_to_int(words)
    if value < MIN_BARE_NUMBER or words.casefold() in ("mil", "cien", "ciento"):
        return match.group(0)
    is_year = bool(lead) and 1900 <= value <= 2099
    return f"{lead}{value if is_year else format(value, ',')}"


def numbers_to_digits(text: str) -> str:
    """Escribe con cifras y símbolos las edades, plazos, horas, montos y porcentajes de un texto en español.

    `un año`, `mil gracias` y los números chicos sin unidad (`los tres hermanos`) quedan en letras.
    """
    text = _CLOCK_RE.sub(_clock, text)
    text = _MILLIONS_RE.sub(_millions, text)
    text = _DOLLAR_SIGN_RE.sub(lambda m: m.group(0) if re.match(r"\s+mill", text[m.end() :]) else _dollars(m), text)
    text = _CURRENCY_RE.sub(_currency, text)
    text = _PERCENT_RE.sub(lambda m: f"{_format_amount(m['amount'])}%", text)
    text = _RANGE_RE.sub(_range, text)
    text = _TIME_SPAN_RE.sub(_time_span, text)
    return _LARGE_RE.sub(_large_number, text)


# --- Comillas -----------------------------------------------------------------------------------------


def close_dialogue_quotes(text: str) -> str:
    """Deja cada diálogo con su comilla de apertura y de cierre, párrafo por párrafo.

    Una réplica sin cerrar se cierra al final de su primera oración; una comilla de cierre sin apertura se quita.
    """
    text = re.sub(r"[“”«»]", '"', text)
    return "\n".join(_close_paragraph_quotes(line) if line.count('"') % 2 else line for line in text.split("\n"))


def _close_paragraph_quotes(text: str) -> str:
    out: list[str] = []
    opened: int | None = None  # posición en `out` de la comilla abierta

    def _close_at_sentence_end(start: int) -> None:
        body = "".join(out[start + 1 :])
        end = re.search(r"[.!?…]+(?=\s|$)", body)
        offset = end.end() if end else len(body.rstrip())
        out[start + 1 :] = [*body[:offset], '"', *body[offset:]]

    for idx, char in enumerate(text):
        if char != '"':
            out.append(char)
            continue
        opens = (idx == 0 or text[idx - 1] in " (:¿¡[") and idx + 1 < len(text) and not text[idx + 1].isspace()
        if opens:
            if opened is not None:
                _close_at_sentence_end(opened)
            opened = len(out)
            out.append(char)
        elif opened is not None:
            out.append(char)
            opened = None
    if opened is not None:
        _close_at_sentence_end(opened)
    return "".join(out)


# --- Guion y tiempos de pantalla ----------------------------------------------------------------------


def _display(text: str) -> str:
    return numbers_to_digits(close_dialogue_quotes(text))


def build_display_script(script: ScriptDocument) -> ScriptDocument:
    """Copia del guion tal como se lee en pantalla: sin etiquetas de voz y con cifras, símbolos y siglas originales."""
    plain = strip_script_dialogue_voice_tags(script)
    scenes = [sc.model_copy(update={"narration_text": _display(sc.narration_text)}) for sc in plain.scenes]
    title = sanitize_display_text(numbers_to_digits(script.title), language=script.language, drop_heading_lines=False)
    return plain.model_copy(update={"title": title.strip() or script.title, "scenes": scenes})


def _tokens(script: ScriptDocument) -> list[str]:
    return [
        token
        for scene in script.scenes
        for token in sanitize_display_text(
            scene.narration_text, language=script.language, drop_heading_lines=True
        ).split()
    ]


def _opcodes(left: Sequence[str], right: Sequence[str]) -> list[tuple[str, int, int, int, int]]:
    norm = _normalize_lexical_token
    return SequenceMatcher(None, [norm(t) for t in left], [norm(t) for t in right], autojunk=False).get_opcodes()


def _secondary_tokens(script: ScriptDocument, cast_bible: Any | None, tts_cfg: TTSConfig) -> tuple[list[str], list[bool]]:
    """Palabras habladas y, por cada una, si la dice un personaje que no es quien narra.

    Usa el mismo reparto que elige la voz: el color del subtítulo coincide con la voz que se escucha.
    """
    tagged, cues = assign_dialogue_voices(build_spoken_script(script).scenes, cast_bible, tts_cfg)
    tokens: list[str] = []
    flags: list[bool] = []
    for scene in tagged:
        parts = re.split(r"\[(REPLICA_\d+)\]", scene.narration_text)
        pieces: list[tuple[str, bool]] = [(parts[0], False)]
        for tag, following in zip(parts[1::2], parts[2::2], strict=True):
            quote = re.match(r"\s*\"[^\"\n]*\"|\s*[^\n.!?]*[.!?]?", following)
            end = quote.end() if quote else 0
            pieces += [(following[:end], cues[tag].speaker != "narrador"), (following[end:], False)]
        for piece, secondary in pieces:
            words = DIALOGUE_VOICE_TAG_RE.sub(" ", piece).split()
            tokens += words
            flags += [secondary] * len(words)
    return tokens, flags


def build_display_timestamps(
    timestamps: TimestampsDocument,
    script: ScriptDocument,
    *,
    cast_bible: Any | None,
    tts_cfg: TTSConfig,
) -> TimestampsDocument:
    """Pasa los tiempos de la voz (`timestamps`, texto hablado) al texto de pantalla de `script`.

    `script` es `02_script.json` con sus etiquetas de voz. Ninguna palabra de pantalla se pierde: `$250,000` ocupa lo
    que tarda la voz en decir "doscientos cincuenta mil dólares".
    """
    spoken = timestamps.words
    secondary = [False] * len(spoken)
    said, flags = _secondary_tokens(script, cast_bible, tts_cfg)
    for tag, i1, i2, j1, j2 in _opcodes(said, [w.word for w in spoken]):
        if tag == "equal":
            secondary[j1:j2] = flags[i1:i2]
        elif i2 > i1:
            secondary[j1:j2] = [all(flags[i1:i2])] * (j2 - j1)

    shown = _tokens(build_display_script(script))
    if not shown:
        return timestamps
    words: list[WordTimestamp] = []

    def _add(source: WordTimestamp, token: str, is_secondary: bool) -> None:
        words.append(SubtitleWord(**{**source.model_dump(), "word": token}, secondary=is_secondary))

    for tag, i1, i2, j1, j2 in _opcodes([w.word for w in spoken], shown):
        if tag == "equal":
            for offset, token in enumerate(shown[j1:j2]):
                _add(spoken[i1 + offset], token, secondary[i1 + offset])
        elif tag == "delete":
            if words:
                words[-1] = words[-1].model_copy(update={"end_ms": max(words[-1].end_ms, spoken[i2 - 1].end_ms)})
        else:
            start = spoken[i1].start_ms if i2 > i1 else (words[-1].end_ms if words else 0)
            end = spoken[i2 - 1].end_ms if i2 > i1 else (spoken[i1].start_ms if i1 < len(spoken) else start)
            speaker = all(secondary[i1:i2]) if i2 > i1 else bool(words) and bool(getattr(words[-1], "secondary", False))
            for source in _layout_tokens_in_span(shown[j1:j2], start, max(start, end)):
                _add(source, source.word, speaker)
    return TimestampsDocument(language=timestamps.language, words=_finalize_word_timings(words))
