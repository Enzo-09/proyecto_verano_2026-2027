"""Tests unitarios para el normalizador de años/fechas TTS y el chunker seguro."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.providers.tts import (
    KOKORO_MODEL_FILENAME,
    KOKORO_VOICES_FILENAME,
    TTS_SAMPLE_RATE,
    KokoroTTSProvider,
    split_text_for_tts,
)
from src.tts_text_normalizer import (
    clean_single_newlines,
    normalize_english_dates_and_years,
    normalize_text_for_tts,
    year_to_english_words,
)


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (1959, "nineteen fifty-nine"),
        (1975, "nineteen seventy-five"),
        (1525, "fifteen twenty-five"),
        (1905, "nineteen oh-five"),
        (1900, "nineteen hundred"),
        (1100, "eleven hundred"),
        (1801, "eighteen oh-one"),
        (2000, "two thousand"),
        (2004, "two thousand four"),
        (2024, "twenty twenty-four"),
    ],
)
def test_year_to_english_words(year: int, expected: str) -> None:
    assert year_to_english_words(year) == expected


def test_normalize_english_dates_with_comma_and_standalone_years() -> None:
    text = (
        "On November 10, 1975, the Edmund Fitzgerald sank. "
        "Earlier events in 1959, 1525, 1905, and 2004 shaped the record."
    )
    normalized = normalize_english_dates_and_years(text)
    assert "November tenth, nineteen seventy-five" in normalized
    assert "nineteen fifty-nine" in normalized
    assert "fifteen twenty-five" in normalized
    assert "nineteen oh-five" in normalized
    assert "two thousand four" in normalized


def test_normalize_english_dates_handles_ordinal_suffix_and_skips_non_years() -> None:
    assert (
        normalize_english_dates_and_years("January 1st, 1905 was cold.")
        == "January first, nineteen oh-five was cold."
    )
    assert (
        normalize_english_dates_and_years("It cost $1959 and rose 1525 feet in the 1970s.")
        == "It cost $1959 and rose 1525 feet in the 1970s."
    )


def test_clean_single_newlines_joins_within_paragraph_and_preserves_breaks() -> None:
    raw = "He studied the origin of each\nherb in the garden.\n\nLater that\nnight, rain fell."
    assert clean_single_newlines(raw) == (
        "He studied the origin of each herb in the garden.\n\nLater that night, rain fell."
    )


def test_chunker_joins_single_newlines_and_only_splits_at_sentence_boundaries() -> None:
    text = (
        "He wrote down the origin of each\nherb, carefully noting its scent, color, and root.\n"
        "Did anyone else read the ledger? Never again!"
    )
    chunks = split_text_for_tts(text, max_chars=55)
    assert chunks == [
        "He wrote down the origin of each herb, carefully noting its scent, color, and root.",
        "Did anyone else read the ledger? Never again!",
    ]


def test_normalize_text_for_tts_respects_language() -> None:
    en_text = "In 1959\nthe ship sailed."
    assert normalize_text_for_tts(en_text, language="en") == "In nineteen fifty-nine the ship sailed."

    es_text = "En 1959\nel barco zarpó."
    assert normalize_text_for_tts(es_text, language="es") == "En 1959 el barco zarpó."


def test_kokoro_provider_normalizes_before_synthesis_without_mutating_input(tmp_path: Path) -> None:
    cache_dir = tmp_path / "kokoro_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (cache_dir / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    spoken_chunks: list[str] = []

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            pass

        def create(self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us") -> tuple[np.ndarray, int]:
            spoken_chunks.append(text)
            return np.zeros(TTS_SAMPLE_RATE // 10, dtype=np.float32), TTS_SAMPLE_RATE

    original_text = "On November 10, 1975, the origin of each\nherb was logged in 1959."
    with patch.dict(sys.modules, {"kokoro_onnx": SimpleNamespace(Kokoro=FakeKokoro)}):
        provider = KokoroTTSProvider(language="en", cache_dir=cache_dir, max_chars=200)
        provider.synthesize(original_text, "am_adam", tmp_path / "out.wav")

    assert spoken_chunks == [
        "On November tenth, nineteen seventy-five, the origin of each herb was logged in nineteen fifty-nine."
    ]
    # El texto original (usado por subtítulos/metadatos) permanece intacto
    assert "November 10, 1975" in original_text
    assert "1959" in original_text
