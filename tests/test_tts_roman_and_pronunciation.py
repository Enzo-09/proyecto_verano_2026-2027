"""Tests unitarios para normalización de números romanos y overrides de pronunciación TTS.

Verifica:
1. Expansión contextual de números romanos (`Suryavarman II` -> `Suryavarman the Second`, etc.).
2. Preservación estricta del pronombre `"I"` y de siglas/acrónimos (`CIA`, `USA`, `an IV drip`).
3. Diccionario configurable `pronunciation_overrides` (YAML global + `TTSConfig.pronunciation_overrides` por canal).
4. Preservación de la grafía original (`Suryavarman II`, `Angkor Wat`) en subtítulos ASS/SRT mientras solo el motor TTS recibe la forma fonética.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from src.models import (
    Scene,
    ScriptDocument,
    TTSConfig,
    TimestampsDocument,
    WordTimestamp,
)
from src.providers.tts import KokoroTTSProvider, build_tts_provider
from src.subtitles import (
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
)
from src.tts_text_normalizer import (
    load_global_pronunciation_overrides,
    normalize_english_roman_numerals,
    normalize_text_for_tts,
    sanitize_text_for_tts,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_roman_numerals_expand_contextually_for_monarchs_titles_and_non_regnal() -> None:
    assert (
        normalize_english_roman_numerals("Suryavarman II commissioned the temple.")
        == "Suryavarman the Second commissioned the temple."
    )
    assert (
        normalize_english_roman_numerals("Suryavarman II's artisans carved sandstone bas-reliefs.")
        == "Suryavarman the Second's artisans carved sandstone bas-reliefs."
    )
    assert (
        normalize_english_roman_numerals("King Jayavarman VII rebuilt the capital.")
        == "King Jayavarman the Seventh rebuilt the capital."
    )
    assert (
        normalize_english_roman_numerals("Pope Innocent III and Emperor Charles V met envoys.")
        == "Pope Innocent the Third and Emperor Charles the Fifth met envoys."
    )
    assert (
        normalize_english_roman_numerals("Pharaoh Ramesses II and Louis XIV left stone monuments.")
        == "Pharaoh Ramesses the Second and Louis the Fourteenth left stone monuments."
    )
    assert (
        normalize_english_roman_numerals("King Henry I issued the charter.")
        == "King Henry the First issued the charter."
    )
    assert (
        normalize_english_roman_numerals("During World War II, Part III of the archive vanished.")
        == "During World War Two, Part Three of the archive vanished."
    )


def test_roman_numeral_normalizer_preserves_pronoun_i_and_acronyms() -> None:
    pronoun_text = "I arrived in Cambodia. When I saw Angkor, John and I stood in silence."
    assert normalize_english_roman_numerals(pronoun_text) == pronoun_text

    acronyms_text = "The CIA and USA archives noted an IV drip and a VIP pass inside MIDI files."
    assert normalize_english_roman_numerals(acronyms_text) == acronyms_text

    sentence_starter = "After IV hours, the rain stopped."
    assert normalize_english_roman_numerals(sentence_starter) == sentence_starter


def test_pronunciation_overrides_config_global_yaml_and_tts_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Validación Pydantic de TTSConfig.pronunciation_overrides
    cfg = TTSConfig(voice="af_heart", pronunciation_overrides={"Angkor": "Ahng-kor"})
    assert cfg.pronunciation_overrides == {"Angkor": "Ahng-kor"}

    with pytest.raises(ValidationError):
        TTSConfig(voice="af_heart", pronunciation_overrides={"Angkor": "   "})

    # 2) YAML global en config/pronunciation_overrides.yaml y canal horror_nosleep_en.yaml
    global_overrides = load_global_pronunciation_overrides(REPO_ROOT / "config" / "pronunciation_overrides.yaml")
    assert global_overrides["Angkor"] == "Ahng-kor"
    assert global_overrides["Angkor Wat"] == "Ahng-kor Waht"

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    assert channel_cfg.tts.pronunciation_overrides["Angkor"] == "Ahng-kor"

    # 3) Verificar que KokoroTTSProvider aplica Roman numerals + overrides (canal gana sobre global)
    captured_chunks: list[str] = []

    class _FakeKokoroEngine:
        def create(self, text: str, *, voice: Any, speed: float, lang: str) -> tuple[np.ndarray, int]:
            captured_chunks.append(text)
            return np.zeros(2400, dtype=np.float32), 24000

    custom_global_yaml = tmp_path / "pronunciation_overrides.yaml"
    custom_global_yaml.write_text(
        'pronunciation_overrides:\n  Angkor: "Global-Angkor"\n  Khmer: "Kuh-mair"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("src.tts_text_normalizer.DEFAULT_PRONUNCIATION_OVERRIDES_PATH", custom_global_yaml)

    provider = build_tts_provider(
        "kokoro",
        language="en",
        pronunciation_overrides={"Angkor": "Ahng-kor"},
    )
    assert isinstance(provider, KokoroTTSProvider)
    provider._kokoro = _FakeKokoroEngine()

    out_wav = tmp_path / "scene_01.wav"
    provider.synthesize(
        "Suryavarman II ruled the Khmer Empire from Angkor.",
        voice="am_onyx",
        output_wav=out_wav,
    )

    assert len(captured_chunks) == 1
    spoken = captured_chunks[0]
    assert "Suryavarman the Second" in spoken
    assert "Kuh-mair" in spoken
    assert "Ahng-kor" in spoken
    assert "Global-Angkor" not in spoken
    assert "Roman" not in spoken


def test_subtitles_preserve_original_spelling_while_tts_gets_normalized_text(tmp_path: Path) -> None:
    original_line = "Suryavarman II built Angkor Wat."
    # 1) sanitize_text_for_tts (usado por subtítulos) mantiene la grafía original
    assert sanitize_text_for_tts(original_line) == original_line

    # 2) normalize_text_for_tts (usado solo en memoria para TTS) aplica romano + override
    tts_input = normalize_text_for_tts(
        original_line,
        language="en",
        phonetic_lexicon={"Angkor Wat": "Ahng-kor Waht", "Angkor": "Ahng-kor"},
    )
    assert tts_input == "Suryavarman the Second built Ahng-kor Waht."

    # 3) Alineación de subtítulos ASS y SRT contra 02_script.json conserva "Suryavarman II" y "Angkor Wat"
    script = ScriptDocument(
        job_id="20261225_sub1",
        channel_id="horror_nosleep_en",
        title="Angkor Wat",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Temple",
                narration_text=original_line,
                visual_prompt="Angkor Wat stone towers",
                mood="mysterious",
            )
        ],
    )
    # Simulamos la transcripción Whisper de lo que leyó el TTS ("Suryavarman the Second built Anchor Wat")
    whisper_ts = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word="Suryavarman", start_ms=0, end_ms=500, probability=0.95),
            WordTimestamp(word="the", start_ms=500, end_ms=650, probability=0.98),
            WordTimestamp(word="Second", start_ms=650, end_ms=1050, probability=0.97),
            WordTimestamp(word="built", start_ms=1050, end_ms=1350, probability=0.98),
            WordTimestamp(word="Anchor", start_ms=1350, end_ms=1750, probability=0.90),
            WordTimestamp(word="Wat.", start_ms=1750, end_ms=2100, probability=0.96),
        ],
    )

    aligned = align_timestamps_with_script(whisper_ts, script)
    aligned_text = " ".join(w.word for w in aligned.words)
    assert "Suryavarman II" in aligned_text
    assert "Angkor Wat." in aligned_text
    assert "Ahng-kor" not in aligned_text
    assert "the Second" not in aligned_text

    srt_path = tmp_path / "05_captions.srt"
    ass_path = tmp_path / "04_subtitles.ass"
    compile_srt_captions(aligned, srt_path)
    compile_ass_subtitles(aligned, {}, ass_path)

    import re

    srt_content = srt_path.read_text(encoding="utf-8")
    ass_content = ass_path.read_text(encoding="utf-8")
    ass_visible = re.sub(r"\{[^}]*\}", "", ass_content)
    assert "Suryavarman II" in srt_content and "Angkor Wat" in srt_content
    assert "Suryavarman II" in ass_visible and "Angkor Wat" in ass_visible
    assert "Ahng-kor" not in srt_content and "Ahng-kor" not in ass_visible
