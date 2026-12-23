"""Tests de regresión para sanitización pre-TTS, chunking seguro con micro-fades y gate QA en consola."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.audio_master import DEFAULT_FADE_MS
from src.models import (
    AudioConfig,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptConfig,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    TimestampsDocument,
    VisualConfig,
    WordTimestamp,
)
from src.providers.tts import (
    DEFAULT_CHUNK_FADE_MS,
    KOKORO_MODEL_FILENAME,
    KOKORO_VOICES_FILENAME,
    TTS_SAMPLE_RATE,
    EdgeTTSProvider,
    KokoroTTSProvider,
    _apply_pcm_chunk_fade_and_trim,
    _concat_wavs,
    split_text_for_tts,
)
from src.script_guards import (
    detect_mixed_language,
    log_script_console_qa_report,
    run_script_console_qa_gate,
)
from src.subtitles import align_timestamps_with_script
from src.tts_text_normalizer import (
    detect_broken_possessives,
    detect_suspicious_glued_tokens,
    normalize_text_for_tts,
    normalize_typographic_quotes,
    repair_broken_possessives,
    sanitize_text_for_tts,
    split_suspicious_glued_tokens,
    strip_literal_single_quotes,
)


# ---------------------------------------------------------------------------
# 1. Sanitizador determinista pre-TTS (artefactos prueba 8)
# ---------------------------------------------------------------------------


def test_typographic_quotes_and_broken_possessives_repaired() -> None:
    raw = "By the ’farol S light’, the captain ’s log and ship' s compass stayed dry."
    assert normalize_typographic_quotes("it’s ‘here’") == "it's 'here'"

    broken = detect_broken_possessives(raw)
    assert any("farol S" in item for item in broken)
    assert any("captain 's" in item for item in broken)
    assert any("ship' s" in item for item in broken)

    cleaned = sanitize_text_for_tts(raw)
    assert "farol's light" in cleaned
    assert "captain's log" in cleaned
    assert "ship's compass" in cleaned
    assert "’" not in cleaned


def test_repair_broken_possessives_preserves_legitimate_s_labels_and_acronyms() -> None:
    text = "Model S, Class S, Harry S Truman, and the U.S. Navy sailed past Section S."
    assert detect_broken_possessives(text) == []
    assert repair_broken_possessives(text) == text


def test_detect_and_clean_suspicious_glued_camel_case_tokens() -> None:
    raw = "Witnesses spoke of 'EstMasks' near farolLight while McCarthy and FitzJames checked YouTube."
    detected = detect_suspicious_glued_tokens(raw)
    assert "EstMasks" in detected
    assert "farolLight" in detected
    assert "McCarthy" not in detected
    assert "FitzJames" not in detected
    assert "YouTube" not in detected

    cleaned = sanitize_text_for_tts(raw)
    assert "Est Masks" in cleaned
    assert "farol Light" in cleaned
    assert "EstMasks" not in cleaned
    assert "'EstMasks'" not in cleaned
    assert "McCarthy" in cleaned
    assert "FitzJames" in cleaned
    assert "YouTube" in cleaned


def test_strip_literal_single_quotes_preserves_contractions_and_plural_possessives() -> None:
    raw = (
        "The keepers' lanterns glowed while they said 'rise' and 'ghost ship'. "
        "It's clear they don't fear the '90s fog."
    )
    cleaned = strip_literal_single_quotes(raw)
    assert "keepers' lanterns" in cleaned
    assert "It's" in cleaned
    assert "don't" in cleaned
    assert "'90s" in cleaned
    assert "'rise'" not in cleaned
    assert "'ghost ship'" not in cleaned
    assert "rise" in cleaned
    assert "ghost ship" in cleaned


def test_subtitles_alignment_uses_sanitized_script_text() -> None:
    script = ScriptDocument(
        job_id="20261223_sub_clean",
        channel_id="demo_en",
        title="Test Case",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="Near the 'EstMasks' under 'farol S light', the tide began to 'rise'.",
                visual_prompt="Dark hill at night",
                mood="mysterious",
                pause_after_ms=300,
            )
        ],
    )
    whisper_ts = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word=w, start_ms=i * 200, end_ms=(i + 1) * 200, probability=0.95)
            for i, w in enumerate(
                ["Near", "the", "Est", "Masks", "under", "farol's", "light", "the", "tide", "began", "to", "rise"]
            )
        ],
    )
    aligned = align_timestamps_with_script(whisper_ts, script)
    joined = " ".join(w.word for w in aligned.words)
    assert "EstMasks" not in joined
    assert "farol S" not in joined
    assert "'rise'" not in joined
    assert "Est Masks" in joined
    assert "farol's light" in joined
    assert "rise." in joined


def test_edge_tts_provider_sanitizes_text_before_synthesis(tmp_path: Path) -> None:
    spoken: list[str] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, rate: str) -> None:
            spoken.append(text)

        async def save(self, filename: str) -> None:
            import wave

            with wave.open(filename, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(TTS_SAMPLE_RATE)
                wf.writeframes(b"\x00\x00" * (TTS_SAMPLE_RATE // 5))

    with patch.dict(sys.modules, {"edge_tts": SimpleNamespace(Communicate=FakeCommunicate)}):
        provider = EdgeTTSProvider(max_chars=350, fallback_to_kokoro=False)
        out_wav = tmp_path / "edge_clean.wav"
        provider.synthesize(
            "## Scene 1\nNear 'EstMasks' under 'farol S light', the mist began to 'rise'.",
            "en-US-ChristopherNeural",
            out_wav,
        )

    assert len(spoken) == 1
    assert "EstMasks" not in spoken[0]
    assert "Est Masks" in spoken[0]
    assert "farol's light" in spoken[0]
    assert "'rise'" not in spoken[0]


# ---------------------------------------------------------------------------
# 2. Chunking seguro para TTS y micro fade-in/fade-out (15-30 ms)
# ---------------------------------------------------------------------------


def test_chunker_only_splits_on_complete_sentences_never_mid_word_or_ellipsis() -> None:
    text = (
        "At fifty-nine seconds the dark coastal fog began to rise... and curl across the hillside "
        "without ever breaking into a clear horizon. "
        "Did the searchers hear anything else? Nothing moved!"
    )
    chunks = split_text_for_tts(text, max_chars=40)
    assert len(chunks) == 3
    assert "rise... and curl" in chunks[0]
    assert chunks[0].endswith("horizon.")
    assert chunks[1] == "Did the searchers hear anything else?"
    assert chunks[2] == "Nothing moved!"


def test_default_fade_durations_are_within_15_to_30_ms() -> None:
    assert 15 <= DEFAULT_FADE_MS <= 30
    assert 15 <= DEFAULT_CHUNK_FADE_MS <= 30


def test_kokoro_multi_chunk_applies_pcm_fade_and_trim(tmp_path: Path) -> None:
    # Señal constante (1.0) con silencio inicial/final para verificar fade-in/out limpio en bordes.
    sr = TTS_SAMPLE_RATE
    tone = np.ones(sr // 2, dtype=np.float32) * 0.5
    faded = _apply_pcm_chunk_fade_and_trim(tone, sr, fade_ms=20, trim_silence=False)
    assert faded[0] == pytest.approx(0.0, abs=1e-5)
    assert faded[-1] == pytest.approx(0.0, abs=1e-5)
    assert faded[len(faded) // 2] == pytest.approx(0.5, abs=1e-5)

    # Verificar que KokoroTTSProvider concatena múltiples chunks con bordes suavizados.
    cache_dir = tmp_path / "kokoro_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (cache_dir / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            pass

        def create(self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us") -> tuple[np.ndarray, int]:
            return np.ones(sr // 5, dtype=np.float32) * 0.5, sr

    with patch.dict(sys.modules, {"kokoro_onnx": SimpleNamespace(Kokoro=FakeKokoro)}):
        provider = KokoroTTSProvider(language="en", cache_dir=cache_dir, max_chars=25)
        out_wav = tmp_path / "kokoro_multi.wav"
        dur = provider.synthesize("First short sentence. Second short sentence.", "am_adam", out_wav)
        assert dur > 0
        assert out_wav.is_file()


def test_concat_wavs_applies_ffmpeg_afade_on_multi_chunk(tmp_path: Path) -> None:
    import wave

    wav1 = tmp_path / "c1.wav"
    wav2 = tmp_path / "c2.wav"
    for p in (wav1, wav2):
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(TTS_SAMPLE_RATE)
            wf.writeframes(b"\x10\x00" * (TTS_SAMPLE_RATE // 4))

    logged_cmds: list[str] = []

    class CapturingLogger:
        def info(self, msg: str, *args: object) -> None:
            logged_cmds.append(msg % args if args else msg)

        def warning(self, msg: str, *args: object) -> None:
            logged_cmds.append(msg % args if args else msg)

        def error(self, msg: str, *args: object) -> None:
            logged_cmds.append(msg % args if args else msg)

    out_wav = tmp_path / "merged.wav"
    dur = _concat_wavs([wav1, wav2], out_wav, fade_ms=20, logger=CapturingLogger())
    assert dur > 0.4
    assert any("afade=t=in:st=0:d=0.020000" in cmd for cmd in logged_cmds)
    assert any("afade=t=out:" in cmd for cmd in logged_cmds)


# ---------------------------------------------------------------------------
# 3. Gate de QA rápido en consola antes de TTS / renderizado de video
# ---------------------------------------------------------------------------


def _make_channel_cfg() -> ChannelConfig:
    return ChannelConfig(
        channel_id="uncharted_test",
        name="Uncharted Test",
        channel_mode="archive_documentary",
        language="en",
        niche="historical mysteries",
        source=SourceConfig(type="original"),
        script=ScriptConfig(target_duration_sec=300, min_words=200, max_words=600),
        llm=LLMConfig(provider="openai_compatible"),
        tts=TTSConfig(provider="kokoro", voice="am_adam"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1920x1080"),
        packaging=PackagingConfig(thumbnail_template="archive_documentary", brand_colors=["#C89B3C"]),
    )


def test_detect_mixed_language_en_and_es() -> None:
    assert "farol" in detect_mixed_language("Under the farol light in the fog.", expected_language="en")
    assert detect_mixed_language("The fog settled over the harbor.", expected_language="en") == []

    # Nombres propios geográficos y secuencias con mayúscula inicial no deben disparar falsos positivos en `en`
    assert (
        detect_mixed_language(
            "The ship was anchored off the coast of Tierra del Fuego after leaving Rio de Janeiro.",
            expected_language="en",
        )
        == []
    )
    assert (
        detect_mixed_language(
            "Expeditions crossed Sierra Nevada and Puerto del Sol without incident.",
            expected_language="en",
        )
        == []
    )
    # Pero palabras comunes en español en minúscula o tras artículo inglés sí se siguen detectando
    assert "fuego" in detect_mixed_language("A sudden fuego lit the dark room.", expected_language="en")
    assert "noche" in detect_mixed_language("The noche settled quickly.", expected_language="en")

    es_mixed = detect_mixed_language("La niebla cubría the harbor and the old bridge.", expected_language="es")
    assert "the" in es_mixed and "and" in es_mixed
    assert detect_mixed_language("La niebla cubría el puerto viejo.", expected_language="es") == []


def test_console_qa_gate_reports_glued_tokens_possessives_mixed_lang_length_and_topic(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = ScriptDocument(
        job_id="20261223_qa_gate",
        channel_id="uncharted_test",
        title="The Unrelated Garden",
        language="en",
        target_duration_sec=300,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="By 'EstMasks' and 'farol S light'.",
                visual_prompt="Lantern in fog",
                mood="mysterious",
                pause_after_ms=400,
            )
        ],
    )
    channel = _make_channel_cfg()
    report = run_script_console_qa_gate(
        script,
        channel_cfg=channel,
        requested_topic="The Lead Masks Case of 1966 Brazil",
        test_mode=False,
    )

    categories = {f.category for f in report.findings}
    assert "glued_token" in categories
    assert "broken_possessive" in categories
    assert "mixed_language" in categories
    assert "section_length" in categories
    assert "topic_mismatch" in categories
    assert report.has_errors
    assert report.has_warnings

    logger = logging.getLogger("test_qa_gate")
    with caplog.at_level(logging.INFO, logger="test_qa_gate"):
        log_script_console_qa_report("20261223_qa_gate", report, stage_label="PRE-RENDER", logger=logger)

    assert any("[QA GATE PRE-RENDER] ERROR [topic_mismatch]" in rec.message for rec in caplog.records)
    assert any("[QA GATE PRE-RENDER] WARNING [glued_token]" in rec.message for rec in caplog.records)
    assert any("[QA GATE PRE-RENDER] WARNING [broken_possessive]" in rec.message for rec in caplog.records)
    assert any("[QA GATE PRE-RENDER] WARNING [mixed_language]" in rec.message for rec in caplog.records)


def test_console_qa_gate_passes_clean_script_in_test_mode() -> None:
    script = ScriptDocument(
        job_id="20261223_qa_ok",
        channel_id="uncharted_test",
        title="The Lead Masks Case of 1966",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "In August 1966, two technicians climbed a rainy hill in Brazil carrying lead masks "
                    "and a short notebook with timed instructions."
                ),
                visual_prompt="Rainy hillside in Brazil",
                mood="mysterious",
                pause_after_ms=400,
            )
        ],
    )
    report = run_script_console_qa_gate(
        script,
        channel_cfg=_make_channel_cfg(),
        requested_topic="The Lead Masks Case of 1966 Brazil",
        test_mode=True,
    )
    assert report.ok
    assert not report.has_errors
    assert not report.has_warnings
