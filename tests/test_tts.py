"""Tests para `src/providers/tts.py` (chunker, proveedores y salida WAV)."""

from __future__ import annotations

import io
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.providers.tts import (
    TTS_CHANNELS,
    TTS_SAMPLE_RATE,
    EdgeTTSProvider,
    ElevenLabsProvider,
    KokoroLocalProvider,
    split_text_for_tts,
)


def _make_sine_wav_bytes(
    *,
    duration_sec: float = 0.25,
    sample_rate: int = 44100,
    channels: int = 2,
    freq_hz: float = 440.0,
) -> bytes:
    """Genera un WAV PCM 16-bit válido en memoria para probar conversión con FFmpeg."""
    num_frames = int(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            sample = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", sample) * channels)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _assert_standard_wav(path: Path) -> None:
    assert path.is_file()
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == TTS_CHANNELS
        assert wf.getsampwidth() == 2  # PCM 16-bit
        assert wf.getframerate() == TTS_SAMPLE_RATE
        assert wf.getnframes() > 0


# --- Chunker ---


def test_split_text_empty_and_invalid_max_chars() -> None:
    assert split_text_for_tts("") == []
    assert split_text_for_tts("   \n\t  ") == []
    with pytest.raises(ValueError, match="max_chars"):
        split_text_for_tts("Hola.", max_chars=0)


def test_split_text_short_stays_single_chunk() -> None:
    text = "Hola mundo. ¿Cómo estás? ¡Todo bien!"
    assert split_text_for_tts(text, max_chars=350) == [text]


def test_split_text_cuts_at_sentence_boundaries() -> None:
    text = "Primera oración. ¿Segunda pregunta? ¡Tercera exclamación!"
    chunks = split_text_for_tts(text, max_chars=25)
    assert chunks == ["Primera oración.", "¿Segunda pregunta?", "¡Tercera exclamación!"]


def test_split_text_cuts_at_newlines() -> None:
    text = "Primer párrafo\n\nSegundo párrafo\nTercer párrafo"
    chunks = split_text_for_tts(text, max_chars=18)
    assert chunks == ["Primer párrafo", "Segundo párrafo", "Tercer párrafo"]


def test_split_text_cuts_long_sentence_only_at_commas() -> None:
    text = "En la casa vieja, cerca del río, cuando cayó la lluvia, nadie dijo una palabra."
    chunks = split_text_for_tts(text, max_chars=35)
    assert chunks == [
        "En la casa vieja, cerca del río,",
        "cuando cayó la lluvia,",
        "nadie dijo una palabra.",
    ]
    # Reconstrucción exacta de palabras sin cortes a mitad de palabra
    assert " ".join(chunks) == text


def test_split_text_never_cuts_mid_word_without_punctuation() -> None:
    long_word = "supercalifragilisticoespialidoso" * 3
    chunks = split_text_for_tts(long_word, max_chars=20)
    assert chunks == [long_word]

    run_on = "una frase muy larga sin comas ni puntos finales que supera el limite"
    chunks_run_on = split_text_for_tts(run_on, max_chars=20)
    assert chunks_run_on == [run_on]


# --- EdgeTTSProvider ---


def test_edge_tts_rate_formatting() -> None:
    assert EdgeTTSProvider._format_rate(1.0) == "+0%"
    assert EdgeTTSProvider._format_rate(1.25) == "+25%"
    assert EdgeTTSProvider._format_rate(0.8) == "-20%"


def test_edge_tts_synthesize_single_and_multi_chunk_to_standard_wav(tmp_path: Path) -> None:
    wav_payload = _make_sine_wav_bytes(duration_sec=0.2, sample_rate=44100, channels=2)
    calls: list[dict[str, str]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, rate: str) -> None:
            calls.append({"text": text, "voice": voice, "rate": rate})

        async def save(self, filename: str) -> None:
            Path(filename).write_bytes(wav_payload)

    fake_module = SimpleNamespace(Communicate=FakeCommunicate)

    with patch.dict(sys.modules, {"edge_tts": fake_module}):
        provider = EdgeTTSProvider(max_chars=350)
        out_single = tmp_path / "single.wav"
        dur_single = provider.synthesize("Hola, esto es una prueba.", "es-AR-ElenaNeural", out_single, speed=1.1)

        _assert_standard_wav(out_single)
        assert dur_single > 0
        assert len(calls) == 1
        assert calls[0]["voice"] == "es-AR-ElenaNeural"
        assert calls[0]["rate"] == "+10%"

        calls.clear()
        provider_short = EdgeTTSProvider(max_chars=25)
        out_multi = tmp_path / "multi.wav"
        dur_multi = provider_short.synthesize(
            "Primera frase corta. Segunda frase corta.",
            "es-AR-ElenaNeural",
            out_multi,
        )

        _assert_standard_wav(out_multi)
        assert len(calls) == 2
        assert dur_multi > dur_single


def test_edge_tts_retries_on_transient_error_with_backoff(tmp_path: Path) -> None:
    wav_payload = _make_sine_wav_bytes(duration_sec=0.2)
    attempts = 0

    class FakeNoAudioReceived(Exception):
        pass

    class FlakyCommunicate:
        def __init__(self, text: str, voice: str, rate: str) -> None:
            pass

        async def save(self, filename: str) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ConnectionError("WebSocket closed with close code 1006")
            if attempts == 2:
                raise FakeNoAudioReceived("No audio was received")
            Path(filename).write_bytes(wav_payload)

    fake_module = SimpleNamespace(
        Communicate=FlakyCommunicate,
        exceptions=SimpleNamespace(NoAudioReceived=FakeNoAudioReceived),
    )

    with (
        patch.dict(sys.modules, {"edge_tts": fake_module}),
        patch("src.providers.tts.time.sleep") as mock_sleep,
    ):
        provider = EdgeTTSProvider(max_retries=3, retry_base_delay_sec=2.0, chunk_delay_sec=0.5)
        out_wav = tmp_path / "retry_ok.wav"
        duration = provider.synthesize("Prueba con reintento.", "es-AR-ElenaNeural", out_wav)

    _assert_standard_wav(out_wav)
    assert duration > 0
    assert attempts == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [2.0, 4.0]


# --- KokoroLocalProvider ---


def test_kokoro_http_mode_converts_to_standard_wav(tmp_path: Path) -> None:
    wav_payload = _make_sine_wav_bytes(duration_sec=0.3, sample_rate=44100, channels=2)
    fake_resp = MagicMock()
    fake_resp.content = wav_payload
    fake_resp.raise_for_status.return_value = None

    with patch("src.providers.tts.httpx.post", return_value=fake_resp) as mock_post:
        provider = KokoroLocalProvider(base_url="http://localhost:8880/v1")
        out_wav = tmp_path / "kokoro.wav"
        duration = provider.synthesize("Hello from Kokoro.", "af_heart", out_wav, speed=0.95)

    _assert_standard_wav(out_wav)
    assert duration > 0
    mock_post.assert_called_once()
    assert mock_post.call_args.args[0] == "http://localhost:8880/v1/audio/speech"
    assert mock_post.call_args.kwargs["json"]["voice"] == "af_heart"
    assert mock_post.call_args.kwargs["json"]["speed"] == 0.95


def test_kokoro_missing_dependency_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KOKORO_BASE_URL", raising=False)
    provider = KokoroLocalProvider(base_url="")

    with patch("src.providers.tts.importlib.import_module", side_effect=ImportError("no module named kokoro")):
        with pytest.raises(RuntimeError, match="KOKORO_BASE_URL"):
            provider.synthesize("Test.", "af_heart", tmp_path / "out.wav")


# --- ElevenLabsProvider & validations ---


def test_elevenlabs_stub_requires_api_key_and_raises_not_implemented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    provider_no_key = ElevenLabsProvider(api_key="")
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        provider_no_key.synthesize("Hello.", "voice_id", tmp_path / "el.wav")

    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-test")
    provider = ElevenLabsProvider()
    assert provider.api_key == "sk-test"
    with pytest.raises(NotImplementedError):
        provider.synthesize("Hello.", "voice_id", tmp_path / "el.wav")


def test_synthesize_argument_validation(tmp_path: Path) -> None:
    provider = EdgeTTSProvider()
    with pytest.raises(ValueError, match="vacío"):
        provider.synthesize("   ", "en-US-AriaNeural", tmp_path / "x.wav")
    with pytest.raises(ValueError, match="voice"):
        provider.synthesize("Hello.", "  ", tmp_path / "x.wav")
    with pytest.raises(ValueError, match="speed"):
        provider.synthesize("Hello.", "en-US-AriaNeural", tmp_path / "x.wav", speed=0.25)
    with pytest.raises(ValueError, match="speed"):
        provider.synthesize("Hello.", "en-US-AriaNeural", tmp_path / "x.wav", speed=4.1)
