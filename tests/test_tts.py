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
    KOKORO_MODEL_FILENAME,
    KOKORO_VOICES_FILENAME,
    TTS_CHANNELS,
    TTS_SAMPLE_RATE,
    EdgeTTSProvider,
    ElevenLabsProvider,
    KokoroLocalProvider,
    KokoroTTSProvider,
    TTSSynthesisResult,
    build_tts_provider,
    resolve_kokoro_lang,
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


def test_split_text_joins_single_newlines_and_respects_paragraphs() -> None:
    text = "The origin of each\nherb was recorded.\n\nSecond paragraph\ncontinues here."
    chunks = split_text_for_tts(text, max_chars=45)
    assert chunks == [
        "The origin of each herb was recorded.",
        "Second paragraph continues here.",
    ]


def test_split_text_never_cuts_mid_clause_even_when_over_max_chars() -> None:
    text = "En la casa vieja, cerca del río, cuando cayó la lluvia, nadie dijo una palabra."
    chunks = split_text_for_tts(text, max_chars=35)
    assert chunks == [text]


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
        patch("src.providers.tts.time") as mock_time,  # solo el del módulo: `subprocess` también usa time.sleep
    ):
        provider = EdgeTTSProvider(max_retries=3, retry_base_delay_sec=2.0, chunk_delay_sec=0.5)
        out_wav = tmp_path / "retry_ok.wav"
        duration = provider.synthesize("Prueba con reintento.", "es-AR-ElenaNeural", out_wav)

    _assert_standard_wav(out_wav)
    assert duration > 0
    assert attempts == 3
    assert [call.args[0] for call in mock_time.sleep.call_args_list] == [2.0, 4.0]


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


# --- KokoroTTSProvider (kokoro-onnx) & factory ---


def test_resolve_kokoro_lang_mapping() -> None:
    assert resolve_kokoro_lang("en") == "en-us"
    assert resolve_kokoro_lang("en-US") == "en-us"
    assert resolve_kokoro_lang("en-GB") == "en-gb"
    assert resolve_kokoro_lang("es") == "es"
    assert resolve_kokoro_lang("es-AR") == "es"
    assert resolve_kokoro_lang("es_MX") == "es"
    assert resolve_kokoro_lang(None) == "en-us"


def test_build_tts_provider_factory() -> None:
    kokoro_en = build_tts_provider("kokoro", language="en")
    assert isinstance(kokoro_en, KokoroTTSProvider)
    assert kokoro_en.lang == "en-us"

    kokoro_es = build_tts_provider("kokoro", language="es")
    assert isinstance(kokoro_es, KokoroTTSProvider)
    assert kokoro_es.lang == "es"

    assert isinstance(build_tts_provider("edge"), EdgeTTSProvider)
    assert isinstance(build_tts_provider("kokoro_local"), KokoroLocalProvider)
    assert isinstance(build_tts_provider("elevenlabs"), ElevenLabsProvider)

    with pytest.raises(ValueError, match="no soportado"):
        build_tts_provider("unknown_provider")


def test_kokoro_onnx_auto_downloads_and_caches_model_files(tmp_path: Path) -> None:
    cache_dir = tmp_path / "kokoro_cache"
    downloaded_urls: list[str] = []

    class FakeStreamResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __enter__(self) -> FakeStreamResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 1024):
            yield self._payload

    def fake_stream(method: str, url: str, **kwargs: object) -> FakeStreamResponse:
        assert method == "GET"
        downloaded_urls.append(url)
        return FakeStreamResponse(b"fake-model-bytes")

    provider = KokoroTTSProvider(language="en", cache_dir=cache_dir)

    with patch("src.providers.tts.httpx.stream", side_effect=fake_stream):
        model_path, voices_path = provider.ensure_model_files()
        assert model_path == cache_dir / KOKORO_MODEL_FILENAME
        assert voices_path == cache_dir / KOKORO_VOICES_FILENAME
        assert model_path.read_bytes() == b"fake-model-bytes"
        assert voices_path.read_bytes() == b"fake-model-bytes"
        assert len(downloaded_urls) == 2

        # Segunda llamada: debe reutilizar caché sin volver a descargar
        model_path_2, voices_path_2 = provider.ensure_model_files()
        assert (model_path_2, voices_path_2) == (model_path, voices_path)
        assert len(downloaded_urls) == 2


def test_kokoro_onnx_synthesize_chunks_concat_wav_duration_ms_and_zero_cost(tmp_path: Path) -> None:
    import numpy as np

    cache_dir = tmp_path / "kokoro_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (cache_dir / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    create_calls: list[dict[str, object]] = []
    init_calls: list[tuple[str, str]] = []

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            init_calls.append((model_path, voices_path))

        def create(
            self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us"
        ) -> tuple[np.ndarray, int]:
            create_calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
            # 0.25s de onda sinusoidal a 24 kHz por chunk (6000 muestras)
            n_samples = TTS_SAMPLE_RATE // 4
            t = np.arange(n_samples, dtype=np.float32) / TTS_SAMPLE_RATE
            samples = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
            return samples, TTS_SAMPLE_RATE

    fake_kokoro_mod = SimpleNamespace(Kokoro=FakeKokoro)

    with patch.dict(sys.modules, {"kokoro_onnx": fake_kokoro_mod}):
        provider = KokoroTTSProvider(language="en", cache_dir=cache_dir, max_chars=30)
        out_wav = tmp_path / "kokoro_multi.wav"
        result = provider.synthesize_with_metadata(
            "First short sentence. Second short sentence.",
            "am_michael",
            out_wav,
            speed=1.05,
        )

        assert isinstance(result, TTSSynthesisResult)
        _assert_standard_wav(out_wav)
        assert len(init_calls) == 1
        assert len(create_calls) == 2
        assert all(c["voice"] == "am_michael" for c in create_calls)
        assert all(c["speed"] == 1.05 for c in create_calls)
        assert all(c["lang"] == "en-us" for c in create_calls)
        # 2 chunks * 250ms = 500ms exactos
        assert result.duration_ms == 500
        assert result.cost_usd == 0.0
        assert provider.last_duration_ms == 500
        assert provider.last_cost_usd == 0.0

        # Verificar compatibilidad de synthesize() -> duración en segundos y reutilización del engine
        out_wav_2 = tmp_path / "kokoro_single.wav"
        dur_sec = provider.synthesize("Short line.", "af_heart", out_wav_2, speed=0.9)
        _assert_standard_wav(out_wav_2)
        assert dur_sec == pytest.approx(0.25, abs=0.002)
        assert len(init_calls) == 1  # Engine cacheado, no se reinicializó


def test_kokoro_onnx_spanish_language_and_resample_fallback(tmp_path: Path) -> None:
    import numpy as np

    cache_dir = tmp_path / "kokoro_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (cache_dir / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    seen_langs: list[str] = []

    class FakeKokoroAltRate:
        def __init__(self, model_path: str, voices_path: str) -> None:
            pass

        def create(
            self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us"
        ) -> tuple[np.ndarray, int]:
            seen_langs.append(lang)
            # Devuelve 22050 Hz para verificar normalización vía FFmpeg a 24 kHz mono pcm_s16le
            sr = 22050
            n_samples = sr // 5  # 200ms
            samples = np.zeros(n_samples, dtype=np.float32)
            return samples, sr

    fake_kokoro_mod = SimpleNamespace(Kokoro=FakeKokoroAltRate)

    with patch.dict(sys.modules, {"kokoro_onnx": fake_kokoro_mod}):
        provider = KokoroTTSProvider(language="es", cache_dir=cache_dir)
        out_wav = tmp_path / "kokoro_es.wav"
        result = provider.synthesize_with_metadata("Hola desde Kokoro.", "em_alex", out_wav)

    _assert_standard_wav(out_wav)
    assert seen_langs == ["es"]
    assert 180 <= result.duration_ms <= 220
    assert result.cost_usd == 0.0


def test_kokoro_onnx_missing_dependency_raises_clear_error(tmp_path: Path) -> None:
    provider = KokoroTTSProvider(language="en", cache_dir=tmp_path / "cache")

    def fake_import(name: str):
        if name == "kokoro_onnx":
            raise ImportError("No module named 'kokoro_onnx'")
        return __import__(name)

    with patch("src.providers.tts.importlib.import_module", side_effect=fake_import):
        with pytest.raises(RuntimeError, match="kokoro-onnx"):
            provider.synthesize("Hello.", "am_michael", tmp_path / "out.wav")


def test_kokoro_voice_blending_presets_and_custom_spec(tmp_path: Path) -> None:
    import numpy as np

    from src.providers.tts import KOKORO_VOICE_PRESETS, parse_kokoro_voice_blend

    cache_dir = tmp_path / "kokoro_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (cache_dir / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    base_styles = {
        "am_onyx": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "am_michael": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "bm_george": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "bm_daniel": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "bm_lewis": np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
    }
    style_calls: list[str] = []
    create_calls: list[dict[str, object]] = []

    class FakeBlendedKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            pass

        def get_voice_style(self, name: str) -> np.ndarray:
            style_calls.append(name)
            return base_styles[name]

        def create(
            self, text: str, voice: object, speed: float = 1.0, lang: str = "en-us"
        ) -> tuple[np.ndarray, int]:
            create_calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
            samples = np.zeros(TTS_SAMPLE_RATE // 5, dtype=np.float32)
            return samples, TTS_SAMPLE_RATE

    fake_kokoro_mod = SimpleNamespace(Kokoro=FakeBlendedKokoro)

    with patch.dict(sys.modules, {"kokoro_onnx": fake_kokoro_mod}):
        provider = KokoroTTSProvider(language="en", cache_dir=cache_dir)

        # 1. edge_like_doc_us: 0.60 * am_onyx + 0.40 * am_michael (en-us)
        out_us = tmp_path / "doc_us.wav"
        provider.synthesize("First test.", "edge_like_doc_us", out_us, speed=KOKORO_VOICE_PRESETS["edge_like_doc_us"].default_speed)
        _assert_standard_wav(out_us)
        assert isinstance(create_calls[-1]["voice"], np.ndarray)
        np.testing.assert_allclose(
            create_calls[-1]["voice"],
            np.array([0.60, 0.40, 0.0, 0.0], dtype=np.float32),
            atol=1e-6,
        )
        assert create_calls[-1]["lang"] == "en-us"
        assert create_calls[-1]["speed"] == pytest.approx(0.94)

        # 2. edge_like_doc_uk: 0.65 * bm_george + 0.35 * bm_daniel (en-gb)
        out_uk = tmp_path / "doc_uk.wav"
        provider.synthesize("Second test.", "edge_like_doc_uk", out_uk, speed=0.93)
        _assert_standard_wav(out_uk)
        np.testing.assert_allclose(
            create_calls[-1]["voice"],
            np.array([0.0, 0.0, 0.65, 0.35], dtype=np.float32),
            atol=1e-6,
        )
        assert create_calls[-1]["lang"] == "en-gb"

        # 3. edge_like_calm: 0.55 * am_michael + 0.45 * bm_lewis (en-us)
        out_calm = tmp_path / "calm.wav"
        provider.synthesize("Third test.", "edge_like_calm", out_calm, speed=0.90)
        _assert_standard_wav(out_calm)
        expected_calm = 0.55 * base_styles["am_michael"] + 0.45 * base_styles["bm_lewis"]
        np.testing.assert_allclose(create_calls[-1]["voice"], expected_calm, atol=1e-6)
        assert create_calls[-1]["lang"] == "en-us"

        # 4. Inline blend expression
        out_custom = tmp_path / "custom_blend.wav"
        provider.synthesize("Custom blend.", "blend:am_onyx=0.7,am_michael=0.3", out_custom, speed=0.95)
        np.testing.assert_allclose(
            create_calls[-1]["voice"],
            np.array([0.70, 0.30, 0.0, 0.0], dtype=np.float32),
            atol=1e-6,
        )

    assert parse_kokoro_voice_blend("am_michael") is None
    with pytest.raises(ValueError, match="al menos 2 voces"):
        parse_kokoro_voice_blend("blend:am_onyx=1.0")


def test_edge_tts_fallback_to_kokoro_on_network_and_rate_limit_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from src.providers.tts import resolve_kokoro_fallback_for_edge_voice

    assert resolve_kokoro_fallback_for_edge_voice("en-US-ChristopherNeural") == ("edge_like_doc_us", 0.94)
    assert resolve_kokoro_fallback_for_edge_voice("en-GB-RyanNeural") == ("edge_like_doc_uk", 0.93)
    assert resolve_kokoro_fallback_for_edge_voice("en-US-AndrewNeural") == ("edge_like_calm", 0.90)

    fallback_calls: list[dict[str, object]] = []
    wav_payload = _make_sine_wav_bytes(duration_sec=0.25, sample_rate=TTS_SAMPLE_RATE, channels=1)

    class FakeKokoroFallback(KokoroTTSProvider):
        def synthesize(
            self, text: str, voice: str, output_wav: Path, speed: float = 1.0
        ) -> float:
            fallback_calls.append({"text": text, "voice": voice, "speed": speed})
            Path(output_wav).write_bytes(wav_payload)
            return 0.25

    class RateLimitedCommunicate:
        def __init__(self, text: str, voice: str, rate: str) -> None:
            pass

        async def save(self, filename: str) -> None:
            raise RuntimeError("HTTP 429 Too Many Requests: rate limit exceeded")

    fake_edge_mod = SimpleNamespace(Communicate=RateLimitedCommunicate)
    provider = EdgeTTSProvider(
        language="en",
        max_retries=1,
        retry_base_delay_sec=0.0,
        fallback_to_kokoro=True,
        kokoro_fallback=FakeKokoroFallback(language="en"),
    )
    provider._logger = logging.getLogger("test_edge_fallback")
    provider._logger.propagate = True

    with (
        patch.dict(sys.modules, {"edge_tts": fake_edge_mod}),
        caplog.at_level(logging.WARNING, logger="test_edge_fallback"),
    ):
        out_wav = tmp_path / "fallback.wav"
        dur = provider.synthesize("A calm documentary line.", "en-GB-RyanNeural", out_wav, speed=1.0)

    _assert_standard_wav(out_wav)
    assert dur == pytest.approx(0.25)
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["voice"] == "edge_like_doc_uk"
    assert fallback_calls[0]["speed"] == pytest.approx(0.93)
    assert any("fallback automático a Kokoro ONNX" in rec.message for rec in caplog.records)


def test_curated_kokoro_blended_presets_validated_against_voices_bin(tmp_path: Path) -> None:
    import numpy as np

    from src.providers.tts import get_curated_tts_voices

    # Cuando faltan voces componentes, los presets afectados se filtran
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    with (partial_dir / KOKORO_VOICES_FILENAME).open("wb") as fh:
        np.savez(
            fh,
            am_onyx=np.zeros((1, 256), dtype=np.float32),
            am_michael=np.zeros((1, 256), dtype=np.float32),
        )
    partial_ids = [v["id"] for v in get_curated_tts_voices(provider="kokoro", language="en", kokoro_cache_dir=partial_dir)]
    assert "edge_like_doc_us" in partial_ids
    assert "edge_like_doc_uk" not in partial_ids
    assert "edge_like_calm" not in partial_ids

    # Cuando están todas las voces componentes, aparecen los 3 presets
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    with (full_dir / KOKORO_VOICES_FILENAME).open("wb") as fh:
        np.savez(
            fh,
            am_onyx=np.zeros((1, 256), dtype=np.float32),
            am_michael=np.zeros((1, 256), dtype=np.float32),
            bm_george=np.zeros((1, 256), dtype=np.float32),
            bm_daniel=np.zeros((1, 256), dtype=np.float32),
            bm_lewis=np.zeros((1, 256), dtype=np.float32),
        )
    full_ids = [v["id"] for v in get_curated_tts_voices(provider="kokoro", language="en", kokoro_cache_dir=full_dir)]
    assert {"edge_like_doc_us", "edge_like_doc_uk", "edge_like_calm"}.issubset(set(full_ids))


def test_kokoro_float32_headroom_scales_1_15_peaks_before_int16_without_clipping(tmp_path: Path) -> None:
    import numpy as np

    from src.media_qa_gate import measure_wav_clipping_details
    from src.providers.tts import normalize_float32_audio_headroom

    # Array float32 con picos de 1.15 en 5 muestras consecutivas
    n_samples = TTS_SAMPLE_RATE // 2
    t = np.arange(n_samples, dtype=np.float32) / TTS_SAMPLE_RATE
    raw = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    raw[1000:1005] = np.float32(1.15)

    scaled = normalize_float32_audio_headroom(raw)
    assert float(np.max(np.abs(scaled))) <= 0.841

    # Verificar end-to-end en KokoroTTSProvider al escribir PCM_16
    cache_dir = tmp_path / "kokoro_headroom"
    cache_dir.mkdir(parents=True)
    (cache_dir / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (cache_dir / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    class FakeHotKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            pass

        def create(self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us"):
            return raw.copy(), TTS_SAMPLE_RATE

    with patch.dict(sys.modules, {"kokoro_onnx": SimpleNamespace(Kokoro=FakeHotKokoro)}):
        provider = KokoroTTSProvider(language="en", cache_dir=cache_dir)
        out_wav = tmp_path / "scene_001.wav"
        provider.synthesize_with_metadata("Hot peak test sentence.", "am_michael", out_wav)

    _assert_standard_wav(out_wav)
    _, peak_dbfs, _, max_consec_clipped, clipped_ratio = measure_wav_clipping_details(out_wav)
    assert peak_dbfs <= -1.4
    assert max_consec_clipped == 0
    assert clipped_ratio == 0.0


def test_edge_tts_decode_ffmpeg_filter_uses_level_disabled(tmp_path: Path) -> None:
    from src.providers.tts import TTS_DECODE_HEADROOM_FILTER

    wav_payload = _make_sine_wav_bytes(duration_sec=0.2, sample_rate=44100, channels=2)
    seen_cmds: list[list[str]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, rate: str) -> None:
            pass

        async def save(self, filename: str) -> None:
            Path(filename).write_bytes(wav_payload)

    from src.utils import run_cmd as real_run_cmd

    def _spy_run_cmd(cmd: list[str], **kwargs):
        seen_cmds.append(list(cmd))
        return real_run_cmd(cmd, **kwargs)

    with (
        patch.dict(sys.modules, {"edge_tts": SimpleNamespace(Communicate=FakeCommunicate)}),
        patch("src.providers.tts.run_cmd", side_effect=_spy_run_cmd),
    ):
        provider = EdgeTTSProvider(max_chars=350)
        out_wav = tmp_path / "edge_headroom.wav"
        provider.synthesize("Testing decode headroom.", "en-US-ChristopherNeural", out_wav)

    _assert_standard_wav(out_wav)
    ffmpeg_cmds = [cmd for cmd in seen_cmds if cmd and cmd[0] == "ffmpeg"]
    assert ffmpeg_cmds, "Debe invocar ffmpeg para decodificar la salida de EdgeTTS"
    af_args = [cmd[cmd.index("-af") + 1] for cmd in ffmpeg_cmds if "-af" in cmd]
    assert any(
        "volume=-1.5dB" in af and "alimiter=limit=0.841:level=disabled" in af
        for af in af_args
    ), f"No se encontró el filtro esperado ({TTS_DECODE_HEADROOM_FILTER}) en {af_args}"
