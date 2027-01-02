"""Tests de robustez para sanitizador pre-TTS español, EdgeTTS, Kokoro ONNX y sincronización de `stage_status.json`."""

from __future__ import annotations

import importlib
import logging
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.audio_master import segment_narration_for_pauses, synthesize_script_scenes
from src.checkpoints import load_stage_status, record_stage_status
from src.models import (
    AudioConfig,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptDocument,
    SourceConfig,
    TimestampsDocument,
    TTSConfig,
    VisualConfig,
    WordTimestamp,
    save_json_model,
)
from src.providers.tts import (
    DEFAULT_EDGE_MAX_CHARS,
    DEFAULT_KOKORO_MAX_CHARS,
    TTS_CHANNELS,
    TTS_SAMPLE_RATE,
    EdgeTTSProvider,
    KokoroTTSProvider,
    TTSProvider,
    resolve_edge_alternate_voice,
    split_text_for_tts,
)
from src.tts_text_normalizer import (
    PreTTSSanitizationError,
    count_alnum_chars,
    normalize_text_for_tts,
    sanitize_pre_tts_text,
)

stage_script = importlib.import_module("src.stages.01_script")
stage_audio = importlib.import_module("src.stages.02_audio")


def _make_sine_wav_bytes(duration_sec: float = 0.25, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    import io

    buf = io.BytesIO()
    n_frames = int(sample_rate * duration_sec)
    frames = bytearray()
    for i in range(n_frames):
        val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        frames.extend(struct.pack("<h", val))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _spanish_long_scene_text() -> str:
    """Escena real en español de 200+ palabras con tildes, ñ, ¿...?, ¡...!, $500, &, <>, guiones e invisibles."""
    return (
        "Al día siguiente, revisé mi correo electrónico y ahí estaba —el PDF del contrato de alquiler— "
        "que mi suegra María había enviado por $500 mensuales. ¿En serio creía que iba a quedarme callado "
        "después de semejante humillación? ¡No me pude creer ni siquiera eso! Carlos & yo revisamos cada "
        "cláusula con lupa: había penalidades ocultas <confidencial> y un cargo extra de $500 por supuesto "
        "mantenimiento que jamás existió.\x07\x0b\u2060\n\n"
        "Esa misma mañana le envié una captura de pantalla por WhatsApp a mi hermano Carlos —quien todavía "
        "no salía de su asombro— preguntándole si conocía algún abogado especialista en temas de vivienda. "
        "¡Qué vergüenza pasó toda la familia durante aquella cena del sábado! Nadie entendía por qué una "
        "señora mayor actuaría con tanta saña frente a sus propios nietos, burlándose de cada plato servido "
        "en la mesa y presumiendo de un departamento que ni siquiera pagaba puntualmente.\u2060\n\n"
        "Anoche estuve ordenando todos los comprobantes bancarios, recibos de transferencia y capturas de "
        "conversaciones en una carpeta llamada Evidencia. ¿Sabes qué fue lo más irónico de toda esta situación? "
        "Que mientras ella gritaba en el pasillo exigiendo $500 adicionales sin ningún respaldo legal, mi banco "
        "ya había confirmado la cancelación del débito automático. ¡Cada acción tiene consecuencias reales y "
        "esta vez la lección le iba a costar mucho más que una simple disculpa frente a todos los vecinos del "
        "edificio! Al final respiré profundo, apagué la pantalla del teléfono y por primera vez en muchos meses "
        "sentí una paz absoluta sabiendo que no volvería a permitir ese abuso nunca más."
    )


# ---------------------------------------------------------------------------
# 1. Sanitizador pre-TTS y chunker español (EdgeTTS + Kokoro ONNX)
# ---------------------------------------------------------------------------


def test_spanish_pre_tts_sanitize_and_chunkers_preserve_utf8_and_strip_ssml_invisibles() -> None:
    raw = _spanish_long_scene_text()
    assert len(raw.split()) >= 200

    sanitized = sanitize_pre_tts_text(raw, language="es", strict=True)
    # Preserva español UTF-8
    for expected in ("día", "electrónico", "ñ", "¿En serio", "¡No me pude", "500 dólares", "Carlos y yo"):
        assert expected in sanitized
    # Limpia caracteres que rompen SSML e invisibles Unicode
    for forbidden in ("&", "<", ">", "\x07", "\x0b", "\u2060"):
        assert forbidden not in sanitized

    # Segmentación por pausas no produce fragmentos vacíos ni ghost segments por \u2060
    segments = segment_narration_for_pauses(raw, pacing_profile="archive_documentary", seed_key="scene_8")
    assert len(segments) >= 5
    for seg_text, _pause_ms in segments:
        assert seg_text.strip()
        assert "\u2060" not in seg_text
        assert count_alnum_chars(seg_text) > 0

    # Chunker de EdgeTTS (máx. ~900 chars) y Kokoro ONNX (máx. ~450 chars)
    normalized = normalize_text_for_tts(raw, language="es")
    edge_chunks = split_text_for_tts(normalized, max_chars=DEFAULT_EDGE_MAX_CHARS, split_long_sentences=True)
    kokoro_chunks = split_text_for_tts(normalized, max_chars=DEFAULT_KOKORO_MAX_CHARS, split_long_sentences=True)

    assert edge_chunks and all(0 < len(c) <= DEFAULT_EDGE_MAX_CHARS for c in edge_chunks)
    assert kokoro_chunks and all(0 < len(c) <= DEFAULT_KOKORO_MAX_CHARS for c in kokoro_chunks)
    assert all(count_alnum_chars(c) > 0 for c in edge_chunks)
    assert all(count_alnum_chars(c) > 0 for c in kokoro_chunks)
    # Ninguna oración con ¿ / ¡ / tildes fue descartada
    joined_kokoro = " ".join(kokoro_chunks)
    assert "¿En serio" in joined_kokoro
    assert "¡No me pude" in joined_kokoro
    assert "saña" in joined_kokoro


def test_scene_8_word_joiner_regression_never_creates_empty_segment() -> None:
    """Regresión exacta de job 20261230_004 Escena 8: `sollozando. \\u2060\\n\\nAnoche...`."""
    text = (
        "Luego me envió una foto: María abrazando la puerta del departamento, sollozando. \u2060\n\n"
        "Anoche había estado revisando los detalles de las transferencias bancarias."
    )
    segments = segment_narration_for_pauses(text, pacing_profile="archive_documentary", seed_key="scene_8")
    assert len(segments) == 2
    assert all("\u2060" not in seg for seg, _ in segments)
    assert all(count_alnum_chars(seg) >= 10 for seg, _ in segments)


def test_synthesize_script_scenes_logs_scene_id_original_and_sanitized_on_too_short(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class _DummyTTS(TTSProvider):
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
            raise AssertionError("No debería invocarse TTS para una escena con < 3 caracteres alfanuméricos")

    bad_scene = Scene(
        scene_id=8,
        narration_text="[pausa] \u2060 !! ",
        visual_prompt="dark room",
        mood="tense",
        pause_after_ms=400,
    )
    logger = logging.getLogger("test_empty_scene_log")
    logger.propagate = True

    with caplog.at_level(logging.ERROR, logger="test_empty_scene_log"):
        with pytest.raises(PreTTSSanitizationError, match="Escena 8"):
            synthesize_script_scenes(
                [bad_scene],
                _DummyTTS(),
                "es-CO-GonzaloNeural",
                tmp_path / "clips",
                pacing_profile="archive_documentary",
                logger=logger,
            )

    error_msgs = [rec.message for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert any("Escena 8" in m and "original=" in m and "sanitizado=" in m for m in error_msgs)


# ---------------------------------------------------------------------------
# 2 & 3. EdgeTTS voz alternativa + logging detallado + fallback Kokoro ES
# ---------------------------------------------------------------------------


def test_edge_tts_tries_alternate_spanish_voice_before_kokoro_and_logs_context(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    wav_payload = _make_sine_wav_bytes(duration_sec=0.2)
    attempted_voices: list[str] = []
    kokoro_called = False

    class FakeNoAudio(Exception):
        pass

    class AltSucceedsCommunicate:
        def __init__(self, text: str, voice: str, rate: str, **kwargs: object) -> None:
            self.voice = voice
            attempted_voices.append(voice)

        async def save(self, filename: str) -> None:
            if self.voice == "es-CO-GonzaloNeural":
                raise FakeNoAudio("No audio was received")
            Path(filename).write_bytes(wav_payload)

    class _FailIfCalledKokoro(KokoroTTSProvider):
        def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
            nonlocal kokoro_called
            kokoro_called = True
            return 0.2

    assert resolve_edge_alternate_voice("es-CO-GonzaloNeural", language="es") == "es-MX-JorgeNeural"

    fake_edge = SimpleNamespace(
        Communicate=AltSucceedsCommunicate,
        exceptions=SimpleNamespace(NoAudioReceived=FakeNoAudio),
    )
    provider = EdgeTTSProvider(
        language="es",
        max_retries=1,
        retry_base_delay_sec=0.0,
        chunk_delay_sec=0.0,
        fallback_to_kokoro=True,
        kokoro_fallback=_FailIfCalledKokoro(language="es"),
    )
    provider._current_scene_id = 8
    provider._logger = logging.getLogger("test_edge_alt_es")
    provider._logger.propagate = True

    with (
        patch.dict(sys.modules, {"edge_tts": fake_edge}),
        caplog.at_level(logging.WARNING, logger="test_edge_alt_es"),
    ):
        out_wav = tmp_path / "alt_ok.wav"
        dur = provider.synthesize(
            "¿En serio creías que no iba a revisar el contrato de $500? ¡Qué error!",
            "es-CO-GonzaloNeural",
            out_wav,
            speed=1.02,
        )

    assert dur > 0
    assert out_wav.is_file()
    assert not kokoro_called
    assert "es-CO-GonzaloNeural" in attempted_voices
    assert "es-MX-JorgeNeural" in attempted_voices
    assert any(
        "scene_id=8" in rec.message and "chunk_idx=0/1" in rec.message and "preview=" in rec.message
        for rec in caplog.records
    )


def test_edge_tts_fallback_to_kokoro_spanish_passes_lang_es_and_chunks_safely(
    tmp_path: Path,
) -> None:
    kokoro_calls: list[dict[str, object]] = []

    class FakeNoAudio(Exception):
        pass

    class AlwaysFailsCommunicate:
        def __init__(self, text: str, voice: str, rate: str, **kwargs: object) -> None:
            pass

        async def save(self, filename: str) -> None:
            raise FakeNoAudio("No audio was received")

    class FakeKokoroEngine:
        def create(self, text: str, voice: object, speed: float, lang: str):
            kokoro_calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
            return np.zeros(2400, dtype=np.float32), TTS_SAMPLE_RATE

    kokoro_fb = KokoroTTSProvider(language="es", cache_dir=tmp_path / "kokoro_cache")
    kokoro_fb._kokoro = FakeKokoroEngine()

    fake_edge = SimpleNamespace(
        Communicate=AlwaysFailsCommunicate,
        exceptions=SimpleNamespace(NoAudioReceived=FakeNoAudio),
    )
    provider = EdgeTTSProvider(
        language="es",
        max_retries=0,
        retry_base_delay_sec=0.0,
        chunk_delay_sec=0.0,
        fallback_to_kokoro=True,
        kokoro_fallback=kokoro_fb,
    )
    provider._current_scene_id = 8

    with patch.dict(sys.modules, {"edge_tts": fake_edge}):
        out_wav = tmp_path / "kokoro_es_fb.wav"
        dur = provider.synthesize(_spanish_long_scene_text(), "es-CO-GonzaloNeural", out_wav, speed=1.02)

    assert dur > 0
    assert out_wav.is_file()
    assert len(kokoro_calls) >= 2
    assert all(call["lang"] == "es" for call in kokoro_calls)
    assert all(call["voice"] == "em_alex" for call in kokoro_calls)
    assert all(0 < len(str(call["text"])) <= DEFAULT_KOKORO_MAX_CHARS for call in kokoro_calls)


def test_kokoro_logs_exact_chunk_text_and_underlying_error_on_chunk_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class FailingKokoroEngine:
        def create(self, text: str, voice: object, speed: float, lang: str):
            raise RuntimeError("ONNX phonemizer crashed on token")

    provider = KokoroTTSProvider(language="es", cache_dir=tmp_path / "kokoro_cache")
    provider._kokoro = FailingKokoroEngine()
    provider._current_scene_id = 8
    provider._logger = logging.getLogger("test_kokoro_err")
    provider._logger.propagate = True

    sample = "¿Por qué falló la pronunciación de ñandú?"
    with (
        caplog.at_level(logging.ERROR, logger="test_kokoro_err"),
        pytest.raises(RuntimeError, match="ONNX phonemizer crashed on token"),
    ):
        provider.synthesize(sample, "em_alex", tmp_path / "fail.wav", speed=1.0)

    error_msgs = [rec.message for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert any(
        "scene_id=8" in m and "ñandú" in m and "ONNX phonemizer crashed on token" in m
        for m in error_msgs
    )


# ---------------------------------------------------------------------------
# 4. Sincronización de `stage_status.json` tras fallo previo + `--force`
# ---------------------------------------------------------------------------


def test_script_force_rerun_clears_failed_stage_status_and_allows_audio_to_advance(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261230_999"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    channel_cfg = ChannelConfig(
        channel_id="test_sync_es",
        name="Canal Sync ES",
        channel_mode="confesiones_venganza",
        language="es",
        niche="confesiones_venganza_reddit",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(provider="edge", voice="es-CO-GonzaloNeural", speed=1.0),
        audio=AudioConfig(ambient_track=None, target_lufs=-15.0),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720", burn_subtitles=False),
        packaging=PackagingConfig(thumbnail_template="tpl.html", brand_colors=["#111111"]),
    )

    # 1) Simular corrida previa fallida de `script` en `stage_status.json`
    record_stage_status(
        run_dir,
        job_id=job_id,
        channel_id=channel_cfg.channel_id,
        stage="script",
        status="failed",
        input_hash="old-failed-hash",
        output_files=[],
        error="DETERMINISTIC_QA_GATE_FAILED: fuga histórica previa",
    )

    # Verificar que `audio` rechaza avanzar mientras `script` está failed
    with pytest.raises(RuntimeError, match="no está completada en `stage_status.json`"):
        stage_audio.run_audio_stage(
            job_id,
            channel_cfg=channel_cfg,
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
        )

    # 2) Re-ejecutar `01_script.py` con `--force` simulando un pipeline exitoso
    good_script = ScriptDocument(
        job_id=job_id,
        channel_id=channel_cfg.channel_id,
        title="Mi cuñada intentó humillarme en la cena familiar",
        language="es",
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="La cena",
                narration_text=(
                    "El sábado pasado mi cuñada intentó humillarme delante de toda mi familia "
                    "por el alquiler del departamento. Guardé cada recibo y captura de WhatsApp "
                    "sin decir una sola palabra esa noche."
                ),
                visual_prompt="dark urban apartment night",
                mood="tense",
                pause_after_ms=400,
            ),
            Scene(
                scene_id=2,
                chapter_title="La respuesta",
                narration_text=(
                    "Al día siguiente cancelé la transferencia automática desde la aplicación del banco "
                    "y le envié el comprobante por correo electrónico. Nunca más volvió a meterse en mis asuntos."
                ),
                visual_prompt="phone screen bank transfer night",
                mood="reflective",
                pause_after_ms=0,
            ),
        ],
    )
    fake_source = SimpleNamespace(
        source_type="original",
        source_id="orig_test",
        url=None,
        title=good_script.title,
        raw_text="raw",
        subreddit=None,
        score=None,
        fetched_at="2026-12-30T18:00:00Z",
    )

    def _fake_original_pipeline(**kwargs: object):
        return good_script, fake_source

    with (
        patch.object(stage_script, "_run_original_three_step_pipeline", side_effect=_fake_original_pipeline),
        patch.object(stage_script, "_run_preflight_script_qa", side_effect=lambda script, **kw: script),
    ):
        script_res = stage_script.run_script_stage(
            channel_cfg,
            job_id=job_id,
            test_mode=True,
            force=True,
            runs_dir=runs_dir,
            db_path=db_path,
            llm=SimpleNamespace(),
        )

    assert script_res.script_path.is_file()
    st = load_stage_status(run_dir)
    assert st is not None
    assert "script" in st.stages
    assert st.stages["script"].status == "completed"
    assert st.stages["script"].error is None
    assert st.stages["script"].output_files == ["02_script.json"]

    # 3) Ahora `02_audio.py` debe avanzar sin errores
    class _FakeFastTTS(TTSProvider):
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
            Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
            Path(output_wav).write_bytes(_make_sine_wav_bytes(duration_sec=10.0))
            return 10.0

    def _fake_aligner(voice_clean_path: Path, language: str, *, test_mode: bool = False, output_json: Path | None = None):
        words = []
        cursor = 0
        for sc in good_script.scenes:
            for token in sc.narration_text.split():
                words.append(WordTimestamp(word=token, start_ms=cursor, end_ms=cursor + 250, probability=0.98))
                cursor += 280
        doc = TimestampsDocument(language=language, words=words)
        if output_json is not None:
            save_json_model(doc, output_json)
        return doc

    audio_res = stage_audio.run_audio_stage(
        job_id,
        channel_cfg=channel_cfg,
        test_mode=True,
        runs_dir=runs_dir,
        db_path=db_path,
        tts=_FakeFastTTS(),
        aligner=_fake_aligner,
    )
    assert audio_res.master_audio_path.is_file()
    st_after_audio = load_stage_status(run_dir)
    assert st_after_audio is not None
    assert st_after_audio.stages["script"].status == "completed"
    assert st_after_audio.stages["script"].error is None
    assert st_after_audio.stages["tts"].status == "completed"


def test_spanish_1400_char_paragraph_splits_under_800_for_edge_and_synthesizes_with_kokoro_es(
    tmp_path: Path,
) -> None:
    """Regresión real: párrafo español de ~1400 chars con tildes, ñ, ¿...?, ¡...!, —, $500 y saltos de línea."""
    paragraph_es = (
        "Al día siguiente, revisé mi correo electrónico y ahí estaba —el PDF del contrato de alquiler— "
        "que mi suegra María había enviado exigiendo $500 extra cada mes. ¿En serio creía que me iba a "
        "quedar callado después de semejante humillación frente a toda la familia?\n"
        "¡No me pude creer ni siquiera eso! Mi hermano Carlos y yo revisamos cada cláusula con lupa, "
        "buscando dónde figuraba ese supuesto cargo por mantenimiento que jamás existió en los últimos "
        "cinco años.\n\n"
        "Esa misma mañana le mandé una captura de pantalla por WhatsApp —donde todavía se veía su mensaje "
        "sarcástico sobre la cena del sábado— y le pregunté si recordaba el recibo de $500 que pagué "
        "puntualmente en enero. ¡Qué vergüenza pasó mi mamá cuando ella empezó a gritar en el pasillo "
        "como si el edificio entero le perteneciera! Nadie entendía tanta saña ni ese afán por ridiculizar "
        "a quienes siempre le tendieron la mano en los momentos más difíciles.\n\n"
        "Anoche ordené cada comprobante bancario, transferencia y correo electrónico en una carpeta "
        "llamada Evidencia, sin omitir ni un solo detalle ni una sola fecha. ¿Sabes qué fue lo más irónico "
        "de toda esta historia? Que mientras ella amenazaba con demandas absurdas por $500 inexistentes, "
        "el banco ya había confirmado la cancelación definitiva del débito automático. ¡Cada decisión "
        "tiene consecuencias reales y esta vez la lección le iba a costar mucho más que una disculpa!"
    )
    assert 1300 <= len(paragraph_es) <= 1500
    assert DEFAULT_EDGE_MAX_CHARS == 800

    # 1) EdgeTTSProvider.synthesize (ruta línea ~766): fragmenta automáticamente > 800 chars por oración
    wav_payload = _make_sine_wav_bytes(duration_sec=0.2)
    edge_chunks_sent: list[str] = []

    class RecordingCommunicate:
        def __init__(self, text: str, voice: str, rate: str, **kwargs: object) -> None:
            edge_chunks_sent.append(text)

        async def save(self, filename: str) -> None:
            Path(filename).write_bytes(wav_payload)

    fake_edge = SimpleNamespace(
        Communicate=RecordingCommunicate,
        exceptions=SimpleNamespace(),
    )
    edge_provider = EdgeTTSProvider(
        language="es",
        max_retries=0,
        retry_base_delay_sec=0.0,
        chunk_delay_sec=0.0,
        fallback_to_kokoro=False,
    )
    with patch.dict(sys.modules, {"edge_tts": fake_edge}):
        edge_wav = tmp_path / "edge_1400_es.wav"
        edge_dur = edge_provider.synthesize(paragraph_es, "es-CO-GonzaloNeural", edge_wav, speed=1.0)

    assert edge_dur > 0
    assert edge_wav.is_file()
    assert len(edge_chunks_sent) >= 2
    assert all(0 < len(chunk) <= 800 for chunk in edge_chunks_sent)
    assert all(count_alnum_chars(chunk) > 0 for chunk in edge_chunks_sent)
    joined_edge = " ".join(edge_chunks_sent)
    for expected in ("electrónico", "saña", "¿En serio", "¡No me pude", "quinientos dólares"):
        assert expected in joined_edge

    # 2) KokoroTTSProvider.synthesize_with_metadata (ruta línea ~1270): fuerza lang="es" para em_*/ef_*
    kokoro_calls: list[dict[str, object]] = []

    class FakeKokoroEngine:
        def create(self, text: str, voice: object, speed: float, lang: str):
            kokoro_calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
            return np.zeros(2400, dtype=np.float32), TTS_SAMPLE_RATE

    # Incluso instanciado con language="en" por defecto, em_alex y ef_dora deben usar lang="es"
    kokoro_provider = KokoroTTSProvider(language="en", cache_dir=tmp_path / "kokoro_cache")
    kokoro_provider._kokoro = FakeKokoroEngine()
    kokoro_wav = tmp_path / "kokoro_1400_es.wav"
    kokoro_res = kokoro_provider.synthesize_with_metadata(paragraph_es, "em_alex", kokoro_wav, speed=0.98)

    assert kokoro_res.duration_ms > 0
    assert kokoro_wav.is_file()
    assert len(kokoro_calls) >= 3
    assert all(call["lang"] == "es" for call in kokoro_calls)
    assert all(0 < len(str(call["text"])) <= DEFAULT_KOKORO_MAX_CHARS for call in kokoro_calls)
    assert all(count_alnum_chars(str(call["text"])) > 0 for call in kokoro_calls)

    _, ef_lang = kokoro_provider.resolve_voice_and_lang("ef_dora")
    assert ef_lang == "es"


def test_empty_chunks_logs_full_diagnostics_before_raising_value_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Nunca lanzar ValueError por chunks vacíos sin loguear provider, voice, lang, len, preview y razón."""
    raw_invisible = "\u2060 [pausa] \u200b"

    # 1) EdgeTTSProvider
    fake_edge = SimpleNamespace(Communicate=object, exceptions=SimpleNamespace())
    edge_provider = EdgeTTSProvider(language="es", fallback_to_kokoro=False)
    edge_provider._current_scene_id = 8
    edge_provider._logger = logging.getLogger("test_empty_diag_edge")
    edge_provider._logger.propagate = True

    with (
        patch.dict(sys.modules, {"edge_tts": fake_edge}),
        caplog.at_level(logging.ERROR, logger="test_empty_diag_edge"),
        pytest.raises(ValueError, match="El texto a sintetizar no produjo fragmentos válidos."),
    ):
        edge_provider.synthesize(raw_invisible, "es-CO-GonzaloNeural", tmp_path / "empty_edge.wav")

    edge_logs = [r.message for r in caplog.records if r.name == "test_empty_diag_edge"]
    assert any(
        "provider=edge" in m
        and "voice=es-CO-GonzaloNeural" in m
        and "lang=es" in m
        and f"len(raw_text)={len(raw_invisible)}" in m
        and f"raw_text[:120]={raw_invisible[:120]!r}" in m
        and "reason=" in m
        for m in edge_logs
    )

    # 2) KokoroTTSProvider
    class DummyKokoroEngine:
        def create(self, text: str, voice: object, speed: float, lang: str):
            raise AssertionError("No debe invocar engine.create si chunks quedó vacío")

    kokoro_provider = KokoroTTSProvider(language="es", cache_dir=tmp_path / "kokoro_cache")
    kokoro_provider._kokoro = DummyKokoroEngine()
    kokoro_provider._current_scene_id = 8
    kokoro_provider._logger = logging.getLogger("test_empty_diag_kokoro")
    kokoro_provider._logger.propagate = True

    with (
        caplog.at_level(logging.ERROR, logger="test_empty_diag_kokoro"),
        pytest.raises(ValueError, match="El texto a sintetizar no produjo fragmentos válidos."),
    ):
        kokoro_provider.synthesize_with_metadata(raw_invisible, "em_alex", tmp_path / "empty_kokoro.wav")

    kokoro_logs = [r.message for r in caplog.records if r.name == "test_empty_diag_kokoro"]
    assert any(
        "provider=kokoro" in m
        and "voice=em_alex" in m
        and "lang=es" in m
        and f"len(raw_text)={len(raw_invisible)}" in m
        and f"raw_text[:120]={raw_invisible[:120]!r}" in m
        and "reason=" in m
        for m in kokoro_logs
    )
