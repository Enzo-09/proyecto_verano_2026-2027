"""Voz local y ritmo narrativo de `confesiones_venganza`: schema, chunking, pausas, recorte sin clicks y audición."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from src.audio_master import (
    AUDIOBOOK_CHUNK_FADE_MS,
    AUDIOBOOK_EDGE_PAD_MS,
    TTS_SAMPLE_RATE,
    segment_narration_for_pauses,
    split_sentence_into_chunks,
    synthesize_script_scenes,
    tighten_speech_silences_wav,
)
from src.checkpoints import compute_stage_input_components
from src.models import ChannelConfig, KokoroVoiceConfig, Scene, TTSConfig
from src.providers.tts import (
    KOKORO_MODEL_FILENAME,
    KOKORO_VOICES_FILENAME,
    EdgeTTSProvider,
    KokoroNarratorSettings,
    KokoroTTSProvider,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANNEL_YAML = REPO_ROOT / "channels" / "confesiones_venganza_es.yaml"
stage_audio = importlib.import_module("src.stages.02_audio")

_spec = importlib.util.spec_from_file_location("audition_voice", REPO_ROOT / "scripts" / "audition_voice.py")
assert _spec is not None and _spec.loader is not None
audition = importlib.util.module_from_spec(_spec)
sys.modules["audition_voice"] = audition
_spec.loader.exec_module(audition)


@pytest.fixture(scope="module")
def channel() -> ChannelConfig:
    return load_channel_config(CHANNEL_YAML)[0]


def _segments(text: str, tts: TTSConfig, seed_key: str = "t") -> list[tuple[str, int]]:
    return segment_narration_for_pauses(
        text,
        pacing_profile="audiobook",
        sentence_pause_ms_range=tts.sentence_pause_ms_range,
        paragraph_pause_ms_range=tts.paragraph_pause_ms_range,
        emphasis_pause_ms_range=tts.emphasis_pause_ms_range,
        update_pause_ms_range=tts.update_pause_ms_range,
        chunk_words_range=tts.chunk_words_range,
        seed_key=seed_key,
    )


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


# --- Schema -------------------------------------------------------------------------------------------


def test_channel_yaml_validates_and_uses_requested_ranges(channel: ChannelConfig) -> None:
    tts = channel.tts
    assert tts.sentence_pause_ms_range == (220, 300)
    assert tts.emphasis_pause_ms_range == (380, 480)
    assert tts.paragraph_pause_ms_range == tts.punchline_pause_ms_range == (550, 700)
    assert tts.update_pause_ms_range == (600, 700)
    assert tts.chunk_words_range == (12, 22)
    assert tts.kokoro is not None
    for speed in (tts.speed, tts.kokoro.speed):
        assert 1.0 <= speed <= 1.04
    # Ida y vuelta por JSON, como al guardar `00_job_config.json`
    assert ChannelConfig.model_validate(channel.model_dump(mode="json")) == channel


@pytest.mark.parametrize(
    "bad",
    [
        {"kokoro": {"voice": "em_alex", "timbre": "warm"}},  # campo extra
        {"kokoro": {"speed": 1.06}},  # sin voz
        {"kokoro": {"voice": "em_alex", "voice_blend": {"em_alex": 0.5, "em_santa": 0.5}}},
        {"kokoro": {"voice_blend": {"em_alex": 1.0}}},
        {"kokoro": {"voice_blend": {"em_alex": 0.5, "em_santa": 0}}},
        {"kokoro": {"voice": "em_alex", "pitch_semitones": -9}},
        {"chunk_words_range": [22, 12]},
        {"emphasis_pause_ms_range": [420, 320]},
        {"dialogue_speed_factor": 0.5},
    ],
)
def test_schema_rejects_invalid_values(bad: dict) -> None:
    with pytest.raises(ValidationError):
        TTSConfig.model_validate({"voice": "es-MX-JorgeNeural", **bad})


def test_local_voice_applies_only_when_kokoro_has_no_explicit_voice(channel: ChannelConfig) -> None:
    spec = "blend:em_alex=0.65,im_nicola=0.35"
    assert channel.tts.effective_voice == channel.tts.voice == "es-MX-JorgeNeural"
    local = channel.tts.model_copy(update={"provider": "kokoro"})
    assert (local.effective_voice, local.effective_speed) == (spec, 1.03)
    picked = local.model_copy(update={"voice": "em_santa"})  # elegida a mano en el Studio
    assert (picked.effective_voice, picked.effective_speed) == ("em_santa", 1.0)


def test_new_fields_do_not_invalidate_existing_jobs(tmp_path: Path, channel: ChannelConfig) -> None:
    def _hash(tts: TTSConfig) -> str:
        cfg = channel.model_copy(update={"tts": tts})
        return compute_stage_input_components("tts", tmp_path, cfg)["config.tts"]

    legacy = {"provider": "edge", "voice": "es-MX-JorgeNeural", "speed": 1.05, "pitch": None, "voice_pool": [],
              "voice_rotation": "fixed", "pacing_profile": "audiobook", "sentence_pause_ms_range": [250, 250],
              "paragraph_pause_ms_range": [500, 500], "scene_pause_ms_range": [500, 600],
              "pronunciation_overrides": {}}  # fmt: skip
    from src.checkpoints import _sha256_json

    old = TTSConfig.model_validate(legacy)
    assert _hash(old) == _sha256_json(legacy)
    assert _hash(old.model_copy(update={"dialogue_speed_factor": 0.97})) != _hash(old)


# --- Chunking -----------------------------------------------------------------------------------------

LONG = (
    "Estaba presentando los resultados del último trimestre frente a todo el equipo, con los números cerrados y los "
    "clientes contentos, cuando mi jefe me interrumpió para decirme que ya tenía a otra persona lista para mi puesto."
)


def test_long_sentence_splits_at_natural_breaks_without_changing_words() -> None:
    chunks = split_sentence_into_chunks(LONG, (12, 22))
    assert len(chunks) >= 2
    assert all(12 <= len(text.split()) <= 22 for text, _ in chunks)
    assert _words(" ".join(text for text, _ in chunks)) == _words(LONG)
    assert [cut for _, cut in chunks][-1] == "end"
    assert all(text.endswith(",") for text, _ in chunks[:-1])


def test_split_keeps_short_sentences_names_and_conjunctions_together() -> None:
    assert split_sentence_into_chunks("No dijo nada.", (12, 22)) == [("No dijo nada.", "end")]
    no_break = " ".join(["palabra"] * 30) + "."
    assert split_sentence_into_chunks(no_break, (12, 22)) == [(no_break, "end")]
    text = (
        "Me llamaron los dueños de Sánchez y Asociados después de varias semanas de silencio y, en la reunión del "
        "lunes, me ofrecieron el doble de lo que ganaba antes."
    )
    chunks = [chunk for chunk, _ in split_sentence_into_chunks(text, (12, 22))]
    assert any("Sánchez y Asociados" in chunk for chunk in chunks)
    assert not any(re.search(r"\b(y|que|pero),?$", chunk) for chunk in chunks)


def test_chunking_keeps_lexical_parity_on_a_full_scene(channel: ChannelConfig) -> None:
    text = f'{LONG}\n\n"¿Dónde estás? Necesito hablar contigo", dijo. Le corté.\n\nActualización: me llamó llorando.'
    spoken = " ".join(chunk for chunk, _ in _segments(text, channel.tts))
    assert _words(spoken) == _words(text)


# --- Pausas -------------------------------------------------------------------------------------------


def _pause_after(text: str, fragment: str, tts: TTSConfig) -> int:
    return next(pause for chunk, pause in _segments(text, tts) if chunk.endswith(fragment))


def test_pauses_depend_on_narrative_role(channel: ChannelConfig) -> None:
    text = (
        "Abrí la puerta. Ella estaba sentada. "
        '"No voy a firmar", me dijo. "Entonces hablamos con la abogada", le contesté. Cerré la carpeta. '
        "Pero entonces sonó el teléfono. Era su hermana.\n\n"
        "Dejé las llaves sobre la mesa.\n\n"
        "Actualización: me llamó tres semanas después."
    )
    normal, emphasis, paragraph = range(220, 301), range(380, 481), range(550, 701)
    for fragment, expected in {
        "Abrí la puerta.": normal,
        "Ella estaba sentada.": emphasis,  # entra al diálogo
        "me dijo.": normal,  # entre réplicas
        "le contesté.": emphasis,  # sale del diálogo
        "Cerré la carpeta.": emphasis,  # antes del giro
        "sonó el teléfono.": emphasis,  # después del giro
        "Era su hermana.": paragraph,
        "sobre la mesa.": paragraph,  # antes de la Actualización
    }.items():
        assert _pause_after(text, fragment, channel.tts) in expected, fragment


def test_quoted_word_is_not_dialogue_and_open_quote_keeps_normal_pause(channel: ChannelConfig) -> None:
    irony = 'Recordaba las llamadas "urgentes" con la consultora. Nadie preguntó nada.'
    assert 220 <= _pause_after(irony, "consultora.", channel.tts) <= 300
    inside = '"¿Dónde estás? Necesito hablar contigo", dijo sin rodeos.'
    assert 220 <= _pause_after(inside, "estás?", channel.tts) <= 300


def test_legacy_audiobook_pacing_is_unchanged_without_new_fields() -> None:
    segments = segment_narration_for_pauses(
        'Ella estaba sentada. "No voy a firmar", me dijo.\n\nActualización: me llamó.', pacing_profile="audiobook"
    )
    assert [pause for _, pause in segments] == [250, 700, 0]


# --- Recorte sin clicks -------------------------------------------------------------------------------


def _tone(sec: float) -> np.ndarray:
    return 0.5 * np.cos(2 * np.pi * 180 * np.arange(round(sec * TTS_SAMPLE_RATE)) / TTS_SAMPLE_RATE)


def _write(path: Path, x: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes((x * 32767).astype("<i2").tobytes())
    return path


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), "<i2") / 32768.0


def _silences_ms(x: np.ndarray, min_ms: int = 100) -> list[float]:
    hop = TTS_SAMPLE_RATE // 200
    n = x.size // hop
    quiet = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) < 0.005
    edges = np.diff(np.r_[0, quiet.astype(int), 0])
    runs = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * 5.0
    return [float(run) for run in runs if run >= min_ms]


class _ToneTTS:
    """Entrega la voz pegada a los bordes (Kokoro) o con silencio sobrante (Edge)."""

    language = "es"

    def __init__(self, lead: float = 0.0, tail: float = 0.0) -> None:
        self.lead, self.tail = lead, tail
        self.calls: list[tuple[str, str, float]] = []

    def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> float:
        self.calls.append((text, voice, speed))
        sil = [np.zeros(round(sec * TTS_SAMPLE_RATE)) for sec in (self.lead, self.tail)]
        voice_wave = _tone(0.5)
        if self.lead:  # una voz con silencio propio alrededor ya entra y sale de a poco
            ramp = np.minimum(1.0, np.arange(voice_wave.size) / 120)
            voice_wave = voice_wave * ramp * ramp[::-1]
        _write(output_wav, np.concatenate([sil[0], voice_wave, sil[1]]))
        return 0.5


def _scene(text: str) -> Scene:
    return Scene(scene_id=1, narration_text=text, visual_prompt="casa", mood="tense")


@pytest.mark.parametrize(("lead", "tail"), [(0.0, 0.0), (0.2, 0.86)])
def test_joined_chunks_have_exact_pauses_and_no_clicks(
    tmp_path: Path, channel: ChannelConfig, lead: float, tail: float
) -> None:
    tts_cfg = channel.tts
    text = "Abrí la puerta. Ella estaba sentada.\n\nNo dijo nada."
    clip = synthesize_script_scenes(
        [_scene(text)],
        _ToneTTS(lead, tail),  # type: ignore[arg-type]
        "v",
        tmp_path,
        pacing_profile="audiobook",
        sentence_pause_ms_range=tts_cfg.sentence_pause_ms_range,
        paragraph_pause_ms_range=tts_cfg.paragraph_pause_ms_range,
        emphasis_pause_ms_range=tts_cfg.emphasis_pause_ms_range,
        chunk_words_range=tts_cfg.chunk_words_range,
    )[0]
    x = _read(clip.wav_path)
    expected = [pause for _, pause in _segments(text, tts_cfg, seed_key="scene_1")][:-1]
    assert _silences_ms(x) == pytest.approx(expected, abs=20)
    # Un corte en seco del tono (arranca en su máximo, 0.5) sería un salto de ~0.5; la propia onda no pasa de 0.03
    assert np.abs(np.diff(x)).max() < 0.05
    assert abs(x[0]) < 0.01 and abs(x[-1]) < 0.01


def test_trim_fills_missing_edge_margin_and_fades(tmp_path: Path) -> None:
    assert 10 <= AUDIOBOOK_CHUNK_FADE_MS <= 15
    clip = _write(tmp_path / "c.wav", _tone(0.5))
    assert tighten_speech_silences_wav(
        clip, max_silence_ms=600, target_silence_ms=250, fade_ms=AUDIOBOOK_CHUNK_FADE_MS, fill_edge_pad=True
    )
    x = _read(clip)
    pad = round(AUDIOBOOK_EDGE_PAD_MS * TTS_SAMPLE_RATE / 1000)
    assert len(x) == round(0.5 * TTS_SAMPLE_RATE) + 2 * pad
    assert not x[:pad].any() and not x[-pad:].any()
    assert np.abs(np.diff(x)).max() < 0.05


def test_dialogue_is_slower_and_keeps_secondary_voice(tmp_path: Path, channel: ChannelConfig) -> None:
    tts = _ToneTTS()
    synthesize_script_scenes(
        [_scene('Abrí la puerta. "Eres completamente reemplazable", me dijo. [VOZ_FEMENINA]"No le hagas caso". Me fui.')],
        tts,  # type: ignore[arg-type]
        "narrador",
        tmp_path,
        speed=1.08,
        secondary_voice="ef_dora",
        dialogue_voice_shift=True,
        pacing_profile="audiobook",
        chunk_words_range=channel.tts.chunk_words_range,
        dialogue_speed_factor=0.97,
    )
    slow = pytest.approx(1.08 * 0.97, abs=1e-3)
    assert [(voice, speed) for _, voice, speed in tts.calls] == [
        ("narrador", 1.08), ("narrador", slow), ("ef_dora", slow), ("narrador", 1.08)
    ]  # fmt: skip


def test_only_long_secondary_lines_are_chunked(tmp_path: Path, channel: ChannelConfig) -> None:
    def _spoken_by_dora(line: str, out: Path) -> list[str]:
        tts = _ToneTTS()
        synthesize_script_scenes(
            [_scene(f"Abrí la puerta. [VOZ_FEMENINA]{line}. Me fui.")],
            tts,  # type: ignore[arg-type]
            "narrador",
            out,
            secondary_voice="ef_dora",
            dialogue_voice_shift=True,
            pacing_profile="audiobook",
            chunk_words_range=channel.tts.chunk_words_range,
        )
        return [text for text, voice, _ in tts.calls if voice == "ef_dora"]

    short = '"No voy a firmar. Nunca. ¿Me oíste?"'
    assert _spoken_by_dora(short, tmp_path / "a") == [short]
    long_line = f'"{LONG}"'
    chunks = _spoken_by_dora(long_line, tmp_path / "b")
    assert len(chunks) >= 2 and _words(" ".join(chunks)) == _words(long_line)


# --- Kokoro: tono, acento y pronunciación -------------------------------------------------------------


class _FakeEngine:
    def __init__(self, *_args: object) -> None:
        self.calls: list[dict] = []

    def get_voice_style(self, _name: str) -> np.ndarray:
        return np.ones((510, 1, 256), dtype=np.float32)

    def create(self, text: str, voice: object, speed: float, lang: str) -> tuple[np.ndarray, int]:
        self.calls.append({"text": text, "speed": speed, "lang": lang})
        return _tone(1.0 / speed).astype(np.float32), TTS_SAMPLE_RATE


@pytest.fixture
def kokoro(tmp_path: Path):
    (tmp_path / KOKORO_MODEL_FILENAME).write_bytes(b"onnx")
    (tmp_path / KOKORO_VOICES_FILENAME).write_bytes(b"voices")

    def _build(narrator: KokoroNarratorSettings | None) -> tuple[KokoroTTSProvider, _FakeEngine]:
        provider = KokoroTTSProvider(language="es", cache_dir=tmp_path, narrator=narrator)
        with patch.dict(sys.modules, {"kokoro_onnx": SimpleNamespace(Kokoro=_FakeEngine)}):
            return provider, provider._get_engine()

    return _build


def _dominant_hz(x: np.ndarray) -> float:
    return float(np.abs(np.fft.rfft(x)).argmax() * TTS_SAMPLE_RATE / x.size)


def test_pitch_lowers_narrator_only_and_keeps_duration(tmp_path: Path, kokoro) -> None:
    provider, _engine = kokoro(KokoroNarratorSettings(voice="em_alex", pitch_semitones=-2.0))
    out = tmp_path / "o.wav"
    assert provider.synthesize("Hola a todos.", "em_alex", out, speed=1.0) == pytest.approx(1.0, abs=0.01)
    assert _dominant_hz(_read(out)) == pytest.approx(180 * 2 ** (-2 / 12), abs=1.5)
    provider.synthesize("Hola a todos.", "ef_dora", out, speed=1.0)
    assert _dominant_hz(_read(out)) == pytest.approx(180, abs=1.5)


def test_accent_and_phonetic_spelling_reach_only_the_engine(tmp_path: Path, kokoro, channel: ChannelConfig) -> None:
    provider, engine = kokoro(stage_audio._resolve_kokoro_narrator(channel.tts))
    scene_text = "Lo subió a Reddit y me escribió por WhatsApp."
    provider.synthesize(scene_text, "em_alex", tmp_path / "o.wav")
    assert engine.calls[-1]["lang"] == "es-419"
    assert engine.calls[-1]["text"] == "Lo subió a Rédit y me escribió por Uátsap."
    # Los fragmentos (misma fuente que los subtítulos) conservan la grafía original
    assert _segments(scene_text, channel.tts)[0][0] == scene_text

    plain, plain_engine = kokoro(None)
    plain.synthesize(scene_text, "em_alex", tmp_path / "o.wav")
    assert plain_engine.calls[-1] == {"text": scene_text, "speed": 1.0, "lang": "es"}


def test_pronunciations_are_respellings_of_a_single_word(channel: ChannelConfig) -> None:
    assert channel.tts.kokoro is not None
    for term, spelling in channel.tts.kokoro.pronunciation_overrides.items():
        assert re.fullmatch(r"\w+", term) and re.fullmatch(r"\w+", spelling)


def test_edge_fallback_uses_channel_narrator(tmp_path: Path, channel: ChannelConfig) -> None:
    used: list[str] = []
    local = SimpleNamespace(
        _current_scene_id=None, synthesize=lambda _t, voice, _o, speed: used.append(voice) or 1.0
    )
    offline = SimpleNamespace(Communicate=lambda **_kw: (_ for _ in ()).throw(ConnectionError("sin red")))
    provider = EdgeTTSProvider(
        language="es",
        max_retries=0,
        retry_base_delay_sec=0,
        kokoro_fallback=local,  # type: ignore[arg-type]
        narrator=stage_audio._resolve_kokoro_narrator(channel.tts),
    )
    with patch.dict(sys.modules, {"edge_tts": offline}):
        provider.synthesize("Hola.", "es-MX-JorgeNeural", tmp_path / "o.wav", speed=1.05)
        provider.synthesize("Hola.", "es-CO-SalomeNeural", tmp_path / "o.wav", speed=1.05)
    assert used == ["blend:em_alex=0.65,im_nicola=0.35", "ef_dora"]


# --- Audición -----------------------------------------------------------------------------------------


def test_audition_generates_four_samples(tmp_path: Path, channel: ChannelConfig) -> None:
    script = audition.load_audition_script(text=None, script_path=None, channel=channel, seconds=23)
    assert '"' in script.scenes[0].narration_text
    tts = _ToneTTS()
    results = audition.run_audition(script=script, channel=channel, out_dir=tmp_path, provider=tts)
    assert [r["path"].name for r in results] == [f"preset_{p}.wav" for p in "abcd"]
    assert all(r["path"].stat().st_size > 0 and r["duration_sec"] > 1 for r in results)
    assert {voice for _, voice, _ in tts.calls} == {r["voice"].voice_spec for r in results}


def test_audition_presets_match_request_and_paste_into_channel_yaml(channel: ChannelConfig) -> None:
    presets = {p.name: p for p in audition.AUDITION_PRESETS}
    assert [presets[f"preset_{p}"].voice["speed"] for p in "abcd"] == [1.06, 1.06, 1.08, 1.06]
    assert presets["preset_c"].dialogue_speed_factor == 0.97
    assert presets["preset_d"].voice["pitch_semitones"] < 0
    for preset in presets.values():
        raw = yaml.safe_load(CHANNEL_YAML.read_text(encoding="utf-8"))
        raw["tts"].update(yaml.safe_load(audition.format_preset_yaml(preset, channel))["tts"])
        raw["tts_provider"] = "kokoro"
        tts = ChannelConfig.model_validate(raw).tts
        assert tts.effective_voice == audition.build_preset_voice(preset, channel).voice_spec
    # El YAML del canal ya trae la voz de `preset_c`, a un ritmo más pausado
    chosen = audition.build_preset_voice(presets["preset_c"], channel)
    assert isinstance(channel.tts.kokoro, KokoroVoiceConfig) and chosen.model_copy(update={"speed": 1.03}) == channel.tts.kokoro


def test_excerpt_respects_budget_and_adds_a_complete_quote() -> None:
    paragraphs = ["Uno dos tres. Cuatro cinco seis.", 'Siete ocho nueve. "Diez once", dijo.']
    assert audition.select_excerpt(paragraphs, max_words=6) == 'Uno dos tres. Cuatro cinco seis.\n\n"Diez once", dijo.'
    assert audition.select_excerpt(paragraphs, max_words=99) == "\n\n".join(paragraphs)
