"""Voz por género, hablante y tono de cada réplica, pausas dramáticas, SFX de la tarjeta y regeneración de audio."""

from __future__ import annotations

import importlib
import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from src import audio_master
from src.audio_master import generate_silence_wav, overlay_card_sfx, segment_narration_for_pauses, synthesize_script_scenes
from src.checkpoints import compute_stage_input_components
from src.dialogue_voices import DialogueCue, assign_dialogue_voices, build_voice_fallbacks, resolve_gendered_tts
from src.models import (
    CastBible,
    ChannelConfig,
    GenderVoices,
    JobRunConfig,
    Scene,
    SpeechProsody,
    load_json_model,
    save_json_model,
)
from src.providers.tts import EdgeTTSProvider, resolve_voice_gender
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
stage_audio = importlib.import_module("src.stages.02_audio")


@pytest.fixture(scope="module")
def channel() -> ChannelConfig:
    return load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]


def _cast(**kw: object) -> CastBible:
    base = {
        "protagonist_name": "María",
        "narrator_gender": "female",
        "narrator_role": "ingeniera",
        "antagonist_name": "Ana",
        "antagonist_relation": "hermana mayor, abogada de 30 años",
        "supporting_characters": ["Carlos (amigo)", "Rosa (madre)"],
        "core_asset_or_conflict": "la casa",
    }
    return CastBible.model_validate({**base, **kw})


def _scene(text: str, scene_id: int = 2) -> Scene:
    return Scene(
        scene_id=scene_id,
        narration_text=text,
        visual_prompt="living room",
        mood="tense",
        pause_after_ms=0,
    )


def _cues(text: str, channel: ChannelConfig, *, scene_id: int = 2, **cast: object) -> list[DialogueCue]:
    bible = _cast(**cast)
    gender = bible.protagonist_gender or ("F" if bible.narrator_gender == "female" else "M")
    scenes = [_scene("Nada que citar acá.", 1), _scene(text)] if scene_id == 2 else [_scene(text, 1)]
    return list(assign_dialogue_voices(scenes, bible, resolve_gendered_tts(channel.tts, gender))[1].values())


# --- Género -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["edge", "kokoro"])
@pytest.mark.parametrize("configured", ["es-MX-JorgeNeural", "es-MX-DaliaNeural", "em_santa", "ef_dora"])
@pytest.mark.parametrize("gender", ["F", "M"])
def test_narrator_voice_always_matches_protagonist(channel, provider, configured, gender) -> None:
    if provider == "edge" and not configured.endswith("Neural"):
        pytest.skip("Edge no usa voces de Kokoro")
    tts = resolve_gendered_tts(channel.tts.model_copy(update={"provider": provider, "voice": configured}), gender)
    assert resolve_voice_gender(tts.effective_voice) == gender
    if provider == "kokoro":
        assert not tts.effective_voice.endswith("Neural")


@pytest.mark.parametrize("gender", ["F", "M"])
def test_secondary_voices_and_their_fallbacks_keep_gender_and_never_sound_like_the_narrator(channel, gender) -> None:
    tts = resolve_gendered_tts(channel.tts, gender)
    fallbacks = build_voice_fallbacks(tts)
    for own, voices in channel.tts.voices_by_gender.items():
        assert all(resolve_voice_gender(v) == own for v in (voices.narrator, *voices.secondary))
        for voice in voices.secondary:
            fallback = fallbacks[voice.lower()]
            spoken = {voice, fallback.edge_voice, fallback.kokoro_voice}
            assert tts.voice not in spoken and tts.kokoro.voice_spec not in spoken
            assert {resolve_voice_gender(v) for v in spoken if v and not v.startswith("blend")} == {own}


def test_gender_voices_reject_duplicates_and_a_missing_gender(channel) -> None:
    with pytest.raises(ValidationError):
        GenderVoices(narrator="es-MX-DaliaNeural", secondary=["es-mx-dalianeural"])
    with pytest.raises(ValidationError):
        type(channel.tts).model_validate(
            {"voice": "x", "voices_by_gender": {"F": {"narrator": "a", "secondary": ["b"]}}}
        )


# --- Quién habla --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "speaker", "voice"),
    [
        ('"Me das pena", dijo Ana.', "Ana", "es-CO-SalomeNeural"),  # sin etiqueta
        ('[VOZ_MASCULINA]"Te ayudo con eso", me aseguró Carlos.', "Carlos", "es-CO-GonzaloNeural"),
        ('Ana me dijo: "Nadie te quiere acá."', "Ana", "es-CO-SalomeNeural"),
        ('"Ya basta, hijas", pidió mi madre.', "Rosa", "es-US-PalomaNeural"),
        ('"Siempre igual", soltó Ana. "Nunca vas a cambiar."', "Ana", "es-CO-SalomeNeural"),  # sigue hablando
        ('[VOZ_FEMENINA]"María, abrime la puerta."', "Ana", "es-CO-SalomeNeural"),
    ],
)
def test_speaker_comes_from_attribution(channel, text, speaker, voice) -> None:
    cue = _cues(text, channel)[-1]
    assert (cue.speaker, cue.voice) == (speaker, voice)


@pytest.mark.parametrize(
    "text",
    [
        '[VOZ_FEMENINA]"No hace falta", respondí.',
        '[VOZ_MASCULINA]"No tengo nada que discutir", le dije a Ana.',
        '[VOZ_FEMENINA]"Estoy bien, Ana. Solo ocupada."',
        'Recordaba las llamadas "urgentes" con la consultora.',
        'Envió un correo con el asunto "Revisión de Contrato".',
    ],
)
def test_narrator_lines_and_loose_quotes_stay_with_the_narrator(channel, text) -> None:
    assert _cues(text, channel) == []


def test_tagging_never_changes_the_spoken_words(channel) -> None:
    from src.tts_text_normalizer import strip_dialogue_voice_tags

    text = 'Entró. [VOZ_FEMENINA]"Hola", dijo Ana con frialdad.\n\n"Andate", grité. [VOZ_FEMENINA] ¿Qué decís?, preguntó.'
    scenes, cues = assign_dialogue_voices([_scene(text, 1)], _cast(), channel.tts)
    assert len(cues) == 3
    spoken = strip_dialogue_voice_tags(scenes[0].narration_text)
    assert spoken.split() == strip_dialogue_voice_tags(text).split()


@pytest.mark.parametrize(
    ("attribution", "emotion"),
    [
        ("dijo Ana con una sonrisa burlona", "burlon"),
        ("respondió Ana con frialdad", "frio"),
        ("gritó Ana", "enojado"),
        ("dijo Ana con la voz quebrada", "quebrado"),
        ("susurró Ana", "susurro"),
        ("dijo Ana", None),
    ],
)
def test_emotion_sets_prosody(channel, attribution, emotion) -> None:
    cue = _cues(f'"No vuelvas más", {attribution}.', channel)[0]
    assert cue.emotion == emotion and cue.strong is (emotion is not None)
    expected = channel.tts.emotion_prosody[emotion] if emotion else None
    assert (cue.speed_factor, cue.pitch_hz, cue.volume_pct) == (
        (expected.speed_factor, expected.pitch_hz, expected.volume_pct) if expected else (1.0, 0, 0)
    )


def test_older_characters_sound_older_and_the_opening_insult_is_strong(channel) -> None:
    assert _cues('"Ya basta", pidió mi madre.', channel)[0].pitch_hz == channel.tts.age_prosody["mayor"].pitch_hz
    assert _cues('"Vinieron por la comida", dijo Ana.', channel, scene_id=1)[0].strong


# --- Síntesis y pausas --------------------------------------------------------------------------------


def test_cues_reach_the_provider_and_neutral_lines_do_not_need_prosody(channel, tmp_path) -> None:
    calls: list[tuple[str, str, float, dict]] = []

    class _TTS:
        language = "es"
        supports_prosody = True

        def synthesize(self, text, voice, output_wav, speed=1.0, **prosody):
            calls.append((text, voice, speed, prosody))
            return generate_silence_wav(300, output_wav)

    tts = resolve_gendered_tts(channel.tts, "F")
    scenes, cues = assign_dialogue_voices(
        [_scene('Entré a la sala. "Das lástima", me dijo Ana con una sonrisa burlona. Me fui.', 1)], _cast(), tts
    )
    synthesize_script_scenes(
        scenes, _TTS(), tts.effective_voice, tmp_path, pacing_profile="audiobook", dialogue_cues=cues,
        chunk_words_range=(12, 22),
    )  # fmt: skip
    assert [c[1] for c in calls] == [tts.voice, "es-CO-SalomeNeural", tts.voice, tts.voice]
    assert calls[1][2:] == (0.94, {"pitch_hz": 12, "volume_pct": 0})
    assert all(c[3] == {} for c in (calls[0], calls[2], calls[3]))
    assert not any("REPLICA" in c[0] for c in calls)


def test_dramatic_pauses_surround_strong_lines_and_punchlines(channel) -> None:
    tts = channel.tts
    segments = segment_narration_for_pauses(
        'Brindé por el año. [REPLICA_1]"Vinieron por la comida", me dijo Ana. Bajé la copa. Miré a todos los invitados '
        "sin entender. El silencio se hizo eterno.\n\nApagué la música.",
        pacing_profile="audiobook",
        sentence_pause_ms_range=tts.sentence_pause_ms_range,
        paragraph_pause_ms_range=tts.paragraph_pause_ms_range,
        emphasis_pause_ms_range=tts.emphasis_pause_ms_range,
        punchline_pause_ms_range=tts.punchline_pause_ms_range,
        strong_tags=frozenset({"REPLICA_1"}),
    )
    pauses = [pause for _, pause in segments]
    strong = range(550, 701)
    assert pauses[0] in strong and pauses[1] == 350 and pauses[2] in strong  # antes, al caer la frase y después
    assert pauses[3] in range(220, 301)
    assert pauses[4] in strong  # antes del remate
    assert max(pauses) <= 700


def test_edge_receives_pitch_and_volume(monkeypatch, tmp_path) -> None:
    seen: list[dict] = []

    class _Communicate:
        def __init__(self, **kwargs):
            seen.append(kwargs)

        async def save(self, path):
            generate_silence_wav(200, Path(path).with_suffix(".wav")).replace(path)

    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_Communicate))
    provider = EdgeTTSProvider(language="es")
    provider.synthesize("Hola a todos.", "es-MX-DaliaNeural", tmp_path / "a.wav", speed=0.9, pitch_hz=-10, volume_pct=20)
    provider.synthesize("Hola a todos.", "es-MX-DaliaNeural", tmp_path / "b.wav")
    assert (seen[0]["rate"], seen[0]["pitch"], seen[0]["volume"]) == ("-10%", "-10Hz", "+20%")
    assert "pitch" not in seen[1] and "volume" not in seen[1]


# --- SFX de la tarjeta --------------------------------------------------------------------------------


def _samples(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), "<i2") / 32768.0, wf.getframerate()


def test_card_sfx_is_soft_sits_at_both_ends_and_keeps_duration(tmp_path) -> None:
    voice = generate_silence_wav(5000, tmp_path / "voz.wav", sample_rate=audio_master.MASTER_SAMPLE_RATE)
    x, rate = _samples(overlay_card_sfx(voice, tmp_path / "out.wav", card_out_ms=3000))
    assert len(x) == pytest.approx(5 * rate, abs=rate * 0.01)

    def _peak(start: float, end: float) -> float:
        return 20 * np.log10(np.abs(x[int(start * rate) : int(end * rate)]).max() + 1e-9)

    assert -36 <= _peak(0, 0.35) <= -18 and -36 <= _peak(3.0, 3.35) <= -18
    assert _peak(0.4, 2.95) < -80 and _peak(3.35, 4.9) < -80


# --- Jobs existentes ----------------------------------------------------------------------------------


def test_new_audio_fields_do_not_invalidate_existing_jobs(channel, tmp_path) -> None:
    from src.checkpoints import _sha256_json

    audio = channel.audio.model_copy(update={"enable_card_sfx": False})
    legacy = audio.model_dump(mode="json")
    legacy.pop("enable_card_sfx")
    components = compute_stage_input_components("tts", tmp_path, channel.model_copy(update={"audio": audio}))
    assert components["config.audio"] == _sha256_json(legacy)


def _narrated_job(tmp_path: Path, channel: ChannelConfig) -> Path:
    """Job viejo ya narrado, con la configuración congelada de entonces."""
    from tests.test_confesiones_prioridad1 import _script

    script = _script("¿Soy la mala por esto? Todo empezó en mayo.")
    run_dir = tmp_path / "runs" / script.job_id
    run_dir.mkdir(parents=True)
    save_json_model(script, run_dir / "02_script.json")
    (run_dir / "03_master.wav").write_bytes(b"viejo")
    (run_dir / "03_audio_manifest.json").write_text("{}", encoding="utf-8")
    old_tts = channel.tts.model_copy(update={"voices_by_gender": {}, "speed": 1.05})
    job = JobRunConfig(
        job_id=script.job_id,
        base_channel=channel.channel_id,
        resolved_channel_config=channel.model_copy(update={"tts": old_tts}),
    )
    save_json_model(job, run_dir / "00_job_config.json")
    return run_dir


def test_regenerate_applies_channel_audio_and_keeps_first_backup(channel, tmp_path, monkeypatch) -> None:
    run_dir = _narrated_job(tmp_path, channel)
    seen: dict[str, object] = {}

    def _stage(job_id, **kwargs):
        seen.update(kwargs)
        (run_dir / "03_master.wav").write_bytes(b"nuevo")
        return "ok"

    monkeypatch.setattr(stage_audio, "run_audio_stage", _stage)
    for _ in range(2):
        stage_audio.regenerate_job_audio(
            run_dir.name, runs_dir=tmp_path / "runs", channels_dir=REPO_ROOT / "channels"
        )
    assert seen["regenerate_existing"] is True
    assert seen["channel_cfg"].tts.voices_by_gender == channel.tts.voices_by_gender
    assert (run_dir / "audio_anterior" / "03_master.wav").read_bytes() == b"viejo"
    stored = load_json_model(JobRunConfig, run_dir / "00_job_config.json").resolved_channel_config
    assert (stored.tts, stored.audio) == (channel.tts, channel.audio)


def test_failed_regeneration_leaves_the_job_config_alone(channel, tmp_path, monkeypatch) -> None:
    run_dir = _narrated_job(tmp_path, channel)
    before = (run_dir / "00_job_config.json").read_bytes()

    def _boom(*_a, **_k):
        raise RuntimeError("sin red")

    monkeypatch.setattr(stage_audio, "run_audio_stage", _boom)
    with pytest.raises(RuntimeError, match="sin red"):
        stage_audio.regenerate_job_audio(run_dir.name, runs_dir=tmp_path / "runs", channels_dir=REPO_ROOT / "channels")
    assert (run_dir / "00_job_config.json").read_bytes() == before


def test_regenerate_requires_a_narrated_job(channel, tmp_path) -> None:
    run_dir = _narrated_job(tmp_path, channel)
    (run_dir / "03_master.wav").unlink()
    with pytest.raises(FileNotFoundError, match="ya narrados"):
        stage_audio.regenerate_job_audio(run_dir.name, runs_dir=tmp_path / "runs", channels_dir=REPO_ROOT / "channels")


def test_cli_exposes_regenerate(monkeypatch) -> None:
    from src.cli import app

    seen: list[str] = []

    def _regenerate(job_id, **_kw):
        seen.append(job_id)
        raise RuntimeError("corte")

    monkeypatch.setattr(stage_audio, "regenerate_job_audio", _regenerate)
    result = CliRunner().invoke(app, ["audio", "--job", "20270102_001", "--regenerate"])
    assert seen == ["20270102_001"] and result.exit_code == 1


# --- Esquema: config del canal, snapshot del job y canales que no definen los campos --------------------

_NEW_TTS_FIELDS = ("punchline_pause_ms_range", "voices_by_gender", "emotion_prosody", "age_prosody")


def test_cli_regenerate_validates_real_channel_and_old_job_snapshot(channel, tmp_path, monkeypatch) -> None:
    """`audio --regenerate` con el YAML real y un `00_job_config.json` anterior a los campos nuevos."""
    from src.cli import app

    run_dir = _narrated_job(tmp_path, channel)
    config_path = run_dir / "00_job_config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    for name in _NEW_TTS_FIELDS:
        raw["resolved_channel_config"]["tts"].pop(name)
    raw["resolved_channel_config"]["audio"].pop("enable_card_sfx")
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "channels").symlink_to(REPO_ROOT / "channels")
    monkeypatch.chdir(tmp_path)  # la CLI usa `runs/` y `channels/` relativos

    received: list[ChannelConfig] = []

    def _stage(job_id, *, channel_cfg, **_kw):
        received.append(channel_cfg)
        return types.SimpleNamespace(
            skipped=True, master_audio_path="x", job_id=job_id, manifest=types.SimpleNamespace(duration_sec=1.0)
        )

    monkeypatch.setattr(stage_audio, "run_audio_stage", _stage)
    # La segunda vuelta lee el snapshot que guardó la primera, ya con los campos nuevos.
    for extra in ([], ["--channel", "confesiones_venganza_es"]):
        result = CliRunner().invoke(app, ["audio", "--job", run_dir.name, "--regenerate", *extra])
        assert result.exit_code == 0, result.output

    for cfg in received:
        assert cfg.tts.punchline_pause_ms_range == (550, 700)
        assert all(isinstance(v, GenderVoices) for v in cfg.tts.voices_by_gender.values())
        assert set(cfg.tts.voices_by_gender) == {"F", "M"}
        prosodies = [*cfg.tts.emotion_prosody.values(), *cfg.tts.age_prosody.values()]
        assert prosodies and all(isinstance(p, SpeechProsody) for p in prosodies)
        assert cfg.audio.enable_card_sfx is True
    assert len(received) == 2


@pytest.mark.parametrize(
    "path", sorted(p for p in (REPO_ROOT / "channels").glob("*.yaml") if p.stem != "confesiones_venganza_es"), ids=lambda p: p.stem
)
def test_other_channels_keep_neutral_defaults(path: Path) -> None:
    cfg = load_channel_config(path)[0]
    assert cfg.tts.punchline_pause_ms_range is None and cfg.audio.enable_card_sfx is False
    assert cfg.tts.voices_by_gender == cfg.tts.emotion_prosody == cfg.tts.age_prosody == {}
