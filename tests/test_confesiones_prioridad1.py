"""Prioridad 1 (1.4–1.7) de `AUDIT_CONFESIONES.md`: hook de miniatura de 4–7 palabras, un solo gancho inicial,
música audible bajo la voz y diálogos en comillas simples. Cada regla verifica también que no cambien otros canales."""

from __future__ import annotations

import importlib
import re
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import audio_master
from src.audio_master import TTS_SAMPLE_RATE, MasterResult, generate_silence_wav, master_audio, measure_ebur128
from src.db import create_job, init_db
from src.media_qa_gate import run_pre_render_audio_qa_gate
from src.metadata_gen import (
    MetadataLLMOutput,
    normalize_thumbnail_hooks,
    resolve_hook_word_limits,
    sanitize_thumbnail_hook,
    validate_thumbnail_hook,
)
from src.models import (
    AudioManifest,
    Scene,
    SceneTiming,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
    save_json_model,
)
from src.script_guards import compute_direct_dialogue_ratio, dedupe_confession_opening_hook
from src.subtitles import resolve_intro_suppression_ms
from src.tts_text_normalizer import sanitize_display_text
from src.utils import load_channel_config
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
MODE = "confesiones_venganza"
CHANNEL = "confesiones_venganza_es"
stage_audio = importlib.import_module("src.stages.02_audio")
stage_script = importlib.import_module("src.stages.01_script")

QUESTION = "¿Soy el malo por cancelar la boda después de descubrir que mi prometida me robaba?"
TITLE = "¿Soy el malo por cancelar la boda de mi prometida?"


def _script(narration: str, *, title: str = TITLE, channel_id: str = CHANNEL, language: str = "es") -> ScriptDocument:
    return ScriptDocument(
        job_id="job_p1",
        channel_id=channel_id,
        title=title,
        language=language,
        target_duration_sec=40,
        scenes=[Scene(scene_id=1, narration_text=narration, visual_prompt="sala", mood="tenso")],
    )


# --- 1. Hook de miniatura: 4–7 palabras ---------------------------------------------------------------


def _hook_errors(hook: str, mode: str = MODE, language: str = "es") -> list[str]:
    errors = validate_thumbnail_hook(
        hook, anchor_entities=["boda"], title="Cancelé la boda", language=language, channel_mode=mode
    )
    return [e for e in errors if "debe tener entre" in e]


@pytest.mark.parametrize(("count", "ok"), [(3, False), (4, True), (7, True), (8, False)])
def test_confesiones_hook_range_is_4_to_7(count: int, ok: bool) -> None:
    hook = " ".join("UNO DOS TRES CUATRO CINCO SEIS SIETE OCHO NUEVE".split()[:count])
    assert (_hook_errors(hook) == []) is ok
    if not ok:
        assert "entre 4 y 7 palabras" in _hook_errors(hook)[0]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("VENDÍ LA CASA SIN AVISARLE A NADIE", "VENDÍ LA CASA SIN AVISARLE A NADIE"),
        ("ME DIVORCIÉ EN SECRETO… MIENTRAS ELLA CREÍA QUE YO SEGUÍA MANTENIÉNDOLA", "ME DIVORCIÉ EN SECRETO"),
        ("VENDÍ LA CASA SIN AVISAR CUANDO ME DEJARON EN LA CALLE", "VENDÍ LA CASA SIN AVISAR"),
        ("¿Y LA CASA QUE PAGUÉ? NO LA VERÁS NUNCA MÁS EN TU VIDA", "¿Y LA CASA QUE PAGUÉ?"),
    ],
)
def test_confesiones_hook_is_cut_only_at_phrase_end(raw: str, expected: str) -> None:
    assert sanitize_thumbnail_hook(raw, channel_mode=MODE) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "LE QUITÉ LA CASA QUE PAGUÉ DURANTE OCHO AÑOS DE MATRIMONIO",  # sin corte natural
        "CUANDO VOLVÍ A CASA, MI ESPOSA YA NO ESTABA ALLÍ",  # la primera cláusula no se entiende sola
        "SOLTÓ LA COPA",
    ],
)
def test_unfixable_hooks_are_replaced_by_complete_phrases(raw: str) -> None:
    title = "MANTUVE A MI ESPOSA 8 AÑOS… CUANDO ME DESPIDIERON, ME ECHARON DE LA CASA QUE PAGABA"
    hooks = normalize_thumbnail_hooks([raw], story_title=title, language="es", channel_mode=MODE)
    assert hooks[0] == "ME ECHARON DE LA CASA QUE PAGABA"
    assert len(set(hooks)) == 3
    assert all(4 <= len(h.split()) <= 7 for h in hooks)


def test_other_channels_keep_their_hook_limits() -> None:
    assert [resolve_hook_word_limits(m) for m in (MODE, "sleep_history", "archive_documentary", None)] == [
        (4, 7),
        (2, 3),
        (2, 4),
        (2, 4),
    ]
    long_hook = "THE LAST SIGNAL FROM THE ABANDONED TOWER"
    assert sanitize_thumbnail_hook(long_hook) == "THE LAST SIGNAL"
    assert sanitize_thumbnail_hook(long_hook, channel_mode="archive_documentary") == "THE LAST SIGNAL"
    assert _hook_errors("ONE TWO THREE FOUR FIVE", "archive_documentary", "en")
    assert _hook_errors("ONE TWO THREE FOUR", "sleep_history", "en")


def test_legacy_llm_schema_uses_channel_limits() -> None:
    raw = {
        "title_options": ["a", "b", "c", "d", "e"],
        "description": "d",
        "tags": ["t"],
        "thumbnail_hook": "VENDÍ LA CASA SIN AVISARLE A NADIE",
    }
    confesiones = MetadataLLMOutput.model_validate(raw, context={"channel_mode": MODE})
    assert confesiones.thumbnail_hook == "VENDÍ LA CASA SIN AVISARLE A NADIE"
    assert len(str(MetadataLLMOutput.model_validate(raw).thumbnail_hook).split()) <= 4


def test_confesiones_prompts_ask_for_the_same_range() -> None:
    for name in ("04_package_metadata", "04_package_metadata_retry"):
        text = (REPO_ROOT / "prompts" / "es" / f"{name}_confesiones_venganza.md").read_text(encoding="utf-8")
        assert "4 y 7 palabras" in text or "4 a 7 palabras" in text
        assert "9 y 15" not in text and "2 a 5 palabras" not in text


def test_studio_api_applies_hook_range_per_channel(tmp_path: Path) -> None:
    db = tmp_path / "studio.db"
    init_db(db)
    for job_id, channel in (("20270101_901", CHANNEL), ("20270101_902", "horror_nosleep_en")):
        create_job(job_id, channel, db_path=db)
        (tmp_path / "runs" / job_id).mkdir(parents=True)
    client = TestClient(
        create_app(runs_dir=tmp_path / "runs", channels_dir=REPO_ROOT / "channels", db_path=db),
        base_url="http://127.0.0.1",
    )

    def _word_error(job_id: str, words: int) -> bool:
        res = client.post(
            f"/api/jobs/{job_id}/thumbnail/render",
            json={
                "template_id": "no_existe",  # si el hook es válido, falla después por la plantilla
                "hook_text": " ".join(["PALABRA"] * words),
                "accent_color": "#DC2626",
                "background_path": "x.png",
            },
        )
        assert res.status_code in (404, 422), res.text
        return res.status_code == 422 and "palabras" in res.text

    assert [_word_error("20270101_901", n) for n in (3, 4, 7, 8)] == [True, False, False, True]
    assert [_word_error("20270101_902", n) for n in (1, 2, 4, 5)] == [True, False, False, True]


# --- 2. Un solo gancho inicial ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "opening",
    [
        f"{QUESTION} ¿De verdad soy el malo por cancelar la boda?",
        f"{QUESTION} ¿Hice mal en cancelar la boda si mi prometida me robaba?",
        f"Cancelé la boda porque mi prometida me robaba. {QUESTION}",
    ],
)
def test_repeated_opening_is_removed(opening: str) -> None:
    rest = "Okay, antes de que me juzguen, necesito contarles cómo empezó todo."
    assert dedupe_confession_opening_hook(f"{opening} {rest}", title=TITLE) == f"{QUESTION} {rest}"


@pytest.mark.parametrize(
    "text",
    [
        f"{QUESTION} ¿Ustedes qué habrían hecho? Todo empezó en mayo.",
        f"{QUESTION} Cancelé la boda y mi prometida me robaba desde mayo.",  # avanza la historia, no pregunta
        "Todo empezó en mayo. Mi prometida me robaba.",
        "",
    ],
)
def test_legitimate_openings_are_untouched(text: str) -> None:
    assert dedupe_confession_opening_hook(text, title=TITLE) == text


def test_script_stage_dedupes_only_confesiones() -> None:
    script = _script(f"{QUESTION} ¿Soy el malo por cancelar la boda? Todo empezó en mayo.")
    fixed = stage_script.enforce_single_confession_hook(script, MODE)
    assert fixed.scenes[0].narration_text.count("malo") == 1
    assert stage_script.enforce_single_confession_hook(script, "relatos_nocturnos") is script


def _run_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, enable_title_intro: bool | None = None
) -> tuple[AudioManifest, list[str], str, dict[str, object]]:
    """Etapa 02 real con la config del canal; solo se simulan TTS, Whisper, máster y gates."""
    cfg = load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0]
    if enable_title_intro is not None:
        cfg = cfg.model_copy(
            update={"audio": cfg.audio.model_copy(update={"enable_title_intro": enable_title_intro})}
        )
    script = _script(f"{QUESTION} Todo empezó en mayo.")
    run_dir = tmp_path / "runs" / script.job_id
    run_dir.mkdir(parents=True)
    save_json_model(script, run_dir / "02_script.json")
    spoken: list[str] = []
    master_kwargs: dict[str, object] = {}

    class _TTS:
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> Path:
            spoken.append(text)
            return generate_silence_wav(9000, output_wav)

    def _align(_wav: Path, _lang: str, **_kw: object) -> TimestampsDocument:
        tokens = script.scenes[0].narration_text.split()
        return TimestampsDocument(
            language="es",
            words=[
                WordTimestamp(word=w, start_ms=i * 350, end_ms=i * 350 + 300, probability=0.99)
                for i, w in enumerate(tokens)
            ],
        )

    def _master(voice: Path, out: Path, **kwargs: object) -> MasterResult:
        master_kwargs.update(kwargs)
        Path(out).write_bytes(Path(voice).read_bytes())
        return MasterResult(master_wav=Path(out), duration_sec=9.0, lufs_measured=-16.0, ambient_used=None)

    ok = types.SimpleNamespace(ok=True, errors=[], warnings=[], summary="OK")
    monkeypatch.setattr(stage_audio, "run_script_console_qa_gate", lambda *_a, **_k: ok)
    for name in ("enforce_script_qa_gate", "run_audio_clips_qa_gate", "unload_ollama_models_for_vram_hygiene"):
        monkeypatch.setattr(stage_audio, name, lambda *_a, **_k: None)
    monkeypatch.setattr(stage_audio, "tighten_speech_silences_wav", lambda path, **_k: path)
    monkeypatch.setattr(stage_audio, "master_audio", _master)
    res = stage_audio.run_audio_stage(
        script.job_id,
        channel_cfg=cfg,
        test_mode=True,
        force=True,
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "t.db",
        tts=_TTS(),
        aligner=_align,
    )
    return res.manifest, spoken, res.subtitles_path.read_text(encoding="utf-8"), master_kwargs


def test_hook_is_spoken_once_when_title_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Jobs con `enable_title_intro: false` en su config: la tarjeta acompaña el gancho, que se dice una vez."""
    manifest, spoken, subtitles, _ = _run_audio(tmp_path, monkeypatch, enable_title_intro=False)
    assert " ".join(spoken).count("Soy el malo") == 1
    assert manifest.title_intro_end_ms is None
    assert manifest.scene_timings[0].start_ms == 0
    # La tarjeta dura hasta el final real de la pregunta y el gancho conserva sus subtítulos
    hook_words = len(QUESTION.split())
    assert manifest.hook_end_sec == pytest.approx(((hook_words - 1) * 350 + 300) / 1000, abs=0.4)
    assert resolve_intro_suppression_ms(manifest, intro_card_enabled=True) is None
    assert "¿Soy el malo" in re.sub(r"\{[^}]*\}", "", subtitles)


# --- 3. Música audible bajo la voz --------------------------------------------------------------------


def _write_wav(path: Path, x: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes((np.clip(x, -0.95, 0.95) * 32767).astype("<i2").tobytes())
    return path


def _tone(path: Path, hz: float, amp: float, seconds: float) -> Path:
    t = np.arange(round(seconds * TTS_SAMPLE_RATE)) / TTS_SAMPLE_RATE
    return _write_wav(path, amp * np.sin(2 * np.pi * hz * t))


def _speech_like(path: Path, seconds: float) -> Path:
    """Ruido con espectro de voz, sílabas a 4 Hz y una pausa cada 3 s.

    Contra la narración real de `20270101_002` da la misma distancia voz/música, con hasta 0.6 dB de diferencia.
    """
    n = round(seconds * TTS_SAMPLE_RATE)
    t = np.arange(n) / TTS_SAMPLE_RATE
    freqs = np.fft.rfftfreq(n, 1 / TTS_SAMPLE_RATE)
    spec = np.fft.rfft(np.random.default_rng(7).standard_normal(n))
    spec *= np.where((freqs > 120) & (freqs < 4000), 200 / np.maximum(freqs, 1), 0)
    x = np.fft.irfft(spec, n)
    x *= 0.12 / np.sqrt((x**2).mean()) * np.sin(np.pi * 4 * t) ** 2
    x[(t % 3) > 2.6] = 0
    return _write_wav(path, x)


def _band_db(path: Path, hz: float, start: float, end: float) -> float:
    with wave.open(str(path), "rb") as wf:
        x = np.frombuffer(wf.readframes(wf.getnframes()), "<i2") / 32768.0
        rate = wf.getframerate()
    x = x[round(start * rate) : round(end * rate)]
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1 / rate)
    return float(10 * np.log10(spec[np.abs(freqs - hz) < 30].sum()))


def test_audio_stage_passes_confesiones_mix_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_audio(tmp_path, monkeypatch)[3]
    assert kwargs["match_music_to_voice_lufs"] is True
    assert kwargs["music_gain_db_under_voice"] == -12.5
    assert kwargs["ducking_ratio"] == audio_master.LOFI_DUCKING_RATIO
    assert kwargs["limiter_ceiling"] == audio_master.LOFI_LIMITER_CEILING


def _mix(voice: Path, music: Path, out: Path) -> Path:
    """`master_audio` con los mismos parámetros que la etapa 02 usa en `confesiones`."""
    cfg = load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0].audio
    master_audio(
        voice,
        out,
        target_lufs=cfg.target_lufs,
        target_voice_lufs=cfg.target_voice_lufs,
        ambient_track=music,
        music_gain_db_under_voice=cfg.music_gain_db_under_voice,
        ducking_attack_ms=audio_master.LOFI_DUCKING_ATTACK_MS,
        ducking_release_ms=audio_master.LOFI_DUCKING_RELEASE_MS,
        ducking_threshold=audio_master.LOFI_DUCKING_THRESHOLD,
        ducking_ratio=audio_master.LOFI_DUCKING_RATIO,
        limiter_ceiling=audio_master.LOFI_LIMITER_CEILING,
        match_music_to_voice_lufs=True,
        voice_postprocess_profile=cfg.voice_postprocess_profile,
        music_loop_crossfade_sec=cfg.music_loop_crossfade_sec,
    )
    return out


def _mute_voice_in_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deja solo la música, con el ducking que le aplica la voz. Restar señales no sirve: el limitador las desfasa."""
    original = audio_master.build_master_mix_filter
    monkeypatch.setattr(
        audio_master,
        "build_master_mix_filter",
        lambda **kw: original(**kw).replace(
            "[voice_mix][amb_ducked]amix", "[voice_mix]volume=0[mute];[mute][amb_ducked]amix"
        ),
    )


def _frame_power(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        x = np.frombuffer(wf.readframes(wf.getnframes()), "<i2") / 32768.0
        hop = wf.getframerate() // 20
    return (x[: x.size // hop * hop].reshape(-1, hop) ** 2).mean(axis=1)


@pytest.mark.parametrize("track", sorted((REPO_ROOT / "assets" / "music" / "confesiones").glob("*.mp3")), ids=lambda p: p.stem)
def test_every_channel_track_sits_about_18_to_21_db_under_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, track: Path
) -> None:
    voice = _speech_like(tmp_path / "voz.wav", 60.0)
    master = _mix(voice, track, tmp_path / "master.wav")
    _, true_peak = measure_ebur128(master)
    assert true_peak is not None and true_peak <= -1.0
    manifest = AudioManifest(
        voice_clean_path=str(voice),
        master_audio_path=str(master),
        duration_sec=60.0,
        lufs_measured=-16.0,
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60000)],
    )
    cfg = load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0]
    gate = run_pre_render_audio_qa_gate(
        _script(" ".join(["palabra"] * 144) + "."), manifest, master, channel_cfg=cfg
    )
    assert gate.ok and not any("pico" in w for w in gate.warnings)

    _mute_voice_in_mix(monkeypatch)
    voice_power = _frame_power(master)
    music_power = _frame_power(_mix(voice, track, tmp_path / "solo_musica.wav"))
    speaking = voice_power > 1e-3
    under = 10 * np.log10(voice_power[speaking].mean() / music_power[speaking].mean())
    # Objetivo ~18–21 dB. En 6 min de narración real da 19.0–20.5; en 60 s pesa más la intro suave de cada pista.
    assert 18.0 <= under <= 22.5


@pytest.mark.parametrize("template", ["template_split_drama.html", "dastories_high_contrast.html"])
def test_templates_have_room_for_an_eight_word_hook(template: str) -> None:
    """Con 3 líneas, un hook válido de 8 palabras salía cortado con `…`."""
    css = (REPO_ROOT / "templates" / "thumbnails" / template).read_text(encoding="utf-8")
    assert int(css.split("-webkit-line-clamp:")[1].split(";")[0]) >= 5


def test_music_distance_ignores_track_mastering_and_rises_slightly_in_pauses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mute_voice_in_mix(monkeypatch)
    voice = _speech_like(tmp_path / "voz.wav", 12.0)
    levels = []
    for amp in (0.10, 0.45):  # 13 dB de diferencia entre pistas
        out = _mix(voice, _tone(tmp_path / "musica.wav", 1000, amp, 14.0), tmp_path / "master.wav")
        levels.append(_band_db(out, 1000, 6.5, 8.0))
        rise = _band_db(out, 1000, 8.65, 8.95) - _band_db(out, 1000, 7.0, 7.3)
        assert 0.5 <= rise <= 5.0
    assert levels[0] == pytest.approx(levels[1], abs=0.5)


def test_music_level_is_unchanged_without_loudness_matching(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Los demás canales siguen usando la ganancia literal de su config y el techo de -1.0 dBFS."""
    gains: list[tuple[float, float]] = []
    original = audio_master.build_master_mix_filter

    def _spy(**kwargs: object) -> str:
        gains.append((kwargs["music_gain_db"], kwargs["limiter_ceiling"]))  # type: ignore[arg-type]
        return original(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(audio_master, "build_master_mix_filter", _spy)
    voice = _tone(tmp_path / "v.wav", 440, 0.2, 3.0)
    music = _tone(tmp_path / "m.wav", 1000, 0.45, 4.0)
    master_audio(voice, tmp_path / "o.wav", ambient_track=music, music_gain_db_under_voice=-28.0, two_pass=False)
    assert gains == [(-28.0, audio_master.DEFAULT_LIMITER_CEILING)]


# --- 4. Diálogos en comillas simples ------------------------------------------------------------------


@pytest.mark.parametrize(
    "quoted",
    [
        "'No pienso firmar nada'",
        "‘No pienso firmar nada’",
        '"No pienso firmar nada"',
        "“No pienso firmar nada”",
        "«No pienso firmar nada»",
        "\n—No pienso firmar nada",
    ],
)
def test_all_dialogue_styles_count_the_same(quoted: str) -> None:
    _, words, quotes = compute_direct_dialogue_ratio(f"Me miró fijo y dijo: {quoted}")
    assert (words, quotes) == (4, 1)


@pytest.mark.parametrize(
    "text",
    [
        "I don't know why John's car wasn't there, but it's gone and they're late.",
        "The sailors' boat left at dawn. The captain's log didn't mention it, and nobody's asked since.",
        "It was the '90s. We couldn’t leave, and James’s brother wouldn’t talk.",
    ],
)
def test_english_apostrophes_are_not_dialogue_and_survive(text: str) -> None:
    assert compute_direct_dialogue_ratio(text)[1:] == (0, 0)
    sanitized = stage_script.sanitize_script_document(
        _script(text, title="Title", channel_id="horror_nosleep_en", language="en")
    )
    narration = sanitized.scenes[0].narration_text
    assert '"' not in narration
    assert narration == sanitize_display_text(text, language="en", drop_heading_lines=True)
    for contraction in ("don't", "John's", "captain's", "couldn't", "James's"):
        if contraction in text.replace("’", "'"):
            assert contraction in narration


def test_web_script_editor_keeps_single_quoted_dialogue(tmp_path: Path) -> None:
    db = tmp_path / "studio.db"
    init_db(db)
    create_job("job_p1", CHANNEL, db_path=db)
    run_dir = tmp_path / "runs" / "job_p1"
    run_dir.mkdir(parents=True)
    save_json_model(_script("Todo empezó en mayo."), run_dir / "02_script.json")
    client = TestClient(
        create_app(runs_dir=tmp_path / "runs", channels_dir=REPO_ROOT / "channels", db_path=db),
        base_url="http://127.0.0.1",
    )
    res = client.patch(
        "/api/jobs/job_p1/script",
        json={"patches": [{"scene_id": 1, "narration_text": "'No pienso firmar nada', me dijo."}]},
    )
    assert res.status_code == 200, res.text
    assert res.json()["script"]["scenes"][0]["narration_text"] == '"No pienso firmar nada", me dijo.'
