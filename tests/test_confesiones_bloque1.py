"""Bloque 1 de la hoja de ruta de `confesiones`: pausas reales de Edge TTS, placa ACTUALIZACIÓN sin pérdida
de subtítulos y actualizaciones únicamente en el Acto 4."""

from __future__ import annotations

import importlib
import re
import types
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src import audio_master
from src.audio_master import (
    AUDIOBOOK_UPDATE_PAUSE_MS,
    TTS_SAMPLE_RATE,
    concat_scene_clips,
    scene_opens_with_update,
    synthesize_script_scenes,
    tighten_speech_silences_wav,
    trim_dead_silences_wav,
)
from src.models import AudioManifest, Scene, SceneTiming, ScriptDocument, TimestampsDocument, WordTimestamp
from src.script_guards import (
    detect_confession_misplaced_updates,
    detect_confession_missing_updates,
    run_script_console_qa_gate,
)
from src.subtitles import (
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    resolve_intro_suppression_ms,
    resolve_subtitle_style,
    validate_subtitle_token_coverage,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
stage_audio = importlib.import_module("src.stages.02_audio")
stage_script = importlib.import_module("src.stages.01_script")

EDGE_LEAD_SEC, EDGE_TAIL_SEC, VOICE_SEC = 0.2, 0.86, 0.6


def _write(path: Path, *parts: tuple[str, float]) -> Path:
    chunks = []
    for kind, sec in parts:
        t = np.arange(round(sec * TTS_SAMPLE_RATE)) / TTS_SAMPLE_RATE
        chunks.append(0.3 * np.sin(2 * np.pi * 220 * t) if kind == "voz" else np.zeros(t.size))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes((np.concatenate(chunks) * 32767).astype("<i2").tobytes())
    return path


def _silences(path: Path, min_sec: float = 0.1) -> tuple[float, list[float]]:
    """`(duración, silencios internos y de borde en segundos)` con umbral de -45 dBFS."""
    with wave.open(str(path), "rb") as wf:
        x = np.frombuffer(wf.readframes(wf.getnframes()), "<i2") / 32768.0
    hop = TTS_SAMPLE_RATE // 200
    n = x.size // hop
    quiet = 10 * np.log10((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12) < -45
    edges = np.diff(np.r_[0, quiet.astype(int), 0])
    runs = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * 0.005
    return x.size / TTS_SAMPLE_RATE, [float(r) for r in runs if r >= min_sec]


class _EdgeLikeTTS:
    language = "es"

    def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> Path:
        return _write(output_wav, ("sil", EDGE_LEAD_SEC), ("voz", VOICE_SEC), ("sil", EDGE_TAIL_SEC))


def _scene(scene_id: int, text: str, title: str | None = None) -> Scene:
    return Scene(scene_id=scene_id, chapter_title=title, narration_text=text, visual_prompt="casa", mood="tense")


# --- (a) Pausas ---------------------------------------------------------------------------------------


def test_edge_tts_pauses_match_confesiones_config(tmp_path: Path) -> None:
    tts_cfg = load_channel_config("confesiones_venganza_es")[0].tts
    text = (
        "Abrí la puerta. Ella estaba sentada. No dijo nada.\n\n"
        "Dejé las llaves sobre la mesa.\n\n"
        "Actualización: me llamó tres semanas después."
    )
    clips = synthesize_script_scenes(
        [_scene(1, text), _scene(2, "Cerré la cuenta.")],
        _EdgeLikeTTS(),  # type: ignore[arg-type]
        "v",
        tmp_path,
        pacing_profile=tts_cfg.pacing_profile,
        sentence_pause_ms_range=tts_cfg.sentence_pause_ms_range,
        paragraph_pause_ms_range=tts_cfg.paragraph_pause_ms_range,
        scene_pause_ms_range=tts_cfg.scene_pause_ms_range,
        update_pause_ms_range=tts_cfg.update_pause_ms_range,
    )
    _, pauses = _silences(clips[0].wav_path)
    ranges = [tts_cfg.sentence_pause_ms_range] * 2 + [tts_cfg.paragraph_pause_ms_range, tts_cfg.update_pause_ms_range]
    assert len(pauses) == len(ranges)
    for pause, (low, high) in zip(pauses, ranges):
        assert low / 1000 - 0.03 <= pause <= high / 1000 + 0.03

    timings, _ = concat_scene_clips(clips, tmp_path / "voz.wav")
    _, all_pauses = _silences(tmp_path / "voz.wav")
    assert len(timings) == 2
    assert 0.5 <= all_pauses[-1] <= 0.7  # cambio de escena
    assert max(all_pauses) <= 0.75


def test_cached_edge_clips_are_tightened_without_touching_update_pause(tmp_path: Path) -> None:
    clip = _write(
        tmp_path / "c.wav",
        ("sil", 0.2), ("voz", 1), ("sil", 1.31), ("voz", 1), ("sil", 0.5), ("voz", 1), ("sil", 0.7), ("voz", 1), ("sil", 0.86),
    )  # fmt: skip
    kwargs = {"max_silence_ms": AUDIOBOOK_UPDATE_PAUSE_MS + 100, "target_silence_ms": 250}
    assert tighten_speech_silences_wav(clip, **kwargs)
    duration, pauses = _silences(clip)
    assert pauses == pytest.approx([0.25, 0.5, 0.7], abs=0.03)
    assert duration == pytest.approx(4 + 1.45 + 0.05, abs=0.03)
    assert not tighten_speech_silences_wav(clip, **kwargs)  # idempotente


def test_tighten_leaves_silent_wav_untouched(tmp_path: Path) -> None:
    clip = _write(tmp_path / "c.wav", ("sil", 1.0))
    before = clip.read_bytes()
    assert not tighten_speech_silences_wav(clip, max_silence_ms=600, target_silence_ms=250)
    assert clip.read_bytes() == before


@pytest.mark.parametrize("channel_id", ["scifi_hfy_en", "relatos_nocturnos_es", "misterio_es"])
def test_other_channels_never_use_tight_silences(tmp_path: Path, channel_id: str) -> None:
    cfg = load_channel_config(channel_id)[0]
    profile = audio_master.resolve_pacing_profile(cfg.tts.pacing_profile, cfg.channel_mode)
    assert profile != "audiobook"
    with patch.object(audio_master, "tighten_speech_silences_wav", side_effect=AssertionError("no debe usarse")):
        clips = synthesize_script_scenes(
            [_scene(1, "The door was open. She sat there.")],
            _EdgeLikeTTS(),  # type: ignore[arg-type]
            "v",
            tmp_path,
            pacing_profile=profile,
            sentence_pause_ms_range=cfg.tts.sentence_pause_ms_range,
        )
    _, pauses = _silences(clips[0].wav_path)
    low = cfg.tts.sentence_pause_ms_range[0] if cfg.tts.sentence_pause_ms_range else 320
    assert pauses[1] >= EDGE_LEAD_SEC + EDGE_TAIL_SEC + (low - 60) / 1000 - 0.03


def test_trim_dead_silences_command_is_unchanged_for_relatos(tmp_path: Path) -> None:
    clip = _write(tmp_path / "c.wav", ("voz", 1), ("sil", 2), ("voz", 1))
    with patch.object(audio_master, "run_cmd", wraps=audio_master.run_cmd) as spy:
        trim_dead_silences_wav(clip, max_silence_sec=audio_master.RELATOS_MAX_INTRA_SCENE_SILENCE_SEC)
    cmd = spy.call_args.args[0]
    assert cmd[cmd.index("-af") + 1] == (
        "silenceremove=stop_periods=-1:stop_duration=0.85:stop_threshold=-45.0dB:stop_silence=0.35"
    )


# --- (b) Placa ACTUALIZACIÓN --------------------------------------------------------------------------


def _words(text: str, start_ms: int, step_ms: int = 200) -> list[WordTimestamp]:
    return [
        WordTimestamp(word=w, start_ms=start_ms + i * step_ms, end_ms=start_ms + (i + 1) * step_ms, probability=0.9)
        for i, w in enumerate(text.split())
    ]


def test_update_cards_sit_in_real_gap_and_keep_every_word(tmp_path: Path) -> None:
    """Regresión de `20261231_005` (título de capítulo) + anuncio hablado a mitad de escena."""
    first = "¿Soy el malo por mandar los chats a sus padres?"
    titled = "La verdad es que esperaba un escándalo aún mayor con mis viejos."
    before, spoken = "Firmé los papeles ese mismo lunes.", "Actualización: tres semanas después me llamó llorando."
    script = ScriptDocument(
        job_id="j",
        channel_id="confesiones_venganza_es",
        title="Mandé los chats",
        language="es",
        target_duration_sec=30,
        scenes=[_scene(1, first), _scene(2, titled, "Actualización 1"), _scene(3, f"{before}\n\n{spoken}", "Cierre")],
    )
    w1, w2, w3, w4 = _words(first, 4000), _words(titled, 7100), _words(before, 10100), _words(spoken, 12400)
    timings = [
        SceneTiming(scene_id=1, start_ms=4000, end_ms=w1[-1].end_ms),
        SceneTiming(scene_id=2, start_ms=7100, end_ms=w2[-1].end_ms),
        SceneTiming(scene_id=3, start_ms=10100, end_ms=w4[-1].end_ms),
    ]
    raw = TimestampsDocument(language="es", words=[*_words("Mandé los chats", 0), *w1, *w2, *w3, *w4])
    ts = align_timestamps_with_script(raw, script, scene_timings=timings)

    cards = stage_audio.resolve_update_card_ranges_sec(script, timings, ts.words)
    assert [c[0] for c in cards] == pytest.approx([7.1 - 0.38, 12.4 - 0.38])
    for start, end in cards:
        assert end - start == pytest.approx(1.6)
        assert not [w for w in ts.words if w.start_ms < start * 1000 < w.end_ms]  # entra en un hueco real

    manifest = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=15,
        lufs_measured=-16,
        title_intro_end_ms=3500,
        hook_end_sec=3.5,
        update_timestamps=cards,
        scene_timings=timings,
    )
    assert resolve_intro_suppression_ms(manifest, intro_card_enabled=False) is None
    before_ms = resolve_intro_suppression_ms(manifest, intro_card_enabled=True)
    assert before_ms == 3500
    ass, srt = tmp_path / "s.ass", tmp_path / "s.srt"
    mode = "confesiones_venganza"
    compile_ass_subtitles(
        ts, resolve_subtitle_style("dastories_clean", mode), ass, channel_mode=mode, suppress_before_ms=before_ms
    )
    compile_srt_captions(ts, srt, channel_mode=mode, suppress_before_ms=before_ms)
    for path in (ass, srt):
        report = validate_subtitle_token_coverage(script, path, language="es", raise_on_error=True)
        assert report.missing_token_count == 0
        assert "Actualización:" in path.read_text(encoding="utf-8")


def test_scene_opens_with_update_prefers_narration_over_title() -> None:
    assert scene_opens_with_update(_scene(1, "Actualización: volvió."))
    assert scene_opens_with_update(_scene(1, "La semana fue tensa.", "Actualización: la caída"))
    assert not scene_opens_with_update(_scene(1, "Firmé todo. Actualización: volvió.", "Actualización 1 y 2"))
    assert not scene_opens_with_update(_scene(1, "Esperé una actualización del banco."))


# --- (c) Actualizaciones solo en el Acto 4 ------------------------------------------------------------

_ACT4 = (
    "Firmé los papeles ese lunes.\n\n"
    "Actualización: tres semanas después Sofía perdió el crédito y me llamó llorando a la oficina.\n\n"
    "Segunda actualización, tres meses después: recuperé mi dinero y corté todo contacto con ella."
)
_PLAIN = '"No voy a firmar nada", me dijo. "Entonces hablamos con la abogada", le contesté con calma.'


def _confession(**overrides: str) -> list[Scene]:
    texts = {f"s{i}": _PLAIN for i in range(1, 7)} | {"s5": _ACT4} | overrides
    return [_scene(i, texts[f"s{i}"]) for i in range(1, 7)]


def test_updates_in_act4_pass() -> None:
    assert detect_confession_missing_updates(_confession()) is None
    assert detect_confession_misplaced_updates(_confession()) == []
    five = _confession()[:5]  # sin outro, el Acto 4 es la última escena
    assert detect_confession_missing_updates(five) is None
    assert detect_confession_misplaced_updates(five) == []


def test_updates_in_earlier_acts_do_not_count_for_act4() -> None:
    res = detect_confession_missing_updates(_confession(s2=_ACT4, s5=_PLAIN))
    assert res is not None and res[0] == 5 and "0/2" in res[1]


@pytest.mark.parametrize("sid", [1, 2, 3, 4])
def test_update_outside_act4_is_blocking_error(sid: int) -> None:
    scenes = _confession(**{f"s{sid}": f"{_PLAIN}\n\nActualización: al día siguiente recibí un correo suyo."})
    script = ScriptDocument(
        job_id="j",
        channel_id="confesiones_venganza_es",
        title="Mi cuñada",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )
    cfg = load_channel_config("confesiones_venganza_es")[0]
    report = run_script_console_qa_gate(script, channel_cfg=cfg, blueprint=types.SimpleNamespace(), test_mode=False)
    hits = [f for f in report.errors if f.category == "confession_misplaced_updates"]
    assert [f.scene_id for f in hits] == [sid]
    assert hits[0].category in stage_script._BLOCKING_QA_GATE_CATEGORIES
    assert not [f for f in report.findings if f.category == "confession_missing_updates"]


@pytest.mark.parametrize("bad_scene", [1, 5])
def test_repair_prompt_only_offers_updates_for_act4(bad_scene: int) -> None:
    from src.models import ContemporarySceneRegenerationOutput
    from src.providers.llm import LLMResponse

    opening = f"¿Soy el malo por cortar todo contacto con mi cuñada? {_PLAIN}"
    bad = {1: {"s1": f"{opening}\n\nActualización: al día siguiente recibí un correo suyo."}, 5: {"s1": opening, "s5": _PLAIN}}
    fixed = {1: opening, 5: _ACT4}
    script = ScriptDocument(
        job_id="j",
        channel_id="confesiones_venganza_es",
        title="Mi cuñada",
        language="es",
        target_duration_sec=1320,
        scenes=_confession(**bad[bad_scene]),
    )
    prompts: dict[int, str] = {}

    class _Provider:
        def generate(self, *, system: str, prompt: str, **_kw: object) -> LLMResponse:
            sid = next(i for i in range(1, 7) if re.search(rf"ÚNICAMENTE (en )?la Escena {i} ", system))
            prompts.setdefault(sid, system)
            text = fixed.get(sid, _PLAIN)
            return LLMResponse(
                content=text
                if _kw.get("json_schema") is None
                else ContemporarySceneRegenerationOutput(narration_text=text, chapter_title=None, visual_prompt=None),
                input_tokens=1,
                output_tokens=1,
                model="m",
                estimated_cost_usd=0.0,
            )

    real_gate = stage_script.run_script_console_qa_gate

    def _only_update_findings(*args: object, **kwargs: object):  # aisla el caso de otras reglas de prosa
        report = real_gate(*args, **{**kwargs, "blueprint": types.SimpleNamespace()})
        report.findings[:] = [f for f in report.findings if "_updates" in f.category]
        return report

    with patch.object(stage_script, "run_script_console_qa_gate", _only_update_findings):
        repaired = stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="j",
            script=script,
            channel_cfg=load_channel_config("confesiones_venganza_es")[0],
            prompts_root=REPO_ROOT / "prompts",
            provider=_Provider(),
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=2000,
            blueprint=None,
            test_mode=False,
        )
    assert list(prompts) == [bad_scene]
    system = prompts[bad_scene]
    assert "ACTO_4]]" not in system
    assert ("EXACTAMENTE 2 actualizaciones" in system) == (bad_scene == 5)
    assert ("PROHIBIDO AGREGAR ACTUALIZACIONES" in system) == (bad_scene == 1)
    assert detect_confession_missing_updates(repaired.scenes) is None
    assert detect_confession_misplaced_updates(repaired.scenes) == []
