"""Prioridad 3 de `AUDIT_CONFESIONES.md`: segunda voz real, máster a 48 kHz y miniaturas con más carga emocional."""

from __future__ import annotations

import importlib
import json
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from src.audio_master import (
    AMBIENT_BED_PRESETS,
    DIALOGUE_INLINE_PAUSE_MS,
    MASTER_SAMPLE_RATE,
    build_master_mix_filter,
    master_audio,
    parse_dialogue_voice_segments,
    segment_narration_for_pauses,
)
from src.models import Scene, ScriptDocument, TimestampsDocument, WordTimestamp, save_json_model
from src.providers.tts import TTS_SAMPLE_RATE, resolve_secondary_voice_for_provider
from src.script_guards import compute_direct_dialogue_ratio, run_script_console_qa_gate
from src.tts_text_normalizer import (
    normalize_dialogue_voice_tags,
    strip_dialogue_voice_tags,
    strip_script_dialogue_voice_tags,
)
from src.utils import load_channel_config, run_cmd

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANNEL = "confesiones_venganza_es"
NARRATOR = "es-MX-JorgeNeural"
SECOND = "es-CO-SalomeNeural"
stage_audio = importlib.import_module("src.stages.02_audio")
stage_script = importlib.import_module("src.stages.01_script")

TAGGED = (
    "¿Soy el malo por vender la casa? Valeria dejó el anillo sobre la mesa. "
    '[VOZ_FEMENINA]"No voy a firmar. Nunca. ¿Me oíste?", me dijo. '
    '"Ya está firmado", le contesté. [VOZ_FEMENINA]"Mientes".\n\n'
    "Esa noche guardé el contrato y cerré la puerta."
)


def _script(narration: str = TAGGED) -> ScriptDocument:
    return ScriptDocument(
        job_id="job_p3",
        channel_id=CHANNEL,
        title="Vendí la casa que mi esposa creía suya",
        language="es",
        target_duration_sec=40,
        scenes=[Scene(scene_id=1, narration_text=narration, visual_prompt="sala", mood="tenso")],
    )


def _channel():
    return load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0]


def _sample_rate(path: Path) -> int:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate"]
    return int(run_cmd([*cmd, "-of", "csv=p=0", str(path)]).stdout.strip())


def _write_tone(path: Path, seconds: float, hz: float = 220.0) -> Path:
    t = np.arange(round(seconds * TTS_SAMPLE_RATE)) / TTS_SAMPLE_RATE
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes((0.3 * np.sin(2 * np.pi * hz * t) * 32767).astype("<i2").tobytes())
    return path


# --- 1. Segunda voz -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('[voz femenina]: "No."', '[VOZ_FEMENINA]"No."'),
        ('Dijo: "[VOZ_FEMENINA] No voy."', 'Dijo: [VOZ_FEMENINA]"No voy."'),
        ('"Hola." [VOZ_FEMENINA] "Chau."', '"Hola." [VOZ_FEMENINA]"Chau."'),
        ("Sin etiquetas.", "Sin etiquetas."),
    ],
)
def test_llm_tag_variants_are_unified(raw: str, expected: str) -> None:
    assert normalize_dialogue_voice_tags(raw) == expected


def test_tags_survive_script_stage_but_other_brackets_do_not() -> None:
    """Antes los dos sanitizadores de la etapa 01 borraban cualquier corchete y la segunda voz nunca sonaba."""
    raw = TAGGED.replace("Esa noche", "[pausa dramática] Esa noche").replace('"Mientes"', "'Mientes'")
    cleaned = stage_script._clean_llm_narration(raw, language="es")
    assert cleaned == TAGGED
    script = stage_script.sanitize_script_document(_script(cleaned))
    assert script.scenes[0].narration_text == TAGGED
    assert stage_script.sanitize_script_document(script) == script
    # No suman palabras a los presupuestos por escena
    assert len(TAGGED.split()) == len(strip_dialogue_voice_tags(TAGGED).split())


def test_whole_quote_keeps_second_voice_and_punctuation_is_not_spoken_alone() -> None:
    segments = segment_narration_for_pauses(TAGGED, pacing_profile="audiobook")
    spoken = [(t, tag, pause) for seg, pause in segments for t, tag in parse_dialogue_voice_segments(seg)]
    assert [t for t, tag, _ in spoken if tag] == ['"No voy a firmar. Nunca. ¿Me oíste?"', '"Mientes"']
    after_quote = spoken[[t for t, _, _ in spoken].index('"No voy a firmar. Nunca. ¿Me oíste?"') + 1]
    assert after_quote[0] == "me dijo."
    assert ('"No voy a firmar. Nunca. ¿Me oíste?"', "VOZ_FEMENINA", DIALOGUE_INLINE_PAUSE_MS) in spoken
    assert ('"Mientes"', "VOZ_FEMENINA", 500) in spoken  # conserva la pausa de párrafo


def test_qa_measures_only_what_is_heard() -> None:
    clean = strip_dialogue_voice_tags(TAGGED)
    assert compute_direct_dialogue_ratio(TAGGED) == compute_direct_dialogue_ratio(clean)
    cfg = _channel()
    reports = [run_script_console_qa_gate(_script(t), channel_cfg=cfg, test_mode=True) for t in (TAGGED, clean)]
    assert reports[0].findings == reports[1].findings
    untouched = _script(clean)
    assert strip_script_dialogue_voice_tags(untouched) is untouched


def test_second_voice_has_local_equivalent_when_job_uses_kokoro() -> None:
    assert resolve_secondary_voice_for_provider(SECOND, "kokoro") == "ef_dora"
    assert resolve_secondary_voice_for_provider(SECOND, "edge") == SECOND
    assert resolve_secondary_voice_for_provider("ef_dora", "kokoro") == "ef_dora"
    assert resolve_secondary_voice_for_provider(None, "kokoro") is None


def _run_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, second_voice: bool = True):
    """Etapa 02 con segmentación, máster, alineación al guion y subtítulos reales. Se simulan TTS, Whisper y gates."""
    cfg = _channel()
    if not second_voice:
        audio = cfg.audio.model_copy(update={"dialogue_voice_shift": False, "secondary_voice": None})
        cfg = cfg.model_copy(update={"audio": audio})
    script = _script()
    run_dir = tmp_path / "runs" / script.job_id
    run_dir.mkdir(parents=True)
    save_json_model(script, run_dir / "02_script.json")
    calls: list[tuple[str, str]] = []

    class _TTS:
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> Path:
            calls.append((text, voice))
            return _write_tone(Path(output_wav), 0.35 * len(text.split()))

    def _align(wav: Path, _lang: str, **_kw: object) -> TimestampsDocument:
        assert _sample_rate(Path(wav)) == TTS_SAMPLE_RATE  # Whisper sigue leyendo la voz limpia
        tokens = strip_dialogue_voice_tags(TAGGED).split()
        words = [
            WordTimestamp(word=w, start_ms=i * 350, end_ms=i * 350 + 300, probability=0.99)
            for i, w in enumerate(tokens)
        ]
        return TimestampsDocument(language="es", words=words)

    ok = types.SimpleNamespace(ok=True, errors=[], warnings=[], summary="OK")
    monkeypatch.setattr(stage_audio, "run_script_console_qa_gate", lambda *_a, **_k: ok)
    for name in ("enforce_script_qa_gate", "run_audio_clips_qa_gate", "unload_ollama_models_for_vram_hygiene"):
        monkeypatch.setattr(stage_audio, name, lambda *_a, **_k: None)

    def _run():
        return stage_audio.run_audio_stage(
            script.job_id,
            channel_cfg=cfg,
            test_mode=True,
            runs_dir=tmp_path / "runs",
            db_path=tmp_path / "t.db",
            tts=_TTS(),
            aligner=_align,
        )

    return _run, calls


def test_audio_stage_routes_tagged_lines_and_never_shows_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, calls = _run_audio(tmp_path, monkeypatch)
    res = run()
    assert [t for t, v in calls if v == SECOND] == ['"No voy a firmar. Nunca. ¿Me oíste?"', '"Mientes"']
    assert {v for _, v in calls} == {NARRATOR, SECOND}
    assert any("Ya está firmado" in t for t, v in calls if v == NARRATOR)

    outputs = [res.timestamps_path, res.subtitles_path, res.captions_srt_path]
    for text in [t for t, _ in calls] + [p.read_text(encoding="utf-8") for p in outputs]:
        assert "VOZ_FEMENINA" not in text.upper() and "xttsvoicetag" not in text
    shown = [w["word"] for w in json.loads(res.timestamps_path.read_text(encoding="utf-8"))["words"]]
    assert shown == strip_dialogue_voice_tags(TAGGED).split()

    # Máster a 48 kHz con la misma duración que la voz que se alineó
    assert _sample_rate(res.master_audio_path) == 48000
    assert _sample_rate(res.voice_clean_path) == TTS_SAMPLE_RATE
    with wave.open(str(res.voice_clean_path)) as wf:
        voice_sec = wf.getnframes() / wf.getframerate()
    assert res.manifest.duration_sec == pytest.approx(voice_sec, abs=0.005)
    assert res.manifest.scene_timings[-1].end_ms <= round(res.manifest.duration_sec * 1000) + 5

    before = len(calls)
    assert run().skipped and len(calls) == before


def test_channels_without_second_voice_ignore_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, calls = _run_audio(tmp_path, monkeypatch, second_voice=False)
    run()
    assert {v for _, v in calls} == {NARRATOR}
    clean = strip_dialogue_voice_tags(TAGGED)
    # La última llamada es el título de la tarjeta.
    assert [t for t, _ in calls[:-1]] == [t for t, _ in segment_narration_for_pauses(clean, pacing_profile="audiobook")]


# --- 2. Máster a 48 kHz -------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [{}, {"ambient_bed_track": "wind"}, {"ambient_track": "m.wav", "music_loop_crossfade_sec": 1.0}])
def test_master_is_48khz_and_keeps_duration(tmp_path: Path, options: dict[str, object]) -> None:
    voice = _write_tone(tmp_path / "voz.wav", 3.217)
    _write_tone(tmp_path / "m.wav", 5.0, 1000.0)
    res = master_audio(voice, tmp_path / "03_master.wav", ambient_dir=tmp_path, two_pass=False, **options)
    assert _sample_rate(res.master_wav) == MASTER_SAMPLE_RATE == 48000
    assert res.duration_sec == pytest.approx(3.217, abs=0.002)


@pytest.mark.parametrize("preset", sorted(AMBIENT_BED_PRESETS))
def test_noise_beds_keep_their_calibrated_source_rate(preset: str) -> None:
    """Generar el ruido a 48 kHz repartiría su energía en más banda y bajaría el lecho de los otros canales."""
    graph = build_master_mix_filter(
        voice_duration=10.0, music_gain_db=-20.0, fade_sec=1.0, has_music=False, ambient_bed_preset=preset
    )
    sources = [part for part in graph.split(";") if "anoisesrc" in part]
    assert sources and all(f"r={TTS_SAMPLE_RATE}:" in part for part in sources)
    assert "sample_rates=48000" in graph


# --- 3. Prompts ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["01b_block_writer", "01i_expand_short_scene", "01m_repair_scene_qa", "01f_script_preflight_qa"])
def test_script_prompts_ask_for_or_keep_second_voice_tags(name: str) -> None:
    assert "[VOZ_FEMENINA]" in (REPO_ROOT / "prompts" / f"{name}_confesiones_venganza.md").read_text(encoding="utf-8")


def test_thumbnail_prompts_tie_expression_and_tension_to_the_hook() -> None:
    folder = REPO_ROOT / "prompts" / "es"
    main = (folder / "04_package_metadata_confesiones_venganza.md").read_text(encoding="utf-8")
    retry = (folder / "04_package_metadata_retry_confesiones_venganza.md").read_text(encoding="utf-8")
    for text in (main, retry):
        assert "thumbnail_bg_prompt" in text and "instante que" in text and "primer plano medio" in text
        assert "4 y 7 palabras" in text or "4 a 7 palabras" in text
    assert "UNA expresión inequívoca" in main and "CARGA EMOCIONAL" in main
