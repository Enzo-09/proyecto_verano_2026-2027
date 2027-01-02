"""Paridad voz/subtítulos, apertura con tarjeta y resaltado palabra por palabra de `confesiones_venganza`."""

from __future__ import annotations

import importlib
import re
import types
from pathlib import Path

import pytest

import src.video_render as vr
from src.audio_master import MasterResult, generate_silence_wav
from src.display_text import build_display_script, build_display_timestamps
from src.metadata_gen import compute_chapters
from src.models import (
    AudioManifest,
    Scene,
    SceneTiming,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
    save_json_model,
)
from src.subtitles import (
    _extract_subtitle_cues,
    compile_ass_subtitles,
    compile_srt_captions,
    resolve_subtitle_style,
)
from src.tts_text_normalizer import (
    build_spoken_script,
    normalize_text_for_tts,
    resolve_spoken_title,
    sanitize_display_text,
    strip_script_dialogue_voice_tags,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
MODE = "confesiones_venganza"
CHANNEL = "confesiones_venganza_es"
CFG = load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0]
stage_audio = importlib.import_module("src.stages.02_audio")
stage_video = importlib.import_module("src.stages.03_video")

TITLE = "Mi jefe me humilló… y los tres clientes principales se fueron conmigo"
OPENING = "¿Soy el malo por llevarme a los clientes? Trabajaba para Sánchez & Asociados."
BODY = (
    "Todos conocían la personalidad del CEO, un tipo que cobraba $12,500 por mes y repartía el 50% del bono. "
    '[VOZ_FEMENINA]"Firmá el contrato; no hay otra opción…", me dijo la Sra. López.'
)


def _script(*narrations: str, title: str = TITLE) -> ScriptDocument:
    return ScriptDocument(
        job_id="20270102_001",
        channel_id=CHANNEL,
        title=title,
        language="es",
        target_duration_sec=40,
        scenes=[
            Scene(scene_id=i, narration_text=text, visual_prompt="oficina", mood="tenso")
            for i, text in enumerate(narrations, start=1)
        ],
    )


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _heard(text: str) -> list[str]:
    """Palabras que salen del parlante: todo proveedor TTS normaliza de nuevo lo que recibe."""
    return _words(normalize_text_for_tts(text, language="es"))


def _read(path: Path) -> list[str]:
    return _words(" ".join(text for _, _, text in _extract_subtitle_cues(path)))


# --- 1. Mismo texto para la voz y los subtítulos ------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("la personalidad del CEO, siempre", "la personalidad del director general, siempre"),
        ("Sánchez & Asociados", "Sánchez y Asociados"),
        ("me debía $12,500 en total", "me debía doce mil quinientos dólares en total"),
        ("el 50% del bono", "el cincuenta por ciento del bono"),
        ("la Sra. López", "la Señora López"),
    ],
)
def test_spoken_script_writes_what_the_voice_says(written: str, spoken: str) -> None:
    assert _words(build_spoken_script(_script(written)).scenes[0].narration_text) == _words(spoken)


@pytest.mark.parametrize("text", [OPENING, BODY, "Pagué $5,000 dólares para formalizar todo.", "Nací en 1990 a las 3:00."])
def test_spoken_script_is_stable_for_tts_and_for_subtitles(text: str) -> None:
    spoken = strip_script_dialogue_voice_tags(build_spoken_script(_script(text))).scenes[0].narration_text
    assert normalize_text_for_tts(spoken, language="es") == spoken, "El proveedor ya no cambia nada"
    assert sanitize_display_text(spoken, language="es", drop_heading_lines=True) == spoken


def test_spoken_script_keeps_voice_tags_paragraphs_and_natural_spelling() -> None:
    script = _script('Revisé el WiFi del CEO.\n\n[VOZ_FEMENINA]"Hablá con el CEO", me dijo.')
    spoken = build_spoken_script(script).scenes[0].narration_text
    assert spoken == (
        'Revisé el WiFi del director general.\n\n[VOZ_FEMENINA]"Hablá con el director general", me dijo.'
    )
    assert "CEO" in script.scenes[0].narration_text, "`02_script.json` no se toca"


# --- Etapa 02 real (solo se simulan TTS, Whisper y máster) --------------------------------------------


def _run_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: ScriptDocument, *, force: bool = True
) -> tuple[stage_audio.AudioStageResult, list[str]]:
    cfg = load_channel_config(CHANNEL, channels_dir=REPO_ROOT / "channels")[0]
    run_dir = tmp_path / "runs" / script.job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json_model(script, run_dir / "02_script.json")
    calls: list[str] = []

    class _TTS:
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> Path:
            calls.append(text)
            return generate_silence_wav(len(text.split()) * 300, output_wav)

    timings: list[SceneTiming] = []
    original_concat = stage_audio.concat_scene_clips

    def _concat(*args: object, **kwargs: object) -> tuple[list[SceneTiming], float]:
        result = original_concat(*args, **kwargs)
        timings[:] = result[0]
        return result

    def _whisper(_wav: Path, _lang: str, **_kw: object) -> TimestampsDocument:
        """Oye el título y después cada escena dentro de su ventana."""
        heard: list[WordTimestamp] = []
        scenes = strip_script_dialogue_voice_tags(script).scenes
        for text, start, end in [
            (script.title, 0, timings[0].start_ms - 450),
            *((s.narration_text, t.start_ms, t.end_ms) for s, t in zip(scenes, timings, strict=True)),
        ]:
            tokens = normalize_text_for_tts(text, language="es").split()
            step = max(40, (end - start) // len(tokens))
            heard.extend(
                WordTimestamp(word=w, start_ms=start + i * step, end_ms=start + i * step + step - 10, probability=0.9)
                for i, w in enumerate(tokens)
            )
        return TimestampsDocument(language="es", words=heard)

    def _master(voice: Path, out: Path, **_kw: object) -> MasterResult:
        Path(out).write_bytes(Path(voice).read_bytes())
        return MasterResult(master_wav=Path(out), duration_sec=40.0, lufs_measured=-16.0, ambient_used=None)

    ok = types.SimpleNamespace(ok=True, errors=[], warnings=[], summary="OK")
    monkeypatch.setattr(stage_audio, "run_script_console_qa_gate", lambda *_a, **_k: ok)
    for name in ("enforce_script_qa_gate", "run_audio_clips_qa_gate", "unload_ollama_models_for_vram_hygiene"):
        monkeypatch.setattr(stage_audio, name, lambda *_a, **_k: None)
    monkeypatch.setattr(stage_audio, "tighten_speech_silences_wav", lambda path, **_k: path)
    monkeypatch.setattr(stage_audio, "concat_scene_clips", _concat)
    monkeypatch.setattr(stage_audio, "master_audio", _master)
    try:
        result = stage_audio.run_audio_stage(
            script.job_id,
            channel_cfg=cfg,
            test_mode=True,
            force=force,
            runs_dir=tmp_path / "runs",
            db_path=tmp_path / "t.db",
            tts=_TTS(),
            aligner=_whisper,
        )
    finally:
        monkeypatch.setattr(stage_audio, "concat_scene_clips", original_concat)
    return result, calls


def test_voice_reads_the_expanded_text_and_subtitles_show_the_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, calls = _run_audio(tmp_path, monkeypatch, _script(OPENING, BODY))
    assert calls[-1] == TITLE, "El título se sintetiza aparte, después de las escenas"
    heard = [word for text in calls[:-1] for word in _heard(text)]
    assert "director" in heard and "ceo" not in heard
    written = _words(" ".join(sc.narration_text for sc in build_display_script(_script(OPENING, BODY)).scenes))
    assert "ceo" in written and "director" not in written
    assert _read(result.subtitles_path) == written
    assert _read(result.captions_srt_path) == written


# --- 2. Tarjeta inicial -------------------------------------------------------------------------------


def test_card_reads_its_title_without_subtitles_and_story_starts_when_it_leaves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script(OPENING, BODY)
    result, calls = _run_audio(tmp_path, monkeypatch, script)
    manifest = result.manifest
    card_end_ms = round(manifest.hook_end_sec * 1000)
    assert card_end_ms == manifest.scene_timings[0].start_ms, "La historia arranca apenas se va la tarjeta"
    assert manifest.title_intro_end_ms < card_end_ms, "El título se lee entero con la tarjeta en pantalla"

    for path in (result.subtitles_path, result.captions_srt_path):
        cues = _extract_subtitle_cues(path)
        assert cues[0][0] >= card_end_ms - 10, "Ningún subtítulo durante la tarjeta (ASS redondea a 10 ms)"
        assert cues[0][0] - card_end_ms <= 50, "Ni demora después"
        assert cues[0][2].startswith("¿Soy el malo")
        assert "clientes principales" not in " ".join(text for _, _, text in cues)

    # La tarjeta del render muestra el texto que se leyó y dura lo mismo.
    shown: list[str] = []
    cmds: list[list[str]] = []
    monkeypatch.setattr(vr, "run_cmd", lambda cmd, **_kw: cmds.append(list(cmd)))
    monkeypatch.setattr(vr, "get_media_duration_sec", lambda *_a, **_kw: 1800.0)
    monkeypatch.setattr(vr, "detect_gameplay_hard_cuts", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        vr, "render_confesiones_intro_card", lambda path, **kw: shown.append(kw["episode_title"]) or path
    )
    vr.render_confesiones_gameplay_video(
        tmp_path / "m.wav",
        tmp_path / "out.mp4",
        gameplay_clips=[tmp_path / "parkour_01.mp4"],
        episode_title=build_display_script(script).title,
        script=script,
        audio_manifest=manifest,
        audio_duration=40.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="libx264",
    )
    assert shown == [calls[-1]]
    assert f"enable='between(t,0,{card_end_ms / 1000:.3f})'" in " ".join(cmds[-1])


@pytest.mark.parametrize(
    ("title", "card"),
    [
        (TITLE, TITLE),
        ("Mi suegra arruinó la cena; dejé de pagarle el alquiler", "Mi suegra arruinó la cena; dejé de pagarle el alquiler"),
        ("El CEO me humilló", "El director general me humilló"),
    ],
)
def test_card_title_only_changes_when_the_voice_says_other_words(title: str, card: str) -> None:
    assert resolve_spoken_title(title, language="es") == card
    assert _heard(card) == _words(card)


def test_title_that_repeats_the_hook_is_still_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    title = "¿Soy el malo por llevarme a los clientes de mi jefe?"
    result, calls = _run_audio(tmp_path, monkeypatch, _script(OPENING, BODY, title=title))
    assert calls[-1] == title and result.manifest.title_intro_end_ms


def test_changed_title_is_read_again_without_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script(OPENING, BODY)
    _run_audio(tmp_path, monkeypatch, script)
    renamed = script.model_copy(update={"title": "Renuncié y se fueron todos conmigo"})
    _, calls = _run_audio(tmp_path, monkeypatch, renamed, force=False)
    assert calls == ["Renuncié y se fueron todos conmigo"], "Solo se vuelve a sintetizar el título"


def test_spoken_title_does_not_open_a_chapter_of_its_own() -> None:
    script = _script(OPENING, BODY)
    script.scenes[0].chapter_title, script.scenes[1].chapter_title = "La reunión anual", "El contrato"
    manifest = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=90.0,
        lufs_measured=-16.0,
        title_intro_end_ms=6000,
        hook_end_sec=6.45,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=6450, end_ms=40000),
            SceneTiming(scene_id=2, start_ms=41000, end_ms=90000),
        ],
    )
    assert [(c.start_sec, c.title) for c in compute_chapters(script, manifest)] == [
        (0, "La reunión anual"),
        (41, "El contrato"),
    ]


def test_video_stage_detects_subtitles_written_before_the_fix(tmp_path: Path) -> None:
    script = _script("El CEO tenía veintiocho años y me debía $250,000 desde la fusión.")
    spoken, display = build_spoken_script(script), build_display_script(script)
    tokens = spoken.scenes[0].narration_text.split()
    old = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word=w, start_ms=i * 300, end_ms=i * 300 + 280, probability=0.9) for i, w in enumerate(tokens)
        ],
    )
    srt = tmp_path / "05_captions.srt"
    compile_srt_captions(old, srt, channel_mode=MODE)
    assert stage_video._subtitles_differ_from_script(display, srt)
    shown = build_display_timestamps(old, script, cast_bible=None, tts_cfg=CFG.tts)
    compile_srt_captions(shown, srt, channel_mode=MODE)
    assert not stage_video._subtitles_differ_from_script(display, srt)
    assert _read(srt) == _words("El CEO tenía 28 años y me debía $250,000 desde la fusión.")


# --- 3. Resaltado palabra activa ----------------------------------------------------------------------

_YELLOW, _WHITE = "&H000AD6FF&", "&H00FFFFFF&"


def _yellow_words(text: str, at_ms: int) -> list[str]:
    """Evalúa los `\\c` y `\\t` de un diálogo como lo hace libass en el instante `at_ms` del cue."""
    yellow = []
    for tags, word in re.findall(r"\{([^}]*)\}([^{]+)", text):
        color = re.match(r"\\c(&H\w+&)", tags).group(1)
        for end, target in re.findall(r"\\t\(\d+,(\d+),\\c(&H\w+&)\)", tags):
            color = target if at_ms >= int(end) else color
        assert color in (_YELLOW, _WHITE)
        if color == _YELLOW:
            yellow.append(word.strip())
    return yellow


def test_exactly_the_active_word_is_yellow_in_every_cue(tmp_path: Path) -> None:
    text = "Firmé el divorcio esa noche, con las pruebas del abogado, y nadie me creyó. Después, una pausa larga."
    words, cursor = [], 1000
    for idx, token in enumerate(text.split()):
        length = 120 + 37 * (idx % 6)
        words.append(WordTimestamp(word=token, start_ms=cursor, end_ms=cursor + length, probability=0.9))
        cursor += length + (900 if token.endswith(".") else 25 * (idx % 4))
    style = resolve_subtitle_style("dastories_clean", MODE)
    assert style["bold"] == -1 and style["italic"] == 0
    ass = compile_ass_subtitles(
        TimestampsDocument(language="es", words=words), style, tmp_path / "s.ass", channel_mode=MODE
    )
    dialogues = [ln.split(",", 9) for ln in ass.read_text(encoding="utf-8").splitlines() if ln.startswith("Dialogue:")]
    cues = _extract_subtitle_cues(ass)
    assert len(dialogues) == len(cues) > 3
    assert " ".join(cue[2] for cue in cues) == text
    for (start, end, _plain), parts in zip(cues, dialogues, strict=True):
        for offset in range(0, end - start, 20):
            assert len(_yellow_words(parts[9], offset)) == 1, "Nunca todo en blanco ni dos palabras a la vez"
    # Y la resaltada es la que se está diciendo.
    for word in words:
        middle = (word.start_ms + word.end_ms) // 2
        idx = next(i for i, (start, end, _p) in enumerate(cues) if start <= middle < end)
        assert _yellow_words(dialogues[idx][9], middle - cues[idx][0]) == [word.word]
