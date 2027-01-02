"""Subtítulos y tarjeta de `confesiones_venganza`: cifras en pantalla, arranque sin recortes, cortes, comillas y colores."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.display_text import (
    build_display_script,
    build_display_timestamps,
    close_dialogue_quotes,
    numbers_to_digits,
)
from src.models import AudioManifest, CastBible, Scene, SceneTiming, ScriptDocument, TimestampsDocument, WordTimestamp
from src.subtitles import (
    ACTIVE_WORD_COLOR,
    SECONDARY_ACTIVE_WORD_COLOR,
    _extract_subtitle_cues,
    align_timestamps_with_script,
    compile_ass_subtitles,
    compile_srt_captions,
    resolve_intro_suppression_ms,
    resolve_subtitle_style,
    validate_subtitle_token_coverage,
)
from src.tts_text_normalizer import build_spoken_script, strip_script_dialogue_voice_tags
from src.utils import load_channel_config
from src.visual_scenes import _select_confesiones_highlight_word_indices

MODE = "confesiones_venganza"
CFG = load_channel_config("confesiones_venganza_es", channels_dir=Path(__file__).resolve().parents[1] / "channels")[0]
CAST = CastBible(
    protagonist_name="María",
    protagonist_gender="F",
    narrator_gender="female",
    narrator_role="ingeniera",
    antagonist_name="Ana",
    antagonist_gender="F",
    antagonist_relation="hermana",
    core_asset_or_conflict="la casa",
)
# Fragmentos reales de `20270102_001`
STORY = (
    "¿Soy la mala por apagar la música? Carlos, mi amigo, siempre bromeaba con eso; nunca pensé que llegaría tan lejos.\n\n"
    '[VOZ_FEMENINA]"Nadie vino por ti, solo vinieron por la comida gratis", me dijo Ana con una sonrisa burlona. '
    '"Entonces váyanse todos ahora mismo", respondí.\n\n'
    "Tengo veintiocho años. Desde hace cinco años pago la hipoteca, y la casa vale unos 250 mil dólares. "
    "Me quedé despierta hasta las tres de la mañana del sábado, después de que mis padres fallecieron, pagando todo."
)


def _script(*texts: str, title: str = "Mi hermana me humilló en mi cumpleaños") -> ScriptDocument:
    return ScriptDocument(
        job_id="t01",
        channel_id="confesiones_venganza_es",
        title=title,
        language="es",
        target_duration_sec=40,
        scenes=[
            Scene(scene_id=i, narration_text=t, visual_prompt="casa", mood="tenso") for i, t in enumerate(texts, start=1)
        ],
    )


def _spoken_words(script: ScriptDocument, start_ms: int = 0) -> TimestampsDocument:
    """Tiempos como los deja la alineación: una entrada por palabra que dice la voz, con pausa tras cada oración."""
    words, cursor = [], start_ms
    for scene in strip_script_dialogue_voice_tags(build_spoken_script(script)).scenes:
        for token in scene.narration_text.split():
            words.append(WordTimestamp(word=token, start_ms=cursor, end_ms=cursor + 260, probability=0.9))
            cursor += 280 + (260 if token[-1] in ".?!" else 0)
    return TimestampsDocument(language="es", words=words)


def _compile(script: ScriptDocument, tmp_path: Path, **kwargs: object) -> tuple[Path, Path, TimestampsDocument]:
    shown = build_display_timestamps(_spoken_words(script), script, cast_bible=CAST, tts_cfg=CFG.tts)
    ass, srt = tmp_path / "s.ass", tmp_path / "s.srt"
    compile_ass_subtitles(shown, resolve_subtitle_style("dastories_clean", MODE), ass, channel_mode=MODE, **kwargs)
    compile_srt_captions(shown, srt, channel_mode=MODE, **kwargs)
    return ass, srt, shown


# --- 1. `tts_text` y `display_text` -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("tengo veintiocho años", "tengo 28 años"),
        ("desde hace cinco años", "desde hace 5 años"),
        ("dos o tres años", "2 o 3 años"),
        ("treinta y cinco años", "35 años"),
        ("hasta las tres de la mañana del sábado", "hasta las 3:00 a.m. del sábado"),
        ("a las diez y media de la noche.", "a las 10:30 p.m."),
        ("a la una de la tarde", "a la 1:00 p.m."),
        ("las nueve menos cuarto de la noche", "las 8:45 p.m."),
        ("doscientos cincuenta mil dólares", "$250,000"),
        ("unos 250 mil dólares", "unos $250,000"),
        ("$5,000 dólares", "$5,000"),
        ("una hipoteca de $500k", "una hipoteca de $500,000"),
        ("dos millones de dólares", "$2 millones"),
        ("tres mil euros", "3,000 euros"),
        ("sesenta por ciento", "60%"),
        ("en dos mil veinticuatro", "en 2024"),
    ],
)
def test_numbers_are_shown_as_digits(written: str, shown: str) -> None:
    assert numbers_to_digits(written) == shown
    assert numbers_to_digits(shown) == shown, "Idempotente"


@pytest.mark.parametrize(
    "text", ["un año", "una hora", "los tres hermanos", "mil gracias", "cien veces", "las tres de mis primas", "uno de esos días"]
)
def test_natural_wording_is_kept(text: str) -> None:
    assert numbers_to_digits(text) == text


def test_subtitles_show_digits_while_the_voice_reads_words(tmp_path: Path) -> None:
    script = _script(STORY)
    spoken = build_spoken_script(script).scenes[0].narration_text
    assert "veintiocho años" in spoken and "doscientos cincuenta mil dólares" in spoken
    ass, srt, shown = _compile(script, tmp_path)
    for path in (ass, srt):
        text = " ".join(cue[2] for cue in _extract_subtitle_cues(path))
        for expected in ("28 años", "5 años", "$250,000", "3:00 a.m."):
            assert expected in text
        assert not re.search(r"veintiocho|cinco años|doscientos|tres de la mañana", text)
        report = validate_subtitle_token_coverage(build_display_script(script), path, raise_on_error=True)
        assert report.missing_token_count == 0

    # La cifra dura lo que tarda la voz en decirla.
    said = _spoken_words(script).words
    first = next(i for i, w in enumerate(said) if w.word == "doscientos")
    amount = next(w for w in shown.words if w.word.startswith("$250,000"))
    assert (amount.start_ms, amount.end_ms) == (said[first].start_ms, said[first + 3].end_ms)


def test_acronyms_and_card_title_keep_the_original_writing() -> None:
    display = build_display_script(_script("El CEO me debía $5,000.", title="El CEO me robó cinco mil dólares"))
    assert display.scenes[0].narration_text == "El CEO me debía $5,000."
    assert display.title == "El CEO me robó $5,000"


# --- 2. Arranque al irse la tarjeta -------------------------------------------------------------------


def _manifest(*, title_ms: int, card_sec: float, scene_start: int, scene_end: int) -> AudioManifest:
    return AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=60,
        lufs_measured=-16,
        title_intro_end_ms=title_ms,
        hook_end_sec=card_sec,
        scene_timings=[SceneTiming(scene_id=1, start_ms=scene_start, end_ms=scene_end)],
    )


def test_card_never_hides_the_first_words_of_the_story(tmp_path: Path) -> None:
    script = _script(STORY)
    manifest = _manifest(title_ms=2000, card_sec=4.2, scene_start=2450, scene_end=60000)
    assert resolve_intro_suppression_ms(manifest, intro_card_enabled=True) == 2450
    shown = build_display_timestamps(_spoken_words(script, 2450), script, cast_bible=CAST, tts_cfg=CFG.tts)
    srt = compile_srt_captions(shown, tmp_path / "s.srt", channel_mode=MODE, suppress_before_ms=2450)
    assert _extract_subtitle_cues(srt)[0][0] == 2450
    assert _extract_subtitle_cues(srt)[0][2].startswith("¿Soy la mala")


def test_words_dated_during_the_title_return_to_the_first_scene(tmp_path: Path) -> None:
    """`20261231_005`: el título repetía la pregunta, `¿Soy yo` quedó en el segundo 0 y el subtítulo empezaba en "el malo"."""
    script = _script("¿Soy yo el malo por haberle mandado las pruebas? Nadie me creyó esa noche.")
    good = _spoken_words(script, 4430).words
    wrong = [w.model_copy(update={"start_ms": i * 300, "end_ms": i * 300 + 250}) for i, w in enumerate(good[:2])] + good[2:]
    manifest = _manifest(title_ms=3984, card_sec=3.984, scene_start=4430, scene_end=good[-1].end_ms)
    aligned = align_timestamps_with_script(
        TimestampsDocument(language="es", words=wrong), build_spoken_script(script), scene_timings=manifest.scene_timings
    )
    shown = build_display_timestamps(aligned, script, cast_bible=CAST, tts_cfg=CFG.tts)
    limit = resolve_intro_suppression_ms(manifest, intro_card_enabled=True)
    srt = compile_srt_captions(shown, tmp_path / "s.srt", channel_mode=MODE, suppress_before_ms=limit)
    start, _end, text = _extract_subtitle_cues(srt)[0]
    assert start == 4430 and text.startswith("¿Soy yo el malo")


# --- 3. Cortes, comillas y colores --------------------------------------------------------------------


def test_no_orphan_words_and_balanced_quotes_in_every_cue(tmp_path: Path) -> None:
    for path in _compile(_script(STORY), tmp_path)[:2]:
        cues = [cue[2] for cue in _extract_subtitle_cues(path)]
        assert all(len(cue.split()) > 1 for cue in cues), cues
        assert all(cue.count('"') % 2 == 0 for cue in cues), cues
        assert all(len(line) <= 42 for cue in cues for line in cue.split("\n"))
        assert any(cue.endswith("tan lejos.") and len(cue.split()) >= 3 for cue in cues)
        assert not any(cue.endswith(("28", "$", "3:00")) for cue in cues), "La cifra no se separa de su unidad"


def test_a_word_isolated_by_a_long_silence_is_not_shown_early(tmp_path: Path) -> None:
    words = [("Me", 0), ("fui.", 300), ("Sola.", 2500), ("Y", 5000), ("volví.", 5300)]
    ts = TimestampsDocument(
        language="es", words=[WordTimestamp(word=w, start_ms=s, end_ms=s + 250, probability=0.9) for w, s in words]
    )
    cues = _extract_subtitle_cues(compile_srt_captions(ts, tmp_path / "s.srt", channel_mode=MODE))
    assert [cue[2] for cue in cues] == ["Me fui.", "Sola.", "Y volví."]


@pytest.mark.parametrize(
    ("text", "fixed"),
    [
        ('Me gritó: "No vales nada. Salí de la casa.', 'Me gritó: "No vales nada." Salí de la casa.'),
        ('Dijo: "Hola. "Chau", dijo.', 'Dijo: "Hola." "Chau", dijo.'),
        ('No vales nada", me dijo.', "No vales nada, me dijo."),
        ('"Vete", me dijo. «Ya», respondí.', '"Vete", me dijo. "Ya", respondí.'),
    ],
)
def test_dialogue_quotes_are_closed(text: str, fixed: str) -> None:
    assert close_dialogue_quotes(text) == fixed


def test_other_characters_are_highlighted_in_cyan(tmp_path: Path) -> None:
    ass, _srt, shown = _compile(_script(STORY), tmp_path)
    secondary = " ".join(w.word for w in shown.words if w.secondary)  # type: ignore[attr-defined]
    assert secondary == '"Nadie vino por ti, solo vinieron por la comida gratis",'
    active = {}
    for tags, word in re.findall(r"\{([^}]*)\}([^{\n]+)", ass.read_text(encoding="utf-8")):
        active[word.strip(' ",.')] = SECONDARY_ACTIVE_WORD_COLOR if SECONDARY_ACTIVE_WORD_COLOR in tags else ACTIVE_WORD_COLOR
        assert (SECONDARY_ACTIVE_WORD_COLOR in tags) != (ACTIVE_WORD_COLOR in tags)
    assert active["Nadie"] == active["comida"] == SECONDARY_ACTIVE_WORD_COLOR
    assert active["burlona"] == active["Entonces"] == active["28"] == ACTIVE_WORD_COLOR


def test_other_channels_keep_their_grouping(tmp_path: Path) -> None:
    ts = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word=w, start_ms=i * 300, end_ms=i * 300 + 280, probability=0.9)
            for i, w in enumerate('Dijo: "nadie vino por ti esa noche tan larga y fría".'.split())
        ],
    )
    cues = [c[2] for c in _extract_subtitle_cues(compile_srt_captions(ts, tmp_path / "s.srt", channel_mode="sleep_history"))]
    assert " ".join(cues).replace("\n", " ") == 'Dijo: "nadie vino por ti esa noche tan larga y fría".'


# --- 4. Tarjeta inicial -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "red"),
    [
        ("Mi hermana me humilló en mi cumpleaños, así respondí", "me humilló"),
        ("Mi suegra me echó de mi propia casa", "me echó"),
        ("La vecina que me robaba los paquetes se llevó una sorpresa", "me robaba"),
        ("¿Soy el malo por enviar pruebas después de que mi novia me engañó?", "me engañó?"),
        ("Mi jefe me dejó sin trabajo el día de mi boda", "me dejó sin trabajo"),
        ("Mi mejor amigo intentó quedarse con mi negocio a mis espaldas", "intentó quedarse con mi negocio"),
        ("Mi hermano usó mi tarjeta para su boda", "usó mi tarjeta"),
        ("¿Soy el malo por dejarlos sin nada al descubrir que mis hijos no son míos?", "no son míos?"),
    ],
)
def test_card_highlights_the_conflict(title: str, red: str) -> None:
    words = title.split()
    assert " ".join(words[i] for i in sorted(_select_confesiones_highlight_word_indices(words))) == red


def test_card_without_a_known_conflict_still_highlights_something() -> None:
    assert _select_confesiones_highlight_word_indices("Cancelé la boda y nadie lo esperaba".split())
