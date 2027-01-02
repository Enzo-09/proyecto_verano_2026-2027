"""Tests unitarios para las mejoras de audio, video/subtítulos y miniaturas de `confesiones_venganza_es`."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import types

from PIL import Image
import pytest

from src.audio_master import (
    AUDIOBOOK_CLAUSE_PAUSE_MS,
    AUDIOBOOK_PARAGRAPH_PAUSE_MS,
    AUDIOBOOK_SENTENCE_PAUSE_MS,
    AUDIOBOOK_UPDATE_PAUSE_MS,
    AUDIOBOOK_VOICE_EQ_FILTER,
    build_voice_postprocess_filter,
    generate_silence_wav,
    parse_dialogue_voice_segments,
    resolve_pacing_profile,
    resolve_scene_pause_ms,
    resolve_voice_postprocess_profile,
    segment_narration_for_pauses,
    synthesize_script_scenes,
)
from src.models import (
    AudioManifest,
    MetadataDocument,
    Scene,
    SceneTiming,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
)
from src.subtitles import (
    compile_ass_subtitles,
    compile_srt_captions,
    resolve_subtitle_style,
)
from src.script_guards import detect_confession_missing_opening_question, detect_structural_markers
from src.thumbnails import (
    AVAILABLE_TEMPLATES,
    CONFESIONES_MAX_THUMBNAIL_BYTES,
    CONFESIONES_MIN_HOOK_FONT_PX,
    DASTORIES_MIN_HOOK_FONT_PX,
    ThumbnailVariantRequest,
    build_highlighted_hook_html,
    compute_confesiones_hook_font_size,
    pick_template_for_channel,
    render_thumbnail_html,
    render_thumbnail_variants,
    validate_thumbnail_layout_qa,
)
from src.utils import load_channel_config
import src.video_render as vr
from src.visual_scenes import render_confesiones_intro_card

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_data_uri() -> str:
    img = Image.new("RGB", (64, 36), (30, 50, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# 1. Pipeline de audio: audiobook pauses, mastering, secondary voice, music_mode
# ---------------------------------------------------------------------------


def test_audiobook_voice_mastering_and_pauses_with_900ms_before_update() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert cfg.audio.music_mode == "lofi"
    assert cfg.audio.target_lufs == pytest.approx(-16.0)
    assert cfg.audio.enable_title_intro is True
    assert cfg.audio.enable_update_sfx is True
    assert cfg.audio.music_loop_crossfade_sec == pytest.approx(3.0)
    assert cfg.audio.voice_postprocess_profile == "audiobook_clean"

    assert resolve_voice_postprocess_profile("auto", "confesiones_venganza") == "audiobook_clean"
    af = build_voice_postprocess_filter("audiobook_clean")
    assert af == AUDIOBOOK_VOICE_EQ_FILTER
    assert "highpass=f=80" in af
    assert "ratio=3" in af
    assert "equalizer=f=6500" in af

    narration = (
        "Trabajé diez años para pagar esa casa. Nunca pedí nada a cambio.\n\n"
        "Esa noche descubrí los recibos en su escritorio.\n\n"
        "Actualización: tres semanas después me llamó pidiendo disculpas."
    )
    segs = segment_narration_for_pauses(narration, pacing_profile="audiobook", seed_key="test_ab")
    assert len(segs) == 4
    assert segs[0][1] == AUDIOBOOK_SENTENCE_PAUSE_MS[0]  # 250 ms
    assert segs[1][1] == AUDIOBOOK_PARAGRAPH_PAUSE_MS[0]  # 500 ms
    assert segs[2][1] == AUDIOBOOK_UPDATE_PAUSE_MS  # 700 ms antes de Actualización
    assert segs[3][1] == 0


def test_parse_dialogue_voice_segments_extracts_secondary_voice_tags() -> None:
    text = (
        'Entré a la cocina y ella me miró molesta. '
        '[VOZ_FEMENINA] "No voy a firmar ningún papel." '
        'Yo solo dejé la carpeta sobre la mesa. '
        '[ANTAGONISTA] "Te vas a arrepentir."'
    )
    parts = parse_dialogue_voice_segments(text)
    assert len(parts) == 4
    assert parts[0][1] is None
    assert parts[1] == ('"No voy a firmar ningún papel."', "VOZ_FEMENINA")
    assert parts[2][1] is None
    assert parts[3] == ('"Te vas a arrepentir."', "ANTAGONISTA")
    for seg_text, _ in parts:
        assert "[VOZ_FEMENINA]" not in seg_text
        assert "[ANTAGONISTA]" not in seg_text


def test_audiobook_pacing_resolution_clauses_and_dialogue_voice_pipeline(tmp_path: Path) -> None:
    # 1) resolve_pacing_profile debe respetar `audiobook` explícito y derivarlo de `confesiones_venganza`
    assert resolve_pacing_profile("audiobook", "confesiones_venganza") == "audiobook"
    assert resolve_pacing_profile("auto", "confesiones_venganza") == "audiobook"
    assert AUDIOBOOK_CLAUSE_PAUSE_MS == 250
    assert AUDIOBOOK_SENTENCE_PAUSE_MS == (250, 250)
    assert AUDIOBOOK_PARAGRAPH_PAUSE_MS == (500, 500)
    assert AUDIOBOOK_UPDATE_PAUSE_MS == 700

    # 2) Oración larga con coma en modo audiobook se divide por cláusula con pausa de 250 ms
    long_sentence = (
        "Cuando revisé los estados de cuenta del banco el lunes por la mañana, "
        "descubrí que llevaba meses transfiriendo dinero a una cuenta secreta sin decirme una sola palabra."
    )
    clause_segs = segment_narration_for_pauses(long_sentence, pacing_profile="audiobook", seed_key="clause_test")
    assert len(clause_segs) >= 2
    assert clause_segs[0][1] == 250

    # 3) resolve_scene_pause_ms devuelve 700 ms antes de una escena de Actualización
    s1 = Scene(scene_id=1, narration_text="Cerré la puerta.", visual_prompt="door", mood="tense")
    s2 = Scene(
        scene_id=2,
        chapter_title="Actualización 1",
        narration_text="Actualización: dos semanas después me escribió.",
        visual_prompt="phone",
        mood="tense",
    )
    assert resolve_scene_pause_ms(s1, is_last=False, next_scene=s2, pacing_profile="audiobook") == 700

    # 4) detect_structural_markers permite etiquetas de voz de diálogo pero rechaza acotaciones genéricas
    tagged_text = (
        'Entré a la cocina. [VOZ_FEMENINA] "No voy a firmar nada." '
        'Luego él gritó. [ANTAGONISTA] "Te vas a arrepentir."'
    )
    assert detect_structural_markers(tagged_text) == []
    assert detect_structural_markers("Texto con [pausa dramática] aquí.") == ["[pausa dramática]"]

    # 5) synthesize_script_scenes conserva [VOZ_FEMENINA]/[ANTAGONISTA] a través de segment_narration_for_pauses
    #    y las sintetiza con `secondary_voice` sin filtrar jamás las etiquetas al texto hablado
    calls: list[tuple[str, str, float]] = []

    class _FakeTTS:
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> Path:
            calls.append((text, voice, speed))
            return generate_silence_wav(150, output_wav)

    scene = Scene(scene_id=1, narration_text=tagged_text, visual_prompt="kitchen", mood="tense")
    clips = synthesize_script_scenes(
        [scene],
        _FakeTTS(),  # type: ignore[arg-type]
        "es-CO-GonzaloNeural",
        tmp_path / "clips",
        speed=1.05,
        secondary_voice="es-CO-SalomeNeural",
        dialogue_voice_shift=True,
        pacing_profile="audiobook",
    )
    assert len(clips) == 1 and clips[0].wav_path.is_file()
    voices_used = [v for _, v, _ in calls]
    assert "es-CO-GonzaloNeural" in voices_used
    assert "es-CO-SalomeNeural" in voices_used
    for spoken_text, _, _ in calls:
        assert "[VOZ_FEMENINA]" not in spoken_text
        assert "[ANTAGONISTA]" not in spoken_text
        assert "VOZ_FEMENINA" not in spoken_text
        assert "ANTAGONISTA" not in spoken_text


def test_run_audio_stage_confesiones_music_mode_none_and_intro_cta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    from src.models import save_json_model

    stage_audio_mod = importlib.import_module("src.stages.02_audio")
    run_audio_stage = stage_audio_mod.run_audio_stage

    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    cfg_none = cfg.model_copy(
        update={
            "audio": cfg.audio.model_copy(
                update={
                    "music_mode": "none",
                    "enable_title_intro": True,
                    "enable_intro_cta": True,
                    "enable_update_sfx": True,
                }
            )
        }
    )

    job_id = "conf_audio_none_01"
    run_dir = tmp_path / "runs" / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    script = ScriptDocument(
        job_id=job_id,
        channel_id=cfg_none.channel_id,
        title="Mantuve a mi familia cinco años y me echaron de casa",
        language="es",
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="¿Soy el malo por cancelar el alquiler? Todo empezó un sábado en la cena.",
                visual_prompt="room",
                mood="tense",
            ),
            Scene(
                scene_id=2,
                chapter_title="Actualización 1",
                narration_text='Actualización: [VOZ_FEMENINA] "Devuélveme las llaves ahora mismo."',
                visual_prompt="keys",
                mood="tense",
            ),
        ],
    )
    save_json_model(script, run_dir / "02_script.json")

    tts_calls: list[tuple[str, str]] = []

    class _FakeTTS:
        language = "es"

        def synthesize(self, text: str, voice: str, output_wav: Path, *, speed: float = 1.0) -> Path:
            tts_calls.append((text, voice))
            return generate_silence_wav(400, output_wav)

    def _fake_align(_wav: Path, _lang: str, **_kw: object) -> TimestampsDocument:
        return TimestampsDocument(
            language="es",
            words=[
                WordTimestamp(word="Mantuve", start_ms=50, end_ms=250, probability=0.99),
                WordTimestamp(word="¿Soy", start_ms=1200, end_ms=1500, probability=0.99),
                WordTimestamp(word="el", start_ms=1550, end_ms=1700, probability=0.99),
                WordTimestamp(word="malo?", start_ms=1750, end_ms=2100, probability=0.99),
                WordTimestamp(word="Devuélveme", start_ms=3200, end_ms=3600, probability=0.99),
                WordTimestamp(word="las", start_ms=3650, end_ms=3800, probability=0.99),
                WordTimestamp(word="llaves", start_ms=3850, end_ms=4200, probability=0.99),
            ],
        )

    monkeypatch.setattr(stage_audio_mod, "run_script_console_qa_gate", lambda *_a, **_kw: types.SimpleNamespace(ok=True, errors=[], warnings=[], summary="OK"))
    monkeypatch.setattr(stage_audio_mod, "enforce_script_qa_gate", lambda *_a, **_kw: None)
    monkeypatch.setattr(stage_audio_mod, "run_audio_clips_qa_gate", lambda *_a, **_kw: None)
    monkeypatch.setattr(stage_audio_mod, "run_subtitles_qa_gate", lambda *_a, **_kw: None)
    monkeypatch.setattr(stage_audio_mod, "validate_subtitle_token_coverage", lambda *_a, **_kw: types.SimpleNamespace(overlong_cues=[], missing_ratio=0.0, max_cue_duration_ms=1000))
    monkeypatch.setattr(stage_audio_mod, "unload_ollama_models_for_vram_hygiene", lambda *_a, **_kw: None)

    res = run_audio_stage(
        job_id,
        channel_cfg=cfg_none,
        test_mode=True,
        force=True,
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "test.db",
        tts=_FakeTTS(),  # type: ignore[arg-type]
        aligner=_fake_align,
    )
    assert res.manifest.title_intro_end_ms is not None and res.manifest.title_intro_end_ms > 0
    # La tarjeta termina con la pausa que sigue al título
    assert res.manifest.hook_end_sec == pytest.approx(res.manifest.title_intro_end_ms / 1000.0 + 0.45, abs=0.002)
    assert res.manifest.selected_music_file is None
    assert len(res.manifest.update_timestamps) == 1
    assert (run_dir / "clips" / "title_intro.wav").is_file()
    assert (run_dir / "clips" / "title_intro_cta.wav").is_file()
    assert any(v == "es-CO-SalomeNeural" for _, v in tts_calls)
    assert "Mantuve" not in res.subtitles_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Subtítulos presets (Dastories / TK) y supresión durante tarjeta inicial
# ---------------------------------------------------------------------------


def test_subtitle_presets_dastories_and_tk_and_intro_suppression(tmp_path: Path) -> None:
    ds = resolve_subtitle_style("preset_dastories", "confesiones_venganza")
    assert ds["margin_v"] == 120
    assert ds["bold"] == -1
    assert ds["italic"] == -1
    assert ds["primary_color"] == "&H00FFFFFF"
    assert ds["outline"] == 5
    assert ds["max_words"] == 5
    assert ds["pop_in"] is True

    tk = resolve_subtitle_style("preset_tk", "confesiones_venganza")
    assert tk["alignment"] == 5  # centrado
    assert tk["border_style"] == 3  # caja/píldora
    assert tk["primary_color"] == "&H00111111"  # negro #111111
    assert tk["outline_color"] == "&H0000E6FF"  # amarillo #FFE600 en BGR ASS
    assert tk["bold"] == -1
    assert tk["italic"] == -1
    assert tk["max_words"] == 5

    ts = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="Mantuve", start_ms=200, end_ms=900, probability=0.99),
            WordTimestamp(word="a", start_ms=950, end_ms=1100, probability=0.99),
            WordTimestamp(word="mi", start_ms=1150, end_ms=1400, probability=0.99),
            WordTimestamp(word="familia", start_ms=1450, end_ms=2200, probability=0.99),
            WordTimestamp(word="Todo", start_ms=6800, end_ms=7200, probability=0.99),
            WordTimestamp(word="empezó", start_ms=7250, end_ms=7700, probability=0.99),
            WordTimestamp(word="un", start_ms=7750, end_ms=7950, probability=0.99),
            WordTimestamp(word="sábado", start_ms=8000, end_ms=8500, probability=0.99),
        ],
    )
    ass_path = tmp_path / "04_subtitles.ass"
    srt_path = tmp_path / "05_captions.srt"
    compile_ass_subtitles(ts, ds, ass_path, channel_mode="confesiones_venganza", suppress_before_ms=6500)
    compile_srt_captions(ts, srt_path, channel_mode="confesiones_venganza", suppress_before_ms=6500)

    ass_content = ass_path.read_text(encoding="utf-8")
    srt_content = srt_path.read_text(encoding="utf-8")
    # Ninguna palabra del título (0–2.2s) debe aparecer en subtítulos mientras la tarjeta está en pantalla
    assert "MANTUVE" not in ass_content
    assert "FAMILIA" not in ass_content
    assert "TODO" in ass_content
    assert "fscx92" in ass_content
    assert "Mantuve" not in srt_content
    assert "Todo" in srt_content

    tk_ass_path = tmp_path / "04_subtitles_tk.ass"
    compile_ass_subtitles(ts, tk, tk_ass_path, channel_mode="confesiones_venganza", suppress_before_ms=6500)
    tk_content = tk_ass_path.read_text(encoding="utf-8")
    assert "\\blur1.2" in tk_content
    assert "fscx92" in tk_content
    assert "Mantuve" not in tk_content
    assert "Todo" in tk_content


# ---------------------------------------------------------------------------
# 3. Tarjeta viral, validador de gameplay 1080p60 y sincronización exacta
# ---------------------------------------------------------------------------


def test_viral_intro_card_light_and_dark_and_gameplay_validator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    light_png = render_confesiones_intro_card(
        tmp_path / "intro_light.png",
        episode_title="MANTUVE A MI ESPOSA 8 AÑOS… ME ECHARON DE LA CASA QUE YO PAGABA",
        theme="light",
        transparent_background=True,
    )
    dark_png = render_confesiones_intro_card(
        tmp_path / "intro_dark.png",
        episode_title="MANTUVE A MI ESPOSA 8 AÑOS… ME ECHARON DE LA CASA QUE YO PAGABA",
        theme="dark",
        transparent_background=True,
    )
    assert light_png.is_file() and Image.open(light_png).size == (1920, 1080)
    assert dark_png.is_file() and Image.open(dark_png).size == (1920, 1080)

    # Validador de gameplay: rechaza HUD/720p/30fps y aprueba 1080p60 limpio
    dirty_clip = tmp_path / "minecraft_hud_double_jump.mp4"
    dirty_clip.write_bytes(b"mp4")
    clean_clip = tmp_path / "parkour_clean_01.mp4"
    clean_clip.write_bytes(b"mp4")

    def _fake_ffprobe(cmd: list[str], **_kw: object) -> types.SimpleNamespace:
        target = Path(cmd[-1])
        if "hud" in target.name:
            payload = {"streams": [{"width": 1280, "height": 720, "r_frame_rate": "30/1"}]}
        else:
            payload = {"streams": [{"width": 1920, "height": 1080, "r_frame_rate": "60/1"}]}
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(vr, "run_cmd", _fake_ffprobe)
    dirty_warnings = vr.validate_gameplay_background_clip(dirty_clip)
    assert len(dirty_warnings) == 3  # nombre HUD + <1080p + <50fps
    assert vr.validate_gameplay_background_clip(clean_clip) == []
    selected = vr.select_validated_gameplay_background_clips(tmp_path)
    assert selected == [clean_clip]


def test_render_confesiones_gameplay_uses_title_intro_end_ms_fade_in_and_crop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "parkour_01.mp4"
    clip.write_bytes(b"mp4")
    audio = tmp_path / "03_master.wav"
    audio.write_bytes(b"wav")
    out_mp4 = tmp_path / "05_base.mp4"

    manifest = AudioManifest(
        voice_clean_path=str(tmp_path / "03_voice_clean.wav"),
        master_audio_path=str(audio),
        duration_sec=25.0,
        lufs_measured=-16.0,
        title_intro_end_ms=6400,
        scene_timings=[SceneTiming(scene_id=1, start_ms=6850, end_ms=25000)],
    )
    script = ScriptDocument(
        job_id="sync_01",
        channel_id="confesiones_venganza_es",
        title="MANTUVE A MI ESPOSA 8 AÑOS… ME ECHARON DE LA CASA",
        language="es",
        target_duration_sec=25,
        scenes=[Scene(scene_id=1, narration_text="Todo empezó un sábado.", visual_prompt="room", mood="tense")],
    )

    recorded_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd: list[str], **_kw: object) -> types.SimpleNamespace:
        recorded_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"mp4")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(vr, "run_cmd", _fake_run_cmd)
    monkeypatch.setattr(vr, "detect_gameplay_hard_cuts", lambda *_a, **_kw: [])
    monkeypatch.setattr(vr, "get_media_duration_sec", lambda *_a, **_kw: 30.0)

    vr.render_confesiones_gameplay_video(
        audio,
        out_mp4,
        gameplay_clips=[clip],
        episode_title=script.title,
        script=script,
        audio_manifest=manifest,
        audio_duration=25.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="libx264",
        intro_card_theme="light",
        gameplay_crop_margin_pct=0.05,
        include_audio=False,
    )
    assert recorded_cmds
    fg = " ".join(recorded_cmds[-1])
    assert "between(t,0,6.400)" in fg
    assert "fade=t=in:st=0:d=0.250:alpha=1" in fg
    assert "scale=w='iw*(0.94+0.0600*min(t/0.250,1))'" in fg
    assert "overlay=(W-w)/2:(H-h)/2:eof_action=pass:enable='between(t,0,6.400)'" in fg
    assert "crop=iw*0.9000:ih*0.9000" in fg
    assert "eq=brightness=-0.04:contrast=1.05,vignette" in fg


def test_dastories_clean_preset_update_suppression_aita_opening_and_high_contrast_thumb(
    tmp_path: Path,
) -> None:
    # 1) QA gate: exige pregunta de apertura estilo AITA
    no_q = [Scene(scene_id=1, narration_text="Todo empezó el sábado pasado en la cena.", visual_prompt="room", mood="tense")]
    assert detect_confession_missing_opening_question(no_q) is not None
    with_q = [
        Scene(
            scene_id=1,
            narration_text="¿Soy el malo por cancelar el fondo universitario después de que me echó de su graduación? Okay, antes de que me juzguen...",
            visual_prompt="room",
            mood="tense",
        )
    ]
    assert detect_confession_missing_opening_question(with_q) is None

    # 2) Preset dastories_clean: capitalización natural, 1 línea, MarginV 135, amarillo #FFD60A en la palabra activa,
    #    y supresión solo durante la tarjeta inicial (la placa ACTUALIZACIÓN nunca oculta narración)
    clean_style = resolve_subtitle_style("dastories_clean", "confesiones_venganza")
    assert clean_style["uppercase"] is False
    assert clean_style["margin_v"] == 135
    assert clean_style["outline"] == 5
    assert clean_style["shadow"] == 2
    assert clean_style["max_lines"] == 1
    assert clean_style["max_words"] == 5

    ts = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="¿Soy", start_ms=100, end_ms=500, probability=0.99),
            WordTimestamp(word="el", start_ms=550, end_ms=700, probability=0.99),
            WordTimestamp(word="malo?", start_ms=750, end_ms=1200, probability=0.99),
            WordTimestamp(word="Tramité", start_ms=5200, end_ms=5700, probability=0.99),
            WordTimestamp(word="el", start_ms=5750, end_ms=5900, probability=0.99),
            WordTimestamp(word="divorcio", start_ms=5950, end_ms=6500, probability=0.99),
            WordTimestamp(word="Actualización", start_ms=12100, end_ms=12900, probability=0.99),
            WordTimestamp(word="Volvió", start_ms=14000, end_ms=14500, probability=0.99),
            WordTimestamp(word="llorando.", start_ms=14550, end_ms=15100, probability=0.99),
        ],
    )
    ass_path = tmp_path / "dastories_clean.ass"
    compile_ass_subtitles(
        ts,
        clean_style,
        ass_path,
        channel_mode="confesiones_venganza",
        suppress_before_ms=5000,
    )
    ass_txt = ass_path.read_text(encoding="utf-8")
    assert "¿Soy" not in ass_txt
    assert clean_style["bold"] == -1 and clean_style["italic"] == 0
    assert (
        r"{\c&H000AD6FF&\t(550,551,\c&H00FFFFFF&)}Tramité "
        r"{\c&H00FFFFFF&\t(550,551,\c&H000AD6FF&)\t(750,751,\c&H00FFFFFF&)}el "
        r"{\c&H00FFFFFF&\t(750,751,\c&H000AD6FF&)}divorcio"
    ) in ass_txt

    # 3) Miniatura dastories_high_contrast: >= 68px, highlight amarillo, safe-zone, < 1.5 MB
    assert "dastories_high_contrast.html" in AVAILABLE_TEMPLATES
    tpl_path = REPO_ROOT / "templates" / "thumbnails" / "dastories_high_contrast.html"
    rendered = render_thumbnail_html(
        tpl_path,
        image_data_uri=_make_dummy_data_uri(),
        hook_text="7 AÑOS MANTENIÉNDOLA… Y ME CAMBIÓ POR OTRO",
        highlight_span="7 AÑOS MANTENIÉNDOLA…",
        subtitle_badge="HISTORIA DE REDDIT",
        accent_color="#FFE600",
    )
    assert '<span class="hook-highlight">7&nbsp;AÑOS MANTENIÉNDOLA…</span>' in rendered
    fake_png = tmp_path / "dastories_hc.png"
    fake_png.write_bytes(b"PNG" + b"\x00" * 512)
    assert (
        validate_thumbnail_layout_qa(
            rendered,
            output_path=fake_png,
            min_font_px=DASTORIES_MIN_HOOK_FONT_PX,
            max_bytes=CONFESIONES_MAX_THUMBNAIL_BYTES,
        )
        == []
    )


# ---------------------------------------------------------------------------
# 4. Miniaturas: template_reddit_card, template_split_drama y QA automático
# ---------------------------------------------------------------------------


def test_confesiones_new_thumbnail_templates_highlight_span_and_qa(tmp_path: Path) -> None:
    assert "template_reddit_card.html" in AVAILABLE_TEMPLATES
    assert "template_split_drama.html" in AVAILABLE_TEMPLATES

    hook = "ME DIVORCIÉ EN SECRETO… MIENTRAS ELLA CREÍA QUE YO SEGUÍA MANTENIÉNDOLA"
    span = "ME DIVORCIÉ EN SECRETO…"
    assert '<span class="hook-highlight">ME DIVORCIÉ EN SECRETO…</span>' in build_highlighted_hook_html(hook, span)
    assert compute_confesiones_hook_font_size(hook) >= CONFESIONES_MIN_HOOK_FONT_PX

    data_uri = _make_dummy_data_uri()
    for tpl_name in ("template_reddit_card.html", "template_split_drama.html"):
        tpl_path = REPO_ROOT / "templates" / "thumbnails" / tpl_name
        assert tpl_path.is_file()
        rendered = render_thumbnail_html(
            tpl_path,
            image_data_uri=data_uri,
            hook_text=hook,
            highlight_span=span,
            subtitle_badge="HISTORIA DE REDDIT",
            accent_color="#E11D48",
        )
        assert '<span class="hook-highlight">ME DIVORCIÉ EN SECRETO…</span>' in rendered
        fake_png = tmp_path / f"{tpl_path.stem}.png"
        fake_png.write_bytes(b"PNG" + b"\x00" * 1024)
        assert validate_thumbnail_layout_qa(rendered, output_path=fake_png) == []

    # QA rechaza fuente < 52px y archivos > 1.5 MB
    bad_html = "<style>:root { --hook-font-size: 40px; } .badge { bottom: 0; right: 0; }</style>"
    big_file = tmp_path / "too_big.png"
    big_file.write_bytes(b"\x00" * (CONFESIONES_MAX_THUMBNAIL_BYTES + 10))
    qa_issues = validate_thumbnail_layout_qa(bad_html, output_path=big_file)
    assert len(qa_issues) == 3

    # Contrato MetadataDocument acepta thumbnail_highlight_span
    meta = MetadataDocument(
        title_options=[f"Opción {i}" for i in range(1, 6)],
        selected_title_index=0,
        description="Descripción de prueba.",
        thumbnail_hook=hook,
        thumbnail_highlight_span=span,
        thumbnail_path="runs/test/06_thumbnail.png",
    )
    assert meta.thumbnail_highlight_span == span


def test_confesiones_thumbnail_selector_font_scale_and_variant_highlight_qa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.thumbnails as thumbs_mod

    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    for short_name in ("template_reddit_card", "template_split_drama"):
        cfg_tpl = cfg.model_copy(
            update={"packaging": cfg.packaging.model_copy(update={"thumbnail_template": short_name})}
        )
        picked = pick_template_for_channel(cfg_tpl, REPO_ROOT / "templates" / "thumbnails")
        assert picked.name == f"{short_name}.html"

    # Un hook corto sale gigante; uno largo se achica, pero nunca baja de 52px
    hook = "ME DIVORCIÉ EN SECRETO… MIENTRAS ELLA CREÍA QUE YO SEGUÍA MANTENIÉNDOLA"
    assert compute_confesiones_hook_font_size("NO ME QUEDÉ CALLADA") >= 130
    assert CONFESIONES_MIN_HOOK_FONT_PX <= compute_confesiones_hook_font_size(hook) < 130
    assert compute_confesiones_hook_font_size(" ".join(["PALABRA"] * 25)) >= CONFESIONES_MIN_HOOK_FONT_PX

    # render_thumbnail_variants propaga highlight_span, aplica tope < 1.5 MB y ejecuta QA automático
    bg_path = tmp_path / "bg.png"
    Image.new("RGB", (1280, 720), (24, 32, 48)).save(bg_path, format="PNG")
    captured_htmls: list[str] = []

    def _fake_render_batch(html_docs: list[str], **_kw: object) -> list[bytes]:
        captured_htmls.extend(html_docs)
        buf = io.BytesIO()
        Image.new("RGB", (1280, 720), (40, 20, 30)).save(buf, format="PNG")
        return [buf.getvalue() for _ in html_docs]

    monkeypatch.setattr(thumbs_mod, "render_html_batch_to_png", _fake_render_batch)
    results = render_thumbnail_variants(
        [
            ThumbnailVariantRequest(
                template_id="template_reddit_card",
                hook_text=hook,
                highlight_span="ME DIVORCIÉ EN SECRETO…",
                subtitle_badge="HISTORIA DE REDDIT",
                accent_color="#E11D48",
                background_path=bg_path,
                output_path=tmp_path / "v1.png",
            ),
            ThumbnailVariantRequest(
                template_id="template_split_drama",
                hook_text=hook,
                highlight_span="ME DIVORCIÉ EN SECRETO…",
                subtitle_badge="KARMA INSTANTÁNEO",
                accent_color="#E11D48",
                background_path=bg_path,
                output_path=tmp_path / "v2.png",
            ),
        ],
        templates_dir=REPO_ROOT / "templates" / "thumbnails",
    )
    assert len(results) == 2
    assert all(r.size_bytes <= CONFESIONES_MAX_THUMBNAIL_BYTES for r in results)
    assert all('<span class="hook-highlight">ME DIVORCIÉ EN SECRETO…</span>' in h for h in captured_htmls)
    assert "HISTORIA DE REDDIT" in captured_htmls[0]
