"""Tests de packaging metadata, render gameplay/audio/subtítulos Dastories y miniaturas para `confesiones_venganza_es`."""

from __future__ import annotations

import re
from pathlib import Path

from src.audio_master import (
    CONFESIONES_MAX_SILENCE_SEC,
    list_channel_music_tracks,
    resolve_channel_ambient_track,
)
from src.metadata_gen import (
    detect_confession_title_bad_spanish,
    detect_confession_title_empty_clickbait,
    detect_proper_person_names_in_confession_title,
    extract_confession_person_names,
    resolve_verified_eyebrow,
    validate_confesiones_description,
    validate_thumbnail_eyebrow,
    validate_thumbnail_hook,
    validate_titles_individually,
)
from src.models import (
    AudioManifest,
    BlueprintBlock,
    CastBible,
    Chapter,
    FactSheet,
    FactSheetEntity,
    HistoricalCard,
    Scene,
    SceneTiming,
    ScriptBlueprint,
    ScriptDocument,
    TimestampsDocument,
    WordTimestamp,
)
from src.subtitles import compile_ass_subtitles, resolve_subtitle_style
from src.thumbnails import (
    AVAILABLE_TEMPLATES,
    _build_variant_templates_and_accents,
)
from src.utils import load_channel_config
from src.video_render import (
    extract_confesiones_update_timestamps,
    list_gameplay_background_clips,
)
from src.visual_scenes import (
    render_confesiones_intro_card,
    render_confesiones_update_separator_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_confesiones_blueprint() -> ScriptBlueprint:
    return ScriptBlueprint(
        working_topic="Mi hermano quiso quedarse con mi casa",
        era_and_setting="Casa familiar contemporánea",
        core_angle="Mi hermano intentó apoderarse de la escritura y ejecuté el comodato.",
        tone_profile="investigative_documentary",
        cast_bible=CastBible(
            narrator_gender="male",
            narrator_role="arquitecto de 34 años",
            antagonist_name="Rodrigo",
            antagonist_relation="hermano menor",
            supporting_characters=["Estela (madre)", "Dra. Carolina Méndez (abogada)"],
            core_asset_or_conflict="Casa de 185.000 dólares a mi nombre con comodato revocable",
            scene_beats=["Bloque 1: cena", "Bloque 2: apuesta"],
        ),
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Juan", type="person", verified_role_or_detail="socio"),
                FactSheetEntity(name="Rodrigo", type="person", verified_role_or_detail="hermano menor"),
            ],
            key_dates=[],
            confirmed_facts=["Contrato de comodato revocable"],
            disputed_or_unknown=[],
        ),
        visual_anchors=["casa moderna de noche"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="El ultimátum",
                target_words=200,
                purpose="hook_paradox",
                beats=["Cena familiar"],
            )
        ],
    )


def test_confesiones_titles_reject_proper_person_names_and_allow_relational_bonds() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    bp = _make_confesiones_blueprint()
    person_names = extract_confession_person_names(blueprint=bp)
    assert "Juan" in person_names
    assert "Rodrigo" in person_names

    assert detect_proper_person_names_in_confession_title("Juan pide participar y todo colapsa", person_names) == ["Juan"]
    assert detect_proper_person_names_in_confession_title("MI HERMANO me humilló en la cena y perdieron la casa", person_names) == []

    titles = [
        "MI HERMANO ME HUMILLÓ en la cena… Y NO SABÍA CON QUIÉN SE METÍA",
        "MI HERMANO me humilló en la cena y no esperaba mi respuesta",
        "¿Soy el malo por no perdonar a MI HERMANO después de esa cena?",
        "Juan se rió cuando le pedí las llaves, hasta que llegó la carta documento...",
        "MI HERMANO quiso $185.000 gratis: lo dejé sin llaves",
    ]
    errors = validate_titles_individually(titles, cfg, blueprint=bp)
    assert 3 in errors
    assert any("Juan" in msg for msg in errors[3])
    assert 0 not in errors


def test_confesiones_description_hook_has_two_lines_question_and_hashtags() -> None:
    scene1 = (
        "El sábado pasado celebrábamos el cumpleaños de mi madre cuando mi hermano levantó la copa "
        "y anunció delante de todos los invitados que la casa ya le pertenecía."
    )
    errors = validate_confesiones_description(scene1, scene1_text=scene1)
    for expected in ("copia textualmente", "2 líneas", "pregunta", "hashtags"):
        assert any(expected in e for e in errors), expected

    hook = "Mi hermano me humilló en plena cena familiar.\n¿Qué hubieras hecho en mi lugar?\n\n"
    assert validate_confesiones_description(hook + "#HistoriasDeReddit #Karma #Familia", scene1_text=scene1) == []
    for count, ok in ((2, False), (3, True), (5, True), (6, False)):
        tags = " ".join(f"#Tema{n}" for n in range(count))
        assert (validate_confesiones_description(hook + tags) == []) is ok


def test_confesiones_ctr_titles_dastories_tk_styles_and_restrictions() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    bp = _make_confesiones_blueprint()

    # Verificar que los prompts incluyan la fórmula de 2/3 golpes, variantes de estilo y SEO actualizado
    prompt_md = (REPO_ROOT / "prompts" / "es" / "04_package_metadata_confesiones_venganza.md").read_text(encoding="utf-8")
    assert "MÁXIMO ABSOLUTO: 75" in prompt_md
    assert "Estilo Dastories" in prompt_md
    assert "Estilo TK - Stories" in prompt_md
    assert "PROHIBIDO ESPAÑOL MAL TRADUCIDO DEL INGLÉS" in prompt_md
    assert "¡Su reacción fue brutal!" in prompt_md
    assert "de 3 a 5 hashtags" in prompt_md

    # Calcos de inglés y clickbait vacío detectados determinísticamente
    assert detect_confession_title_bad_spanish("Divorcié silenciosamente después de 8 años de mentiras")
    assert detect_confession_title_bad_spanish("Me divorcié en secreto después de 8 años de mentiras") == []
    assert detect_confession_title_bad_spanish("Tramité el divorcio sin decirle y vendí el departamento") == []

    assert detect_confession_title_empty_clickbait("MI ESPOSA ME TRAICIONÓ… ¡Su reacción fue brutal!")
    assert detect_confession_title_empty_clickbait("MI HERMANO ME ECHÓ DE CASA… ¡No creerás lo que pasó!")
    assert detect_confession_title_empty_clickbait("MI SOCIO ROBÓ EL CONTRATO… ¡Terminó mal!")

    # Títulos válidos con ambas variantes (Dastories en #1 y TK - Stories en #2) pasan sin error
    good_titles = [
        "Mi esposa me echó de la casa que yo pagaba… Y NO ME QUEDÉ CALLADO",
        "Mi hijastra me dejó afuera de su graduación y esa noche tomé una decisión.",
        "MI ESPOSA CREYÓ QUE ESTABA DE VIAJE… YO YA HABÍA VUELTO",
        "Mi hermano intentó quedarse con mi casa en plena cena familiar.",
        "¿Soy el malo por no perdonar a mi hijastra después de su graduación?",
    ]
    assert validate_titles_individually(good_titles, cfg) == {}

    # Títulos con fallos: #1 sin estilo Dastories (sin `…`), #2 todo en mayúsculas (rompe TK - Stories),
    # #3 con calco mal traducido, #4 con remate clickbait vacío
    bad_titles = [
        "Mi esposa me echó de la casa que yo pagaba hace ocho años",
        "MI HIJASTRA ME DEJÓ AFUERA DE SU GRADUACIÓN Y TOMÉ UNA DECISIÓN",
        "Divorcié silenciosamente de mi esposa tras ocho años de hipoteca",
        "MI HERMANO ME HUMILLÓ EN LA CENA… ¡Su reacción fue brutal!",
        "¿Soy el malo por vender la casa que pagué ocho años?",
    ]
    bad_errors = validate_titles_individually(bad_titles, cfg, blueprint=bp)
    assert 0 in bad_errors
    assert 1 in bad_errors
    assert 2 in bad_errors
    assert 3 in bad_errors
    assert 4 not in bad_errors


def test_confesiones_eyebrow_and_hook_block_1975_ciudad_leak_and_abstract_hooks() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    fake_hist_card = HistoricalCard(
        exact_period="1975",
        thumbnail_date_label="1975",
        specific_location="Ciudad",
        verifiable_facts=["Hecho 1"],
        period_material_vocabulary=["papel"],
    )
    assert validate_thumbnail_eyebrow("1975 · CIUDAD", cfg, historical_card=fake_hist_card)
    assert validate_thumbnail_eyebrow("HISTORIA DE REDDIT", cfg, historical_card=fake_hist_card) == []
    assert resolve_verified_eyebrow("1975 · CIUDAD", historical_card=fake_hist_card, channel_mode="confesiones_venganza") == "HISTORIA DE REDDIT"

    assert validate_thumbnail_hook("TRAICIÓN Y COLAPSO", anchor_entities=["mi hermano"], title="MI HERMANO me humilló", language="es", channel_mode="confesiones_venganza")
    assert validate_thumbnail_hook("SOLTÓ LA COPA", anchor_entities=["mi hermano"], title="MI HERMANO me humilló en la cena", language="es", channel_mode="confesiones_venganza") == []


def test_dastories_subtitles_audio_lofi_and_gameplay_helpers(tmp_path: Path) -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert cfg.tts.speed == 1.0
    assert cfg.audio.target_lufs == -16.0
    assert cfg.audio.music_gain_db_under_voice == -15.0
    assert cfg.audio.music_dir == "assets/music/confesiones"
    assert cfg.visual.gameplay_backgrounds_dir == "assets/backgrounds/confesiones"
    assert cfg.visual.subtitle_style == "dastories_clean"
    assert CONFESIONES_MAX_SILENCE_SEC == 0.38

    style = resolve_subtitle_style(cfg.visual.subtitle_style, cfg.channel_mode)
    assert style["uppercase"] is False
    assert style["outline"] == 5
    assert style["shadow"] == 2
    assert style["primary_color"] == "&H00FFFFFF"
    assert style["max_words"] == 5

    ts_doc = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="Soltó", start_ms=100, end_ms=350, probability=0.99),
            WordTimestamp(word="la", start_ms=360, end_ms=480, probability=0.99),
            WordTimestamp(word="copa", start_ms=490, end_ms=780, probability=0.99),
            WordTimestamp(word="y", start_ms=790, end_ms=890, probability=0.99),
            WordTimestamp(word="calló.", start_ms=900, end_ms=1300, probability=0.99),
        ],
    )
    ass_path = compile_ass_subtitles(
        ts_doc,
        style,
        tmp_path / "dastories.ass",
        channel_mode="confesiones_venganza",
    )
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "Soltó la copa y calló." in re.sub(r"\{[^}]*\}", "", ass_text)

    # Music dir & gameplay dir resolution
    music_dir = tmp_path / "music"
    music_dir.mkdir()
    assert list_channel_music_tracks(music_dir) == []
    track, from_dir = resolve_channel_ambient_track("assets/music/demo_ambient.wav", music_dir=str(music_dir))
    assert track == "assets/music/demo_ambient.wav" and from_dir is False

    (music_dir / "lofi_chill.mp3").write_bytes(b"fake")
    track2, from_dir2 = resolve_channel_ambient_track("assets/music/demo_ambient.wav", music_dir=str(music_dir), seed="job1")
    assert from_dir2 is True and track2 is not None and track2.endswith("lofi_chill.mp3")

    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    (bg_dir / "parkour_01.mp4").write_bytes(b"fake")
    assert len(list_gameplay_background_clips(bg_dir)) == 1

    # Update separator & transparent intro card
    intro_png = render_confesiones_intro_card(
        tmp_path / "intro_rgba.png",
        episode_title="MI HERMANO quiso mi casa",
        transparent_background=True,
    )
    sep_png = render_confesiones_update_separator_png(
        tmp_path / "sep.png",
        label="ACTUALIZACIÓN 1",
    )
    assert intro_png.is_file() and sep_png.is_file()

    script = ScriptDocument(
        job_id="j1",
        channel_id="confesiones_venganza_es",
        title="Test",
        language="es",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=1, chapter_title="Gancho", narration_text="Inicio del conflicto.", visual_prompt="room", mood="tense"),
            Scene(scene_id=2, chapter_title="Actualización 1", narration_text="Actualización — 3 semanas después.", visual_prompt="room", mood="calm"),
        ],
    )
    manifest = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=120.0,
        lufs_measured=-14.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=60000),
            SceneTiming(scene_id=2, start_ms=60000, end_ms=120000),
        ],
    )
    updates = extract_confesiones_update_timestamps(script, manifest)
    assert updates == [(60.0, "ACTUALIZACIÓN 1")]


def test_confesiones_thumbnail_presets_isolated_and_both_styles_registered() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert "dastories_high_contrast.html" in AVAILABLE_TEMPLATES
    assert "template_reddit_card.html" in AVAILABLE_TEMPLATES
    assert "template_split_drama.html" in AVAILABLE_TEMPLATES
    assert (REPO_ROOT / "templates" / "thumbnails" / "dastories_high_contrast.html").is_file()
    assert (REPO_ROOT / "templates" / "thumbnails" / "template_reddit_card.html").is_file()
    assert (REPO_ROOT / "templates" / "thumbnails" / "template_split_drama.html").is_file()

    templates, accents = _build_variant_templates_and_accents(
        cfg,
        REPO_ROOT / "templates" / "thumbnails",
        count=3,
    )
    tpl_names = [t.name for t in templates]
    assert set(tpl_names).issubset({"dastories_high_contrast.html", "template_reddit_card.html", "template_split_drama.html"})
    assert "dastories_high_contrast.html" in tpl_names
    assert "archive_documentary.html" not in tpl_names
    assert "sleep_history.html" not in tpl_names
    assert accents == ["#FFE600", "#E11D48", "#E11D2E"]


def test_confesiones_music_credits_and_gameplay_attribution() -> None:
    from src.metadata_gen import (
        CONFESIONES_GAMEPLAY_CREDIT_LINE,
        append_confesiones_credits_to_description,
        load_music_credits,
    )
    from src.models import MetadataDocument

    credits_map = load_music_credits(REPO_ROOT / "assets" / "music" / "confesiones")
    assert "lukrembo_biscuit.mp3" in credits_map
    assert "massobeats_honey_jam.mp3" in credits_map

    base_desc = (
        "Sinopsis gancho.\n\n¿Vos qué hubieras hecho?\n\n"
        "#HistoriasDeReddit #Karma #Venganza\n\nCapítulos:\n00:00 El ultimátum"
    )
    enriched = append_confesiones_credits_to_description(
        base_desc,
        selected_music_file="lukrembo_biscuit.mp3",
        music_dir=REPO_ROOT / "assets" / "music" / "confesiones",
    )
    assert "♪ Biscuit (Prod. by Lukrembo)" in enriched
    assert "https://www.youtube.com/watch?v=EtZ2m2Zm3vY" in enriched
    assert CONFESIONES_GAMEPLAY_CREDIT_LINE in enriched
    assert enriched.rstrip().endswith(CONFESIONES_GAMEPLAY_CREDIT_LINE)

    # El aviso de ficción queda siempre al final, después de los créditos
    with_notice = append_confesiones_credits_to_description(f"{base_desc}\n\nAviso: historia de ficción.")
    assert with_notice.endswith(f"{CONFESIONES_GAMEPLAY_CREDIT_LINE}\n\nAviso: historia de ficción.")

    # Idempotente: no duplica si ya fue anexado
    enriched_again = append_confesiones_credits_to_description(
        enriched,
        selected_music_file="lukrembo_biscuit.mp3",
        music_dir=REPO_ROOT / "assets" / "music" / "confesiones",
    )
    assert enriched_again == enriched

    # Verifica contrato Pydantic en AudioManifest y MetadataDocument
    am = AudioManifest(
        voice_clean_path="voice.wav",
        master_audio_path="master.wav",
        duration_sec=60.0,
        lufs_measured=-14.0,
        selected_music_file="lukrembo_biscuit.mp3",
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60000)],
    )
    assert am.selected_music_file == "lukrembo_biscuit.mp3"

    md = MetadataDocument(
        title_options=["T1", "T2", "T3", "T4", "T5"],
        selected_title_index=0,
        description=enriched,
        thumbnail_path="thumb.png",
        selected_music_file="lukrembo_biscuit.mp3",
    )
    assert md.selected_music_file == "lukrembo_biscuit.mp3"


def test_render_confesiones_gameplay_video_builds_valid_ffmpeg_commands_nvenc_and_libx264(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ejercita `render_confesiones_gameplay_video` (gameplay dinámico + intro + separador ACTUALIZACIÓN)
    con `h264_nvenc` (multi-clip concat) y fallback `libx264` (single-clip loop), verificando que no
    haya `NameError` ni argumentos FFmpeg mal armados."""
    import src.video_render as vr

    clip1 = tmp_path / "gp1.mp4"
    clip2 = tmp_path / "gp2.mp4"
    clip1.write_bytes(b"fake_mp4_1")
    clip2.write_bytes(b"fake_mp4_2")
    audio_wav = tmp_path / "03_master.wav"
    audio_wav.write_bytes(b"fake_wav")

    script = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa se burló de mí en su fiesta de ascenso",
        language="es",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El brindis",
                narration_text='En la cena dijo: "Ya estás muy por debajo de mi nivel."',
                visual_prompt="Dinner party",
                mood="tense",
            ),
            Scene(
                scene_id=2,
                chapter_title="Actualización — 3 semanas después",
                narration_text='Actualización — tres semanas después me escribió: "Te pido perdón."',
                visual_prompt="Phone call",
                mood="dramatic",
            ),
        ],
    )
    audio_manifest = AudioManifest(
        voice_clean_path=str(audio_wav),
        master_audio_path=str(audio_wav),
        duration_sec=24.0,
        lufs_measured=-14.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=14000),
            SceneTiming(scene_id=2, start_ms=14000, end_ms=24000),
        ],
    )

    captured_cmds: list[list[str]] = []
    probed_clips: list[Path] = []

    def _fake_duration(media_path: str | Path, *, logger=None) -> float:
        probed_clips.append(Path(media_path))
        return 12.0

    def _fake_run_cmd(cmd: list[str], *, check: bool = True, logger=None):
        captured_cmds.append(list(cmd))
        return None

    monkeypatch.setattr(vr, "get_media_duration_sec", _fake_duration)
    monkeypatch.setattr(vr, "run_cmd", _fake_run_cmd)
    monkeypatch.setattr(vr, "detect_gameplay_hard_cuts", lambda *_a, **_kw: [])

    # 1) Modo h264_nvenc con 2 clips (dispara concat + composición final con intro + separador ACTUALIZACIÓN)
    out_nvenc = tmp_path / "out_nvenc.mp4"
    res_nvenc = vr.render_confesiones_gameplay_video(
        audio_wav,
        out_nvenc,
        gameplay_clips=[clip1, clip2],
        episode_title=script.title,
        script=script,
        audio_manifest=audio_manifest,
        audio_duration=24.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        include_audio=True,
        seed=42,
    )
    assert res_nvenc.encoder_used == "h264_nvenc"
    assert res_nvenc.clips_rendered >= 2
    assert len(probed_clips) == 2
    assert len(captured_cmds) == 2  # 1: concat, 2: composición final

    concat_cmd, final_nvenc_cmd = captured_cmds
    assert concat_cmd[0] == "ffmpeg" and "-filter_complex" in concat_cmd
    assert "xfade=transition=fade:duration=0.35" in concat_cmd[concat_cmd.index("-filter_complex") + 1]
    assert ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-pix_fmt", "yuv420p"] == [
        concat_cmd[concat_cmd.index("-c:v") + i] for i in range(8)
    ]
    assert final_nvenc_cmd[0] == "ffmpeg"
    assert "h264_nvenc" in final_nvenc_cmd
    assert "-filter_complex" in final_nvenc_cmd
    fc_nvenc = final_nvenc_cmd[final_nvenc_cmd.index("-filter_complex") + 1]
    assert "vignette" in fc_nvenc
    assert "fade=t=out:" in fc_nvenc
    assert "between(t,14.000,15.600)" in fc_nvenc  # separador ACTUALIZACIÓN de 1.6s en Escena 2
    assert str(out_nvenc) == final_nvenc_cmd[-1]

    # 2) Fallback libx264 con 1 solo clip suficientemente largo (un tramo leído directo, sin pasada previa)
    captured_cmds.clear()
    monkeypatch.setattr(vr, "get_media_duration_sec", lambda p, *, logger=None: 40.0)
    out_cpu = tmp_path / "out_libx264.mp4"
    res_cpu = vr.render_confesiones_gameplay_video(
        audio_wav,
        out_cpu,
        gameplay_clips=[clip1],
        episode_title=script.title,
        script=script,
        audio_manifest=audio_manifest,
        audio_duration=24.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="libx264",
        include_audio=True,
        seed=42,
    )
    assert res_cpu.encoder_used == "libx264"
    assert len(captured_cmds) == 1
    final_cpu_cmd = captured_cmds[0]
    assert float(final_cpu_cmd[final_cpu_cmd.index("-ss") + 1]) > 0
    assert ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"] == [
        final_cpu_cmd[final_cpu_cmd.index("-c:v") + i] for i in range(8)
    ]
    assert str(out_cpu) == final_cpu_cmd[-1]
