"""Tests para mejoras visuales (Documental 10–18s + overlays, Sleep History nocturno + sleep dim)
y miniaturas (silueta temática en mitad derecha + badge conectado a ficha histórica)."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageStat

from src.metadata_gen import (
    build_historical_eyebrow,
    resolve_verified_eyebrow,
    validate_thumbnail_eyebrow,
)
from src.models import (
    AudioConfig,
    AudioManifest,
    BlueprintBlock,
    ChannelConfig,
    FactSheet,
    HistoricalCard,
    LLMConfig,
    MetadataDocument,
    PackagingConfig,
    Scene,
    SceneTiming,
    ScriptBlueprint,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    VisualConfig,
    save_json_model,
)
from src.thumbnails import (
    THUMBNAIL_HEIGHT,
    THUMBNAIL_WIDTH,
    generate_thumbnail_variants_for_job,
)
from src.video_render import (
    build_sleep_dim_filter_chain,
    ensure_synthetic_loop,
    get_media_duration_sec,
    plan_documentary_segments,
    plan_sleep_segments,
    render_atmosphere_video,
)
from src.visual_scenes import (
    classify_documentary_shot,
    extract_documentary_overlay,
    has_right_side_visual_interest,
    infer_visual_theme,
    render_documentary_overlay_png,
    render_documentary_plate,
    render_sleep_atmosphere_plate,
    render_thumbnail_thematic_bg,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates" / "thumbnails"


def _write_silence_wav(path: Path, duration_sec: float, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return path


def _extract_frame_luma(video_path: Path, ts_sec: float, out_png: Path) -> float:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ts_sec:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
    )
    with Image.open(out_png) as img:
        return float(ImageStat.Stat(img.convert("L")).mean[0])


def _sample_channel(*, channel_mode: str, template: str) -> ChannelConfig:
    return ChannelConfig(
        channel_id="test_chan",
        name="Bedtime History" if channel_mode == "sleep_history" else "Uncharted archive",
        channel_mode=channel_mode,  # type: ignore[arg-type]
        language="en",
        niche="history_for_sleep" if channel_mode == "sleep_history" else "real_mysteries",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="ollama"),
        tts=TTSConfig(provider="edge", voice="en-US-AndrewMultilingualNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(
            mode="atmosphere",
            resolution="320x180",
            fps=15,
            enable_subtitles=False,
            burn_subtitles=False,
        ),
        packaging=PackagingConfig(
            thumbnail_template=template,
            brand_colors=["#0A1120", "#D97706", "#F8FAFC"],
        ),
    )


# ---------------------------------------------------------------------------
# 1. Ritmo visual en Documental (10–18s máx, crossfade 0.6–1.0s, overlays)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("duration_sec", [35.0, 120.0, 900.0])
def test_documentary_segment_planner_never_exceeds_20s(duration_sec: float) -> None:
    count, seg_dur, fade_d = plan_documentary_segments(duration_sec, crossfade_sec=0.8)
    assert count >= 2
    assert 10.0 <= seg_dur <= 18.0
    assert seg_dur < 20.0
    assert 0.6 <= fade_d <= 1.0


def test_documentary_shot_variety_and_overlay_extraction(tmp_path: Path) -> None:
    card = HistoricalCard(
        exact_period="July 2, 1937",
        thumbnail_date_label="JULY 2, 1937",
        specific_location="Pacific Ocean, near Howland Island",
        verifiable_facts=["Amelia Earhart departed Lae in a Lockheed Electra."],
        period_material_vocabulary=["shortwave radio receiver", "nautical chart"],
    )
    s1 = classify_documentary_shot("She plotted the route across the Pacific Ocean on a nautical chart.", segment_index=0)
    s2 = classify_documentary_shot("On 3105 kHz, the radio transmission crackled with static from Itasca.", segment_index=1, prev_shot=s1)
    s3 = classify_documentary_shot("Inside the cockpit lay a worn logbook and brass chronometer.", segment_index=2, prev_shot=s2)
    assert s1 == "map_route"
    assert s2 == "radio_signal"
    assert s3 == "period_artifact"

    used: set[str] = set()
    ov_date = extract_documentary_overlay(
        "On July 2, 1937, the twin-engine aircraft crossed the international date line.",
        historical_card=card,
        used_overlays=used,
    )
    assert ov_date is not None
    assert ov_date.kind == "dateline"
    assert "JULY 2, 1937" in ov_date.primary_text
    assert "PACIFIC OCEAN" in ov_date.primary_text

    ov_quote = extract_documentary_overlay(
        'At 7:42 AM the radio operator heard: "KHAQQ calling Itasca. We must be on you but cannot see you."',
        historical_card=card,
        used_overlays=used,
    )
    assert ov_quote is not None
    assert ov_quote.kind == "quote"
    assert ov_quote.secondary_text == "RADIO TRANSMISSION"

    ov_png = render_documentary_overlay_png(ov_date, tmp_path / "ov.png", width=640, height=360)
    assert ov_png.is_file()
    with Image.open(ov_png) as img:
        assert img.mode == "RGBA"
        assert img.size == (640, 360)


def test_documentary_render_30s_varies_scenes_and_overlays(tmp_path: Path) -> None:
    loops_dir = tmp_path / "loops"
    ensure_synthetic_loop(loops_dir, width=320, height=180, fps=15, duration_sec=3.0, encoder="libx264")
    audio_wav = _write_silence_wav(tmp_path / "doc_30s.wav", duration_sec=30.0)
    card = HistoricalCard(
        exact_period="July 2, 1937",
        thumbnail_date_label="JULY 2, 1937",
        specific_location="Pacific Ocean",
        verifiable_facts=["Final flight toward Howland Island."],
        period_material_vocabulary=["Lockheed Electra", "radio dial"],
    )
    script = ScriptDocument(
        job_id="doc_test",
        channel_id="horror_nosleep_en",
        title="The Last Transmission of Amelia Earhart",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Departure",
                narration_text="On July 2, 1937, they plotted the route across the Pacific Ocean.",
                visual_prompt="Nautical flight map",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="The Signal",
                narration_text='Static broke on the radio: "KHAQQ calling Itasca, we are running low on fuel."',
                visual_prompt="Vintage shortwave radio",
                mood="tense",
            ),
            Scene(
                scene_id=3,
                chapter_title="Silence",
                narration_text="Only empty ocean horizon remained beneath the clouds.",
                visual_prompt="Pacific horizon",
                mood="dramatic",
            ),
        ],
    )
    manifest = AudioManifest(
        voice_clean_path=str(audio_wav),
        master_audio_path=str(audio_wav),
        duration_sec=30.0,
        lufs_measured=-15.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=10000),
            SceneTiming(scene_id=2, start_ms=10000, end_ms=20000),
            SceneTiming(scene_id=3, start_ms=20000, end_ms=30000),
        ],
    )
    out_mp4 = tmp_path / "doc_out.mp4"
    res = render_atmosphere_video(
        audio_wav,
        out_mp4,
        loops_dir=loops_dir,
        channel_mode="archive_documentary",
        script=script,
        audio_manifest=manifest,
        historical_card=card,
        crossfade_sec=0.8,
        doc_segment_min_sec=10.0,
        doc_segment_max_sec=18.0,
        enable_doc_overlays=True,
        include_audio=True,
        resolution="320x180",
        fps=15,
        encoder="libx264",
    )
    assert out_mp4.is_file()
    assert res.clips_rendered >= 2
    assert abs(get_media_duration_sec(out_mp4) - 30.0) < 0.4


# ---------------------------------------------------------------------------
# 2. Visuales para Sleep History (20–30% luminancia, xfade 3–4s, sleep dim)
# ---------------------------------------------------------------------------


def test_sleep_atmosphere_plate_luminance_and_living_structure(tmp_path: Path) -> None:
    plate = render_sleep_atmosphere_plate(
        tmp_path / "alexandria_sleep.png",
        theme="alexandria",
        scene_index=0,
        width=640,
        height=360,
    )
    assert plate.is_file()
    with Image.open(plate) as img:
        gray = img.convert("L")
        mean_luma = ImageStat.Stat(gray).mean[0]
        std_luma = ImageStat.Stat(gray).stddev[0]
    # 20%–30% de luminancia (51–76 sobre 255) y contraste estructural real (no degradado plano)
    assert 48.0 <= mean_luma <= 80.0
    assert std_luma >= 14.0


def test_sleep_segments_and_gradual_sleep_dim_darkens_over_time(tmp_path: Path) -> None:
    count, seg_dur, fade_d = plan_sleep_segments(600.0, crossfade_sec=5.0)
    assert count >= 6
    assert 4.0 <= fade_d <= 6.0
    # Ciclo de 6 variantes nunca recicla un mismo loop en menos de 2 minutos (120s)
    assert 6 * (seg_dur - fade_d) >= 120.0

    # Antes del minuto 5 no debe activarse el velo
    assert build_sleep_dim_filter_chain("v0", "v1", width=320, height=180, fps=15, audio_duration=240.0) == []
    # En videos de 10 minutos debe construir el filtro fade alpha entre 300s y 600s
    dim_chain = build_sleep_dim_filter_chain("v0", "v1", width=320, height=180, fps=15, audio_duration=600.0)
    assert len(dim_chain) == 2
    assert "st=300.000:d=300.000:alpha=1" in dim_chain[0]

    # Render real de 14s con sleep dim acelerado (4s->11s) para verificar oscurecimiento real
    loops_dir = tmp_path / "loops"
    ensure_synthetic_loop(loops_dir, width=320, height=180, fps=15, duration_sec=3.0, encoder="libx264")
    audio_wav = _write_silence_wav(tmp_path / "sleep_14s.wav", duration_sec=14.0)
    out_mp4 = tmp_path / "sleep_out.mp4"
    card = HistoricalCard(
        exact_period="c. 250 BCE",
        thumbnail_date_label="c. 250 BCE",
        specific_location="Alexandria, Ptolemaic Egypt",
        verifiable_facts=["The Library of Alexandria housed papyrus scrolls."],
        period_material_vocabulary=["papyrus scrolls", "clay oil lamps"],
    )
    res = render_atmosphere_video(
        audio_wav,
        out_mp4,
        loops_dir=loops_dir,
        channel_mode="sleep_history",
        historical_card=card,
        crossfade_sec=3.5,
        sleep_dim_start_sec=4.0,
        sleep_dim_end_sec=11.0,
        sleep_dim_max_opacity=0.60,
        include_audio=True,
        resolution="320x180",
        fps=15,
        encoder="libx264",
    )
    assert res.clips_rendered >= 1
    early_luma = _extract_frame_luma(out_mp4, 1.5, tmp_path / "early.png")
    late_luma = _extract_frame_luma(out_mp4, 12.5, tmp_path / "late.png")
    # El arranque debe verse vivo (no negro/vacío) y el tramo final notablemente más oscuro
    assert early_luma > 35.0
    assert late_luma < early_luma * 0.72


# ---------------------------------------------------------------------------
# 3. Miniaturas: mitad derecha con silueta temática + badge desde ficha histórica
# ---------------------------------------------------------------------------


def test_historical_eyebrow_rejects_generic_ranges_and_anchors_to_card() -> None:
    channel = _sample_channel(channel_mode="sleep_history", template="sleep_history.html")
    alexandria_card = HistoricalCard(
        exact_period="c. 250 BCE",
        thumbnail_date_label="c. 250 BCE",
        specific_location="Alexandria, Ptolemaic Egypt",
        verifiable_facts=["Library founded under the Ptolemaic dynasty."],
        period_material_vocabulary=["papyrus scrolls", "clay oil lamps"],
    )

    assert build_historical_eyebrow(alexandria_card) == "c. 250 BCE · ALEXANDRIA"

    # Rango genérico rechazado por validador
    errs_broad = validate_thumbnail_eyebrow("1500 BCE - 500 CE", channel, historical_card=alexandria_card)
    assert any("rango temporal" in e for e in errs_broad)

    errs_bce = validate_thumbnail_eyebrow("1500 BCE - 500 BCE", channel, historical_card=alexandria_card)
    assert any("rango temporal" in e for e in errs_bce)

    # Resolución automática corrige rangos genéricos usando la ficha histórica
    assert resolve_verified_eyebrow("1500 BCE - 500 CE", historical_card=alexandria_card) == "c. 250 BCE · ALEXANDRIA"
    assert resolve_verified_eyebrow("", historical_card=alexandria_card) == "c. 250 BCE · ALEXANDRIA"
    assert resolve_verified_eyebrow("c. 250 BCE · ALEXANDRIA", historical_card=alexandria_card) == "c. 250 BCE · ALEXANDRIA"


def test_thumbnail_right_side_visual_interest_and_alexandria_variants(tmp_path: Path) -> None:
    # Un rectángulo azul plano debe ser detectado como sin interés visual en la mitad derecha
    flat_bg = tmp_path / "flat_blue.png"
    Image.new("RGB", (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), (12, 22, 42)).save(flat_bg)
    assert has_right_side_visual_interest(flat_bg) is False

    # El fondo temático de Alejandría debe tener alto contraste y estructura en la mitad derecha
    alex_bg = render_thumbnail_thematic_bg(
        tmp_path / "alex_bg.png",
        theme=infer_visual_theme("A Quiet Night in Ancient Alexandria"),
        channel_mode="sleep_history",
        variant_index=0,
    )
    assert has_right_side_visual_interest(alex_bg) is True

    # Integración con generate_thumbnail_variants_for_job:
    # aunque 06_metadata.json tenga un badge genérico "1500 BCE - 500 CE" y no haya escenas,
    # debe usar "c. 250 BCE · ALEXANDRIA" de 02a_historical_card.json y fondos con silueta a la derecha.
    runs_dir = tmp_path / "runs"
    job_id = "20261220_alex"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    save_json_model(
        HistoricalCard(
            exact_period="c. 250 BCE",
            thumbnail_date_label="c. 250 BCE",
            specific_location="Alexandria, Ptolemaic Egypt",
            verifiable_facts=["The Pharos lighthouse guided ships into the Great Harbor."],
            period_material_vocabulary=["papyrus scrolls", "limestone columns", "oil lamps"],
        ),
        run_dir / "02a_historical_card.json",
    )
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="test_chan",
            title="A Quiet Night in Ancient Alexandria",
            language="en",
            target_duration_sec=40,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="The Harbor",
                    narration_text="Oil lamps flickered along the harbor of Alexandria.",
                    visual_prompt="Alexandria harbor at night",
                    mood="calm",
                )
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        MetadataDocument(
            title_options=["T1", "T2", "T3", "T4", "T5"],
            selected_title_index=0,
            description="Sleep history of Alexandria.",
            thumbnail_eyebrow="1500 BCE - 500 CE",
            thumbnail_hook="ALEXANDRIA AT DUSK",
            thumbnail_hooks=["ALEXANDRIA AT DUSK", "SCROLLS IN SHADOW", "LIGHT OF PHAROS"],
            thumbnail_path=str(run_dir / "06_thumbnail.png"),
        ),
        run_dir / "06_metadata.json",
    )

    captured_html: list[str] = []
    import io

    def _fake_render_batch(html_docs: list[str], **kwargs: object) -> list[bytes]:
        captured_html.extend(html_docs)
        buf = io.BytesIO()
        Image.new("RGB", (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), (15, 25, 45)).save(buf, format="PNG")
        return [buf.getvalue() for _ in html_docs]

    channel = _sample_channel(channel_mode="sleep_history", template="sleep_history.html")
    with patch("src.thumbnails.render_html_batch_to_png", side_effect=_fake_render_batch):
        res = generate_thumbnail_variants_for_job(
            job_id,
            channel_cfg=channel,
            test_mode=True,
            runs_dir=runs_dir,
            templates_dir=TEMPLATES_DIR,
            loops_dir=tmp_path / "empty_loops",
        )

    assert len(res.variants) == 3
    assert len(captured_html) == 3
    for doc in captured_html:
        assert "c. 250 BCE · ALEXANDRIA" in doc
        assert "1500 BCE - 500 CE" not in doc

    for variant in res.variants:
        assert variant.background_path is not None
        bg_file = run_dir / variant.background_path
        assert has_right_side_visual_interest(bg_file) is True


# ---------------------------------------------------------------------------
# 4. Etiquetado `environment`, filtrado estricto de loops, 6 variantes sleep sin hflip,
#    luna única, hooks factuales y diferenciación entre canales/épocas
# ---------------------------------------------------------------------------


def test_environment_inference_and_strict_loop_filtering(tmp_path: Path) -> None:
    from src.video_render import select_era_coherent_loops
    from src.visual_scenes import infer_environment

    # Inferencia canónica de escenarios clave
    assert infer_environment("The Dyatlov Pass Incident in the Ural Mountains, 1959") == "snow_mountains"
    assert infer_environment("The Sinking of the SS Edmund Fitzgerald on Lake Superior, 1975") == "great_lakes_storm"
    assert infer_environment("A Quiet Evening in Renaissance Florence, 1525") == "renaissance_city"
    assert infer_environment("Inside a 16th-Century Apothecary Mixing Dried Herbs") == "interior_apothecary"

    # Crear un directorio de loops con un clip de océano + un loop sintético neutral
    loops_dir = tmp_path / "loops"
    loops_dir.mkdir()
    ocean_clip = loops_dir / "dark_ocean_waves.mp4"
    ocean_clip.write_bytes(b"fake-ocean-mp4")
    snow_clip = loops_dir / "snow_mountains" / "alpine_wind.mp4"
    snow_clip.parent.mkdir(parents=True)
    snow_clip.write_bytes(b"fake-snow-mp4")
    neutral_clip = loops_dir / "synthetic_dark_loop.mp4"
    neutral_clip.write_bytes(b"fake-neutral-mp4")
    (loops_dir / "catalog.yaml").write_text(
        """assets:
  dark_ocean_waves.mp4:
    tags: [ocean, sea, maritime]
    environments: [open_water, great_lakes_storm]
    exclude_environments: [snow_mountains, renaissance_city, interior_apothecary, desert, forest]
  synthetic_dark_loop.mp4:
    tags: [neutral, fallback]
    environments: []
    exclude_environments: []
""",
        encoding="utf-8",
    )

    snow_bp = ScriptBlueprint(
        working_topic="The Dyatlov Pass Incident",
        era_and_setting="February 1959, Ural Mountains",
        environment="snow_mountains",
        core_angle="Nine hikers vanished on a freezing mountain slope.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(),
        visual_anchors=["Snow-covered ridge in the Urals"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Ridge",
                target_words=100,
                purpose="hook_paradox",
                beats=["Camp pitched on Kholat Syakhl"],
            )
        ],
    )

    # En video de nieve/montaña: nunca debe devolver el clip de océano, ni aunque sea fallback_loop_asset
    selected_snow = select_era_coherent_loops(
        loops_dir=loops_dir,
        blueprint=snow_bp,
        fallback_loop_asset="dark_ocean_waves.mp4",
    )
    assert ocean_clip.resolve() not in selected_snow
    assert snow_clip.resolve() in selected_snow

    # En video de Florencia renacentista (sin clip específico de Florencia): tampoco debe devolver agua/océano
    selected_florence = select_era_coherent_loops(
        loops_dir=loops_dir,
        environment="renaissance_city",
        fallback_loop_asset="dark_ocean_waves.mp4",
    )
    assert ocean_clip.resolve() not in selected_florence


def test_sleep_variants_are_distinct_not_mirrored_and_never_draw_two_moons(tmp_path: Path) -> None:
    import numpy as np

    import src.visual_scenes as vs

    # Verificar que en modo sleep se generan 6 variantes realmente distintas (no espejadas horizontalmente)
    plates: list[np.ndarray] = []
    moon_counts: list[int] = []

    orig_moon = vs._draw_single_crescent_moon

    for idx in range(vs.SLEEP_VARIANT_COUNT):
        calls = 0

        def _counting_moon(*args: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            orig_moon(*args, **kwargs)  # type: ignore[arg-type]

        with patch.object(vs, "_draw_single_crescent_moon", side_effect=_counting_moon):
            p = vs.render_sleep_atmosphere_plate(
                tmp_path / f"florence_sleep_{idx}.png",
                theme="renaissance_city",
                scene_index=idx,
                width=480,
                height=270,
            )
        moon_counts.append(calls)
        with Image.open(p) as img:
            plates.append(np.asarray(img.convert("RGB"), dtype=np.float32))

    # Nunca más de 1 luna en una misma placa, y nunca dos placas consecutivas con luna
    assert all(c <= 1 for c in moon_counts)
    assert not any(a == 1 and b == 1 for a, b in zip(moon_counts, moon_counts[1:]))

    # Ninguna variante consecutiva es el espejo horizontal de la anterior
    for i in range(len(plates) - 1):
        flipped = np.fliplr(plates[i])
        diff_from_flip = float(np.mean(np.abs(plates[i + 1] - flipped)))
        diff_direct = float(np.mean(np.abs(plates[i + 1] - plates[i])))
        assert diff_from_flip > 4.0
        assert diff_direct > 3.0

    # En escenarios interiores (botica) no debe dibujarse ninguna luna
    interior_calls = 0

    def _count_interior_moon(*args: object, **kwargs: object) -> None:
        nonlocal interior_calls
        interior_calls += 1
        orig_moon(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(vs, "_draw_single_crescent_moon", side_effect=_count_interior_moon):
        vs.render_sleep_atmosphere_plate(
            tmp_path / "apothecary_sleep.png",
            theme="interior_apothecary",
            scene_index=0,
            width=480,
            height=270,
        )
        vs.render_thumbnail_thematic_bg(
            tmp_path / "apothecary_thumb.png",
            theme="interior_apothecary",
            channel_mode="sleep_history",
            variant_index=0,
            width=640,
            height=360,
        )
    assert interior_calls == 0


def test_thumbnail_hook_rejects_factual_contradictions_like_frozen_in_ice_for_edmund_fitzgerald() -> None:
    from src.metadata_gen import validate_thumbnail_hook
    from src.models import FactSheetDate, FactSheetEntity

    fitz_card = HistoricalCard(
        exact_period="November 10, 1975",
        thumbnail_date_label="NOV 10, 1975",
        specific_location="Lake Superior, Whitefish Bay",
        verifiable_facts=[
            "The SS Edmund Fitzgerald sank in a severe November gale on Lake Superior.",
            "Captain Ernest McSorley sent the final radio transmission: We are holding our own.",
            "All 29 crew members were lost without a distress signal.",
        ],
        period_material_vocabulary=["steel lake freighter", "marine radar", "VHF radio"],
    )
    fitz_bp = ScriptBlueprint(
        working_topic="The Sinking of the SS Edmund Fitzgerald",
        era_and_setting="November 10, 1975, Lake Superior",
        environment="great_lakes_storm",
        core_angle="Why the largest Great Lakes freighter vanished in a November storm without sending a mayday.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="SS Edmund Fitzgerald", type="ship", verified_role_or_detail="Great Lakes ore carrier"),
                FactSheetEntity(name="Lake Superior", type="place", verified_role_or_detail="Site of sinking"),
            ],
            key_dates=[FactSheetDate(date="November 10, 1975", event="Sinking during hurricane-force gale")],
            confirmed_facts=["Sank in 530 feet of water during a storm without a distress call."],
        ),
        visual_anchors=["Steel ore carrier battered by Lake Superior storm waves"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Last Transmission",
                target_words=100,
                purpose="hook_paradox",
                beats=["Final radio contact before vanishing from radar"],
            )
        ],
    )

    bad_errors = validate_thumbnail_hook(
        "FROZEN IN ICE",
        anchor_entities=["Edmund Fitzgerald"],
        blueprint=fitz_bp,
        historical_card=fitz_card,
        title="Why Did the Edmund Fitzgerald Sink Without a Distress Call?",
    )
    assert any("hielo/nieve" in err for err in bad_errors)

    good_errors_1 = validate_thumbnail_hook(
        "SANK WITHOUT A TRACE",
        anchor_entities=["Edmund Fitzgerald"],
        blueprint=fitz_bp,
        historical_card=fitz_card,
        title="Why Did the Edmund Fitzgerald Sink Without a Distress Call?",
    )
    assert good_errors_1 == []

    good_errors_2 = validate_thumbnail_hook(
        "LAST TRANSMISSION",
        anchor_entities=["Edmund Fitzgerald"],
        blueprint=fitz_bp,
        historical_card=fitz_card,
        title="Why Did the Edmund Fitzgerald Sink Without a Distress Call?",
    )
    assert good_errors_2 == []


def test_channel_thumbnail_templates_and_era_silhouettes_are_visually_distinct(tmp_path: Path) -> None:
    import numpy as np

    from src.thumbnails import _build_variant_templates_and_accents

    sleep_ch = _sample_channel(channel_mode="sleep_history", template="sleep_history.html")
    doc_ch = _sample_channel(channel_mode="archive_documentary", template="archive_documentary.html")

    sleep_tpls, _ = _build_variant_templates_and_accents(sleep_ch, TEMPLATES_DIR, count=3)
    doc_tpls, _ = _build_variant_templates_and_accents(doc_ch, TEMPLATES_DIR, count=3)

    assert all(p.name == "sleep_history.html" for p in sleep_tpls)
    assert all(p.name != "sleep_history.html" for p in doc_tpls)
    assert doc_tpls[0].name == "archive_documentary.html"

    # Siluetas de distintas épocas/escenarios deben tener estructura en mitad derecha y ser distintas entre sí
    bg_fitz = render_thumbnail_thematic_bg(
        tmp_path / "bg_fitz.png",
        theme="great_lakes_storm",
        channel_mode="archive_documentary",
        variant_index=0,
        modern_era=True,
    )
    bg_florence = render_thumbnail_thematic_bg(
        tmp_path / "bg_florence.png",
        theme="renaissance_city",
        channel_mode="sleep_history",
        variant_index=0,
    )
    bg_snow = render_thumbnail_thematic_bg(
        tmp_path / "bg_snow.png",
        theme="snow_mountains",
        channel_mode="archive_documentary",
        variant_index=0,
    )
    for path in (bg_fitz, bg_florence, bg_snow):
        assert has_right_side_visual_interest(path) is True

    arr_fitz = np.asarray(Image.open(bg_fitz).convert("RGB"), dtype=np.float32)
    arr_florence = np.asarray(Image.open(bg_florence).convert("RGB"), dtype=np.float32)
    arr_snow = np.asarray(Image.open(bg_snow).convert("RGB"), dtype=np.float32)
    assert float(np.mean(np.abs(arr_fitz - arr_florence))) > 6.0
    assert float(np.mean(np.abs(arr_fitz - arr_snow))) > 4.0


def test_oak_island_sleep_history_uses_forest_island_motif_instead_of_classical_arches(tmp_path: Path) -> None:
    """En `bedtime_stories` (`sleep_history`), Oak Island debe inferir `forest` y no caer en arcos clásicos."""
    import numpy as np

    from src.visual_scenes import infer_environment

    env = infer_environment("The Oak Island Money Pit of 1795 in Nova Scotia")
    theme = infer_visual_theme("The Oak Island Money Pit of 1795 in Nova Scotia")
    assert env == "forest"
    assert theme == "forest"

    bg_oak = render_thumbnail_thematic_bg(
        tmp_path / "oak_island_bg.png",
        theme=theme,
        channel_mode="sleep_history",
        variant_index=0,
    )
    bg_generic_arches = render_thumbnail_thematic_bg(
        tmp_path / "generic_arches_bg.png",
        theme="generic_archive",
        channel_mode="sleep_history",
        variant_index=0,
    )
    assert has_right_side_visual_interest(bg_oak) is True
    arr_oak = np.asarray(Image.open(bg_oak).convert("RGB"), dtype=np.float32)
    arr_arches = np.asarray(Image.open(bg_generic_arches).convert("RGB"), dtype=np.float32)
    assert float(np.mean(np.abs(arr_oak - arr_arches))) > 5.0


def test_archive_documentary_has_at_least_6_distinct_visuals_per_2min_and_dynamic_chapter_hud(tmp_path: Path) -> None:
    """En 2 minutos de documental debe haber >= 6-8 tipos visuales distintos y HUD actualizado por capítulo."""
    from src.models import FactSheetDate
    from src.visual_scenes import SHOT_CYCLE

    assert len(SHOT_CYCLE) >= 8

    seg_count, seg_dur, _ = plan_documentary_segments(120.0, crossfade_sec=0.8)
    assert seg_count >= 8
    assert seg_dur <= 18.0

    # Simular 9 segmentos en 2 minutos con texto repetitivo (sin keywords variados)
    recent: list[str] = []
    prev = None
    chosen: list[str] = []
    for idx in range(seg_count):
        shot = classify_documentary_shot(
            "Waves rolled over the steel hull in the dark strait.",
            segment_index=idx,
            prev_shot=prev,
            recent_shots=recent[-5:],  # type: ignore[arg-type]
        )
        chosen.append(shot)
        prev = shot
        recent.append(shot)

    # Al menos 6-8 tipos visuales distintos en 2 minutos, nunca repetidos seguidos
    assert len(set(chosen)) >= 6
    assert all(a != b for a, b in zip(chosen, chosen[1:]))

    # Renderizar las 4 nuevas tarjetas de evidencia/timeline/extracto/radar
    card = HistoricalCard(
        exact_period="June 1947",
        thumbnail_date_label="JUNE 1947",
        specific_location="Malacca Strait, Indonesia",
        verifiable_facts=["Distress call received by multiple ships in the Malacca Strait."],
        period_material_vocabulary=["Morse key", "cargo freighter"],
        key_dates=[
            FactSheetDate(date="June 1947", event="SOS transmission received in Malacca Strait"),
            FactSheetDate(date="1948", event="First published maritime inquiry"),
        ],
        verified_quotes=["All officers including captain are dead, lying in chartroom and bridge."],
    )
    for idx, shot_type in enumerate(("evidence_dossier", "timeline_card", "transmission_excerpt", "radar_sonar_grid")):
        out = render_documentary_plate(
            tmp_path / f"plate_{shot_type}.png",
            shot_type=shot_type,  # type: ignore[arg-type]
            theme="open_water",
            segment_index=idx,
            width=640,
            height=360,
            modern_era=True,
            historical_card=card,
            chapter_title=f"Chapter {idx + 1}: Malacca Strait",
        )
        assert out.is_file()
        with Image.open(out) as img:
            assert img.size == (640, 360)

    # HUD ARCHIVE LOG debe reactivarse en cada cambio de capítulo con datos actualizados
    used: set[str] = set()
    ov_ch1 = extract_documentary_overlay(
        "The freighter drifted silently under a humid sky.",
        historical_card=card,
        used_overlays=used,
        chapter_title="The Silent Distress Call",
        chapter_changed=True,
    )
    ov_ch2 = extract_documentary_overlay(
        "Boarders stepped onto the deck without hearing an engine.",
        historical_card=card,
        used_overlays=used,
        chapter_title="Boarding the Ourang Medan",
        chapter_changed=True,
    )
    assert ov_ch1 is not None and ov_ch2 is not None
    assert "ARCHIVE LOG" in ov_ch1.secondary_text
    assert "ARCHIVE LOG" in ov_ch2.secondary_text
    assert ov_ch1.primary_text != ov_ch2.primary_text
    assert "SILENT DISTRESS CALL" in ov_ch1.primary_text
    assert "BOARDING THE OURANG MEDAN" in ov_ch2.primary_text


# ---------------------------------------------------------------------------
# 5. Regresiones: fugas de beats internos, citas reales, selección temática y sleep coherente
# ---------------------------------------------------------------------------


def test_internal_beat_labels_never_leak_and_evidence_counter_is_strictly_incremental(tmp_path: Path) -> None:
    from src.models import FactSheetDate
    from src.visual_scenes import (
        build_diegetic_card_title,
        is_internal_structure_label,
    )

    for bad_label in (
        "Hook Paradox",
        "hook_paradox",
        "Setting Scene",
        "Setting the Scene",
        "Act 1",
        "Act II",
        "Chapter 1: Hook Paradox",
        "Block 2 - Rising Action",
        "Resolution",
        "Intro",
    ):
        assert is_internal_structure_label(bad_label) is True

    assert is_internal_structure_label("Vermont Frost Log") is False
    assert is_internal_structure_label("April 1815 · Sumbawa") is False

    tambora_card = HistoricalCard(
        exact_period="April 1815",
        thumbnail_date_label="APRIL 1815",
        specific_location="Sumbawa, Dutch East Indies",
        verifiable_facts=[
            "Mount Tambora erupted in April 1815, ejecting massive stratospheric ash.",
            "In June 1816, killing frosts struck Vermont and New England.",
        ],
        period_material_vocabulary=["barometer", "farm almanac", "parish register"],
        key_dates=[
            FactSheetDate(date="April 1815", event="Mount Tambora eruption on Sumbawa"),
            FactSheetDate(date="June 1816", event="Vermont Frost Log recorded snow in summer"),
        ],
    )

    # Títulos diegéticos generados cuando chapter_title es un beat interno
    title_1 = build_diegetic_card_title(
        scene_text="In April 1815, ash darkened the sky over Sumbawa.",
        chapter_title="Hook Paradox",
        historical_card=tambora_card,
        theme="volcanic_climate",
        card_index=0,
    )
    assert "HOOK" not in title_1.upper()
    assert "APRIL 1815" in title_1.upper()
    assert "SUMBAWA" in title_1.upper()

    # Overlays HUD tampoco filtran beats internos
    used: set[str] = set()
    ov_beat = extract_documentary_overlay(
        "The sky turned copper over distant valleys.",
        historical_card=tambora_card,
        used_overlays=used,
        chapter_title="Setting Scene",
        chapter_changed=True,
        theme="volcanic_climate",
        segment_index=0,
    )
    assert ov_beat is not None
    assert "SETTING SCENE" not in ov_beat.primary_text.upper()
    assert "APRIL 1815" in ov_beat.primary_text.upper()

    # Verificar que el contador EVIDENCE FILE #01, #02, #03 es estrictamente incremental y único
    drawn_texts: list[str] = []
    orig_text = ImageDraw.ImageDraw.text if hasattr(Image, "ImageDraw") else None
    from PIL import ImageDraw as _ID

    orig_draw_text = _ID.ImageDraw.text

    def _capture_text(self: object, xy: object, text: str, *args: object, **kwargs: object) -> None:
        drawn_texts.append(str(text))
        orig_draw_text(self, xy, text, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(_ID.ImageDraw, "text", _capture_text):
        for card_num, seg_idx in ((1, 2), (2, 7), (3, 12)):
            render_documentary_plate(
                tmp_path / f"ev_{card_num}.png",
                shot_type="evidence_dossier",
                theme="volcanic_climate",
                segment_index=seg_idx,
                width=640,
                height=360,
                historical_card=tambora_card,
                chapter_title="Act 1: Hook Paradox",
                evidence_card_number=card_num,
            )

    headers = [t for t in drawn_texts if t.startswith("EVIDENCE FILE #")]
    assert [h.split("·")[0].strip() for h in headers] == [
        "EVIDENCE FILE #01",
        "EVIDENCE FILE #02",
        "EVIDENCE FILE #03",
    ]
    assert not any("HOOK PARADOX" in t.upper() or "ACT 1" in t.upper() for t in drawn_texts)


def test_transmission_excerpt_never_quotes_intro_script_without_primary_quote(tmp_path: Path) -> None:
    from PIL import ImageDraw as _ID

    from src.visual_scenes import extract_primary_quote

    intro_narration = "In the spring of 1816, farmers across New England watched their fields freeze in June."
    card_no_quotes = HistoricalCard(
        exact_period="June 1816",
        thumbnail_date_label="JUNE 1816",
        specific_location="Vermont, United States",
        verifiable_facts=["Heavy frost and snow fell across Vermont in June 1816."],
        period_material_vocabulary=["farm ledger", "mercury thermometer"],
        verified_quotes=[],
    )

    assert extract_primary_quote(intro_narration, historical_card=card_no_quotes) is None

    # classify_documentary_shot debe omitir `transmission_excerpt` si no hay cita primaria real
    for idx in range(12):
        shot = classify_documentary_shot(
            "He wrote a note in the diary and reported the testimony about frost.",
            segment_index=idx,
            theme="volcanic_climate",
            has_primary_quote=False,
        )
        assert shot != "transmission_excerpt"

    # Si se invoca directamente `render_documentary_plate(..., shot_type="transmission_excerpt")`
    # sin cita primaria real, debe redirigir a otro layout y NUNCA renderizar RECORDED EXCERPT
    drawn_texts: list[str] = []
    orig_draw_text = _ID.ImageDraw.text

    def _capture_text(self: object, xy: object, text: str, *args: object, **kwargs: object) -> None:
        drawn_texts.append(str(text))
        orig_draw_text(self, xy, text, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(_ID.ImageDraw, "text", _capture_text):
        render_documentary_plate(
            tmp_path / "no_fake_quote.png",
            shot_type="transmission_excerpt",
            theme="volcanic_climate",
            segment_index=0,
            width=640,
            height=360,
            historical_card=card_no_quotes,
            scene_text=intro_narration,
        )

    assert not any("RECORDED EXCERPT" in t or "ARCHIVE TRANSCRIPT" in t for t in drawn_texts)
    assert any("EVIDENCE FILE #" in t for t in drawn_texts)


def test_documentary_thematic_filtering_blocks_naval_radar_and_ocean_broll_for_climate_and_urban(tmp_path: Path) -> None:
    from src.video_render import select_era_coherent_loops
    from src.visual_scenes import infer_environment, infer_theme_category

    env_tambora = infer_environment("The Year Without a Summer: Mount Tambora Eruption of 1815 in Sumbawa")
    assert env_tambora == "volcanic_climate"
    assert infer_theme_category(env_tambora) == "geological_climate"
    assert infer_theme_category("renaissance_city") == "urban_historical"
    assert infer_theme_category("open_water") == "maritime"
    assert infer_theme_category("aviation_ocean") == "aerial"

    # Para temas geológicos/climáticos o urbanos/históricos: NUNCA elegir radar_sonar_grid ni radio_signal
    for non_maritime_theme in ("volcanic_climate", "snow_mountains", "renaissance_city", "ancient_city"):
        chosen = []
        recent = []
        prev = None
        for idx in range(12):
            shot = classify_documentary_shot(
                "Radar bearing tracking coordinates sweep search radio transmission khz.",
                segment_index=idx,
                prev_shot=prev,
                recent_shots=recent[-5:],
                theme=non_maritime_theme,
                has_primary_quote=False,
            )
            chosen.append(shot)
            prev = shot
            recent.append(shot)
        assert "radar_sonar_grid" not in chosen
        assert "radio_signal" not in chosen
        assert len(set(chosen)) >= 6

    # B-roll de océano oscuro debe bloquearse para volcanic_climate y también para generic_archive
    loops_dir = tmp_path / "loops"
    loops_dir.mkdir()
    ocean_clip = loops_dir / "11028763-hd_1920_1080_60fps.mp4"
    ocean_clip.write_bytes(b"fake-ocean")
    neutral_clip = loops_dir / "synthetic_dark_loop.mp4"
    neutral_clip.write_bytes(b"fake-neutral")
    (loops_dir / "catalog.yaml").write_text(
        """assets:
  11028763-hd_1920_1080_60fps.mp4:
    tags: [dark_ocean, ocean, sea, maritime]
    environments: [open_water, great_lakes_storm, arctic_ice, aviation_ocean]
    exclude_environments: [volcanic_climate, cabin_woods, snow_mountains]
  synthetic_dark_loop.mp4:
    tags: [neutral, fallback]
    environments: []
    exclude_environments: []
""",
        encoding="utf-8",
    )

    for env_name in ("volcanic_climate", "generic_archive", "cabin_woods"):
        selected = select_era_coherent_loops(
            loops_dir=loops_dir,
            environment=env_name,
            fallback_loop_asset="11028763-hd_1920_1080_60fps.mp4",
        )
        assert ocean_clip.resolve() not in selected


def test_sleep_cabin_mode_coherent_variations_long_crossfades_and_no_2min_recycle(tmp_path: Path) -> None:
    import numpy as np

    from src.visual_scenes import SLEEP_VARIANT_COUNT, infer_environment

    env_cabin = infer_environment("A Quiet Winter Night in a Log Cabin by the Hearth")
    assert env_cabin == "cabin_woods"

    # Crossfade largo de 4 a 6 segundos y ciclo >= 120s para videos >= 2 min
    for dur in (180.0, 600.0, 1200.0):
        count, seg_dur, fade_d = plan_sleep_segments(dur, crossfade_sec=5.0)
        assert 4.0 <= fade_d <= 6.0
        step_sec = seg_dur - fade_d
        assert SLEEP_VARIANT_COUNT * step_sec >= 120.0

    # Renderizar las 6 variaciones de cabaña: todas válidas, 20%-30% luminancia, distintas entre sí,
    # y la variante 3 (ventana/bosque) distinta de los reflejos de océano de `open_water`
    cabin_v3 = render_sleep_atmosphere_plate(
        tmp_path / "cabin_v3.png",
        theme="cabin_woods",
        scene_index=3,
        width=480,
        height=270,
    )
    ocean_v3 = render_sleep_atmosphere_plate(
        tmp_path / "ocean_v3.png",
        theme="open_water",
        scene_index=3,
        width=480,
        height=270,
    )
    arr_cabin = np.asarray(Image.open(cabin_v3).convert("RGB"), dtype=np.float32)
    arr_ocean = np.asarray(Image.open(ocean_v3).convert("RGB"), dtype=np.float32)
    assert float(np.mean(np.abs(arr_cabin - arr_ocean))) > 5.0

    for idx in range(SLEEP_VARIANT_COUNT):
        p = render_sleep_atmosphere_plate(
            tmp_path / f"cabin_{idx}.png",
            theme="cabin_woods",
            scene_index=idx,
            width=480,
            height=270,
        )
        with Image.open(p) as img:
            luma = float(ImageStat.Stat(img.convert("L")).mean[0])
            assert 48.0 <= luma <= 80.0
