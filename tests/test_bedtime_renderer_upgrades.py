"""Tests de mejoras del renderizador de Bedtime Stories (audio ambiente, deband NVENC y banco visual oscuro)."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageStat

from src.audio_master import (
    AMBIENT_BED_PRESETS,
    build_master_mix_filter,
    master_audio,
    measure_ebur128,
    resolve_scene_ambient_bed,
)
from src.models import (
    BlueprintBlock,
    EnvironmentLock,
    FactSheet,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    SleepSceneBible,
)
stage_video = importlib.import_module("src.stages.03_video")
assemble_final_video = stage_video.assemble_final_video
from src.utils import run_cmd
from src.video_render import (
    NVENC_DEBAND_DITHER_FILTER,
    NVENC_DEBAND_INTERMEDIATE_FILTER,
    build_anti_banding_filter,
    build_sleep_shader_filter,
    render_atmosphere_video,
)
from src.visual_scenes import (
    infer_environment,
    render_sleep_atmosphere_plate,
    resolve_sleep_thematic_mode,
)


def _make_sine_wav(path: Path, *, duration_sec: float = 4.0, freq: int = 220, amp: float = 0.25) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:sample_rate=24000:duration={duration_sec}:beep_factor=0",
        "-af",
        f"volume={amp}",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(path),
    ]
    run_cmd(cmd)
    return path


def test_ambient_bed_auto_detection_supports_rain_hum_white_noise_and_ocean() -> None:
    assert (
        resolve_scene_ambient_bed(
            "auto",
            text_hint="Inside the quiet orbital space station, a gentle low hum fills the corridor.",
            channel_mode="sleep_history",
        )
        == "hum"
    )
    assert (
        resolve_scene_ambient_bed(
            "auto",
            environment="space_station",
            channel_mode="sleep_history",
        )
        == "hum"
    )
    assert (
        resolve_scene_ambient_bed(
            "auto",
            text_hint="Soft white noise drifts through the dark cabin.",
            channel_mode="sleep_history",
        )
        == "white_noise"
    )
    assert (
        resolve_scene_ambient_bed(
            "auto",
            environment="cabin_woods",
            text_hint="Steady rain taps gently against the wooden cabin window.",
            channel_mode="sleep_history",
        )
        == "rain"
    )
    assert (
        resolve_scene_ambient_bed(
            "auto",
            environment="open_water",
            channel_mode="sleep_history",
        )
        == "ocean"
    )
    # Palabra completa: "human" o "humble" NO debe disparar "hum"
    assert (
        resolve_scene_ambient_bed(
            "auto",
            environment="cabin_woods",
            text_hint="A humble human traveler warms their hands by the stone hearth.",
            channel_mode="sleep_history",
        )
        == "fireplace"
    )


def test_ambient_bed_presets_calibrated_audible_and_gentle_ducking(tmp_path: Path) -> None:
    for preset in ("rain", "hum", "white_noise", "ocean", "wind", "night", "fireplace"):
        assert preset in AMBIENT_BED_PRESETS

    # Medir LUFS real de rain, hum y white_noise a -26 dB (audible y cálido, nunca enterrado a -47 LUFS)
    for preset in ("rain", "hum", "white_noise", "ocean"):
        out_wav = tmp_path / f"bed_{preset}.wav"
        chain = AMBIENT_BED_PRESETS[preset].format(sample_rate=24000)
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"{chain},atrim=0:5,volume=-26dB",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        lufs, _peak = measure_ebur128(out_wav)
        assert lufs is not None
        assert -42.0 <= lufs <= -33.0, f"Preset {preset} fuera de rango audible/cálido: {lufs} LUFS"

    # Verificar grafo de ducking suave sobre cama ambiental
    fg = build_master_mix_filter(
        voice_duration=10.0,
        music_gain_db=-28.0,
        fade_sec=1.0,
        enable_ducking=False,
        has_music=False,
        ambient_bed_preset="hum",
        ambient_bed_db=-26.0,
        enable_ambient_bed_ducking=True,
    )
    assert "asplit=2[voice_mix][voice_bed_sc]" in fg
    assert "[bed_layer][voice_bed_sc]sidechaincompress=" in fg
    assert "[voice_mix][bed_ducked]amix=" in fg

    # Master real con sleep_warm + hum
    voice_wav = _make_sine_wav(tmp_path / "voice.wav", duration_sec=3.0)
    master_wav = tmp_path / "master.wav"
    res = master_audio(
        voice_wav,
        master_wav,
        target_voice_lufs=-16.0,
        ambient_track=None,
        voice_postprocess_profile="sleep_warm",
        ambient_bed_track="hum",
        ambient_bed_db=-26.0,
        two_pass=False,
    )
    assert res.master_wav.is_file()
    assert res.duration_sec > 2.5


def test_anti_banding_filter_applied_for_nvenc_and_dark_gradients(tmp_path: Path) -> None:
    assert build_anti_banding_filter("h264_nvenc") == NVENC_DEBAND_DITHER_FILTER
    assert build_anti_banding_filter("h264_nvenc", intermediate=True) == NVENC_DEBAND_INTERMEDIATE_FILTER
    assert "gradfun=" in NVENC_DEBAND_DITHER_FILTER
    assert "noise=" in NVENC_DEBAND_DITHER_FILTER
    assert build_anti_banding_filter("libx264") == ""
    assert build_anti_banding_filter("libx264", for_dark_gradients=True) == NVENC_DEBAND_DITHER_FILTER

    # Verificar que assemble_final_video incluye deband/noise antes de h264_nvenc al quemar subtítulos
    base_video = tmp_path / "base.mp4"
    base_video.write_bytes(b"fake")
    audio_wav = tmp_path / "audio.wav"
    audio_wav.write_bytes(b"fake")
    subs_ass = tmp_path / "04_subtitles.ass"
    subs_ass.write_text(
        "[Script Info]\nScriptType: v4.00+\n[Events]\nDialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,Hello\n",
        encoding="utf-8",
    )
    out_mp4 = tmp_path / "final.mp4"
    captured_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd: list[str], **kwargs):
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"mp4")
        return None

    with patch.object(stage_video, "run_cmd", side_effect=_fake_run_cmd):
        assemble_final_video(
            base_video,
            audio_wav,
            out_mp4,
            subtitles_path=subs_ass,
            enable_subtitles=True,
            encoder="h264_nvenc",
            fps=30,
        )

    assert len(captured_cmds) == 1
    vf_idx = captured_cmds[0].index("-vf")
    vf_val = captured_cmds[0][vf_idx + 1]
    assert "gradfun=" in vf_val
    assert "noise=" in vf_val
    assert "h264_nvenc" in captured_cmds[0]


def test_sleep_thematic_dark_bank_modes_low_palette_and_zero_flashes(tmp_path: Path) -> None:
    assert infer_environment("Quiet night inside an orbital space station viewport") == "space_station"

    assert (
        resolve_sleep_thematic_mode(
            "space_station",
            environment_lock=EnvironmentLock(
                time_of_day="night",
                weather="deep space vacuum",
                sky_visible=True,
                ambient_sound_profile="low orbital hum",
            ),
        )
        == "space_station"
    )
    assert (
        resolve_sleep_thematic_mode(
            "cabin_woods",
            environment_lock=EnvironmentLock(
                time_of_day="night",
                weather="steady gentle rain",
                sky_visible=False,
                ambient_sound_profile="soft rain on wooden roof",
            ),
        )
        == "rain_cabin"
    )
    assert resolve_sleep_thematic_mode("open_water") == "ocean_night"
    assert resolve_sleep_thematic_mode("night_window") == "night_window"

    # Shaders oscuros: cero flashes en space_station, ocean_night y night_window
    assert "sin(" not in build_sleep_shader_filter("space_station", subtle_hearth_pulse=True)
    assert "sin(" not in build_sleep_shader_filter("ocean_night", subtle_hearth_pulse=True)
    assert "sin(" not in build_sleep_shader_filter("night_window", subtle_hearth_pulse=True)
    assert "vignette=" in build_sleep_shader_filter("space_station")

    # Renderizar placas de cada modo temático y verificar baja luminancia (paleta oscura)
    means: dict[str, tuple[float, float, float]] = {}
    for mode, theme in (
        ("space_station", "space_station"),
        ("rain_cabin", "cabin_woods"),
        ("ocean_night", "open_water"),
        ("night_window", "night_window"),
    ):
        plate = render_sleep_atmosphere_plate(
            tmp_path / f"plate_{mode}.png",
            theme=theme,
            scene_index=0,
            width=320,
            height=180,
            thematic_mode=mode,  # type: ignore[arg-type]
        )
        assert plate.is_file()
        with Image.open(plate) as img:
            rgb = img.convert("RGB")
            mean_luma = ImageStat.Stat(rgb.convert("L")).mean[0]
            assert 40.0 <= mean_luma <= 76.0, f"Modo {mode} fuera de rango de brillo nocturno: {mean_luma}"
            stat_rgb = ImageStat.Stat(rgb).mean
            means[mode] = (stat_rgb[0], stat_rgb[1], stat_rgb[2])

    # Paleta cálida de rain_cabin debe tener más componente rojo que space_station (frío/orbital)
    assert means["rain_cabin"][0] > means["space_station"][0]
    # Paleta de ocean_night debe ser predominantemente azul-fría (B > R)
    assert means["ocean_night"][2] > means["ocean_night"][0]


def test_render_atmosphere_sleep_space_station_end_to_end(tmp_path: Path) -> None:
    audio_wav = _make_sine_wav(tmp_path / "sleep_audio.wav", duration_sec=13.0)
    out_mp4 = tmp_path / "sleep_space.mp4"
    blueprint = ScriptBlueprint(
        working_topic="Quiet Night on an Orbital Space Station",
        era_and_setting="Orbital observation cupola, quiet night shift",
        environment="space_station",
        environment_lock=EnvironmentLock(
            time_of_day="night",
            weather="deep space",
            sky_visible=True,
            ambient_sound_profile="low orbital hum",
        ),
        sleep_scene_bible=SleepSceneBible(
            historical_setting="Orbital Research Station, Night Shift",
            time_of_day="night",
            location_progression=["Observation cupola", "Quiet corridor", "Dim sleeping berth"],
            sensory_palette=["soft blue Earth glow", "gentle ventilation hum", "still viewport glass"],
        ),
        core_angle="Calm sleep walk through an orbital station",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(),
        visual_anchors=["curved planetary limb", "dark viewport window"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Observation Cupola",
                target_words=100,
                purpose="setting_scene",
                beats=["Quiet orbital view"],
            )
        ],
    )
    script = ScriptDocument(
        job_id="test_space_sleep",
        channel_id="scifi_hfy_en",
        title="Quiet Night on an Orbital Space Station",
        language="en",
        target_duration_sec=13,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="Outside the curved viewport, a quiet blue horizon curves gently in the dark.",
                visual_prompt="Dark orbital space station observation window",
                mood="calm",
                environment="space_station",
            )
        ],
    )

    res = render_atmosphere_video(
        audio_wav,
        out_mp4,
        loops_dir=tmp_path / "empty_loops",
        blueprint=blueprint,
        script=script,
        channel_mode="sleep_history",
        include_audio=False,
        resolution="320x180",
        fps=15,
        encoder="libx264",
        test_mode=True,
    )
    assert res.output_path.is_file()
    assert res.duration_sec > 10.0
    assert res.clips_rendered >= 2


def test_sleep_intro_title_plate_ultra_dim_no_pure_whites_and_3s_crossfade(tmp_path: Path) -> None:
    """La placa de apertura de Bedtime Stories es ultra-tenue (sin blancos puros) y hace xfade de 3s al lienzo oscuro."""
    from unittest.mock import patch

    from src.video_render import _compose_crossfaded_segments
    from src.visual_scenes import (
        SLEEP_INTRO_CARD_DURATION_SEC,
        SLEEP_INTRO_CROSSFADE_SEC,
        render_sleep_intro_title_plate,
    )

    assert 8.0 <= SLEEP_INTRO_CARD_DURATION_SEC <= 10.0
    assert SLEEP_INTRO_CROSSFADE_SEC == 3.0

    for mode in ("rain_cabin", "ocean_night", "space_station"):
        intro_png = render_sleep_intro_title_plate(
            tmp_path / f"intro_{mode}.png",
            episode_title="A Quiet Walk Through Rainy Pines | Sleep History",
            theme="cabin_woods",
            thematic_mode=mode,  # type: ignore[arg-type]
            subtitle="Northern Forest, Late Autumn",
            width=640,
            height=360,
        )
        assert intro_png.is_file()
        with Image.open(intro_png) as img:
            rgb = img.convert("RGB")
            mean_luma = ImageStat.Stat(rgb.convert("L")).mean[0]
            extrema = rgb.getextrema()
            max_rgb = max(hi for _lo, hi in extrema)
            assert mean_luma < 40.0, f"Placa intro demasiado brillante ({mean_luma})"
            assert max_rgb <= 170, f"Placa intro contiene blancos puros o alto contraste (max RGB={max_rgb})"

    # Verificar que _compose_crossfaded_segments emite xfade de exactamente 3.0s desde la placa de 9s
    seg0 = tmp_path / "intro.mp4"
    seg1 = tmp_path / "body.mp4"
    audio = tmp_path / "a.wav"
    dst = tmp_path / "out.mp4"
    seg0.write_bytes(b"0")
    seg1.write_bytes(b"1")
    audio.write_bytes(b"a")

    captured: list[list[str]] = []

    def _fake_run_cmd(cmd: list[str], **_kwargs: object) -> None:
        captured.append(cmd)
        Path(cmd[-1]).write_bytes(b"mp4")

    with patch("src.video_render.run_cmd", side_effect=_fake_run_cmd):
        _compose_crossfaded_segments(
            [seg0, seg1],
            audio,
            dst,
            audio_duration=40.0,
            segment_duration=34.0,
            segment_durations=[9.0, 34.0],
            crossfade_sec=5.0,
            first_crossfade_sec=3.0,
            width=640,
            height=360,
            fps=24,
            encoder="libx264",
            include_audio=False,
            enable_waveform=False,
            sleep_dim_params=None,
            logger=None,
        )

    assert captured
    cmd_str = " ".join(captured[0])
    assert "xfade=transition=fade:duration=3.0000:offset=6.0000" in cmd_str


def test_sleep_writer_prompts_enforce_locomotion_consistency_and_lexical_variation() -> None:
    """Los prompts de Bedtime Stories exigen consistencia de locomoción y variación léxica (200 palabras en la base, 150 en `es/`)."""
    for rel_path, lexical_window in (
        ("prompts/01b_block_writer_sleep.md", "200 palabras"),
        ("prompts/es/01b_block_writer_sleep.md", "150 palabras"),
    ):
        text = Path(rel_path).read_text(encoding="utf-8")
        assert "ruedas de carruaje" in text
        assert ("thick undergrowth" in text or "maleza espesa" in text)
        assert lexical_window in text
