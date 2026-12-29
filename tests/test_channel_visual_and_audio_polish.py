"""Tests de mejoras visuales y de audio/subtítulos para los 3 canales:
- Relatos Nocturnos (ES): placa título 00:00–00:05 + fondo atmosférico en movimiento lento
- Confesiones de Venganza (ES): tarjeta post 00:00–00:06 + fondo dark minimalista/cards chat + recorte silencios >0.7s + padding +150ms subtítulos
- Bedtime Stories (EN): textura temática 12–18% detrás del bokeh + lecho continuo -32 LUFS con fade-in/fade-out
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from src.audio_master import (
    SLEEP_CONTINUOUS_BED_TARGET_LUFS,
    build_master_mix_filter,
    get_audio_duration_sec,
    resolve_scene_ambient_bed,
    trim_dead_silences_wav,
)
from src.models import HistoricalCard, Scene, ScriptDocument, TimestampsDocument, WordTimestamp
from src.subtitles import compile_ass_subtitles, compile_srt_captions
from src.utils import run_cmd
from src.video_render import render_atmosphere_video
from src.visual_scenes import (
    render_confesiones_intro_card,
    render_confesiones_scene_plate,
    render_relatos_atmosphere_plate,
    render_relatos_intro_title_plate,
    render_sleep_atmosphere_plate,
)


def _make_wav_with_silence_gap(path: Path, *, speech1: float = 1.5, silence: float = 2.2, speech2: float = 1.5) -> Path:
    """Genera un WAV sintético con un silencio muerto de `silence` segundos en el medio."""
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={speech1}",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=24000:cl=mono:d={silence}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=520:duration={speech2}",
            "-filter_complex",
            "[0:a][1:a][2:a]concat=n=3:v=0:a=1[out]",
            "-map",
            "[out]",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ]
    )
    return path


def _make_short_wav(path: Path, duration_sec: float = 9.0) -> Path:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:duration={duration_sec}",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ]
    )
    return path


def test_relatos_nocturnos_intro_plate_atmosphere_and_video_render(tmp_path: Path) -> None:
    intro = render_relatos_intro_title_plate(
        tmp_path / "relatos_intro.png",
        episode_title="El Último Tren de las 3:17",
        location_subtitle="Estación Norte · Noviembre de 1998",
        width=640,
        height=360,
    )
    assert intro.is_file()
    with Image.open(intro) as im:
        assert im.size == (640, 360)
        assert ImageStat.Stat(im.convert("L")).stddev[0] > 8.0

    plate_forest = render_relatos_atmosphere_plate(
        tmp_path / "rel_0.png",
        scene_index=0,
        theme="forest",
        scene_text="La niebla cubría el bosque solitario.",
        width=640,
        height=360,
    )
    plate_train = render_relatos_atmosphere_plate(
        tmp_path / "rel_1.png",
        scene_index=1,
        theme="forest",
        scene_text="El tren avanzaba lentamente hacia el andén de la estación.",
        width=640,
        height=360,
    )
    with Image.open(plate_forest) as i0, Image.open(plate_train) as i1:
        diff = ImageChops.difference(i0, i1)
        assert ImageStat.Stat(diff).mean[0] > 1.0

    audio = _make_short_wav(tmp_path / "relatos.wav", duration_sec=9.0)
    script = ScriptDocument(
        job_id="rel_vid_01",
        channel_id="relatos_nocturnos_es",
        title="El Último Tren de las 3:17",
        language="es",
        target_duration_sec=9,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="El tren avanzaba lentamente hacia el andén cubierto de niebla.",
                visual_prompt="Estación nocturna",
                mood="tense",
            )
        ],
    )
    card = HistoricalCard(
        exact_period="Noviembre de 1998",
        thumbnail_date_label="3:17 AM",
        specific_location="Estación Norte",
        verifiable_facts=["El tren pasaba a las 3:17 AM."],
        period_material_vocabulary=["niebla", "andén"],
    )
    res = render_atmosphere_video(
        audio,
        tmp_path / "relatos_out.mp4",
        loops_dir=tmp_path / "empty_loops",
        resolution="640x360",
        fps=15,
        test_mode=True,
        encoder="libx264",
        channel_mode="relatos_nocturnos",
        script=script,
        historical_card=card,
    )
    assert res.output_path.is_file()
    assert res.clips_rendered >= 2
    assert res.duration_sec >= 8.0


def test_confesiones_visuals_silence_trim_and_subtitle_padding(tmp_path: Path) -> None:
    intro = render_confesiones_intro_card(
        tmp_path / "conf_intro.png",
        episode_title="Mi jefe me robó el ascenso y le costó la empresa",
        width=640,
        height=360,
    )
    assert intro.is_file()
    with Image.open(intro) as im:
        assert im.size == (640, 360)
        assert ImageStat.Stat(im.convert("L")).stddev[0] > 12.0

    plate_chat = render_confesiones_scene_plate(
        tmp_path / "conf_chat.png",
        scene_index=0,
        scene_text='Me llegó su mensaje de WhatsApp diciendo: "No hace falta que vengas mañana".',
        chapter_title="El mensaje",
        width=640,
        height=360,
    )
    plate_plain = render_confesiones_scene_plate(
        tmp_path / "conf_plain.png",
        scene_index=1,
        scene_text="Al día siguiente presenté todas las copias firmadas ante recursos humanos.",
        chapter_title="La reunión",
        width=640,
        height=360,
    )
    with Image.open(plate_chat) as ic, Image.open(plate_plain) as ip:
        diff = ImageChops.difference(ic, ip)
        assert ImageStat.Stat(diff).mean[0] > 1.0

    # Render real corto para Confesiones
    audio = _make_short_wav(tmp_path / "conf.wav", duration_sec=9.0)
    script = ScriptDocument(
        job_id="conf_vid_01",
        channel_id="confesiones_venganza_es",
        title="Mi jefe intentó robarme el bono",
        language="es",
        target_duration_sec=9,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El chat",
                narration_text="Todo empezó con un mensaje de WhatsApp a medianoche.",
                visual_prompt="Oficina oscura",
                mood="tense",
            )
        ],
    )
    res = render_atmosphere_video(
        audio,
        tmp_path / "conf_out.mp4",
        loops_dir=tmp_path / "empty_loops",
        resolution="640x360",
        fps=15,
        test_mode=True,
        encoder="libx264",
        channel_mode="confesiones_venganza",
        script=script,
    )
    assert res.output_path.is_file()
    assert res.clips_rendered >= 2

    # Recorte de silencios muertos > 0.7s
    gapped_wav = _make_wav_with_silence_gap(tmp_path / "gapped.wav", speech1=1.5, silence=2.2, speech2=1.5)
    orig_dur = get_audio_duration_sec(gapped_wav)
    trimmed_wav = trim_dead_silences_wav(gapped_wav, tmp_path / "trimmed.wav", max_silence_sec=0.7)
    trimmed_dur = get_audio_duration_sec(trimmed_wav)
    assert trimmed_dur < orig_dur - 1.0

    # Padding +150ms en subtítulos sin solapar el siguiente cue
    ts = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="Hola.", start_ms=0, end_ms=500, probability=0.99),
            WordTimestamp(word="Seguimos.", start_ms=1500, end_ms=2000, probability=0.99),
        ],
    )
    srt_path = tmp_path / "padded.srt"
    ass_path = tmp_path / "padded.ass"
    compile_srt_captions(ts, srt_path, channel_mode="confesiones_venganza")
    compile_ass_subtitles(ts, {"karaoke": False}, ass_path, channel_mode="confesiones_venganza")
    srt_txt = srt_path.read_text(encoding="utf-8")
    ass_txt = ass_path.read_text(encoding="utf-8")
    # 500ms + 150ms = 650ms y 2000ms + 150ms = 2150ms
    assert "00:00:00,650" in srt_txt
    assert "00:00:02,150" in srt_txt
    assert "0:00:00.65" in ass_txt
    assert "0:00:02.15" in ass_txt


def test_bedtime_stories_thematic_texture_layer_and_continuous_room_tone_bed(tmp_path: Path) -> None:
    p_rain = render_sleep_atmosphere_plate(
        tmp_path / "sleep_rain.png",
        theme="cabin_woods",
        scene_index=0,
        width=640,
        height=360,
        thematic_mode="rain_cabin",
    )
    p_ocean = render_sleep_atmosphere_plate(
        tmp_path / "sleep_ocean.png",
        theme="open_water",
        scene_index=0,
        width=640,
        height=360,
        thematic_mode="ocean_night",
    )
    with Image.open(p_rain) as ir, Image.open(p_ocean) as io:
        # Mantener estética oscura relajante (baja luminancia media)
        assert ImageStat.Stat(ir.convert("L")).mean[0] < 75.0
        assert ImageStat.Stat(io.convert("L")).mean[0] < 75.0
        # Capas temáticas diferenciadas entre episodios
        assert ImageStat.Stat(ImageChops.difference(ir, io)).mean[0] > 2.0

    # Bedtime Stories siempre tiene un lecho continuo (room_tone si no hay track explícito)
    assert resolve_scene_ambient_bed(None, channel_mode="sleep_history") == "room_tone"
    flt = build_master_mix_filter(
        voice_duration=30.0,
        music_gain_db=-28.0,
        fade_sec=2.0,
        ambient_bed_preset="room_tone",
        ambient_bed_target_lufs=SLEEP_CONTINUOUS_BED_TARGET_LUFS,
        has_music=False,
    )
    assert "loudnorm=I=-32.0:TP=-3.0:LRA=7" in flt
    assert "afade=t=in" in flt
    assert "afade=t=out" in flt
