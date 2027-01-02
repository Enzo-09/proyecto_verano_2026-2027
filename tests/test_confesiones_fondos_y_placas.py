"""Prioridad 2 visual de `confesiones`: fondos variados por `job_id`, tarjeta inicial y separador de ACTUALIZACIÓN."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

import src.video_render as vr
from src.models import AudioManifest, Scene, SceneTiming, ScriptDocument
from src.subtitles import DASTORIES_CLEAN_SUBTITLE_STYLE
from src.visual_scenes import render_confesiones_intro_card, render_confesiones_update_separator_png

REPO_ROOT = Path(__file__).resolve().parents[1]
# Duraciones reales de los 3 clips del canal
CLIPS = {Path("parkour_01.mp4"): 1814.933, Path("parkour_02.mp4"): 1198.383, Path("parkour_03.mp4"): 1852.217}
JOB_IDS = [f"2026123{day}_{num:03d}" for day in (0, 1) for num in range(1, 16)]
TOTAL_SEC = 1320.0


def _plan(job_id: str, clips: dict[Path, float] = CLIPS, total: float = TOTAL_SEC) -> list[vr.GameplaySegment]:
    return vr.plan_confesiones_gameplay_segments(clips, total, seed_key=job_id)


def _script(job_id: str = "20261231_005") -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id="confesiones_venganza_es",
        title="Mi novia me engañó… le envié las pruebas a sus padres",
        language="es",
        target_duration_sec=60,
        scenes=[Scene(scene_id=1, narration_text="Todo empezó un sábado.", visual_prompt="casa", mood="tenso")],
    )


def _manifest(duration: float, updates: list[tuple[float, float]], hook_end: float = 3.0) -> AudioManifest:
    return AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=duration,
        lufs_measured=-16.0,
        hook_end_sec=hook_end,
        update_timestamps=updates,
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=int(duration * 1000))],
    )


# --- Plan de fondos -----------------------------------------------------------------------------------


def test_two_jobs_get_different_start_offsets_and_clip_orders() -> None:
    first, second = _plan("20261231_001"), _plan("20261231_005")
    assert first[0].start_sec != second[0].start_sec
    assert [seg.clip for seg in first] != [seg.clip for seg in second]
    # Con 3 clips solo hay 6 órdenes para la primera vuelta: en 30 videos deben aparecer todos.
    plans = [_plan(job_id) for job_id in JOB_IDS]
    assert len({tuple(seg.clip for seg in plan[:3]) for plan in plans}) == 6
    assert len({tuple(seg.clip for seg in plan) for plan in plans}) == len(JOB_IDS)
    assert len({plan[0].start_sec for plan in plans}) == len(JOB_IDS)


def test_plan_is_reproducible_across_python_processes() -> None:
    code = (
        "from pathlib import Path; import src.video_render as vr;"
        f"print(vr.plan_confesiones_gameplay_segments({{Path(k): v for k, v in {[(str(k), v) for k, v in CLIPS.items()]}}},"
        f" {TOTAL_SEC}, seed_key='20261231_005'))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            env={"PYTHONHASHSEED": hash_seed, "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hash_seed in ("1", "2")
    }
    assert outputs == {str(_plan("20261231_005"))}


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_segments_stay_inside_clips_and_rotate_every_35_to_45_sec(job_id: str) -> None:
    plan = _plan(job_id)
    for seg in plan:
        assert seg.start_sec > 0
        assert seg.start_sec + seg.read_sec <= CLIPS[seg.clip]
        assert 35.0 - 1 / 30 <= seg.span_sec <= 45.0
        assert seg.read_sec >= seg.span_sec + vr.CONFESIONES_GAMEPLAY_XFADE_SEC
    assert all(a.clip != b.clip for a, b in zip(plan, plan[1:], strict=False))
    assert sum(seg.span_sec for seg in plan) == pytest.approx(TOTAL_SEC, abs=1 / 30)
    # Alcanza el material: en un video de 22 minutos ningún tramo se repite.
    for clip in CLIPS:
        ranges = sorted((seg.start_sec, seg.start_sec + seg.read_sec) for seg in plan if seg.clip == clip)
        assert all(a[1] <= b[0] + 0.002 for a, b in zip(ranges, ranges[1:], strict=False))


@pytest.mark.parametrize("total", [1.0, 38.0, 46.0, 60.0, 95.0, 137.0, 600.01, 3600.0])
@pytest.mark.parametrize(
    "durations", [(12.0,), (40.0,), (3.0, 8.0), (12.0, 12.0), (50.0, 1200.0), (1800.0,)], ids=str
)
def test_plan_covers_any_length_with_short_clips(durations: tuple[float, ...], total: float) -> None:
    clips = {Path(f"c{i}.mp4"): duration for i, duration in enumerate(durations)}
    for job_id in JOB_IDS[:5]:
        plan = _plan(job_id, clips, total)
        assert total - 0.001 <= sum(seg.span_sec for seg in plan) <= total + 1 / 30 + 0.001
        for seg in plan:
            assert 0 < seg.start_sec and seg.start_sec + seg.read_sec <= clips[seg.clip]
            assert seg.span_sec <= 45.0
        for prev, cur in zip(plan, plan[1:], strict=False):
            if len(clips) > 1:
                assert cur.clip != prev.clip
            else:
                assert cur.start_sec >= prev.start_sec + prev.read_sec - 0.002 or (
                    cur.start_sec + cur.read_sec <= prev.start_sec + 0.002
                ), "Con un solo clip, dos tramos seguidos no comparten material"


def test_plan_without_usable_clips_fails_clearly() -> None:
    with pytest.raises(ValueError, match="duración suficiente"):
        _plan("j", {})
    with pytest.raises(ValueError, match="duración suficiente"):
        _plan("j", {Path("c.mp4"): 1.0})


# --- Separador y tarjeta ------------------------------------------------------------------------------


def test_update_windows_follow_audio_and_never_collide() -> None:
    manifest = _manifest(60.0, [(2.0, 4.6), (20.0, 21.6), (21.2, 22.8), (59.5, 61.1)])
    windows = vr.resolve_confesiones_update_windows(None, manifest, audio_duration=60.0, intro_end_sec=3.0)
    assert windows == [
        (3.0, 4.6, "ACTUALIZACIÓN"),
        (20.0, 21.2, "ACTUALIZACIÓN 2"),
        (21.2, 22.8, "ACTUALIZACIÓN 3"),
    ], "Espera a la tarjeta, cede ante la siguiente y se omite si no llega a leerse"


def _subtitle_top(height: int = 1080) -> float:
    style = DASTORIES_CLEAN_SUBTITLE_STYLE
    return height - style["margin_v"] - style["font_size"] * 1.2 - style["outline"]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_cards_keep_safe_margins_and_leave_subtitles_free(tmp_path: Path, theme: str) -> None:
    titles = [
        "MI HERMANO quiso mi casa",
        "Mi novia me engañó… le envié las pruebas a sus padres",
        "Mi esposa se burló de mí en su fiesta de ascenso frente a todo el directorio y me llamó mantenido… "
        "no sabía que la empresa, la casa y el auto estaban a mi nombre desde hacía ocho años",
    ]
    heights = []
    for idx, title in enumerate(titles):
        path = render_confesiones_intro_card(
            tmp_path / f"i{idx}.png", episode_title=title, theme=theme, transparent_background=True
        )
        left, top, right, bottom = Image.open(path).getchannel("A").getbbox()
        assert left >= 96 and right <= 1920 - 96 and top >= 54
        assert bottom <= _subtitle_top()
        heights.append(bottom - top)
    assert heights == sorted(heights) and heights[0] < heights[-1], "La altura sigue al título"
    for label in ("ACTUALIZACIÓN", "ACTUALIZACIÓN 2", "ACTUALIZACIÓN FINAL"):
        path = render_confesiones_update_separator_png(tmp_path / "s.png", label=label, theme=theme)
        left, top, right, bottom = Image.open(path).getchannel("A").getbbox()
        assert left >= 96 and right <= 1920 - 96 and top >= 54
        assert bottom <= 1080 / 2, "El separador queda en la mitad superior"


def test_intro_card_and_separator_share_panel_and_accent_colors(tmp_path: Path) -> None:
    for theme, accent in (("light", (217, 4, 41)), ("dark", (255, 214, 10))):
        card = render_confesiones_intro_card(
            tmp_path / "i.png", episode_title="Mi jefe me robó el ascenso", theme=theme, transparent_background=True
        )
        separator = render_confesiones_update_separator_png(tmp_path / "s.png", label="ACTUALIZACIÓN 2", theme=theme)
        colors = [
            {color for _count, color in Image.open(path).getcolors(maxcolors=1 << 20)} for path in (card, separator)
        ]
        assert all((*accent, 255) in found for found in colors)
        # El color más frecuente (sin contar la transparencia) es el del panel.
        panels = [
            max((c for c in Image.open(path).getcolors(maxcolors=1 << 20) if c[1][3] > 0))[1]
            for path in (card, separator)
        ]
        assert panels[0] == panels[1]


# --- Grafo FFmpeg -------------------------------------------------------------------------------------


def _capture_render(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, job_id: str, duration: float) -> list[list[str]]:
    cmds: list[list[str]] = []
    monkeypatch.setattr(vr, "run_cmd", lambda cmd, **_kw: cmds.append(list(cmd)))
    monkeypatch.setattr(vr, "get_media_duration_sec", lambda path, **_kw: CLIPS[Path(Path(path).name)])
    monkeypatch.setattr(vr, "detect_gameplay_hard_cuts", lambda *_a, **_kw: [])
    vr.render_confesiones_gameplay_video(
        tmp_path / "m.wav",
        tmp_path / "out.mp4",
        gameplay_clips=[tmp_path / clip for clip in CLIPS],
        episode_title="Mi jefe",
        script=_script(job_id),
        audio_manifest=_manifest(duration, [(30.0, 31.6)]),
        audio_duration=duration,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        include_audio=False,
    )
    return cmds


def test_render_uses_job_id_as_seed_and_timed_overlays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = _capture_render(monkeypatch, tmp_path, "20261231_001", TOTAL_SEC)
    assert first[0][:-1] == _capture_render(monkeypatch, tmp_path, "20261231_001", TOTAL_SEC)[0][:-1]
    second = _capture_render(monkeypatch, tmp_path, "20261231_005", TOTAL_SEC)
    starts = [[cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-ss"] for cmd in (first[0], second[0])]
    assert starts[0][0] != starts[1][0]
    assert all(float(start) > 0 for start in starts[0] + starts[1])

    background, final = first
    graph = background[background.index("-filter_complex") + 1]
    offsets = [float(x) for x in re.findall(r"offset=([\d.]+)", graph)]
    assert len(offsets) == len(starts[0]) - 1 and offsets == sorted(offsets)
    assert background[background.index("-t", background.index("-map")) + 1] == "1320.000"
    graph = final[final.index("-filter_complex") + 1]
    assert "fade=t=in:st=0:d=0.200:alpha=1,fade=t=out:st=1.350:d=0.250:alpha=1,setpts=PTS+30.000/TB[sep0]" in graph
    assert "enable='between(t,30.000,31.600)'" in graph


def test_long_plans_are_split_in_groups_without_reencoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vr, "CONFESIONES_GAMEPLAY_MAX_SEGMENTS_PER_CMD", 10)
    cmds = _capture_render(monkeypatch, tmp_path, "20261231_001", TOTAL_SEC)
    *groups, final = cmds
    assert len(groups) == 4
    assert all(cmd.count("-ss") <= 10 for cmd in groups)
    assert sum(float(cmd[cmd.index("-t", cmd.index("-map")) + 1]) for cmd in groups) == pytest.approx(1320, abs=0.05)
    assert final[2:8] == ["-f", "concat", "-safe", "0", "-i", final[7]]


def test_unreadable_clip_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(CLIPS, Path("parkour_02.mp4"), 1198.383)
    cmds: list[list[str]] = []

    def _duration(path: Path, **_kw: object) -> float:
        if "02" in Path(path).name:
            raise RuntimeError("archivo dañado")
        return CLIPS[Path(Path(path).name)]

    monkeypatch.setattr(vr, "run_cmd", lambda cmd, **_kw: cmds.append(list(cmd)))
    monkeypatch.setattr(vr, "get_media_duration_sec", _duration)
    monkeypatch.setattr(vr, "detect_gameplay_hard_cuts", lambda *_a, **_kw: [])
    vr.render_confesiones_gameplay_video(
        tmp_path / "m.wav",
        tmp_path / "out.mp4",
        gameplay_clips=[tmp_path / clip for clip in CLIPS],
        episode_title="Mi jefe",
        script=_script(),
        audio_manifest=None,
        audio_duration=300.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="libx264",
        include_audio=False,
    )
    assert "parkour_02" not in " ".join(cmds[0]) and "parkour_01" in " ".join(cmds[0])


def test_segment_with_recorded_cuts_gets_a_crossfade_and_keeps_its_length() -> None:
    clip = Path("parkour_03.mp4")
    segment = vr.GameplaySegment(clip, 719.118, 43.3, vr._confesiones_gameplay_read_sec(43.3))
    pieces = vr.split_segment_at_hard_cuts(segment, [746.8, 750.0, 750.3], clip_duration=1852.0)
    assert len(pieces) == 3
    assert sum(p.span_sec for p in pieces) == pytest.approx(43.3, abs=1e-6)
    assert all(round(p.span_sec * 30, 4).is_integer() for p in pieces)
    for cut in (746.8, 750.0, 750.3):
        assert not any(p.start_sec < cut < p.start_sec + p.read_sec for p in pieces), "Ningún corte queda a la vista"
    # Sin cortes, o sin material de sobra en el clip, el tramo no cambia.
    assert vr.split_segment_at_hard_cuts(segment, [], clip_duration=1852.0) == [segment]
    assert vr.split_segment_at_hard_cuts(segment, [746.8], clip_duration=763.0) == [segment]


def test_groups_join_inside_a_segment_never_between_two_clips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vr, "CONFESIONES_GAMEPLAY_MAX_SEGMENTS_PER_CMD", 10)
    plan = _plan("20261231_001")
    groups = vr.group_gameplay_segments(plan)
    assert len(groups) > 1 and all(len(group) <= 10 for group in groups)
    assert sum(seg.span_sec for group in groups for seg in group) == pytest.approx(sum(s.span_sec for s in plan))
    for before, after in zip(groups, groups[1:], strict=False):
        assert before[-1].clip == after[0].clip
        assert after[0].start_sec == pytest.approx(before[-1].start_sec + before[-1].span_sec, abs=0.001)


def test_real_ffmpeg_background_has_no_hard_cut_even_inside_a_clip(tmp_path: Path) -> None:
    """Clips con un corte grabado de negro (cueva) a blanco (día): en el fondo armado todo cambio es gradual."""
    clips = {}
    for idx in range(2):
        clip = tmp_path / f"c{idx}.mp4"
        graph = "color=c=0x101010:s=320x180:r=60:d=10[a];color=c=0xE0E0E0:s=320x180:r=60:d=10[b];[a][b]concat"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-filter_complex", graph, "-c:v", "libx264", "-preset", "ultrafast", str(clip)],
            check=True,
        )
        clips[clip] = 20.0
    plan = [vr.GameplaySegment(clip, 4.0, 11.0, vr._confesiones_gameplay_read_sec(11.0)) for clip in clips]
    segments = vr.smooth_gameplay_hard_cuts(plan, clips)
    assert len(segments) == 4

    def _steps(chosen: list[vr.GameplaySegment]) -> list[float]:
        out = tmp_path / "bg.mp4"
        cmd = vr.build_confesiones_background_cmd(chosen, out, width=320, height=180, fps=30, encoder="libx264")
        subprocess.run(cmd, check=True, capture_output=True)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(out), "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
            check=True,
            capture_output=True,
        ).stdout
        assert len(raw) == 22 * 30, "La duración total no cambia"
        return [abs(a - b) for a, b in zip(raw, raw[1:], strict=False)]

    assert max(_steps(plan)) > 150, "Sin tratar, el corte del clip queda a la vista"
    steps = _steps(segments)
    assert max(steps) < 40
    assert sum(1 for step in steps if step > 5) >= 3 * 8, "Tres crossfades de ~0.35 s"


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc"])
def test_real_ffmpeg_render_has_exact_length_and_visible_cards(tmp_path: Path, encoder: str) -> None:
    """Render real corto: 3 clips sintéticos, tarjeta inicial y separador con el encoder indicado."""
    if encoder == "h264_nvenc" and vr.detect_video_encoder() != "h264_nvenc":
        pytest.skip("h264_nvenc no disponible en este equipo")
    clips = []
    for idx, color in enumerate(("0x204020", "0x202040", "0x402020")):
        clip = tmp_path / f"clip{idx}.mp4"
        source = f"color=c={color}:s=640x360:r=60:d=7"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", source, "-c:v", "libx264", "-preset", "ultrafast", str(clip)],
            check=True,
        )
        clips.append(clip)
    out = tmp_path / "out.mp4"
    result = vr.render_confesiones_gameplay_video(
        tmp_path / "no_usado.wav",
        out,
        gameplay_clips=clips,
        episode_title="Mi jefe me robó el ascenso",
        script=_script(),
        audio_manifest=_manifest(14.0, [(8.0, 9.6)], hook_end=2.0),
        audio_duration=14.0,
        width=640,
        height=360,
        fps=30,
        encoder=encoder,
        include_audio=False,
    )
    assert result.clips_rendered >= 3
    frames = tmp_path / "frames"
    frames.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), str(frames / "%04d.png")], check=True)
    assert len(list(frames.iterdir())) == 14 * 30

    def _bright(second: float, y0: int, y1: int) -> float:
        image = Image.open(frames / f"{int(second * 30) + 1:04d}.png").convert("L").crop((200, y0, 440, y1))
        histogram = image.histogram()
        return sum(histogram[200:]) / sum(histogram)

    assert _bright(1.0, 120, 240) > 0.4, "Tarjeta inicial visible"
    assert _bright(2.1, 120, 240) < 0.01, "La tarjeta termina con el gancho"
    assert _bright(7.9, 50, 100) < 0.01
    assert _bright(8.7, 50, 100) > 0.4, "El separador acompaña el anuncio"
    assert _bright(9.7, 50, 100) < 0.01
    assert max(_bright(second, 290, 345) for second in (1.0, 8.7)) < 0.01, "La franja de subtítulos queda libre"
