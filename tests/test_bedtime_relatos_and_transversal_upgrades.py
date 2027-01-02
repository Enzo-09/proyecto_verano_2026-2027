"""Tests de regresión para Bedtime Stories, Relatos Nocturnos y mejoras transversales."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.audio_master import AMBIENT_BED_PRESETS, build_master_mix_filter
from src.metadata_gen import (
    detect_relatos_fantasy_leak,
    sanitize_relatos_eyebrow,
    validate_titles_individually,
)
from src.models import Scene
from src.script_guards import (
    detect_consecutive_sensory_motif_repetition,
    detect_sleep_abrupt_spatial_teleport,
    detect_spanish_abrupt_spatial_teleport,
    detect_spanish_object_material_contradictions,
    detect_spanish_unpunctuated_dialogue_runons,
)
from src.subtitles import wrap_text_balanced_lines
from src.utils import load_channel_config
from src.video_qa import run_pre_publish_visual_text_qa
from src.visual_scenes import (
    extract_sleep_scene_visual_tags,
    render_relatos_atmosphere_plate,
    render_relatos_intro_title_plate,
    render_sleep_atmosphere_plate,
)
from src.web.api import RerenderJobRequest
from src.web.worker import StudioWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"


# ---------------------------------------------------------------------------
# A. Bedtime Stories (`sleep_history` / `scifi_hfy_en.yaml`)
# ---------------------------------------------------------------------------


def test_bedtime_stories_audio_calibration_and_fade_in() -> None:
    cfg, _ = load_channel_config("scifi_hfy_en", channels_dir=CHANNELS_DIR)
    assert cfg.channel_mode == "sleep_history"
    assert cfg.tts.speed == pytest.approx(0.85)
    assert cfg.tts.paragraph_pause_ms_range == (2100, 2900)
    assert cfg.audio.target_lufs == pytest.approx(-19.0)
    assert cfg.audio.target_voice_lufs == pytest.approx(-19.0)
    assert cfg.visual.qa.expected_lufs == pytest.approx(-19.0)

    assert "lowpass=f=480" in AMBIENT_BED_PRESETS["wind"]
    mix_filter = build_master_mix_filter(
        voice_duration=60.0,
        music_gain_db=-28.0,
        fade_sec=2.0,
        ambient_bed_preset="wind",
        ambient_bed_db=-26.0,
        soften_ambient_bed=True,
    )
    assert "afade=t=in:st=0:d=3.000000" in mix_filter
    assert "lowpass=f=900" in mix_filter


def test_bedtime_stories_three_scene_sensory_window_and_boat_teleport() -> None:
    scenes = [
        Scene(
            scene_id=1,
            narration_text="Cool air brushes against your exposed skin as you stand along the stone shore.",
            visual_prompt="Shore at dusk",
            mood="calm",
        ),
        Scene(
            scene_id=2,
            narration_text="A lantern glows softly near the timber pier while quiet reeds bend in the breeze.",
            visual_prompt="Lantern on pier",
            mood="calm",
        ),
        Scene(
            scene_id=3,
            narration_text="Seated in the boat, you feel the damp night breeze on your exposed skin as the oars dip into the dark water.",
            visual_prompt="Boat on dark lake",
            mood="calm",
        ),
    ]
    sensory_hits = detect_consecutive_sensory_motif_repetition(scenes, window_scenes=3)
    assert any(sid == 3 and "exposed skin" in phrase.lower() for sid, phrase in sensory_hits)

    teleport_hits = detect_sleep_abrupt_spatial_teleport(scenes)
    assert any(sid == 3 for sid, _ in teleport_hits)


def test_bedtime_stories_visual_tags_respect_overcast_sky_and_water(tmp_path: Path) -> None:
    tags_overcast = extract_sleep_scene_visual_tags(
        "Heavy clouds form an overcast, starless sky above the quiet river."
    )
    assert tags_overcast["sky_state"] == "overcast"
    assert tags_overcast["allow_stars"] is False
    assert tags_overcast["allow_moon"] is False
    assert tags_overcast["has_water"] is True

    tags_starry = extract_sleep_scene_visual_tags(
        "A clear night sky reveals faint constellations over the calm harbor."
    )
    assert tags_starry["sky_state"] == "starry"
    assert tags_starry["allow_stars"] is True
    assert tags_starry["allow_moon"] is True
    assert tags_starry["has_water"] is True

    out = render_sleep_atmosphere_plate(
        tmp_path / "sleep_overcast.png",
        theme="open_water",
        scene_index=0,
        width=1280,
        height=720,
        scene_text="Thick clouds cover the sky with no stars above the misty harbor.",
    )
    assert out.is_file()
    with Image.open(out) as img:
        assert img.size == (1280, 720)


def test_rerender_request_and_worker_support_ignore_stale_checkpoint(tmp_path: Path) -> None:
    req = RerenderJobRequest(from_stage="audio", ignore_stale_checkpoint=True)
    assert req.ignore_stale_checkpoint is True

    worker = StudioWorker(runs_dir=tmp_path / "runs", db_path=tmp_path / "studio.db")
    cmd = worker.build_cli_command(
        job_id="20261230_011",
        channel_id="scifi_hfy_en",
        from_stage="audio",
        ignore_stale_checkpoint=True,
    )
    assert "--ignore-stale-checkpoint" in cmd
    assert "--from-stage" in cmd


# ---------------------------------------------------------------------------
# B. Relatos Nocturnos (`relatos_nocturnos_es.yaml`)
# ---------------------------------------------------------------------------


def test_relatos_nocturnos_packaging_blocks_fantasy_and_fixes_eyebrow() -> None:
    cfg, _ = load_channel_config("relatos_nocturnos_es", channels_dir=CHANNELS_DIR)
    assert cfg.audio.ambient_bed_track == "relatos_nocturnos"
    assert "relatos_nocturnos" in AMBIENT_BED_PRESETS
    assert -32.0 <= cfg.audio.ambient_bed_db <= -28.0

    assert detect_relatos_fantasy_leak("La Llave Mágica de San Pedro ✨🔑")
    assert not detect_relatos_fantasy_leak("Nunca vayas a la fiesta de San Pedro")

    errs = validate_titles_individually(
        [
            "La Llave Mágica de las Fiestas ✨",
            "El pueblo al que solo podés entrar una vez al año",
        ],
        cfg,
    )
    assert 0 in errs
    assert 1 not in errs

    fixed_eyebrow = sanitize_relatos_eyebrow(
        "VERANO DE 2023 PUEBLO",
        location_hint="Pueblo de San Pedro, Valle del Cauca",
        year_hint="2023",
    )
    assert fixed_eyebrow == "SAN PEDRO • 2023"


def test_relatos_nocturnos_spanish_qa_and_visual_plates(tmp_path: Path) -> None:
    scenes = [
        Scene(
            scene_id=1,
            narration_text=(
                "Sostuve la llave de madera gastada en mi dormitorio. "
                "Un segundo después sentí el frío del metal en la palma mientras mi abuelo decía: "
                "\"pero ten cuidado las sombras no perdonan\"."
            ),
            visual_prompt="Dark wooden room",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            narration_text="De pronto ya estaba en medio del bosque escuchando pasos detrás de los árboles.",
            visual_prompt="Dark forest",
            mood="eerie",
        ),
    ]
    mat_hits = detect_spanish_object_material_contradictions(scenes)
    assert any(sid == 1 and obj == "llave" for sid, obj, _ in mat_hits)

    tele_hits = detect_spanish_abrupt_spatial_teleport(scenes)
    assert any(sid == 2 for sid, _ in tele_hits)

    dlg_hits = detect_spanish_unpunctuated_dialogue_runons(scenes)
    assert any(sid == 1 for sid, _ in dlg_hits)

    # Placa inicial con subtítulo largo no debe fallar ni cortar "2023"
    intro_png = render_relatos_intro_title_plate(
        tmp_path / "relatos_intro.png",
        episode_title="Nunca vayas a la fiesta de San Pedro",
        location_subtitle="Pueblo de San Pedro, Valle del Cauca, Colombia · Verano de 2023",
        width=1280,
        height=720,
    )
    assert intro_png.is_file()

    # Compositor de cabaña + ventana en grupo sincronizado
    cabin_png = render_relatos_atmosphere_plate(
        tmp_path / "relatos_cabin.png",
        scene_index=0,
        scene_text="La vieja casa del pueblo tenía una sola ventana encendida frente al camino.",
        width=1280,
        height=720,
    )
    assert cabin_png.is_file()


# ---------------------------------------------------------------------------
# C. Componentes transversales (subtítulos y Pre-Publish QA visual)
# ---------------------------------------------------------------------------


def test_subtitle_wrapping_preserves_proper_noun_and_splits_at_punctuation() -> None:
    lines = wrap_text_balanced_lines(
        "The Northern Lighthouse Board, responsible for Scottish beacons",
        max_chars_per_line=42,
    )
    assert len(lines) == 2
    assert lines[0] == "The Northern Lighthouse Board,"
    assert lines[1] == "responsible for Scottish beacons"


def test_pre_publish_visual_text_qa_catches_truncation_duplicates_and_placeholders() -> None:
    bad_res = run_pre_publish_visual_text_qa(
        rendered_texts=["Pueblo de San Pedro, Colombia · Verano de"],
        quote_card_texts=["The year is 1900", "The year is 1900"],
        evidence_card_texts=["Stopped clocks inside", "Stopped clocks inside"],
        chapter_titles=["The Extinguished Light", "Compound Record 1", "Scene 3"],
        thumbnail_eyebrow="VERANO DE",
        thumbnail_hook="NO VUELVAS",
    )
    assert bad_res["passed"] is False
    assert "truncated_or_dangling_text" in bad_res["issues_by_rule"]
    assert "duplicate_card_text" in bad_res["issues_by_rule"]
    assert "internal_chapter_placeholder" in bad_res["issues_by_rule"]

    good_res = run_pre_publish_visual_text_qa(
        rendered_texts=["Pueblo de San Pedro, Valle del Cauca · Verano de 2023"],
        quote_card_texts=["Three keepers vanished from Eilean Mòr", "Two oilskins were missing inside"],
        evidence_card_texts=["Stopped clocks inside", "Hesperus arrives on December 26"],
        chapter_titles=["The Extinguished Light", "Arrival of the Hesperus"],
        thumbnail_eyebrow="SAN PEDRO • 2023",
        thumbnail_hook="NO VUELVAS AHÍ",
    )
    assert good_res["passed"] is True
    assert good_res["total_issues"] == 0
