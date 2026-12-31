"""Tests unitarios para los 4 ajustes finos de publicación en `Bedtime Stories` (`sleep_history`):
1. Placa de título sin truncado (`Mid-19th Century: Port Royal, Nova Scotia, Canada` completo con wrap limpio).
2. Deduplicación narrativa (`clinging to your cloak` vs `clings to your cloak`, abuso de `You notice` / `You pause` / `You see`) y progresión espacial.
3. Textura histórica sutil en prompts de `sleep_history`.
4. Luna con parámetros globales constantes entre escenas y recorte de subgraves en el audio ambiental de sueño.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.audio_master import AMBIENT_BED_PRESETS, build_master_mix_filter
from src.models import Scene
from src.script_guards import (
    detect_consecutive_sensory_motif_repetition,
    detect_sleep_second_person_connector_overuse,
)
from src.visual_scenes import (
    SLEEP_GLOBAL_MOON_ALPHA,
    SLEEP_GLOBAL_MOON_RADIUS_RATIO,
    SLEEP_GLOBAL_MOON_XY,
    render_sleep_atmosphere_plate,
    render_sleep_intro_title_plate,
)


def test_sleep_intro_title_plate_never_truncates_long_subtitle(tmp_path: Path) -> None:
    """Subtítulos > 48 chars como `Mid-19th Century: Port Royal, Nova Scotia, Canada` no deben cortarse en `Canad`."""
    long_sub = "Mid-19th Century: Port Royal, Nova Scotia, Canada"
    drawn_texts: list[str] = []

    from PIL import ImageDraw

    orig_text = ImageDraw.ImageDraw.text

    def _spy_text(self, xy, text, *args, **kwargs):
        drawn_texts.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    with patch.object(ImageDraw.ImageDraw, "text", _spy_text):
        out = render_sleep_intro_title_plate(
            tmp_path / "sleep_intro.png",
            episode_title="A Foggy Night in Port Royal",
            subtitle=long_sub,
            width=1280,
            height=720,
        )
    assert out.is_file()
    joined = " ".join(drawn_texts)
    assert "Canada" in joined, f"El subtítulo quedó truncado: {drawn_texts}"
    assert "Canad " not in joined and not joined.endswith("Canad")


def test_sleep_qa_catches_stemmed_cloak_repetition_and_second_person_connectors() -> None:
    scenes = [
        Scene(
            scene_id=1,
            narration_text=(
                "Cold fog drifts along the harbor clinging to your cloak while wooden hulls creak softly. "
                "You notice a dim oil lantern glowing beside the timber wharf."
            ),
            visual_prompt="Dark misty harbor at night",
            mood="calm",
        ),
        Scene(
            scene_id=2,
            narration_text=(
                "The sea mist clings to your cloak as you step onto the wet planks near the dock. "
                "You notice the quiet tide moving beneath the pilings."
            ),
            visual_prompt="Dark misty dock at night",
            mood="calm",
        ),
    ]
    motif_hits = detect_consecutive_sensory_motif_repetition(scenes)
    assert motif_hits, "Debe detectar la repetición stem-normalizada de 'clinging/clings to your cloak'"
    assert motif_hits[0][0] == 2

    conn_hits = detect_sleep_second_person_connector_overuse(scenes)
    assert conn_hits, "Debe detectar la repetición de 'You notice' en escenas adyacentes"
    assert conn_hits[0][0] == 2
    assert "you notice" in conn_hits[0][1].lower()

    # Verificar que los prompts incluyen textura histórica sutil y progresión espacial
    writer_prompt = Path("prompts/01b_block_writer_sleep.md").read_text(encoding="utf-8")
    assert "You notice" in writer_prompt
    assert "descubras de nuevo" in writer_prompt
    assert "faroles de aceite" in writer_prompt


def test_sleep_moon_uses_constant_global_parameters_across_variants(tmp_path: Path) -> None:
    """Todas las escenas nocturnas con luna deben renderizar exactamente la misma posición, radio y opacidad."""
    calls: list[dict[str, object]] = []

    import src.visual_scenes as vs

    orig_draw_moon = vs._draw_single_crescent_moon

    def _spy_moon(canvas, *, cx_ratio, cy_ratio, radius_ratio, sky_rgb, alpha):
        calls.append(
            {
                "cx_ratio": cx_ratio,
                "cy_ratio": cy_ratio,
                "radius_ratio": radius_ratio,
                "alpha": alpha,
            }
        )
        return orig_draw_moon(
            canvas,
            cx_ratio=cx_ratio,
            cy_ratio=cy_ratio,
            radius_ratio=radius_ratio,
            sky_rgb=sky_rgb,
            alpha=alpha,
        )

    with patch.object(vs, "_draw_single_crescent_moon", _spy_moon):
        for variant_idx in (0, 3):
            render_sleep_atmosphere_plate(
                tmp_path / f"sleep_{variant_idx}.png",
                scene_index=variant_idx,
                theme="forest",
                scene_visual_type="exterior_moon",
                width=640,
                height=360,
            )

    assert len(calls) == 2
    assert calls[0] == calls[1] == {
        "cx_ratio": SLEEP_GLOBAL_MOON_XY[0],
        "cy_ratio": SLEEP_GLOBAL_MOON_XY[1],
        "radius_ratio": SLEEP_GLOBAL_MOON_RADIUS_RATIO,
        "alpha": SLEEP_GLOBAL_MOON_ALPHA,
    }


def test_sleep_ambient_presets_and_mix_filter_roll_off_dark_subbass() -> None:
    """Los presets ambientales y la mezcla `sleep_history` deben filtrar subgraves oscuros."""
    for preset in ("night", "wind", "ocean", "room_tone"):
        assert "highpass=f=" in AMBIENT_BED_PRESETS[preset], f"Falta highpass en preset {preset}"

    filt = build_master_mix_filter(
        voice_duration=30.0,
        music_gain_db=-28.0,
        fade_sec=2.0,
        enable_ducking=False,
        flatten_music_dynamics=True,
        ambient_bed_preset="night",
        soften_ambient_bed=True,
    )
    assert "highpass=f=110:p=1" in filt
    assert "highpass=f=130:p=1" in filt
