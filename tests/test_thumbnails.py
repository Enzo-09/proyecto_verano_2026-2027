"""Tests para `src/thumbnails.py` y el comando CLI `preview-thumb`."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from src.cli import app
from src.models import (
    AudioConfig,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    VisualConfig,
    save_json_model,
)
from src.providers.image import MockPlaceholderImageProvider, scene_image_path
from src.thumbnails import (
    AVAILABLE_TEMPLATES,
    MAX_THUMBNAIL_BYTES,
    THUMBNAIL_HEIGHT,
    THUMBNAIL_WIDTH,
    enforce_thumbnail_size,
    generate_thumbnail,
    render_thumbnail_html,
    select_best_scene_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates" / "thumbnails"


def _channel(mode: str = "scenes") -> ChannelConfig:
    return ChannelConfig(
        channel_id="demo_en",
        name="Demo Story Lab",
        language="en",
        niche="mystery_short_stories",
        source=SourceConfig(type="original", min_words=80),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        tts=TTSConfig(provider="edge", voice="en-US-AndrewNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(
            mode=mode,  # type: ignore[arg-type]
            resolution="1280x720",
            image_provider="mock" if mode == "scenes" else None,
        ),
        packaging=PackagingConfig(
            thumbnail_template="templates/thumbnails/mystery_editorial.html",
            brand_colors=["#0F172A", "#F59E0B"],
        ),
    )


def _sample_script(job_id: str) -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Quiet Signal",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(scene_id=1, chapter_title="Calm", narration_text="All was quiet.", visual_prompt="Calm sea", mood="calm"),
            Scene(scene_id=2, chapter_title="Terror", narration_text="Then it screamed.", visual_prompt="Dark hallway horror", mood="horror"),
            Scene(scene_id=3, chapter_title="After", narration_text="Morning came.", visual_prompt="Warm sunrise", mood="warm"),
        ],
    )


def test_all_three_templates_exist_and_escape_html() -> None:
    dummy_uri = "data:image/png;base64,iVBORw0KGgo="
    for tpl_name in AVAILABLE_TEMPLATES:
        tpl_path = TEMPLATES_DIR / tpl_name
        assert tpl_path.is_file()
        rendered = render_thumbnail_html(
            tpl_path,
            image_data_uri=dummy_uri,
            hook_text="<script>alert('x')</script>",
            subtitle_badge='CASE "01"',
            accent_color="#F59E0B",
        )
        assert "<script>" not in rendered
        assert "&lt;script&gt;" in rendered
        assert "CASE &quot;01&quot;" in rendered
        assert dummy_uri in rendered
        assert "#F59E0B" in rendered

    with pytest.raises(ValueError, match="accent_color"):
        render_thumbnail_html(
            TEMPLATES_DIR / AVAILABLE_TEMPLATES[0],
            image_data_uri=dummy_uri,
            hook_text="TEST HOOK",
            accent_color="red",
        )


def test_render_thumbnail_html_handles_none_badge_and_extra_css() -> None:
    dummy_uri = "data:image/png;base64,iVBORw0KGgo="
    for tpl_name in AVAILABLE_TEMPLATES:
        rendered = render_thumbnail_html(
            TEMPLATES_DIR / tpl_name,
            image_data_uri=dummy_uri,
            hook_text="NIGHT & FOG'S END",
            subtitle_badge=None,
            accent_color="#D97706",
            extra_css=None,
        )
        assert "None" not in rendered
        assert "NIGHT &amp; FOG&#x27;S END" in rendered


def test_select_best_scene_image_prefers_most_intense_mood(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261218_001"
    script = _sample_script("20261218_001")
    provider = MockPlaceholderImageProvider()
    for scene in script.scenes:
        provider.generate(scene.visual_prompt, scene_image_path(run_dir, scene.scene_id), width=320, height=180, mood=scene.mood)

    selected = select_best_scene_image(script, run_dir)
    assert selected is not None
    scene, path = selected
    assert scene.scene_id == 2
    assert path == scene_image_path(run_dir, 2)


def test_enforce_thumbnail_size_compresses_oversized_png_to_jpeg(tmp_path: Path) -> None:
    # Imagen con ruido pseudoaleatorio de alta entropía difícil de comprimir como PNG
    noise = os.urandom(640 * 360 * 3)
    img = Image.frombytes("RGB", (640, 360), noise)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()
    assert len(raw_png) > 500_000

    limit = 350_000
    saved_path, size_bytes, compressed = enforce_thumbnail_size(
        raw_png,
        tmp_path / "06_thumbnail.png",
        max_bytes=limit,
    )
    assert compressed is True
    assert saved_path.suffix == ".jpg"
    assert saved_path.is_file()
    assert size_bytes < limit


def test_generate_thumbnail_dimensions_size_and_atmosphere_fallback(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    job_id = "20261218_020"
    run_dir = runs_dir / job_id
    save_json_model(_sample_script(job_id), run_dir / "02_script.json")

    result = generate_thumbnail(
        job_id,
        channel_cfg=_channel(mode="atmosphere"),
        hook_text="IT NEVER STOPPED",
        subtitle_badge="MYSTERY FILE",
        runs_dir=runs_dir,
        templates_dir=TEMPLATES_DIR,
        test_mode=True,
    )

    assert not result.skipped
    assert result.output_path.is_file()
    assert result.width == THUMBNAIL_WIDTH
    assert result.height == THUMBNAIL_HEIGHT
    assert 0 < result.size_bytes < MAX_THUMBNAIL_BYTES

    with Image.open(result.output_path) as img:
        assert img.size == (1280, 720)
    assert result.output_path.stat().st_size < 2 * 1024 * 1024

    # Idempotencia sin --force
    second = generate_thumbnail(
        job_id,
        channel_cfg=_channel(mode="atmosphere"),
        runs_dir=runs_dir,
        templates_dir=TEMPLATES_DIR,
        test_mode=True,
    )
    assert second.skipped
    assert second.output_path == result.output_path


def test_cli_preview_thumb_generates_three_variants(tmp_path: Path) -> None:
    out_dir = tmp_path / "previews"
    runner = CliRunner()
    res = runner.invoke(app, ["preview-thumb", "--channel", "demo_en", "--output-dir", str(out_dir)])
    assert res.exit_code == 0, res.output

    generated = sorted(out_dir.glob("demo_en_*.png"))
    assert len(generated) == 3
    for path in generated:
        assert path.stat().st_size < MAX_THUMBNAIL_BYTES
        with Image.open(path) as img:
            assert img.size == (1280, 720)


def test_new_editorial_templates_and_channel_mappings() -> None:
    from src.utils import load_channel_config

    # Plantillas viejas conservadas + nuevas disponibles
    for expected_tpl in (
        "scifi_cinematic.html",
        "horror_high_contrast.html",
        "mystery_editorial.html",
        "sleep_history.html",
        "archive_documentary.html",
    ):
        assert (TEMPLATES_DIR / expected_tpl).is_file()

    sleep_html = (TEMPLATES_DIR / "sleep_history.html").read_text(encoding="utf-8")
    assert "hud-frame" not in sleep_html
    assert "scanlines" not in sleep_html
    assert "serif" in sleep_html.lower()

    archive_html = (TEMPLATES_DIR / "archive_documentary.html").read_text(encoding="utf-8")
    assert "rec-dot" not in archive_html
    assert "skewX" not in archive_html

    bedtime_cfg, _ = load_channel_config("scifi_hfy_en", channels_dir=REPO_ROOT / "channels")
    assert bedtime_cfg.packaging.thumbnail_template == "templates/thumbnails/sleep_history.html"

    archive_cfg, _ = load_channel_config("horror_nosleep_en", channels_dir=REPO_ROOT / "channels")
    assert archive_cfg.packaging.thumbnail_template == "templates/thumbnails/archive_documentary.html"
