"""Tests para Fase C — Thumbnail Studio Interactivo (`src/web/api.py` + `src/thumbnails.py`)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.db import create_job, init_db
from src.models import (
    Chapter,
    MetadataDocument,
    Scene,
    ScriptDocument,
    load_json_model,
    save_json_model,
)
from src.thumbnails import THUMBNAIL_HEIGHT, THUMBNAIL_WIDTH
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"
TEMPLATES_DIR = REPO_ROOT / "templates"


def _make_png_bytes(width: int = 320, height: int = 180, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _seed_studio_job(
    tmp_path: Path,
    job_id: str = "20261218_701",
    *,
    with_metadata: bool = True,
) -> tuple[TestClient, Path]:
    runs_dir = tmp_path / "runs"
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio.db"
    init_db(db_path)

    create_job(
        job_id,
        "demo_en",
        status="completed",
        current_stage="04_package",
        test_mode=True,
        db_path=db_path,
    )

    run_dir = runs_dir / job_id
    scenes_dir = run_dir / "scenes"
    thumb_assets_dir = run_dir / "thumb_assets"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    thumb_assets_dir.mkdir(parents=True, exist_ok=True)

    # Guion con 2 escenas
    script = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Signal Under Ice",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Discovery",
                narration_text="The sonar pinged back from beneath the glacier.",
                visual_prompt="Arctic research station under green aurora at night",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Breach",
                narration_text="Something answered in our own frequency.",
                visual_prompt="Cracked dark ice cavern glowing with red warning lights",
                mood="horror",
            ),
        ],
    )
    save_json_model(script, run_dir / "02_script.json")

    # Imágenes en scenes/ y thumb_assets/
    (scenes_dir / "scene_0001.png").write_bytes(_make_png_bytes(640, 360, (15, 35, 70)))
    (scenes_dir / "scene_0002.png").write_bytes(_make_png_bytes(640, 360, (70, 15, 25)))
    (thumb_assets_dir / "upload_1000.png").write_bytes(_make_png_bytes(640, 360, (30, 60, 40)))
    (thumb_assets_dir / "gen_2000.png").write_bytes(_make_png_bytes(640, 360, (50, 30, 80)))

    # Miniatura oficial inicial y metadata
    (run_dir / "06_thumbnail.png").write_bytes(_make_png_bytes(1280, 720, (5, 5, 5)))
    if with_metadata:
        meta = MetadataDocument(
            title_options=[
                "The Signal Under Ice",
                "Something Answered Beneath Antarctica",
                "We Found a Frequency Below the Glacier",
                "Never Answer the Deep Signal",
                "Arctic Station 9: Final Log",
            ],
            selected_title_index=0,
            description="A deep-ice sci-fi thriller.",
            chapters=[Chapter(start_sec=0, title="Discovery")],
            tags=["scifi", "mystery"],
            thumbnail_hook="DEEP ICE SIGNAL",
            thumbnail_path=str(run_dir / "06_thumbnail.png"),
        )
        save_json_model(meta, run_dir / "06_metadata.json")

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=CHANNELS_DIR,
        assets_dir=assets_dir,
        templates_dir=TEMPLATES_DIR,
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
    )
    return TestClient(app), run_dir


@pytest.mark.parametrize("bad_hook", ["", "   ", "SOLO", "ONE TWO THREE FOUR FIVE SIX"])
def test_render_rejects_invalid_hook_word_count(tmp_path: Path, bad_hook: str) -> None:
    client, _ = _seed_studio_job(tmp_path)
    resp = client.post(
        "/api/jobs/20261218_701/thumbnail/render",
        json={
            "template_id": "scifi_cinematic",
            "hook_text": bad_hook,
            "subtitle_badge": "SCI-FI",
            "accent_color": "#22D3EE",
            "background_path": "scenes/scene_0001.png",
            "variants": 1,
        },
    )
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "valid_hook",
    [
        "IT ANSWERED",
        "THE SIGNAL RETURNED",
        "DO NOT OPEN IT",
    ],
)
def test_render_accepts_two_three_four_word_hooks(tmp_path: Path, valid_hook: str) -> None:
    client, run_dir = _seed_studio_job(tmp_path)
    resp = client.post(
        "/api/jobs/20261218_701/thumbnail/render",
        json={
            "template_id": "horror_high_contrast",
            "hook_text": valid_hook,
            "subtitle_badge": "CASE FILE",
            "accent_color": "#DC2626",
            "background_path": "scenes/scene_0002.png",
            "variants": 1,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["variants"]) == 1
    variant = body["variants"][0]
    assert variant["hook_text"] == valid_hook
    assert (run_dir / variant["path"]).is_file()


def test_list_scenes_media_includes_scenes_and_thumb_assets(tmp_path: Path) -> None:
    client, _ = _seed_studio_job(tmp_path)
    resp = client.get("/api/jobs/20261218_701/scenes-media")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["job_id"] == "20261218_701"
    items = body["items"]

    by_rel = {item["relative_path"]: item for item in items}
    assert "scenes/scene_0001.png" in by_rel
    assert "scenes/scene_0002.png" in by_rel
    assert "thumb_assets/upload_1000.png" in by_rel
    assert "thumb_assets/gen_2000.png" in by_rel

    s1 = by_rel["scenes/scene_0001.png"]
    assert s1["source"] == "scene"
    assert s1["scene_index"] == 1
    assert "Arctic research station" in s1["visual_prompt"]

    up = by_rel["thumb_assets/upload_1000.png"]
    assert up["source"] == "uploaded"
    assert up["scene_index"] is None

    gen = by_rel["thumb_assets/gen_2000.png"]
    assert gen["source"] == "generated"

    # Verificar que el endpoint de serving seguro entrega la imagen
    img_resp = client.get(s1["url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"].startswith("image/png")


def test_upload_bg_validates_image_and_blocks_path_traversal(tmp_path: Path) -> None:
    client, run_dir = _seed_studio_job(tmp_path)

    # 1. PNG válido -> 201
    png_bytes = _make_png_bytes(640, 360, (10, 90, 120))
    ok_resp = client.post(
        "/api/jobs/20261218_701/thumbnail/upload-bg",
        files={"file": ("my_bg.png", png_bytes, "image/png")},
    )
    assert ok_resp.status_code == 201, ok_resp.text
    uploaded = ok_resp.json()
    assert uploaded["source"] == "uploaded"
    assert uploaded["relative_path"].startswith("thumb_assets/upload_")
    assert (run_dir / uploaded["relative_path"]).is_file()

    # 2. Archivo no-imagen (texto disfrazado de PNG) -> 400
    bad_resp = client.post(
        "/api/jobs/20261218_701/thumbnail/upload-bg",
        files={"file": ("fake.png", b"not a real png image at all", "image/png")},
    )
    assert bad_resp.status_code == 400

    # 3. Path traversal en filename de upload -> 403
    trav_upload = client.post(
        "/api/jobs/20261218_701/thumbnail/upload-bg",
        files={"file": ("../../evil.png", png_bytes, "image/png")},
    )
    assert trav_upload.status_code == 403

    # 4. Path traversal en serving de archivos -> 403/404 (nunca 200)
    trav_file = client.get("/api/jobs/20261218_701/files/scenes/../../02_script.json")
    assert trav_file.status_code in (400, 403, 404)

    # 5. Path traversal en background_path de render -> 403
    trav_render = client.post(
        "/api/jobs/20261218_701/thumbnail/render",
        json={
            "template_id": "mystery_editorial",
            "hook_text": "BAD PATH",
            "subtitle_badge": "",
            "accent_color": "#F59E0B",
            "background_path": "../../etc/passwd",
            "variants": 1,
        },
    )
    assert trav_render.status_code == 403


def test_generate_bg_creates_16_9_image_in_thumb_assets(tmp_path: Path) -> None:
    client, run_dir = _seed_studio_job(tmp_path)
    resp = client.post(
        "/api/jobs/20261218_701/thumbnail/generate-bg",
        json={"prompt": "Lonely lighthouse under red storm clouds", "style": "cinematic noir"},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["relative_path"].startswith("thumb_assets/gen_")
    saved = run_dir / body["relative_path"]
    assert saved.is_file()
    with Image.open(saved) as img:
        assert img.size == (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)


def test_render_three_variants_and_select_updates_official_thumbnail_and_metadata(tmp_path: Path) -> None:
    client, run_dir = _seed_studio_job(tmp_path)
    original_thumb_bytes = (run_dir / "06_thumbnail.png").read_bytes()

    # Renderizar 3 variantes
    render_resp = client.post(
        "/api/jobs/20261218_701/thumbnail/render",
        json={
            "template_id": "mystery_editorial",
            "hook_text": "NOBODY CAME BACK",
            "subtitle_badge": "ARCTIC FILE",
            "accent_color": "#22D3EE",
            "background_path": "scenes/scene_0001.png",
            "variants": 3,
        },
    )
    assert render_resp.status_code == 200, render_resp.text
    variants = render_resp.json()["variants"]
    assert len(variants) == 3

    for variant in variants:
        v_file = run_dir / variant["path"]
        assert v_file.is_file()
        with Image.open(v_file) as img:
            assert img.size == (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)

    # Elegir variante B (índice 1) como miniatura oficial
    chosen = variants[1]
    select_resp = client.post(
        "/api/jobs/20261218_701/thumbnail/select",
        json={
            "variant_path": chosen["path"],
            "template_id": chosen["template_id"],
            "hook_text": chosen["hook_text"],
            "subtitle_badge": chosen["subtitle_badge"],
            "accent_color": chosen["accent_color"],
            "background_path": chosen["background_path"],
        },
    )
    assert select_resp.status_code == 200, select_resp.text
    sel_body = select_resp.json()
    assert sel_body["status"] == "ok"
    assert "/api/jobs/20261218_701/media/thumbnail?t=" in sel_body["thumbnail_url"]

    # Verificar que 06_thumbnail.png fue sobrescrito exactamente con la variante elegida
    new_thumb_bytes = (run_dir / "06_thumbnail.png").read_bytes()
    assert new_thumb_bytes != original_thumb_bytes
    assert new_thumb_bytes == (run_dir / chosen["path"]).read_bytes()

    # Verificar que 06_metadata.json fue actualizado atómicamente con hook y params
    updated_meta = load_json_model(MetadataDocument, run_dir / "06_metadata.json")
    assert updated_meta.thumbnail_hook == "NOBODY CAME BACK"
    assert updated_meta.thumbnail_params is not None
    assert updated_meta.thumbnail_params.template_id == chosen["template_id"]
    assert updated_meta.thumbnail_params.subtitle_badge == "ARCTIC FILE"
    assert updated_meta.thumbnail_params.accent_color == chosen["accent_color"]
    assert updated_meta.thumbnail_params.background_path == "scenes/scene_0001.png"


def test_thumbnail_studio_sleep_history_hides_long_niche_badge_and_suggests_bg_prompt(tmp_path: Path) -> None:
    """En Thumbnail Studio para `sleep_history`, sugiere prompt Story Bible y oculta badges largos de nicho."""
    from src.models import HistoricalCard

    runs_dir = tmp_path / "runs"
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio_sleep.db"
    init_db(db_path)

    job_id = "20261229_sleep_studio"
    create_job(
        job_id,
        "scifi_hfy_en",
        status="completed",
        current_stage="04_package",
        test_mode=True,
        db_path=db_path,
    )
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="scifi_hfy_en",
            title="A Rainy Night in the 1850s Appalachians",
            language="en",
            target_duration_sec=60,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Rain on the Road",
                    narration_text="Rain taps softly on the wooden carriage roof.",
                    visual_prompt="Lantern-lit wooden carriage on a muddy 1850s Appalachian road in steady rain",
                    mood="calm",
                )
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        HistoricalCard(
            exact_period="1850s",
            thumbnail_date_label="1850S",
            specific_location="Appalachia",
            verifiable_facts=["Carriages traveled mountain roads by oil lantern in the 1850s."],
            period_material_vocabulary=["oil lantern", "wooden carriage"],
        ),
        run_dir / "02a_historical_card.json",
    )
    (run_dir / "06_thumbnail_bg.png").write_bytes(_make_png_bytes(1280, 720, (14, 22, 38)))

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=CHANNELS_DIR,
        assets_dir=assets_dir,
        templates_dir=TEMPLATES_DIR,
        db_path=db_path,
        web_dist_dir=tmp_path / "no_dist",
    )
    client = TestClient(app)

    media_resp = client.get(f"/api/jobs/{job_id}/scenes-media")
    assert media_resp.status_code == 200, media_resp.text
    media_body = media_resp.json()
    assert media_body["recommended_bg_prompt"]
    assert "1850s" in media_body["recommended_bg_prompt"]
    assert "Appalachia" in media_body["recommended_bg_prompt"]
    assert "oil painting" in media_body["recommended_bg_prompt"].lower()

    render_long = client.post(
        f"/api/jobs/{job_id}/thumbnail/render",
        json={
            "template_id": "sleep_history",
            "hook_text": "MIDNIGHT CARRIAGE",
            "subtitle_badge": "RELAXING BEDTIME HISTORY FOR SLEEP",
            "accent_color": "#EAB308",
            "background_path": "06_thumbnail_bg.png",
            "variants": 1,
        },
    )
    assert render_long.status_code == 200, render_long.text
    assert render_long.json()["variants"][0]["subtitle_badge"] == ""

    render_short = client.post(
        f"/api/jobs/{job_id}/thumbnail/render",
        json={
            "template_id": "sleep_history",
            "hook_text": "BY LANTERN LIGHT",
            "subtitle_badge": "1850S · APPALACHIA",
            "accent_color": "#EAB308",
            "background_path": "06_thumbnail_bg.png",
            "variants": 1,
        },
    )
    assert render_short.status_code == 200, render_short.text
    assert render_short.json()["variants"][0]["subtitle_badge"] == "1850S · APPALACHIA"

