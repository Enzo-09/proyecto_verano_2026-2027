"""Tests para Studio v2 Fase 1 — Generación automática de 3 variantes de miniatura y selección 1-clic."""

from __future__ import annotations

import importlib
import io
import logging
import shlex
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel, ValidationError

from src.db import create_job, init_db
from src.metadata_gen import (
    MetadataLLMOutput,
    generate_metadata,
    normalize_thumbnail_hooks,
)
from src.models import (
    AudioConfig,
    AudioManifest,
    ChannelConfig,
    Chapter,
    LLMConfig,
    MetadataDocument,
    PackagingConfig,
    Scene,
    SceneTiming,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    ThumbnailVariantMeta,
    VisualConfig,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.thumbnails import (
    THUMBNAIL_HEIGHT,
    THUMBNAIL_WIDTH,
    extract_atmosphere_frames,
    select_top_scene_images,
)
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
TEMPLATES_DIR = REPO_ROOT / "templates" / "thumbnails"
CHANNELS_DIR = REPO_ROOT / "channels"
stage_package = importlib.import_module("src.stages.04_package")


def _make_png_bytes(
    width: int = THUMBNAIL_WIDTH,
    height: int = THUMBNAIL_HEIGHT,
    color: tuple[int, int, int] = (20, 40, 80),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _write_png(path: Path, color: tuple[int, int, int] = (20, 40, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_make_png_bytes(color=color))
    return path


class FakeLLM(LLMProvider):
    def __init__(self, payload: dict[str, object] | MetadataLLMOutput) -> None:
        self._payload = payload
        self.calls = 0

    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            content=self._payload,  # type: ignore[arg-type]
            input_tokens=120,
            output_tokens=90,
            model="local-test",
            estimated_cost_usd=0.001,
        )


def _sample_channel(*, visual_mode: str = "scenes") -> ChannelConfig:
    return ChannelConfig(
        channel_id="demo_en",
        name="Demo Story Lab",
        language="en",
        niche="mystery_short_stories",
        source=SourceConfig(type="original", min_words=80),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.7),
        tts=TTSConfig(provider="edge", voice="en-US-AndrewNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(
            mode=visual_mode,  # type: ignore[arg-type]
            resolution="1280x720",
            image_provider="mock" if visual_mode == "scenes" else None,
        ),
        packaging=PackagingConfig(
            thumbnail_template="scifi_cinematic.html",
            brand_colors=["#0F172A", "#F59E0B"],
            default_tags=["storytelling", "mystery"],
        ),
    )


def _seed_job_artifacts(
    runs_dir: Path,
    job_id: str,
    *,
    scenes: list[Scene],
) -> Path:
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    script = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Station Beneath The Ice",
        language="en",
        target_duration_sec=40,
        scenes=scenes,
    )
    timings = [
        SceneTiming(
            scene_id=s.scene_id,
            start_ms=(idx) * 10_000,
            end_ms=(idx + 1) * 10_000,
        )
        for idx, s in enumerate(scenes)
    ]
    audio = AudioManifest(
        voice_clean_path=str(run_dir / "03_voice_clean.wav"),
        master_audio_path=str(run_dir / "03_master.wav"),
        duration_sec=float(len(scenes) * 10),
        lufs_measured=-15.0,
        scene_timings=timings,
    )
    save_json_model(script, run_dir / "02_script.json")
    save_json_model(audio, run_dir / "03_audio_manifest.json")
    return run_dir


# ---------------------------------------------------------------------------
# 1. Contratos (`ThumbnailVariantMeta` + `MetadataDocument`)
# ---------------------------------------------------------------------------


def test_contracts_thumbnail_variant_meta_and_backward_compat() -> None:
    # Retrocompatibilidad: JSON viejo sin los campos nuevos valida sin errores
    legacy_payload = {
        "title_options": ["T1", "T2", "T3", "T4", "T5"],
        "selected_title_index": 0,
        "description": "Legacy description.",
        "chapters": [{"start_sec": 0, "title": "Intro"}],
        "tags": ["mystery"],
        "thumbnail_hook": "DO NOT LOOK",
        "thumbnail_path": "runs/20261218_001/06_thumbnail.png",
        "youtube_video_id": None,
    }
    legacy = MetadataDocument.model_validate(legacy_payload)
    assert legacy.thumbnail_hooks == []
    assert legacy.thumbnail_variants == []
    assert legacy.selected_thumbnail_index == 0

    # Extra fields prohibidos (`extra="forbid"`)
    with pytest.raises(ValidationError):
        ThumbnailVariantMeta(
            index=0,
            label="Curiosity",
            path="thumb_variants/variant_1.png",
            hook_text="THE HIDDEN ROOM",
            template_id="scifi_cinematic",
            accent_color="#F59E0B",
            unexpected="boom",  # type: ignore[call-arg]
        )

    # Hex color inválido rechazado
    with pytest.raises(ValidationError):
        ThumbnailVariantMeta(
            index=0,
            label="Curiosity",
            path="thumb_variants/variant_1.png",
            hook_text="THE HIDDEN ROOM",
            template_id="scifi_cinematic",
            accent_color="not-a-color",
        )

    variants = [
        ThumbnailVariantMeta(
            index=i,
            label=f"Var {i + 1}",
            path=f"thumb_variants/variant_{i + 1}.png",
            hook_text=f"HOOK TEXT {i + 1}",
            template_id="scifi_cinematic",
            accent_color="#F59E0B",
            background_path=f"scenes/scene_000{i + 1}.png",
        )
        for i in range(3)
    ]
    valid_meta = MetadataDocument(
        title_options=["T1", "T2", "T3", "T4", "T5"],
        selected_title_index=0,
        description="Desc",
        thumbnail_hook="HOOK TEXT 2",
        thumbnail_hooks=["HOOK TEXT 1", "HOOK TEXT 2", "HOOK TEXT 3"],
        thumbnail_path="runs/x/06_thumbnail.png",
        thumbnail_variants=variants,
        selected_thumbnail_index=1,
    )
    assert valid_meta.selected_thumbnail_index == 1
    assert len(valid_meta.thumbnail_variants) == 3

    # selected_thumbnail_index fuera de rango rechazado
    with pytest.raises(ValidationError, match="selected_thumbnail_index"):
        MetadataDocument(
            title_options=["T1", "T2", "T3", "T4", "T5"],
            selected_title_index=0,
            description="Desc",
            thumbnail_path="runs/x/06_thumbnail.png",
            thumbnail_variants=variants,
            selected_thumbnail_index=5,
        )


# ---------------------------------------------------------------------------
# 2. Generación de 3 hooks + sanitización + fallback seguro
# ---------------------------------------------------------------------------


def test_normalize_thumbnail_hooks_sanitizes_and_falls_back() -> None:
    hooks = normalize_thumbnail_hooks(
        ["DO NOT OPEN THE DOOR IN THE BASEMENT.", "RUN"],
        title_options=["The Signal Under Ice", "Why Nobody Returned"],
        story_title="The Station",
        language="en",
    )
    assert len(hooks) == 3
    assert hooks[0] == "DO NOT OPEN"
    for h in hooks:
        words = h.split()
        assert 2 <= len(words) <= 4
    assert len({h.casefold() for h in hooks}) == 3


def test_generate_metadata_persists_three_hooks_even_if_local_llm_returns_one(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261219_001"
    init_db(db_path)
    _seed_job_artifacts(
        runs_dir,
        job_id,
        scenes=[
            Scene(scene_id=1, chapter_title="Intro", narration_text="It began at dusk.", visual_prompt="V", mood="eerie"),
        ],
    )

    llm = FakeLLM(
        {
            "title_options": [
                "The Signal Under Ice",
                "Why Nobody Returned From Station 9",
                "Something Answered The Sonar",
                "The Frozen Hatch Opened",
                "Three Voices Beneath The Glacier",
            ],
            "description": "Paragraph one.\n\nParagraph two.",
            "tags": ["mystery", "scifi", "ice"],
            "thumbnail_hooks": ["WHAT WAS INSIDE..."],
        }
    )

    res = generate_metadata(
        job_id,
        channel_cfg=_sample_channel(),
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=llm,
    )
    assert len(res.metadata.thumbnail_hooks) == 3
    assert res.metadata.thumbnail_hooks[0] == "WHAT WAS INSIDE"
    assert res.metadata.thumbnail_hook == res.metadata.thumbnail_hooks[0]
    assert res.metadata.selected_thumbnail_index == 0


# ---------------------------------------------------------------------------
# 3. Etapa 04 en modo `scenes` + idempotencia
# ---------------------------------------------------------------------------


def test_stage_package_scenes_mode_renders_3_variants_in_one_session_and_is_idempotent(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261219_010"
    init_db(db_path)

    scenes = [
        Scene(scene_id=1, chapter_title="Intro", narration_text="Calm start.", visual_prompt="Calm sea", mood="calm"),
        Scene(scene_id=2, chapter_title="Shock", narration_text="Terror struck.", visual_prompt="Dark corridor", mood="horror"),
        Scene(scene_id=3, chapter_title="Climax", narration_text="The reveal.", visual_prompt="Glowing vault", mood="climax"),
        Scene(scene_id=4, chapter_title="Tension", narration_text="Don't move.", visual_prompt="Shadow figure", mood="tense"),
    ]
    run_dir = _seed_job_artifacts(runs_dir, job_id, scenes=scenes)
    for idx, color in enumerate([(10, 10, 10), (180, 20, 20), (20, 180, 20), (20, 20, 180)], start=1):
        _write_png(run_dir / "scenes" / f"scene_{idx:04d}.png", color=color)

    top3 = select_top_scene_images(load_json_model(ScriptDocument, run_dir / "02_script.json"), run_dir, count=3)
    assert [s.scene_id for s, _ in top3] == [2, 3, 4]

    llm = FakeLLM(
        MetadataLLMOutput(
            title_options=["T1", "T2", "T3", "T4", "T5"],
            description="Hook.\n\nOutro.",
            tags=["mystery", "horror"],
            thumbnail_hooks=["THE HIDDEN VAULT", "DO NOT LOOK", "THREE EMPTY BEDS"],
            thumbnail_hook="THE HIDDEN VAULT",
        )
    )

    batch_colors = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]
    batch_calls: list[int] = []

    def _fake_render_batch(html_docs: list[str], **kwargs: object) -> list[bytes]:
        batch_calls.append(len(html_docs))
        return [_make_png_bytes(color=batch_colors[i % len(batch_colors)]) for i in range(len(html_docs))]

    with patch("src.thumbnails.render_html_batch_to_png", side_effect=_fake_render_batch):
        first = stage_package.run_package_stage(
            job_id,
            channel_cfg=_sample_channel(visual_mode="scenes"),
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            templates_dir=TEMPLATES_DIR,
            db_path=db_path,
            llm=llm,
        )

    assert not first.skipped
    assert batch_calls == [3]  # Una sola sesión Playwright para las 3 variantes
    assert llm.calls == 1

    variants_dir = run_dir / "thumb_variants"
    for idx in (1, 2, 3):
        v_file = variants_dir / f"variant_{idx}.png"
        assert v_file.is_file()
        with Image.open(v_file) as img:
            assert img.size == (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT)

    # Variante 0 copiada como 06_thumbnail.png por defecto
    official = run_dir / "06_thumbnail.png"
    assert official.is_file()
    assert official.read_bytes() == (variants_dir / "variant_1.png").read_bytes()

    saved_meta = load_json_model(MetadataDocument, run_dir / "06_metadata.json")
    assert len(saved_meta.thumbnail_variants) == 3
    assert saved_meta.selected_thumbnail_index == 0
    assert saved_meta.thumbnail_hook == "THE HIDDEN VAULT"
    assert [v.hook_text for v in saved_meta.thumbnail_variants] == [
        "THE HIDDEN VAULT",
        "DO NOT LOOK",
        "THREE EMPTY BEDS",
    ]
    assert [v.background_path for v in saved_meta.thumbnail_variants] == [
        "scenes/scene_0002.png",
        "scenes/scene_0003.png",
        "scenes/scene_0004.png",
    ]
    assert len({v.template_id for v in saved_meta.thumbnail_variants}) == 3

    # Segunda ejecución sin force -> estrictamente idempotente
    with patch("src.thumbnails.render_html_batch_to_png", side_effect=_fake_render_batch):
        second = stage_package.run_package_stage(
            job_id,
            channel_cfg=_sample_channel(visual_mode="scenes"),
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            templates_dir=TEMPLATES_DIR,
            db_path=db_path,
            llm=llm,
        )
    assert second.skipped
    assert batch_calls == [3]
    assert llm.calls == 1

    # Tercera ejecución con force=True -> regenera todo
    with patch("src.thumbnails.render_html_batch_to_png", side_effect=_fake_render_batch):
        third = stage_package.run_package_stage(
            job_id,
            channel_cfg=_sample_channel(visual_mode="scenes"),
            test_mode=True,
            force=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            templates_dir=TEMPLATES_DIR,
            db_path=db_path,
            llm=llm,
        )
    assert not third.skipped
    assert batch_calls == [3, 3]
    assert llm.calls == 2


# ---------------------------------------------------------------------------
# 4. Etapa 04 en modo `atmosphere` (extracción de 3 frames con ffmpeg logueado)
# ---------------------------------------------------------------------------


def test_stage_package_atmosphere_extracts_3_distinct_frames_and_logs_ffmpeg(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261219_020"
    init_db(db_path)

    run_dir = _seed_job_artifacts(
        runs_dir,
        job_id,
        scenes=[
            Scene(scene_id=1, chapter_title="Intro", narration_text="Fog rolled in.", visual_prompt="Fog", mood="eerie"),
        ],
    )
    # Sembrar tanto el video base limpio (pre-subtítulos) como `05_final.mp4` (subtitulado)
    # para verificar que SIEMPRE se capture desde el asset limpio y NUNCA desde `05_final.mp4`.
    base_video = run_dir / "tmp_clips" / "video_base.mp4"
    base_video.parent.mkdir(parents=True, exist_ok=True)
    base_video.write_bytes(b"clean-base-video-without-subtitles")
    fake_video = run_dir / "05_final.mp4"
    fake_video.write_bytes(b"subtitled-final-video-must-never-be-captured")

    logged_cmds: list[str] = []
    frame_colors = [(50, 20, 20), (20, 50, 20), (20, 20, 50)]
    frame_idx = 0

    def _fake_run_cmd(cmd: list[str], *, check: bool = True, cwd=None, logger=None):
        nonlocal frame_idx
        literal = shlex.join(cmd)
        logged_cmds.append(literal)
        if logger is not None:
            logger.info("CMD: %s", literal)
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="30.0\n", stderr="")
        if cmd[0] == "ffmpeg":
            out_path = Path(cmd[-1])
            _write_png(out_path, color=frame_colors[frame_idx % len(frame_colors)])
            frame_idx += 1
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    llm = FakeLLM(
        MetadataLLMOutput(
            title_options=["T1", "T2", "T3", "T4", "T5"],
            description="Hook.\n\nOutro.",
            tags=["ambient", "mystery"],
            thumbnail_hooks=["WHAT IS THERE", "DON'T BREATHE", "THE FOURTH KNOCK"],
            thumbnail_hook="WHAT IS THERE",
        )
    )

    def _fake_render_batch(html_docs: list[str], **kwargs: object) -> list[bytes]:
        assert len(html_docs) == 3
        return [_make_png_bytes(color=frame_colors[i]) for i in range(3)]

    with (
        caplog.at_level(logging.INFO),
        patch("src.thumbnails.run_cmd", side_effect=_fake_run_cmd),
        patch("src.thumbnails.render_html_batch_to_png", side_effect=_fake_render_batch),
    ):
        res = stage_package.run_package_stage(
            job_id,
            channel_cfg=_sample_channel(visual_mode="atmosphere"),
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            templates_dir=TEMPLATES_DIR,
            db_path=db_path,
            llm=llm,
        )

    assert not res.skipped
    ffmpeg_cmds = [c for c in logged_cmds if c.startswith("ffmpeg ")]
    assert len(ffmpeg_cmds) == 3
    # Verificar que NINGÚN comando ffmpeg/ffprobe haya leído `05_final.mp4`
    assert all("05_final.mp4" not in c for c in logged_cmds)
    assert all("video_base.mp4" in c for c in ffmpeg_cmds)
    # Verificar timestamps distintos en los 3 comandos ffmpeg
    assert "-ss 4.500" in ffmpeg_cmds[0]
    assert "-ss 15.000" in ffmpeg_cmds[1]
    assert "-ss 25.500" in ffmpeg_cmds[2]

    saved_meta = load_json_model(MetadataDocument, run_dir / "06_metadata.json")
    assert len(saved_meta.thumbnail_variants) == 3
    assert [v.background_path for v in saved_meta.thumbnail_variants] == [
        "thumb_variants/bg_frame_1.png",
        "thumb_variants/bg_frame_2.png",
        "thumb_variants/bg_frame_3.png",
    ]


def test_extract_atmosphere_frames_never_captures_from_subtitled_final_mp4(tmp_path: Path) -> None:
    """Si solo existe `05_final.mp4` (sin `video_base.mp4` ni loops), NUNCA captura frames de `05_final.mp4`."""
    run_dir = tmp_path / "runs" / "20261221_clean"
    run_dir.mkdir(parents=True)
    (run_dir / "05_final.mp4").write_bytes(b"final-subtitled-video")
    empty_loops = tmp_path / "empty_loops"
    empty_loops.mkdir()

    invoked: list[list[str]] = []

    def _fail_if_called(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        invoked.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("src.thumbnails.run_cmd", side_effect=_fail_if_called):
        frames = extract_atmosphere_frames(run_dir, loops_dir=empty_loops, count=3, force=True)

    assert frames == []
    assert invoked == []


# ---------------------------------------------------------------------------
# 5. API `POST /api/jobs/{job_id}/thumbnail/pick` + edición inline de título
# ---------------------------------------------------------------------------


def test_api_thumbnail_pick_and_inline_title_edit(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio.db"
    job_id = "20261219_030"
    init_db(db_path)
    create_job(job_id, "demo_en", status="completed", current_stage="04_package", test_mode=True, db_path=db_path)

    run_dir = runs_dir / job_id
    v1_bytes = _make_png_bytes(color=(210, 30, 30))
    v2_bytes = _make_png_bytes(color=(30, 210, 30))
    v3_bytes = _make_png_bytes(color=(30, 30, 210))
    (run_dir / "thumb_variants").mkdir(parents=True, exist_ok=True)
    (run_dir / "thumb_variants" / "variant_1.png").write_bytes(v1_bytes)
    (run_dir / "thumb_variants" / "variant_2.png").write_bytes(v2_bytes)
    (run_dir / "thumb_variants" / "variant_3.png").write_bytes(v3_bytes)
    (run_dir / "06_thumbnail.png").write_bytes(v1_bytes)

    variants = [
        ThumbnailVariantMeta(
            index=0,
            label="Curiosity",
            path="thumb_variants/variant_1.png",
            hook_text="THE HIDDEN DOOR",
            template_id="scifi_cinematic",
            accent_color="#F59E0B",
            background_path="scenes/scene_0001.png",
        ),
        ThumbnailVariantMeta(
            index=1,
            label="Tension",
            path="thumb_variants/variant_2.png",
            hook_text="DO NOT ENTER",
            template_id="horror_high_contrast",
            accent_color="#EF4444",
            background_path="scenes/scene_0002.png",
        ),
        ThumbnailVariantMeta(
            index=2,
            label="Plot Twist",
            path="thumb_variants/variant_3.png",
            hook_text="EMPTY FOR YEARS",
            template_id="mystery_editorial",
            accent_color="#22D3EE",
            background_path="scenes/scene_0003.png",
        ),
    ]
    meta = MetadataDocument(
        title_options=["Title A", "Title B", "Title C", "Title D", "Title E"],
        selected_title_index=0,
        description="Desc.\n\nChapters:\n00:00 Intro",
        chapters=[Chapter(start_sec=0, title="Intro")],
        tags=["mystery"],
        thumbnail_hook="THE HIDDEN DOOR",
        thumbnail_hooks=["THE HIDDEN DOOR", "DO NOT ENTER", "EMPTY FOR YEARS"],
        thumbnail_path=str(run_dir / "06_thumbnail.png"),
        thumbnail_variants=variants,
        selected_thumbnail_index=0,
    )
    save_json_model(meta, run_dir / "06_metadata.json")

    app = create_app(
        runs_dir=runs_dir,
        channels_dir=CHANNELS_DIR,
        templates_dir=REPO_ROOT / "templates",
        assets_dir=assets_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
    )
    client = TestClient(app)

    # Selección en 1 clic de variante 1
    resp = client.post(f"/api/jobs/{job_id}/thumbnail/pick", json={"variant_index": 1})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["selected_thumbnail_index"] == 1
    assert body["thumbnail_hook"] == "DO NOT ENTER"
    assert isinstance(body["thumbnail_version"], int) and body["thumbnail_version"] > 0

    assert (run_dir / "06_thumbnail.png").read_bytes() == v2_bytes
    reloaded = load_json_model(MetadataDocument, run_dir / "06_metadata.json")
    assert reloaded.selected_thumbnail_index == 1
    assert reloaded.thumbnail_hook == "DO NOT ENTER"

    # Índice fuera de {0, 1, 2} rechazado con 422
    bad_idx = client.post(f"/api/jobs/{job_id}/thumbnail/pick", json={"variant_index": 4})
    assert bad_idx.status_code == 422

    # Protección contra path traversal en `variant.path`
    tampered = reloaded.model_copy(
        update={
            "thumbnail_variants": [
                reloaded.thumbnail_variants[0],
                reloaded.thumbnail_variants[1],
                reloaded.thumbnail_variants[2].model_copy(update={"path": "../../etc/passwd"}),
            ]
        }
    )
    save_json_model(tampered, run_dir / "06_metadata.json")
    traversal = client.post(f"/api/jobs/{job_id}/thumbnail/pick", json={"variant_index": 2})
    assert traversal.status_code == 403

    # Edición rápida de título elegido / inline vía PATCH /api/jobs/{job_id}/metadata
    patch_resp = client.patch(
        f"/api/jobs/{job_id}/metadata",
        json={"selected_title_index": 2, "selected_title": "Edited Killer Title"},
    )
    assert patch_resp.status_code == 200, patch_resp.text
    patched_meta = patch_resp.json()["metadata"]
    assert patched_meta["selected_title_index"] == 2
    assert patched_meta["title_options"][2] == "Edited Killer Title"
