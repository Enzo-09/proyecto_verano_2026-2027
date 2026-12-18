"""Tests para `src/youtube_uploader.py`, `src/stages/04_package.py` y CLI `package`/`upload`/`run`."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from pydantic import BaseModel
from typer.testing import CliRunner

from src.cli import app
from src.db import create_job, get_job, init_db
from src.metadata_gen import MetadataLLMOutput
from src.models import (
    AudioManifest,
    Chapter,
    MetadataDocument,
    Scene,
    SceneTiming,
    ScriptDocument,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.utils import load_channel_config
from src.youtube_uploader import (
    FORCED_PRIVACY_STATUS,
    build_upload_payload,
    get_channel_credential_paths,
    upload_video,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
TEMPLATES_DIR = REPO_ROOT / "templates" / "thumbnails"
stage_package = importlib.import_module("src.stages.04_package")


class FakeLLM(LLMProvider):
    def __init__(self) -> None:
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
            content=MetadataLLMOutput(
                title_options=[
                    "Title Option One",
                    "Title Option Two",
                    "Title Option Three",
                    "Title Option Four",
                    "Title Option Five",
                ],
                description="Hook paragraph.\n\nOutro paragraph.",
                tags=["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8", "tag9", "tag10"],
                thumbnail_hook="IT NEVER STOPPED",
            ),
            input_tokens=100,
            output_tokens=80,
            model="gpt-4o-mini",
            estimated_cost_usd=0.001,
        )


def _sample_metadata(thumb_path: str) -> MetadataDocument:
    return MetadataDocument(
        title_options=["Title 0", "Title 1", "Title 2", "Title 3", "Title 4"],
        selected_title_index=0,
        description="Desc.\n\nChapters:\n00:00 Intro",
        chapters=[Chapter(start_sec=0, title="Intro")],
        tags=["storytelling", "mystery"],
        thumbnail_hook="WATCH CLOSELY",
        thumbnail_path=thumb_path,
        youtube_video_id=None,
    )


def test_youtube_uploader_forces_private_and_isolates_credentials() -> None:
    assert FORCED_PRIVACY_STATUS == "private"
    assert "privacy_status" not in inspect.signature(build_upload_payload).parameters
    assert "privacy_status" not in inspect.signature(upload_video).parameters

    meta = _sample_metadata("06_thumbnail.png")
    payload = build_upload_payload(meta, title_index=2, language="es")
    assert payload["snippet"]["title"] == "Title 2"
    assert payload["snippet"]["defaultLanguage"] == "es"
    assert payload["status"]["privacyStatus"] == "private"

    secret_a, token_a = get_channel_credential_paths("scifi_hfy_en")
    secret_b, token_b = get_channel_credential_paths("misterio_es")
    assert secret_a != secret_b
    assert token_a != token_b
    assert secret_a.name == "scifi_hfy_en_client_secret.json"
    assert token_a.name == "scifi_hfy_en_token.json"

    with pytest.raises(ValueError, match="title_index"):
        build_upload_payload(meta, title_index=5)


def test_upload_video_dry_run_and_mocked_resumable_upload(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_099"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True)

    init_db(db_path)
    create_job(job_id, "misterio_es", status="completed", current_stage="04_package", db_path=db_path)

    video_path = run_dir / "05_final.mp4"
    video_path.write_bytes(b"fake-mp4-bytes")
    thumb_path = run_dir / "06_thumbnail.png"
    Image.new("RGB", (1280, 720), color=(10, 20, 30)).save(thumb_path, format="PNG")

    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="misterio_es",
            title="Prueba",
            language="es",
            target_duration_sec=35,
            scenes=[Scene(scene_id=1, chapter_title="Inicio", narration_text="Hola.", visual_prompt="V", mood="mysterious")],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(_sample_metadata(str(thumb_path)), run_dir / "06_metadata.json")

    dry = upload_video(job_id, title_index=1, dry_run=True, runs_dir=runs_dir, db_path=db_path)
    assert dry.dry_run is True
    assert dry.video_id is None
    assert dry.privacy_status == "private"
    assert dry.title == "Title 1"

    fake_request = MagicMock()
    fake_request.next_chunk.side_effect = [
        (SimpleNamespace(progress=lambda: 0.5), None),
        (SimpleNamespace(progress=lambda: 1.0), {"id": "yt_abc123"}),
    ]
    fake_service = MagicMock()
    fake_service.videos.return_value.insert.return_value = fake_request
    fake_service.thumbnails.return_value.set.return_value.execute.return_value = {"items": []}

    real = upload_video(
        job_id,
        title_index=3,
        dry_run=False,
        runs_dir=runs_dir,
        db_path=db_path,
        youtube_service=fake_service,
        show_progress=False,
    )
    assert real.dry_run is False
    assert real.video_id == "yt_abc123"
    assert real.privacy_status == "private"
    assert real.thumbnail_uploaded is True

    insert_kwargs = fake_service.videos.return_value.insert.call_args.kwargs
    assert insert_kwargs["body"]["status"]["privacyStatus"] == "private"
    assert insert_kwargs["body"]["snippet"]["title"] == "Title 3"

    reloaded = load_json_model(MetadataDocument, run_dir / "06_metadata.json")
    assert reloaded.youtube_video_id == "yt_abc123"
    assert reloaded.selected_title_index == 3

    job = get_job(job_id, db_path=db_path)
    assert job is not None
    assert job["status"] == "uploaded"


def test_stage_package_is_idempotent(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_100"
    run_dir = runs_dir / job_id
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="demo_en",
            title="Signal",
            language="en",
            target_duration_sec=35,
            scenes=[Scene(scene_id=1, chapter_title="Intro", narration_text="Hello.", visual_prompt="Foggy tower", mood="mysterious")],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=35.0,
            lufs_measured=-14.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=35_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    llm = FakeLLM()
    first = stage_package.run_package_stage(
        job_id,
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        templates_dir=TEMPLATES_DIR,
        db_path=db_path,
        llm=llm,
    )
    assert not first.skipped
    assert first.metadata_path.is_file()
    assert first.thumbnail_path.is_file()
    assert llm.calls == 1

    second = stage_package.run_package_stage(
        job_id,
        test_mode=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        templates_dir=TEMPLATES_DIR,
        db_path=db_path,
        llm=llm,
    )
    assert second.skipped
    assert llm.calls == 1


def test_cli_run_uploads_only_when_flag_passed() -> None:
    runner = CliRunner()
    fake_script = SimpleNamespace(job_id="20261218_777")
    fake_pkg = SimpleNamespace(metadata_path=Path("m.json"), thumbnail_path=Path("t.png"))
    fake_upload = SimpleNamespace(dry_run=True, video_id=None)

    script_mod = SimpleNamespace(run_script_stage=MagicMock(return_value=fake_script))
    audio_mod = SimpleNamespace(run_audio_stage=MagicMock())
    video_mod = SimpleNamespace(run_video_stage=MagicMock())
    pkg_mod = SimpleNamespace(run_package_stage=MagicMock(return_value=fake_pkg))

    mapping = {
        "src.stages.01_script": script_mod,
        "src.stages.02_audio": audio_mod,
        "src.stages.03_video": video_mod,
        "src.stages.04_package": pkg_mod,
    }

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None):
        if name in mapping:
            return mapping[name]
        return real_import(name, package)

    with (
        patch("src.youtube_uploader.upload_video", return_value=fake_upload) as mock_upload,
        patch("src.cli.importlib.import_module", side_effect=_fake_import),
    ):
        res_no_upload = runner.invoke(app, ["run", "--channel", "demo_en", "--test-mode"])
        assert res_no_upload.exit_code == 0, res_no_upload.output
        assert mock_upload.call_count == 0

        res_upload = runner.invoke(app, ["run", "--channel", "demo_en", "--test-mode", "--upload", "--dry-run"])
        assert res_upload.exit_code == 0, res_upload.output
        assert mock_upload.call_count == 1
