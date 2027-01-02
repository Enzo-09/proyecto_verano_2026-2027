"""Tests de validación estricta de TODOS los YAML de canales y dry-run de creación de job."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.audio_master import resolve_channel_ambient_track
from src.db import init_db
from src.models import (
    ChannelConfig,
    JobRunConfig,
    Scene,
    ScriptConfig,
    ScriptDocument,
    load_json_model,
)
from src.script_guards import run_script_console_qa_gate
from src.utils import load_channel_config, load_effective_channel_config
from src.video_render import list_gameplay_background_clips
from src.web.api import create_app
from src.web.worker import StudioWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"
CONFESIONES_DRY_RUN_TITLE = (
    "Mi esposa se rio de mí en su fiesta de ascenso: «Ya estás muy por debajo de mi nivel». "
    "Al día siguiente el directorio le mostró quién era su socio mayoritario"
)


class _DryRunStubWorker(StudioWorker):
    """Stub de `StudioWorker` que valida y registra el encolado sin lanzar subprocesos."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.enqueued_calls: list[dict[str, Any]] = []

    async def start(self) -> None:
        init_db(self.db_path)

    async def stop(self) -> None:
        return None

    async def enqueue(
        self,
        *,
        job_id: str,
        channel_id: str,
        command: list[str] | None = None,
        test_mode: bool = False,
        force: bool = False,
        pause_after_script: bool = False,
        from_stage: str | None = None,
        stage_hint: str | None = None,
        **extra_kwargs: Any,
    ) -> dict[str, Any]:
        self.enqueued_calls.append(
            {
                "job_id": job_id,
                "channel_id": channel_id,
                "test_mode": test_mode,
                "pause_after_script": pause_after_script,
                "from_stage": from_stage,
            }
        )
        return await super().enqueue(
            job_id=job_id,
            channel_id=channel_id,
            command=command,
            test_mode=test_mode,
            force=force,
            pause_after_script=pause_after_script,
            from_stage=from_stage,
            stage_hint=stage_hint,
            **extra_kwargs,
        )


def test_all_channel_yamls_validate_strictly_with_pydantic() -> None:
    """Todos los archivos `channels/*.yaml` deben pasar `ChannelConfig` sin campos extra."""
    yaml_files = sorted(CHANNELS_DIR.glob("*.yaml"))
    assert yaml_files, "Debe existir al menos un archivo YAML en `channels/`."

    loaded_ids: set[str] = set()
    for yaml_path in yaml_files:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), f"{yaml_path.name} debe contener un mapeo YAML."

        cfg_direct = ChannelConfig.model_validate(raw)
        cfg_loader, resolved_path = load_channel_config(yaml_path.stem, channels_dir=CHANNELS_DIR)
        assert resolved_path == yaml_path
        assert cfg_direct == cfg_loader
        assert cfg_loader.channel_id == yaml_path.stem
        loaded_ids.add(cfg_loader.channel_id)

        if cfg_loader.channel_id == "confesiones_venganza_es":
            assert cfg_loader.script.min_dialogue_ratio == pytest.approx(0.22)
            assert cfg_loader.tts.pacing_profile == "audiobook"
            assert cfg_loader.audio.voice_postprocess_profile == "audiobook_clean"
            assert cfg_loader.audio.music_dir == "assets/music/confesiones"
            assert cfg_loader.audio.music_mode == "lofi"
            assert cfg_loader.audio.music_loop_crossfade_sec == pytest.approx(3.0)
            assert cfg_loader.audio.enable_title_intro is True
            assert cfg_loader.audio.enable_intro_cta is False
            assert cfg_loader.audio.enable_update_sfx is True
            assert cfg_loader.audio.dialogue_voice_shift is True
            assert cfg_loader.audio.secondary_voice == "es-CO-SalomeNeural"
            assert cfg_loader.visual.gameplay_backgrounds_dir == "assets/backgrounds/confesiones"
            assert cfg_loader.visual.intro_card_enabled is True
            assert cfg_loader.visual.intro_card_theme == "light"
            assert cfg_loader.visual.gameplay_crop_margin_pct == pytest.approx(0.0)
        else:
            assert cfg_loader.script.min_dialogue_ratio is None
            assert cfg_loader.audio.music_dir is None
            assert cfg_loader.audio.music_mode == "default"
            assert cfg_loader.audio.enable_title_intro is False
            assert cfg_loader.audio.enable_intro_cta is False
            assert cfg_loader.audio.intro_cta_text is None
            assert cfg_loader.audio.enable_update_sfx is False
            assert cfg_loader.audio.dialogue_voice_shift is False
            assert cfg_loader.audio.secondary_voice is None
            assert cfg_loader.visual.gameplay_backgrounds_dir is None
            assert cfg_loader.visual.intro_card_enabled is False
            assert cfg_loader.visual.gameplay_crop_margin_pct == pytest.approx(0.0)

    assert "confesiones_venganza_es" in loaded_ids


def test_min_dialogue_ratio_bounds_validation() -> None:
    """`ScriptConfig.min_dialogue_ratio` debe respetar el rango [0.0, 1.0]."""
    assert ScriptConfig().min_dialogue_ratio is None
    assert ScriptConfig(min_dialogue_ratio=0.0).min_dialogue_ratio == 0.0
    assert ScriptConfig(min_dialogue_ratio=1.0).min_dialogue_ratio == 1.0

    with pytest.raises(ValidationError):
        ScriptConfig(min_dialogue_ratio=-0.01)

    with pytest.raises(ValidationError):
        ScriptConfig(min_dialogue_ratio=1.01)


def test_dry_run_create_job_confesiones_venganza_and_stage_field_consumption(
    tmp_path: Path,
) -> None:
    """Dry-run de creación de job vía FastAPI para `confesiones_venganza_es` y verificación en etapas."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio.db"
    worker = _DryRunStubWorker(runs_dir=runs_dir, db_path=db_path)

    app = create_app(
        runs_dir=runs_dir,
        db_path=db_path,
        channels_dir=CHANNELS_DIR,
        worker=worker,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs/create",
            json={
                "base_channel": "confesiones_venganza_es",
                "source_mode": "original",
                "custom_topic": CONFESIONES_DRY_RUN_TITLE,
                "test_mode": True,
                "pause_after_script": True,
            },
        )

    assert resp.status_code == 201, resp.text
    payload = resp.json()
    job_id = payload["job_id"]
    assert payload["status"] == "queued"
    assert payload["config"]["resolved_channel_config"]["channel_id"] == "confesiones_venganza_es"
    assert len(worker.enqueued_calls) == 1
    assert worker.enqueued_calls[0]["job_id"] == job_id
    assert worker.enqueued_calls[0]["channel_id"] == "confesiones_venganza_es"

    # 1. Verificar que `00_job_config.json` persiste y rehidrata los 3 campos intactos
    job_cfg_path = runs_dir / job_id / "00_job_config.json"
    assert job_cfg_path.is_file()
    saved_job_cfg = load_json_model(JobRunConfig, job_cfg_path)
    assert saved_job_cfg.custom_topic == CONFESIONES_DRY_RUN_TITLE
    assert saved_job_cfg.resolved_channel_config.script.min_dialogue_ratio == pytest.approx(0.22)
    assert saved_job_cfg.resolved_channel_config.audio.music_dir == "assets/music/confesiones"
    assert (
        saved_job_cfg.resolved_channel_config.visual.gameplay_backgrounds_dir
        == "assets/backgrounds/confesiones"
    )

    effective_cfg, effective_job_cfg = load_effective_channel_config(
        runs_dir / job_id,
        "confesiones_venganza_es",
        channels_dir=CHANNELS_DIR,
    )
    assert effective_job_cfg is not None
    assert effective_cfg.script.min_dialogue_ratio == pytest.approx(0.22)
    assert effective_cfg.audio.music_dir == "assets/music/confesiones"
    assert effective_cfg.visual.gameplay_backgrounds_dir == "assets/backgrounds/confesiones"

    # 2. Verificar que la etapa `script` (QA gate) lee `script.min_dialogue_ratio` del objeto validado
    no_dialogue_script = ScriptDocument(
        job_id=job_id,
        channel_id="confesiones_venganza_es",
        title=CONFESIONES_DRY_RUN_TITLE,
        language="es",
        target_duration_sec=1320,
        scenes=[
            Scene(
                scene_id=idx,
                chapter_title=f"Escena {idx}",
                narration_text=(
                    "Aquel jueves llegué a la oficina con el sobre de auditoría en mi maletín. "
                    "Revisé cada firma con calma absoluta mientras todos hablaban del ascenso reciente. "
                    "No dije una sola palabra durante el brindis y guardé los recibos en la carpeta."
                ),
                visual_prompt="Modern office desk with folder",
                mood="tense",
            )
            for idx in range(1, 7)
        ],
    )
    qa_report = run_script_console_qa_gate(
        no_dialogue_script,
        channel_cfg=effective_cfg,
        requested_topic=CONFESIONES_DRY_RUN_TITLE,
        test_mode=False,
    )
    assert any(
        finding.category == "confession_low_dialogue" for finding in qa_report.errors
    ), "La etapa script debe consumir `script.min_dialogue_ratio` y detectar escenas sin diálogo."

    # 3. Verificar que la etapa `audio` consume `audio.music_dir` del objeto validado
    resolved_music_path, used_music_dir = resolve_channel_ambient_track(
        effective_cfg.audio.ambient_track,
        music_dir=str(REPO_ROOT / effective_cfg.audio.music_dir),
        seed=job_id,
    )
    assert used_music_dir is True
    assert resolved_music_path is not None
    assert Path(resolved_music_path).parent == (REPO_ROOT / "assets/music/confesiones")

    # 4. Verificar que la etapa `video` consume `visual.gameplay_backgrounds_dir` del objeto validado
    gameplay_clips = list_gameplay_background_clips(
        REPO_ROOT / effective_cfg.visual.gameplay_backgrounds_dir
    )
    assert len(gameplay_clips) >= 1
    assert all(clip.parent == (REPO_ROOT / "assets/backgrounds/confesiones") for clip in gameplay_clips)


def test_dry_run_create_job_accepts_flat_overrides_for_new_fields(tmp_path: Path) -> None:
    """Los overrides planos en `POST /api/jobs/create` para los 3 campos también deben validarse."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "studio.db"
    worker = _DryRunStubWorker(runs_dir=runs_dir, db_path=db_path)

    app = create_app(
        runs_dir=runs_dir,
        db_path=db_path,
        channels_dir=CHANNELS_DIR,
        worker=worker,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs/create",
            json={
                "base_channel": "confesiones_venganza_es",
                "custom_topic": CONFESIONES_DRY_RUN_TITLE,
                "overrides": {
                    "min_dialogue_ratio": 0.18,
                    "music_dir": "assets/music/confesiones",
                    "gameplay_backgrounds_dir": "assets/backgrounds/confesiones",
                },
                "test_mode": True,
            },
        )

    assert resp.status_code == 201, resp.text
    job_id = resp.json()["job_id"]
    saved_job_cfg = load_json_model(JobRunConfig, runs_dir / job_id / "00_job_config.json")
    assert saved_job_cfg.resolved_channel_config.script.min_dialogue_ratio == pytest.approx(0.18)
    assert saved_job_cfg.resolved_channel_config.audio.music_dir == "assets/music/confesiones"
    assert (
        saved_job_cfg.resolved_channel_config.visual.gameplay_backgrounds_dir
        == "assets/backgrounds/confesiones"
    )
