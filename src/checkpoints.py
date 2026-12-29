"""Checkpointing verificable por etapa (`stage_status.json`) y soporte para `--resume-from`."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import (
    ChannelConfig,
    StageCheckpointEntry,
    StageCheckpointStatus,
    StageName,
    StageStatusDocument,
    load_json_model,
    save_json_model,
)

STAGE_STATUS_FILENAME = "stage_status.json"
PIPELINE_STAGE_ORDER: tuple[StageName, ...] = ("script", "tts", "subtitles", "video")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_file_into(hasher: "hashlib._Hash", path: Path) -> None:
    if not path.is_file():
        hasher.update(f"missing:{path.name}\n".encode("utf-8"))
        return
    hasher.update(f"file:{path.name}:{path.stat().st_size}\n".encode("utf-8"))
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)


def _hash_json_into(hasher: "hashlib._Hash", label: str, payload: Any) -> None:
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    hasher.update(f"{label}:{serialized}\n".encode("utf-8"))


def compute_stage_input_hash(
    stage: StageName,
    run_dir: str | Path,
    channel_cfg: ChannelConfig,
    *,
    test_mode: bool = False,
    smoke: bool = False,
) -> str:
    """Calcula un SHA-256 determinista de los inputs efectivos de `stage`."""
    root = Path(run_dir)
    h = hashlib.sha256()
    _hash_json_into(
        h,
        "meta",
        {
            "stage": stage,
            "channel_id": channel_cfg.channel_id,
            "channel_mode": channel_cfg.channel_mode,
            "language": channel_cfg.language,
            "test_mode": bool(test_mode),
            "smoke": bool(smoke),
        },
    )

    if stage == "script":
        _hash_json_into(h, "source", channel_cfg.source.model_dump(mode="json"))
        _hash_json_into(h, "script", channel_cfg.script.model_dump(mode="json"))
        _hash_json_into(h, "llm", channel_cfg.llm.model_dump(mode="json"))
        _hash_file_into(h, root / "00_job_config.json")
    elif stage == "tts":
        _hash_json_into(h, "tts", channel_cfg.tts.model_dump(mode="json"))
        _hash_json_into(h, "audio", channel_cfg.audio.model_dump(mode="json"))
        _hash_file_into(h, root / "02_script.json")
    elif stage == "subtitles":
        _hash_json_into(
            h,
            "subtitles_cfg",
            {
                "subtitle_style": channel_cfg.visual.subtitle_style,
                "language": channel_cfg.language,
                "channel_mode": channel_cfg.channel_mode,
            },
        )
        _hash_file_into(h, root / "02_script.json")
        _hash_file_into(h, root / "03_voice_clean.wav")
    elif stage == "video":
        _hash_json_into(h, "visual", channel_cfg.visual.model_dump(mode="json"))
        _hash_file_into(h, root / "02_script.json")
        _hash_file_into(h, root / "03_audio_manifest.json")
        _hash_file_into(h, root / "03_master.wav")
        if channel_cfg.visual.should_burn_subtitles:
            _hash_file_into(h, root / "04_subtitles.ass")

    return h.hexdigest()


def load_stage_status(run_dir: str | Path) -> StageStatusDocument | None:
    """Carga `stage_status.json` si existe y es válido; devuelve `None` en caso contrario."""
    path = Path(run_dir) / STAGE_STATUS_FILENAME
    if not path.is_file():
        return None
    try:
        return load_json_model(StageStatusDocument, path)
    except (ValidationError, ValueError, OSError):
        return None


def record_stage_status(
    run_dir: str | Path,
    *,
    job_id: str,
    channel_id: str,
    stage: StageName,
    status: StageCheckpointStatus,
    input_hash: str,
    output_files: list[str] | None = None,
    error: str | None = None,
) -> StageStatusDocument:
    """Actualiza atómicamente `runs/{job_id}/stage_status.json` para la etapa indicada."""
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing = load_stage_status(root)
    stages = dict(existing.stages) if existing is not None else {}

    now_iso = _utc_now_iso()
    cleaned_outputs = [str(f).strip() for f in (output_files or []) if str(f).strip()]
    stages[stage] = StageCheckpointEntry(
        stage=stage,
        status=status,
        input_hash=input_hash,
        output_files=cleaned_outputs,
        updated_at=now_iso,
        error=error,
    )
    doc = StageStatusDocument(
        job_id=job_id,
        channel_id=channel_id,
        stages=stages,
        updated_at=now_iso,
    )
    save_json_model(doc, root / STAGE_STATUS_FILENAME)
    return doc


def is_stage_checkpoint_valid(
    run_dir: str | Path,
    stage: StageName,
    expected_input_hash: str,
) -> bool:
    """Devuelve True si `stage` está `completed` en `stage_status.json`, el hash coincide y existen sus outputs."""
    root = Path(run_dir)
    doc = load_stage_status(root)
    if doc is None:
        return False
    entry = doc.stages.get(stage)
    if entry is None or entry.status != "completed":
        return False
    if entry.input_hash != expected_input_hash:
        return False
    if not entry.output_files:
        return False
    for rel in entry.output_files:
        target = root / rel
        if not target.is_file() or target.stat().st_size == 0:
            return False
    return True


def stages_from_resume_point(resume_from: StageName | None) -> tuple[StageName, ...]:
    """Devuelve la sub-tupla de etapas a ejecutar desde `resume_from` (inclusive)."""
    if resume_from is None:
        return PIPELINE_STAGE_ORDER
    idx = PIPELINE_STAGE_ORDER.index(resume_from)
    return PIPELINE_STAGE_ORDER[idx:]
