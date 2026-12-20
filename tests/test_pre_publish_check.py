"""Tests para el panel Pre-Publish Check (API de detalle + edición rápida de packaging)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.db import create_job, init_db, update_job_stage
from src.models import (
    BlueprintBlock,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    MetadataDocument,
    ScriptBlueprint,
    ScriptQAIssue,
    ScriptQAReport,
    save_json_model,
)
from src.web.api import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"
TEMPLATES_DIR = REPO_ROOT / "templates"


def _seed_completed_job(
    tmp_path: Path,
    job_id: str,
    *,
    with_blueprint: bool = True,
    with_qa: bool = True,
) -> TestClient:
    db_path = tmp_path / "test.db"
    runs_dir = tmp_path / "runs"
    init_db(db_path)
    create_job(job_id, "demo_en", test_mode=True, db_path=db_path)
    update_job_stage(job_id, current_stage="package", status="completed", db_path=db_path)

    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "05_final.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (run_dir / "06_thumbnail.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    metadata = MetadataDocument(
        title_options=[
            "The Lost Expedition of 1845",
            "Frozen in the Arctic Passage",
            "Two Ships That Never Returned",
            "What Happened to HMS Erebus",
            "The Franklin Mystery Explained",
        ],
        selected_title_index=0,
        description="Full documentary overview of the 1845 expedition.",
        tags=["history", "arctic"],
        thumbnail_eyebrow="1845 · 129 MEN VANISHED",
        thumbnail_hook="TRAPPED IN ICE",
        thumbnail_path="06_thumbnail.png",
    )
    save_json_model(metadata, run_dir / "06_metadata.json")

    if with_blueprint:
        blueprint = ScriptBlueprint(
            working_topic="The Franklin Expedition",
            era_and_setting="1845 Arctic Northwest Passage",
            core_angle="Logbooks and Inuit testimony reveal the final march.",
            tone_profile="investigative_documentary",
            fact_sheet=FactSheet(
                entities=[
                    FactSheetEntity(
                        name="Sir John Franklin",
                        type="person",
                        verified_role_or_detail="Commander of the 1845 expedition",
                    ),
                    FactSheetEntity(
                        name="HMS Erebus",
                        type="ship",
                        verified_role_or_detail="Bomb vessel refitted for polar exploration",
                    ),
                ],
                key_dates=[
                    FactSheetDate(date="May 19, 1845", event="Ships depart Greenhithe, England"),
                    FactSheetDate(date="April 22, 1848", event="Crews abandon the icebound ships"),
                ],
                confirmed_facts=["Both ships carried 129 officers and men."],
                disputed_or_unknown=["Exact cause of death of several crew members."],
            ),
            visual_anchors=["Icebound wooden hull in polar twilight"],
            blocks=[
                BlueprintBlock(
                    block_index=1,
                    title="Departure from Greenhithe",
                    target_words=300,
                    purpose="hook_paradox",
                    beats=["Two ships sail north with three years of provisions."],
                )
            ],
        )
        save_json_model(blueprint, run_dir / "02a_blueprint.json")

    if with_qa:
        qa_report = ScriptQAReport(
            passed=True,
            severity="minor",
            issues=[
                ScriptQAIssue(
                    block_index=2,
                    type="ai_cliche",
                    quote="Little did they know what awaited them.",
                    fix_instruction="Replace with a concrete logistical detail.",
                )
            ],
            blocks_to_regenerate=[2],
        )
        save_json_model(qa_report, run_dir / "02b_script_qa.json")

    app = create_app(
        db_path=db_path,
        runs_dir=runs_dir,
        channels_dir=CHANNELS_DIR,
        templates_dir=TEMPLATES_DIR,
        web_dist_dir=tmp_path / "no_dist",
    )
    return TestClient(app)


def test_job_detail_returns_blueprint_and_script_qa(tmp_path: Path) -> None:
    client = _seed_completed_job(tmp_path, "20261220_001")
    resp = client.get("/api/jobs/20261220_001")
    assert resp.status_code == 200
    body = resp.json()

    assert body["metadata"]["thumbnail_eyebrow"] == "1845 · 129 MEN VANISHED"
    assert body["metadata"]["thumbnail_hook"] == "TRAPPED IN ICE"

    assert body["script_qa"] is not None
    assert body["script_qa"]["pass"] is True
    assert body["script_qa"]["severity"] == "minor"
    assert body["script_qa"]["blocks_to_regenerate"] == [2]
    assert len(body["script_qa"]["issues"]) == 1
    assert body["script_qa"]["issues"][0]["type"] == "ai_cliche"

    assert body["blueprint"] is not None
    assert body["blueprint"]["era_and_setting"] == "1845 Arctic Northwest Passage"
    assert len(body["blueprint"]["fact_sheet"]["entities"]) == 2
    assert body["blueprint"]["fact_sheet"]["entities"][0]["name"] == "Sir John Franklin"
    assert len(body["blueprint"]["fact_sheet"]["key_dates"]) == 2
    assert body["blueprint"]["fact_sheet"]["key_dates"][0]["date"] == "May 19, 1845"


def test_job_detail_handles_missing_blueprint_and_qa_gracefully(tmp_path: Path) -> None:
    client = _seed_completed_job(
        tmp_path,
        "20261220_002",
        with_blueprint=False,
        with_qa=False,
    )
    resp = client.get("/api/jobs/20261220_002")
    assert resp.status_code == 200
    body = resp.json()

    assert body["blueprint"] is None
    assert body["script_qa"] is None
    assert body["metadata"]["thumbnail_hook"] == "TRAPPED IN ICE"


def test_patch_metadata_updates_packaging_fields(tmp_path: Path) -> None:
    client = _seed_completed_job(tmp_path, "20261220_003")
    resp = client.patch(
        "/api/jobs/20261220_003/metadata",
        json={
            "selected_title_index": 0,
            "selected_title": "129 Men Vanished in the 1845 Arctic Ice",
            "thumbnail_eyebrow": "1845 · ARCTIC ARCHIVE",
            "thumbnail_hook": "NO SURVIVORS",
        },
    )
    assert resp.status_code == 200
    updated = resp.json()["metadata"]
    assert updated["title_options"][0] == "129 Men Vanished in the 1845 Arctic Ice"
    assert updated["thumbnail_eyebrow"] == "1845 · ARCTIC ARCHIVE"
    assert updated["thumbnail_hook"] == "NO SURVIVORS"

    # Also verify clearing eyebrow/hook with empty string sets them to null
    clear_resp = client.patch(
        "/api/jobs/20261220_003/metadata",
        json={"thumbnail_eyebrow": "   "},
    )
    assert clear_resp.status_code == 200
    assert clear_resp.json()["metadata"]["thumbnail_eyebrow"] is None
