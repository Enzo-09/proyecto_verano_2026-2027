"""Tests para preflight, modo --smoke (corte en oración + fade-out 1.5s), checkpointing/--resume-from y --scripts-only."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from src.batch import (
    BatchJobSummary,
    extract_first_and_last_paragraph,
    generate_batch_scripts_review_markdown,
    resolve_batch_tasks,
    run_batch,
)
from src.checkpoints import (
    STAGE_STATUS_FILENAME,
    compute_stage_input_hash,
    is_stage_checkpoint_valid,
    load_stage_status,
    record_stage_status,
    stages_from_resume_point,
)
from src.cli import app
from src.models import (
    AudioManifest,
    Scene,
    SceneTiming,
    ScriptDocument,
    ScriptQAIssue,
    ScriptQAReport,
    StageStatusDocument,
    TimestampsDocument,
    WordTimestamp,
    save_json_model,
)
from src.preflight import (
    CheckResult,
    DEFAULT_ACTIVE_CHANNELS,
    run_preflight,
)
from src.utils import load_channel_config

script_stage = importlib.import_module("src.stages.01_script")
audio_stage = importlib.import_module("src.stages.02_audio")
video_stage = importlib.import_module("src.stages.03_video")


# ---------------------------------------------------------------------------
# 1. Preflight
# ---------------------------------------------------------------------------


def _write_minimal_valid_channel(
    channels_dir: Path,
    *,
    channel_id: str = "test_ch",
    ambient_path: Path,
    thumb_path: Path,
    fallback_loop: Path,
    extra_top_key: dict[str, Any] | None = None,
) -> Path:
    data: dict[str, Any] = {
        "channel_id": channel_id,
        "name": "Test Channel",
        "channel_mode": "sleep_history",
        "language": "en",
        "niche": "calm_history",
        "source": {"type": "original", "subreddits": [], "min_score": 0, "min_words": 500},
        "llm": {
            "provider": "ollama",
            "model": "gemma3:12b",
            "structured_model": "gemma3:12b",
            "prose_model": "gemma3:12b",
            "temperature": 0.6,
        },
        "tts": {"provider": "kokoro", "voice": "am_michael", "speed": 1.0},
        "audio": {"ambient_track": str(ambient_path), "ambient_db": -26.0, "target_lufs": -16.0},
        "visual": {
            "mode": "atmosphere",
            "resolution": "1920x1080",
            "fps": 30,
            "fallback_loop_asset": str(fallback_loop),
        },
        "packaging": {
            "thumbnail_template": str(thumb_path),
            "brand_colors": ["#0C1220", "#EAB308"],
            "default_tags": ["history"],
        },
    }
    if extra_top_key:
        data.update(extra_top_key)
    out = channels_dir / f"{channel_id}.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out


def test_preflight_passes_when_all_assets_and_services_ok(tmp_path: Path) -> None:
    ch_dir = tmp_path / "channels"
    ch_dir.mkdir()
    ambient = tmp_path / "ambient.wav"
    ambient.write_bytes(b"RIFF")
    thumb = tmp_path / "thumb.html"
    thumb.write_text("<html></html>", encoding="utf-8")
    loop = tmp_path / "loop.mp4"
    loop.write_bytes(b"ftyp")
    kokoro_dir = tmp_path / "kokoro"
    kokoro_dir.mkdir()
    (kokoro_dir / "kokoro-v1.0.onnx").write_bytes(b"onnx")
    (kokoro_dir / "voices-v1.0.bin").write_bytes(b"bin")

    _write_minimal_valid_channel(
        ch_dir,
        channel_id="good_ch",
        ambient_path=ambient,
        thumb_path=thumb,
        fallback_loop=loop,
    )

    report = run_preflight(
        channels_dir=ch_dir,
        kokoro_dir=kokoro_dir,
        ollama_base_url="http://localhost:11434/v1",
        check_fonts_fn=lambda: CheckResult(name="fonts", passed=True, detail="OK"),
        check_ffmpeg_fn=lambda: CheckResult(name="ffmpeg_nvenc", passed=True, detail="NVENC OK"),
        query_ollama_fn=lambda **_: (True, {"gemma3:12b"}, "1 modelo"),
    )

    assert report.passed is True
    assert len(report.channels) == 1
    assert report.channels[0].passed is True


def test_preflight_rejects_unknown_legacy_yaml_key(tmp_path: Path) -> None:
    ch_dir = tmp_path / "channels"
    ch_dir.mkdir()
    ambient = tmp_path / "ambient.wav"
    ambient.write_bytes(b"RIFF")
    thumb = tmp_path / "thumb.html"
    thumb.write_text("<html></html>", encoding="utf-8")
    loop = tmp_path / "loop.mp4"
    loop.write_bytes(b"ftyp")

    _write_minimal_valid_channel(
        ch_dir,
        channel_id="bad_schema_ch",
        ambient_path=ambient,
        thumb_path=thumb,
        fallback_loop=loop,
        extra_top_key={"legacy_unknown_flag": True},
    )

    report = run_preflight(
        channels_dir=ch_dir,
        check_fonts_fn=lambda: CheckResult(name="fonts", passed=True, detail="OK"),
        check_ffmpeg_fn=lambda: CheckResult(name="ffmpeg_nvenc", passed=True, detail="OK"),
        query_ollama_fn=lambda **_: (True, {"gemma3:12b"}, "OK"),
    )

    assert report.passed is False
    failed_names = {c.name for c in report.channels[0].failed_checks}
    assert "schema" in failed_names


def test_preflight_catches_missing_audio_template_tts_and_ollama_model(tmp_path: Path) -> None:
    ch_dir = tmp_path / "channels"
    ch_dir.mkdir()
    _write_minimal_valid_channel(
        ch_dir,
        channel_id="missing_assets_ch",
        ambient_path=tmp_path / "does_not_exist.mp3",
        thumb_path=tmp_path / "missing_template.html",
        fallback_loop=tmp_path / "missing_loop.mp4",
    )

    report = run_preflight(
        channels_dir=ch_dir,
        kokoro_dir=tmp_path / "empty_kokoro",
        ollama_base_url="http://localhost:11434/v1",
        check_fonts_fn=lambda: CheckResult(name="fonts", passed=True, detail="OK"),
        check_ffmpeg_fn=lambda: CheckResult(name="ffmpeg_nvenc", passed=False, detail="no nvenc"),
        query_ollama_fn=lambda **_: (True, {"other-model:7b"}, "1 modelo"),
    )

    assert report.passed is False
    failed_names = {c.name for c in report.channels[0].failed_checks}
    assert {"ambient_audio", "visual_templates", "tts_model", "ffmpeg_nvenc", "ollama_model"} <= failed_names


def test_cli_preflight_exits_nonzero_on_failure(tmp_path: Path) -> None:
    ch_dir = tmp_path / "channels"
    ch_dir.mkdir()
    _write_minimal_valid_channel(
        ch_dir,
        channel_id="broken_ch",
        ambient_path=tmp_path / "nope.wav",
        thumb_path=tmp_path / "nope.html",
        fallback_loop=tmp_path / "nope.mp4",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["preflight", "--channels-dir", str(ch_dir)])
    assert result.exit_code == 1
    assert "PREFLIGHT FAIL" in result.output


# ---------------------------------------------------------------------------
# 2. --smoke, corte en cierre de oración y fade-out 1.5s
# ---------------------------------------------------------------------------


def test_compute_original_targets_smoke_uses_two_short_scenes() -> None:
    cfg, _ = load_channel_config("horror_nosleep_en")
    target_words, num_blocks, target_dur = script_stage._compute_original_targets(
        cfg,
        test_mode=True,
        smoke=True,
    )
    assert num_blocks == 2
    assert 20 <= target_dur <= 25
    assert 45 <= target_words <= 75


def test_trim_text_to_sentence_budget_never_cuts_mid_sentence() -> None:
    text = (
        "The lighthouse stood quiet above the northern cliffs. "
        "At midnight the fog bell began to ring without a hand on the rope. "
        "Three sailors from the harbor watched the lamp flicker across the waves and then abruptly"
    )
    trimmed = script_stage.trim_text_to_sentence_budget(text, max_words=28)
    assert trimmed.endswith(".")
    assert "abruptly" not in trimmed
    assert "rope." in trimmed
    assert len(trimmed.split()) <= 28


def test_trim_script_to_sentence_boundary_caps_scenes_and_preserves_complete_sentences() -> None:
    doc = ScriptDocument(
        job_id="20261229_smoke",
        channel_id="horror_nosleep_en",
        title="Smoke Test",
        language="en",
        target_duration_sec=22,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Opening",
                narration_text="First complete sentence here. Second complete sentence follows closely. Third extra sentence that pushes past budget and",
                visual_prompt="Dark archive",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Second",
                narration_text="Another complete sentence opens scene two. Final closing sentence ends cleanly.",
                visual_prompt="Foggy harbor",
                mood="calm",
            ),
            Scene(
                scene_id=3,
                chapter_title="Extra",
                narration_text="This third scene should be removed in smoke mode.",
                visual_prompt="Extra",
                mood="calm",
            ),
        ],
    )
    trimmed = script_stage.trim_script_to_sentence_boundary(doc, max_total_words=30, max_scenes=2)
    assert len(trimmed.scenes) == 2
    for sc in trimmed.scenes:
        assert sc.narration_text.endswith((".", "!", "?", "…"))
        assert not sc.narration_text.endswith("and")


def test_assemble_final_video_applies_1_5s_audio_and_video_fade_out(tmp_path: Path) -> None:
    base_v = tmp_path / "base.mp4"
    audio_in = tmp_path / "master.wav"
    out_v = tmp_path / "final.mp4"
    base_v.write_bytes(b"video")
    audio_in.write_bytes(b"audio")

    captured_cmds: list[list[str]] = []

    def fake_run_cmd(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        # Crear archivo temporal de salida simulado
        Path(cmd[-1]).write_bytes(b"mp4-ok")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with (
        patch.object(video_stage, "get_media_duration_sec", return_value=22.0),
        patch.object(video_stage, "run_cmd", side_effect=fake_run_cmd),
    ):
        dst, burned = video_stage.assemble_final_video(
            base_v,
            audio_in,
            out_v,
            enable_subtitles=False,
            encoder="libx264",
            fps=30,
            fade_out_sec=1.5,
        )

    assert dst == out_v
    assert burned is False
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "-vf" in cmd
    vf_val = cmd[cmd.index("-vf") + 1]
    assert "fade=t=out:st=20.500:d=1.500" in vf_val
    assert "-af" in cmd
    af_val = cmd[cmd.index("-af") + 1]
    assert "afade=t=out:st=20.500:d=1.500" in af_val


# ---------------------------------------------------------------------------
# 3. Checkpointing (stage_status.json) y --resume-from
# ---------------------------------------------------------------------------


def test_stage_status_model_forbids_extra_fields_and_persists_atomically(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        StageStatusDocument.model_validate(
            {"job_id": "20261229_001", "channel_id": "demo_en", "unexpected": 123}
        )

    cfg, _ = load_channel_config("horror_nosleep_en")
    run_dir = tmp_path / "20261229_001"
    run_dir.mkdir()
    (run_dir / "02_script.json").write_text("{}", encoding="utf-8")

    h1 = compute_stage_input_hash("tts", run_dir, cfg, test_mode=False, smoke=False)
    (run_dir / "03_master.wav").write_bytes(b"wav")
    record_stage_status(
        run_dir,
        job_id="20261229_001",
        channel_id=cfg.channel_id,
        stage="tts",
        status="completed",
        input_hash=h1,
        output_files=["03_master.wav"],
    )

    assert (run_dir / STAGE_STATUS_FILENAME).is_file()
    assert is_stage_checkpoint_valid(run_dir, "tts", h1) is True

    # Si cambia el guion upstream, el hash cambia y el checkpoint ya no coincide
    (run_dir / "02_script.json").write_text('{"changed": true}', encoding="utf-8")
    h2 = compute_stage_input_hash("tts", run_dir, cfg, test_mode=False, smoke=False)
    assert h1 != h2
    assert is_stage_checkpoint_valid(run_dir, "tts", h2) is False
    assert stages_from_resume_point("subtitles") == ("subtitles", "video")


def test_audio_stage_subtitles_only_skips_tts_and_updates_subtitles_checkpoint(tmp_path: Path) -> None:
    job_id = "20261229_sub"
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True)

    cfg, _ = load_channel_config("horror_nosleep_en")
    script = ScriptDocument(
        job_id=job_id,
        channel_id=cfg.channel_id,
        title="Resume Subtitles",
        language="en",
        target_duration_sec=22,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Part 1",
                narration_text="Hello world from the northern archive.",
                visual_prompt="Archive room",
                mood="mysterious",
            )
        ],
    )
    save_json_model(script, run_dir / "02_script.json")
    (run_dir / "03_voice_clean.wav").write_bytes(b"RIFFvoice")
    (run_dir / "03_master.wav").write_bytes(b"RIFFmaster")
    save_json_model(
        AudioManifest(
            voice_clean_path=str(run_dir / "03_voice_clean.wav"),
            master_audio_path=str(run_dir / "03_master.wav"),
            duration_sec=4.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=4000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    def fake_aligner(*args: Any, **kwargs: Any) -> TimestampsDocument:
        return TimestampsDocument(
            language="en",
            words=[
                WordTimestamp(word="Hello", start_ms=0, end_ms=400, probability=0.99),
                WordTimestamp(word="world", start_ms=420, end_ms=800, probability=0.99),
                WordTimestamp(word="from", start_ms=820, end_ms=1100, probability=0.99),
                WordTimestamp(word="the", start_ms=1120, end_ms=1300, probability=0.99),
                WordTimestamp(word="northern", start_ms=1320, end_ms=1800, probability=0.99),
                WordTimestamp(word="archive.", start_ms=1820, end_ms=2400, probability=0.99),
            ],
        )

    class ForbiddenTTS:
        def synthesize(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("TTS no debe invocarse cuando subtitles_only=True")

    res = audio_stage.run_audio_stage(
        job_id,
        channel_cfg=cfg,
        subtitles_only=True,
        runs_dir=runs_dir,
        db_path=tmp_path / "test.db",
        tts=ForbiddenTTS(),  # type: ignore[arg-type]
        aligner=fake_aligner,
    )

    assert res.skipped is False
    assert res.subtitles_path.is_file()
    assert res.captions_srt_path is not None and res.captions_srt_path.is_file()
    status_doc = load_stage_status(run_dir)
    assert status_doc is not None
    assert "subtitles" in status_doc.stages
    assert status_doc.stages["subtitles"].status == "completed"


def test_cli_run_resume_from_video_skips_script_and_audio() -> None:
    calls: list[str] = []

    class FakeScriptMod:
        @staticmethod
        def run_script_stage(*args: Any, **kwargs: Any) -> Any:
            calls.append("script")
            raise AssertionError("No debe correr script")

    class FakeAudioMod:
        @staticmethod
        def run_audio_stage(*args: Any, **kwargs: Any) -> Any:
            calls.append("audio")
            raise AssertionError("No debe correr audio")

    class FakeVideoMod:
        @staticmethod
        def run_video_stage(job_id: str, **kwargs: Any) -> Any:
            calls.append(f"video:{job_id}:force={kwargs.get('force')}")
            return None

    class FakePackageMod:
        @staticmethod
        def run_package_stage(*args: Any, **kwargs: Any) -> Any:
            calls.append("package")
            return type("P", (), {"metadata_path": "m", "thumbnail_path": "t"})()

    def fake_import(name: str) -> Any:
        mapping = {
            "src.stages.01_script": FakeScriptMod,
            "src.stages.02_audio": FakeAudioMod,
            "src.stages.03_video": FakeVideoMod,
            "src.stages.04_package": FakePackageMod,
        }
        return mapping[name]

    runner = CliRunner()
    with patch("src.cli.importlib.import_module", side_effect=fake_import):
        result = runner.invoke(
            app,
            ["run", "--channel", "horror_nosleep_en", "--job-id", "20261229_999", "--resume-from", "video", "--smoke"],
        )

    assert result.exit_code == 0, result.output
    assert calls == ["video:20261229_999:force=True"]


# ---------------------------------------------------------------------------
# 4. --scripts-only y batch_scripts_review.md
# ---------------------------------------------------------------------------


def test_resolve_batch_tasks_defaults_to_four_active_channels_for_smoke_and_scripts_only() -> None:
    tasks_smoke = resolve_batch_tasks(smoke=True)
    assert [t.channel for t in tasks_smoke] == list(DEFAULT_ACTIVE_CHANNELS)
    assert all(t.smoke and t.test_mode for t in tasks_smoke)

    tasks_scripts = resolve_batch_tasks(scripts_only=True)
    assert [t.channel for t in tasks_scripts] == list(DEFAULT_ACTIVE_CHANNELS)


def test_batch_scripts_only_generates_batch_scripts_review_markdown(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    db_path = tmp_path / "batch.db"
    review_path = tmp_path / "batch_scripts_review.md"

    def fake_runner(channel_cfg: Any, **kwargs: Any) -> Any:
        job_id = kwargs["job_id"]
        run_dir = Path(kwargs["runs_dir"]) / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        script = ScriptDocument(
            job_id=job_id,
            channel_id=channel_cfg.channel_id,
            title=f"Title for {channel_cfg.channel_id}",
            language=channel_cfg.language,
            target_duration_sec=22,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Opening Scene",
                    narration_text="First paragraph of scene one.\n\nMiddle paragraph.\n\nLast paragraph of scene one.",
                    visual_prompt="Moody room",
                    mood="calm",
                ),
                Scene(
                    scene_id=2,
                    chapter_title="Closing Scene",
                    narration_text="Single paragraph in scene two.",
                    visual_prompt="Night sky",
                    mood="calm",
                ),
            ],
        )
        save_json_model(script, run_dir / "02_script.json")
        save_json_model(
            ScriptQAReport(
                passed=True,
                severity="minor",
                issues=[
                    ScriptQAIssue(
                        block_index=1,
                        type="ai_cliche",
                        quote="example quote",
                        fix_instruction="Replace mild cliché in scene 1",
                    )
                ],
            ),
            run_dir / "02b_script_qa.json",
        )
        (run_dir / "02_script_qa_report.json").write_text(
            json.dumps({"status": "applied", "qa_fixes_applied": ["Cleaned pacing"], "tts_pronunciation_flags": []}),
            encoding="utf-8",
        )
        return None

    result = run_batch(
        channel="horror_nosleep_en",
        count=1,
        scripts_only=True,
        review_output=review_path,
        runs_dir=runs_dir,
        db_path=db_path,
        job_runner=fake_runner,
    )

    assert result.completed_count == 1
    assert result.review_report_path == review_path
    assert review_path.is_file()
    md = review_path.read_text(encoding="utf-8")
    assert "Title for horror_nosleep_en" in md
    assert "**Escenas:** 2" in md
    assert "Replace mild cliché in scene 1" in md
    assert "Cleaned pacing" in md
    assert "First paragraph of scene one." in md
    assert "Last paragraph of scene one." in md
    assert "Middle paragraph." not in md
    assert "Single paragraph in scene two." in md

    first_p, last_p = extract_first_and_last_paragraph("A.\n\nB.\n\nC.")
    assert (first_p, last_p) == ("A.", "C.")
