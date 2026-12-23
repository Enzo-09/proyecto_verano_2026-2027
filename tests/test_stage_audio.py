"""Tests de integración para `src/stages/02_audio.py` y comando CLI `audio`."""

from __future__ import annotations

import importlib
import math
import struct
import wave
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from src.cli import app
from src.db import get_job
from src.models import (
    AudioConfig,
    AudioManifest,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptDocument,
    SourceConfig,
    TimestampsDocument,
    TTSConfig,
    VisualConfig,
    WordTimestamp,
    load_json_model,
    save_json_model,
)
from src.providers.tts import TTS_CHANNELS, TTS_SAMPLE_RATE, TTSProvider

stage_audio = importlib.import_module("src.stages.02_audio")


def _write_tone_wav(path: Path, duration_sec: float = 0.3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for i in range(int(TTS_SAMPLE_RATE * duration_sec)):
        val = int(10000 * math.sin(2.0 * math.pi * 440.0 * i / TTS_SAMPLE_RATE))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes(bytes(frames))


class FakeTTS(TTSProvider):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
        self.calls.append(text)
        _write_tone_wav(Path(output_wav), duration_sec=0.3)
        return 0.3


def _channel_cfg() -> ChannelConfig:
    return ChannelConfig(
        channel_id="test_ch",
        name="Test Channel",
        language="en",
        niche="mystery",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(provider="edge", voice="en-US-AriaNeural", speed=1.0),
        audio=AudioConfig(ambient_track=None, target_lufs=-14.0),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720"),
        packaging=PackagingConfig(thumbnail_template="tpl.png", brand_colors=["#111111"]),
    )


def _sample_script(job_id: str) -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id="test_ch",
        title="Test Story",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(scene_id=1, narration_text="Hello world.", visual_prompt="img 1", mood="calm", pause_after_ms=200),
            Scene(scene_id=2, narration_text="Goodbye now.", visual_prompt="img 2", mood="calm", pause_after_ms=0),
        ],
    )


def _fake_aligner(voice_clean_path: Path, language: str, *, test_mode: bool = False, output_json: Path | None = None):
    doc = TimestampsDocument(
        language=language,
        words=[
            WordTimestamp(word="Hello", start_ms=0, end_ms=150, probability=0.99),
            WordTimestamp(word="world.", start_ms=160, end_ms=300, probability=0.98),
            WordTimestamp(word="Goodbye", start_ms=500, end_ms=650, probability=0.97),
            WordTimestamp(word="now.", start_ms=660, end_ms=800, probability=0.96),
        ],
    )
    if output_json is not None:
        save_json_model(doc, output_json)
    return doc


def test_run_audio_stage_end_to_end_idempotency_and_force(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_100"
    save_json_model(_sample_script(job_id), runs_dir / job_id / "02_script.json")

    tts = FakeTTS()
    res = stage_audio.run_audio_stage(
        job_id,
        channel_cfg=_channel_cfg(),
        test_mode=True,
        runs_dir=runs_dir,
        db_path=db_path,
        tts=tts,
        aligner=_fake_aligner,
    )

    assert res.skipped is False
    assert len(tts.calls) == 2
    assert res.voice_clean_path.is_file()
    assert res.master_audio_path.is_file()
    assert res.manifest_path.is_file()
    assert res.timestamps_path.is_file()
    assert res.subtitles_path.is_file()
    assert load_json_model(AudioManifest, res.manifest_path) == res.manifest
    assert len(res.manifest.scene_timings) == 2

    job = get_job(job_id, db_path=db_path)
    assert job is not None
    assert job["status"] == "completed"
    assert job["current_stage"] == "02_audio"

    # Segunda ejecución sin --force: idempotente, 0 llamadas TTS
    idle_tts = FakeTTS()
    res2 = stage_audio.run_audio_stage(
        job_id,
        channel_cfg=_channel_cfg(),
        test_mode=True,
        force=False,
        runs_dir=runs_dir,
        db_path=db_path,
        tts=idle_tts,
        aligner=_fake_aligner,
    )
    assert res2.skipped is True
    assert len(idle_tts.calls) == 0

    # Tercera ejecución con --force: regenera
    force_tts = FakeTTS()
    res3 = stage_audio.run_audio_stage(
        job_id,
        channel_cfg=_channel_cfg(),
        test_mode=True,
        force=True,
        runs_dir=runs_dir,
        db_path=db_path,
        tts=force_tts,
        aligner=_fake_aligner,
    )
    assert res3.skipped is False
    assert len(force_tts.calls) == 2


def test_cli_audio_command(tmp_path: Path) -> None:
    manifest = AudioManifest(
        voice_clean_path=str(tmp_path / "03_voice_clean.wav"),
        master_audio_path=str(tmp_path / "03_master.wav"),
        duration_sec=1.2,
        lufs_measured=-14.0,
        scene_timings=[{"scene_id": 1, "start_ms": 0, "end_ms": 1200}],
    )
    fake_result = stage_audio.AudioStageResult(
        job_id="20261218_100",
        manifest=manifest,
        manifest_path=tmp_path / "03_audio_manifest.json",
        voice_clean_path=tmp_path / "03_voice_clean.wav",
        master_audio_path=tmp_path / "03_master.wav",
        timestamps_path=tmp_path / "04_timestamps.json",
        subtitles_path=tmp_path / "04_subtitles.ass",
        skipped=False,
    )

    runner = CliRunner()
    with patch.object(stage_audio, "run_audio_stage", return_value=fake_result) as mocked:
        res = runner.invoke(app, ["audio", "--job", "20261218_100", "--test-mode", "--force"])

    assert res.exit_code == 0, res.output
    assert "Audio generado" in res.output
    mocked.assert_called_once()
    assert mocked.call_args.args[0] == "20261218_100"
    assert mocked.call_args.kwargs["test_mode"] is True
    assert mocked.call_args.kwargs["force"] is True


def test_run_audio_stage_sleep_auto_ambient_bed_resolution(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test_sleep.db"
    job_id = "20261222_200"

    script = ScriptDocument(
        job_id=job_id,
        channel_id="sleep_ch",
        title="Winter Night in a Timber Cabin",
        language="en",
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="Warm embers glowed softly in the stone hearth. Snow fell outside.",
                visual_prompt="Cozy dark timber cabin hearth at night",
                mood="calm",
                environment="cabin_woods",
                pause_after_ms=600,
            ),
        ],
    )
    save_json_model(script, runs_dir / job_id / "02_script.json")

    sleep_cfg = ChannelConfig(
        channel_id="sleep_ch",
        name="Bedtime History",
        channel_mode="sleep_history",
        language="en",
        niche="sleep",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(
            provider="kokoro",
            voice="edge_like_calm",
            speed=0.85,
            pacing_profile="sleep_history",
            sentence_pause_ms_range=(850, 1200),
            paragraph_pause_ms_range=(1800, 2500),
            scene_pause_ms_range=(1800, 2500),
        ),
        audio=AudioConfig(
            ambient_track=None,
            target_lufs=-16.0,
            target_voice_lufs=-16.0,
            enable_ducking=False,
            voice_postprocess_profile="sleep_warm",
            ambient_bed_track="auto",
            ambient_bed_db=-28.0,
        ),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720", burn_subtitles=False),
        packaging=PackagingConfig(thumbnail_template="tpl.png", brand_colors=["#111111"]),
    )

    tts = FakeTTS()
    captured: dict[str, object] = {}
    real_master_audio = stage_audio.master_audio

    def _spy_master_audio(*args, **kwargs):
        captured["ambient_bed_track"] = kwargs.get("ambient_bed_track")
        captured["ambient_bed_db"] = kwargs.get("ambient_bed_db")
        captured["voice_postprocess_profile"] = kwargs.get("voice_postprocess_profile")
        return real_master_audio(*args, **kwargs)

    with patch.object(stage_audio, "master_audio", side_effect=_spy_master_audio):
        res = stage_audio.run_audio_stage(
            job_id,
            channel_cfg=sleep_cfg,
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
            tts=tts,
            aligner=_fake_aligner,
        )

    assert res.skipped is False
    assert captured["ambient_bed_track"] == "fireplace"
    assert captured["ambient_bed_db"] == -28.0
    assert captured["voice_postprocess_profile"] == "sleep_warm"
