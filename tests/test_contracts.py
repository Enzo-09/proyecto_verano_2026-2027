"""Tests unitarios para los contratos de datos en `src/models.py`."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.models import (
    AudioManifest,
    ChannelConfig,
    Chapter,
    MetadataDocument,
    Scene,
    SceneTiming,
    ScriptConfig,
    ScriptDocument,
    SourceConfig,
    SourceDocument,
    TimestampsDocument,
    TTSConfig,
    VideoManifest,
    VisualConfig,
    WordTimestamp,
    load_json_model,
    save_json_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _valid_script() -> ScriptDocument:
    return ScriptDocument(
        job_id="20261218_001",
        channel_id="demo_en",
        title="The Last Lighthouse Keeper",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Arrival",
                narration_text="Every winter the fog swallowed the headland.",
                visual_prompt="Stone lighthouse in dense fog at dusk, moody lighting",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                narration_text="Only one lantern still burned inside the tower.",
                visual_prompt="Warm lantern glow through a rain-streaked glass window",
                mood="calm",
                pause_after_ms=900,
            ),
        ],
    )


def test_load_demo_en_channel_config() -> None:
    config_path = REPO_ROOT / "channels" / "demo_en.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = ChannelConfig.model_validate(raw)

    assert config.channel_id == "demo_en"
    assert config.language == "en"
    assert config.source.type == "original"
    assert config.source.min_words == 2200
    assert config.script.target_duration_sec == 900
    assert config.script.min_words == 2200
    assert config.script.max_words == 2500
    assert config.script.min_scenes == 24
    assert config.script.max_scenes == 36
    assert config.llm.max_tokens == 4096
    assert config.tts.provider == "kokoro"
    assert config.tts.voice == "am_michael"
    assert config.visual.mode == "atmosphere"
    assert config.visual.image_provider == "mock"
    assert config.visual.resolution == "1280x720"
    assert config.packaging.brand_colors == ["#0F172A", "#F59E0B"]


def test_all_models_json_roundtrip(tmp_path: Path) -> None:
    source = SourceDocument(
        source_type="reddit",
        source_id="t3_abc123",
        url="https://www.reddit.com/r/shortstories/comments/abc123/example/",
        title="The Last Lighthouse Keeper",
        raw_text="Every winter the fog swallowed the headland.",
        subreddit="shortstories",
        score=1420,
        fetched_at=datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc),
    )
    script = _valid_script()
    assert script.scenes[0].pause_after_ms == 600

    audio = AudioManifest(
        voice_clean_path="runs/20261218_001/voice_clean.wav",
        master_audio_path="runs/20261218_001/master_audio.wav",
        duration_sec=38.4,
        lufs_measured=-16.1,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=19200),
            SceneTiming(scene_id=2, start_ms=19200, end_ms=38400),
        ],
    )
    timestamps = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word="Every", start_ms=100, end_ms=340, probability=0.98),
            WordTimestamp(word="winter", start_ms=350, end_ms=680, probability=0.96),
        ],
    )
    video = VideoManifest(
        output_path="runs/20261218_001/final.mp4",
        resolution="1920x1080",
        fps=30,
        duration_sec=38.4,
        encoder_used="libx264",
        visual_mode="scenes",
    )
    metadata = MetadataDocument(
        title_options=[
            "Title One",
            "Title Two",
            "Title Three",
            "Title Four",
            "Title Five",
        ],
        selected_title_index=2,
        description="A quiet mystery on a foggy coastline.",
        chapters=[
            Chapter(start_sec=0, title="Arrival"),
            Chapter(start_sec=20, title="The Lantern"),
        ],
        tags=["storytelling", "mystery"],
        thumbnail_path="runs/20261218_001/thumbnail.png",
        youtube_video_id=None,
    )
    channel_raw = yaml.safe_load((REPO_ROOT / "channels" / "demo_en.yaml").read_text(encoding="utf-8"))
    channel = ChannelConfig.model_validate(channel_raw)

    samples = [
        ("01_source.json", source, SourceDocument),
        ("02_script.json", script, ScriptDocument),
        ("03_audio_manifest.json", audio, AudioManifest),
        ("04_timestamps.json", timestamps, TimestampsDocument),
        ("05_video_manifest.json", video, VideoManifest),
        ("06_metadata.json", metadata, MetadataDocument),
        ("channel.json", channel, ChannelConfig),
    ]

    for filename, instance, model_cls in samples:
        target = tmp_path / "nested" / filename
        save_json_model(instance, target)
        reloaded = load_json_model(model_cls, target)
        assert reloaded == instance


def test_script_malformed_json_raises_validation_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "02_script.json"
    bad_file.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_json_model(ScriptDocument, bad_file)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.pop("title"),
        lambda d: d.pop("scenes"),
        lambda d: d.__setitem__("scenes", []),
        lambda d: d["scenes"][0].pop("narration_text"),
        lambda d: d["scenes"][0].__setitem__("narration_text", "   "),
        lambda d: d["scenes"][0].__setitem__("scene_id", 2),
        lambda d: d["scenes"][1].__setitem__("scene_id", 1),
        lambda d: d["scenes"][1].__setitem__("scene_id", 3),
        lambda d: d.__setitem__("unexpected_field", True),
    ],
)
def test_script_invalid_payloads_raise_validation_error(tmp_path: Path, mutator) -> None:
    payload = _valid_script().model_dump()
    mutator(payload)

    script_file = tmp_path / "02_script.json"
    script_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_json_model(ScriptDocument, script_file)


def test_metadata_requires_exact_five_titles_and_valid_chapters() -> None:
    base = {
        "title_options": ["1", "2", "3", "4"],
        "selected_title_index": 0,
        "description": "Desc",
        "thumbnail_path": "thumb.png",
    }
    with pytest.raises(ValidationError):
        MetadataDocument.model_validate(base)

    base["title_options"] = ["1", "2", "3", "4", "5", "6"]
    with pytest.raises(ValidationError):
        MetadataDocument.model_validate(base)

    base["title_options"] = ["1", "2", "3", "4", "5"]
    base["selected_title_index"] = 5
    with pytest.raises(ValidationError):
        MetadataDocument.model_validate(base)

    base["selected_title_index"] = 0
    base["chapters"] = [{"start_sec": 10, "title": "Not zero"}]
    with pytest.raises(ValidationError):
        MetadataDocument.model_validate(base)


def test_cross_field_validators() -> None:
    with pytest.raises(ValidationError):
        SourceDocument(
            source_type="reddit",
            source_id="t3_1",
            title="Title",
            raw_text="Body",
            fetched_at=datetime(2026, 12, 18, tzinfo=timezone.utc),
        )

    with pytest.raises(ValidationError):
        SourceConfig(type="reddit", subreddits=[])

    with pytest.raises(ValidationError):
        ScriptConfig(min_words=2500, max_words=2000)

    with pytest.raises(ValidationError):
        ScriptConfig(min_scenes=30, max_scenes=10)

    with pytest.raises(ValidationError):
        VisualConfig(mode="scenes", resolution="1920x1080", image_provider=None)

    with pytest.raises(ValidationError):
        TTSConfig(provider="invalid_tts", voice="am_michael")

    with pytest.raises(ValidationError):
        AudioManifest(
            voice_clean_path="a.wav",
            master_audio_path="b.wav",
            duration_sec=10.0,
            lufs_measured=-14.0,
            scene_timings=[
                SceneTiming(scene_id=1, start_ms=0, end_ms=6000),
                SceneTiming(scene_id=2, start_ms=5000, end_ms=10000),
            ],
        )

    with pytest.raises(ValidationError):
        TimestampsDocument(
            language="en",
            words=[
                WordTimestamp(word="b", start_ms=500, end_ms=600, probability=0.9),
                WordTimestamp(word="a", start_ms=400, end_ms=450, probability=0.9),
            ],
        )


def test_visual_config_loop_asset_and_contracts_sync() -> None:
    # Retrocompatible: `loop_asset` es opcional y por defecto `None`.
    default_visual = VisualConfig(mode="atmosphere", resolution="1920x1080")
    assert default_visual.loop_asset is None

    # Acepta ruta válida no vacía.
    with_loop = VisualConfig(
        mode="atmosphere",
        resolution="1920x1080",
        loop_asset="assets/loops/rain_night.mp4",
    )
    assert with_loop.loop_asset == "assets/loops/rain_night.mp4"

    # Rechaza cadena vacía o solo espacios.
    with pytest.raises(ValidationError):
        VisualConfig(mode="atmosphere", resolution="1920x1080", loop_asset="   ")

    # Respeta extra="forbid".
    with pytest.raises(ValidationError):
        VisualConfig.model_validate(
            {
                "mode": "atmosphere",
                "resolution": "1920x1080",
                "loop_asset": "assets/loops/rain_night.mp4",
                "unknown_visual_field": True,
            }
        )

    # Verifica sincronización con CONTRACTS.md.
    contracts_text = (REPO_ROOT / "CONTRACTS.md").read_text(encoding="utf-8")
    assert "`loop_asset`" in contracts_text
    assert "### `VisualConfig`" in contracts_text


def test_audio_and_tts_profile_configs_and_channel_yamls() -> None:
    # Validación de rangos inválidos en TTSConfig
    with pytest.raises(ValidationError):
        TTSConfig(provider="edge", voice="en-US-AndrewMultilingualNeural", sentence_pause_ms_range=(1500, 1000))
    with pytest.raises(ValidationError):
        TTSConfig(provider="edge", voice="en-US-AndrewMultilingualNeural", paragraph_pause_ms_range=(-10, 2000))

    # Sleep History channel YAML
    sleep_raw = yaml.safe_load((REPO_ROOT / "channels" / "scifi_hfy_en.yaml").read_text(encoding="utf-8"))
    sleep_cfg = ChannelConfig.model_validate(sleep_raw)
    assert sleep_cfg.channel_mode == "sleep_history"
    assert 0.85 <= sleep_cfg.tts.speed <= 0.92
    assert sleep_cfg.tts.pacing_profile == "sleep_history"
    assert sleep_cfg.tts.sentence_pause_ms_range == (850, 1200)
    assert sleep_cfg.tts.paragraph_pause_ms_range == (2100, 2900)
    assert sleep_cfg.tts.scene_pause_ms_range == (2000, 2800)
    assert sleep_cfg.audio.voice_postprocess_profile == "sleep_warm"
    assert -30.0 <= sleep_cfg.audio.effective_music_gain_db <= -26.0
    assert sleep_cfg.audio.flatten_music_dynamics is True
    assert sleep_cfg.audio.ambient_bed_track == "auto"
    assert -30.0 <= sleep_cfg.audio.ambient_bed_db <= -26.0

    # Documentary channel YAML
    doc_raw = yaml.safe_load((REPO_ROOT / "channels" / "horror_nosleep_en.yaml").read_text(encoding="utf-8"))
    doc_cfg = ChannelConfig.model_validate(doc_raw)
    assert doc_cfg.channel_mode == "archive_documentary"
    assert 1.05 <= doc_cfg.tts.speed <= 1.10
    assert doc_cfg.tts.pacing_profile == "archive_documentary"
    assert doc_cfg.audio.voice_postprocess_profile == "documentary_clear"
    assert -26.0 <= doc_cfg.audio.effective_music_gain_db <= -23.0
    assert doc_cfg.audio.enable_ducking is True

    # Diferenciación estricta de voz, velocidad y pausas entre Sleep History y Uncharted Archive
    assert sleep_cfg.tts.voice != doc_cfg.tts.voice
    assert sleep_cfg.tts.voice == "edge_like_calm"
    assert doc_cfg.tts.voice == "edge_like_doc_us"
    assert sleep_cfg.tts.speed < doc_cfg.tts.speed
    assert doc_cfg.tts.sentence_pause_ms_range is not None
    assert sleep_cfg.tts.sentence_pause_ms_range is not None
    assert doc_cfg.tts.sentence_pause_ms_range[1] < sleep_cfg.tts.sentence_pause_ms_range[0]

    # Sincronización con CONTRACTS.md
    contracts_text = (REPO_ROOT / "CONTRACTS.md").read_text(encoding="utf-8")
    for token in (
        "`pacing_profile`",
        "`sentence_pause_ms_range`",
        "`paragraph_pause_ms_range`",
        "`voice_postprocess_profile`",
        "`flatten_music_dynamics`",
        "`ambient_bed_track`",
        "`ambient_bed_db`",
        "`tts_provider`",
        "edge_broadcast",
    ):
        assert token in contracts_text


def test_tts_provider_default_and_channel_job_sync_and_edge_broadcast_profile() -> None:
    from src.models import JobRunConfig, TTSConfig

    # TTSConfig.provider tiene default "kokoro"
    tts_default = TTSConfig(voice="edge_like_doc_us", speed=0.94)
    assert tts_default.provider == "kokoro"

    raw_ch = yaml.safe_load((REPO_ROOT / "channels" / "demo_en.yaml").read_text(encoding="utf-8"))
    raw_ch["tts_provider"] = "edge"
    raw_ch["audio"]["voice_postprocess_profile"] = "edge_broadcast"
    ch = ChannelConfig.model_validate(raw_ch)
    assert ch.tts_provider == "edge"
    assert ch.tts.provider == "edge"
    assert ch.audio.voice_postprocess_profile == "edge_broadcast"

    job_cfg = JobRunConfig(
        job_id="20261220_tts_test",
        base_channel="demo_en",
        resolved_channel_config=ch,
        tts_provider="kokoro",
    )
    assert job_cfg.tts_provider == "kokoro"
    assert job_cfg.resolved_channel_config.tts.provider == "kokoro"


def test_all_channel_yamls_load_cleanly_and_qa_reads_script_config_fields() -> None:
    from src.models import Scene, ScriptConfig, ScriptDocument
    from src.script_guards import run_script_console_qa_gate
    from src.utils import load_channel_config

    # 1) Defaults y rangos de ScriptConfig
    default_script_cfg = ScriptConfig()
    assert default_script_cfg.banned_cliches == []
    assert default_script_cfg.banned_names == []
    assert default_script_cfg.max_same_starter_ratio == pytest.approx(0.4)
    assert ScriptConfig(max_same_starter_ratio=0.0).max_same_starter_ratio == 0.0
    assert ScriptConfig(max_same_starter_ratio=1.0).max_same_starter_ratio == 1.0
    with pytest.raises(ValidationError):
        ScriptConfig(max_same_starter_ratio=-0.01)
    with pytest.raises(ValidationError):
        ScriptConfig(max_same_starter_ratio=1.01)

    # 2) Todos los archivos YAML en channels/ deben cargar sin errores de validación Pydantic
    channel_files = sorted((REPO_ROOT / "channels").glob("*.yaml"))
    assert len(channel_files) >= 4
    loaded_channels: dict[str, ChannelConfig] = {}
    for yaml_path in channel_files:
        cfg, resolved_path = load_channel_config(yaml_path)
        assert resolved_path == yaml_path
        assert isinstance(cfg.script.banned_cliches, list)
        assert isinstance(cfg.script.banned_names, list)
        assert 0.0 <= cfg.script.max_same_starter_ratio <= 1.0
        loaded_channels[cfg.channel_id] = cfg

    # 3) El QA gate lee directamente los 3 campos desde `channel_cfg.script`
    base = loaded_channels["demo_en"].model_copy(
        update={
            "script": ScriptConfig(
                banned_cliches=["echoing void of eternity"],
                banned_names=["Professor Sterling"],
                max_same_starter_ratio=0.25,
            )
        }
    )
    sample_script = ScriptDocument(
        job_id="20261227_cfg_qa",
        channel_id=base.channel_id,
        title="Test Config Wiring",
        language="en",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "The clock chimed once above the courtyard. "
                    "The stone steps stayed dry beneath the archway. "
                    "The lamp flickered near Professor Sterling. "
                    "The shadows settled across an echoing void of eternity. "
                    "Rain drifted past the northern shutters. "
                    "Quiet wind moved along the rafters."
                ),
                visual_prompt="Courtyard at night",
                mood="calm",
            )
        ],
    )
    report = run_script_console_qa_gate(sample_script, channel_cfg=base)
    error_categories = {f.category for f in report.errors}
    assert "banned_cliche" in error_categories
    assert "banned_llm_name" in error_categories
    assert "starter_monotony" in error_categories
