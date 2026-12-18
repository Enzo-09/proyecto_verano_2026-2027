"""Tests unitarios para `src/metadata_gen.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from src.db import create_job, get_job, init_db
from src.metadata_gen import (
    MetadataLLMOutput,
    build_description_with_chapters,
    compute_chapters,
    format_chapters_block,
    format_timestamp,
    generate_metadata,
    merge_tags,
    sanitize_thumbnail_hook,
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
    VisualConfig,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


class FakeLLM(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system: str,
        prompt: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "prompt": prompt,
                "json_schema": json_schema,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        assert self._responses, "FakeLLM recibió más llamadas de las esperadas."
        return self._responses.pop(0)


def _sample_channel() -> ChannelConfig:
    return ChannelConfig(
        channel_id="demo_en",
        name="Demo Story Lab",
        language="en",
        niche="mystery_short_stories",
        source=SourceConfig(type="original", min_words=80),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.7),
        tts=TTSConfig(provider="edge", voice="en-US-AndrewNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720"),
        packaging=PackagingConfig(
            thumbnail_template="templates/thumbnails/default_en.png",
            brand_colors=["#0F172A", "#F59E0B"],
            default_tags=["storytelling", "mystery", "short story"],
        ),
    )


def _sample_llm_output(
    *,
    titles: list[str] | None = None,
    description: str = "Paragraph one draws you in.\n\nParagraph two invites you to subscribe.",
    tags: list[str] | None = None,
    hook: str = "NEVER LOOK BACK",
) -> MetadataLLMOutput:
    return MetadataLLMOutput(
        title_options=titles
        or [
            "The Lighthouse Signal That Never Stopped",
            "Why Did the Keeper Lock the Tower?",
            "Alone in the Fog at 3 AM",
            "A Voice From Across the Empty Bay",
            "The Last Night on Blackwood Point",
        ],
        description=description,
        tags=tags
        or [
            "Mystery",
            "lighthouse story",
            "creepy fiction",
            "night narration",
            "sleep story",
            "suspense",
            "audio drama",
            "foggy coast",
            "eerie tales",
            "short mystery",
            "bedtime story",
            "calm horror",
        ],
        thumbnail_hook=hook,
    )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00"),
        (5, "00:05"),
        (59, "00:59"),
        (60, "01:00"),
        (65.9, "01:05"),
        (600, "10:00"),
        (3599, "59:59"),
        (3600, "1:00:00"),
        (3661, "1:01:01"),
        (7384, "2:03:04"),
        (36000, "10:00:00"),
    ],
)
def test_format_timestamp_mmss_and_hmmss(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


def test_format_timestamp_rejects_negative() -> None:
    with pytest.raises(ValueError, match="negativo"):
        format_timestamp(-1)


def test_compute_chapters_from_script_titles_and_timings() -> None:
    script = ScriptDocument(
        job_id="20261218_001",
        channel_id="demo_en",
        title="Test",
        language="en",
        target_duration_sec=4000,
        scenes=[
            Scene(scene_id=1, chapter_title="The Arrival", narration_text="A", visual_prompt="V", mood="calm"),
            Scene(scene_id=2, chapter_title="The Arrival", narration_text="B", visual_prompt="V", mood="calm"),
            Scene(scene_id=3, chapter_title="The Warning", narration_text="C", visual_prompt="V", mood="tense"),
            Scene(scene_id=4, chapter_title=None, narration_text="D", visual_prompt="V", mood="tense"),
            Scene(scene_id=5, chapter_title="The Reveal", narration_text="E", visual_prompt="V", mood="eerie"),
        ],
    )
    audio = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=3720.0,
        lufs_measured=-14.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=60_000),
            SceneTiming(scene_id=2, start_ms=60_000, end_ms=125_000),
            SceneTiming(scene_id=3, start_ms=125_400, end_ms=3_600_000),
            SceneTiming(scene_id=4, start_ms=3_600_000, end_ms=3_661_000),
            SceneTiming(scene_id=5, start_ms=3_661_900, end_ms=3_720_000),
        ],
    )

    chapters = compute_chapters(script, audio)
    assert chapters == [
        Chapter(start_sec=0, title="The Arrival"),
        Chapter(start_sec=125, title="The Warning"),
        Chapter(start_sec=3661, title="The Reveal"),
    ]
    assert format_chapters_block(chapters) == (
        "00:00 The Arrival\n"
        "02:05 The Warning\n"
        "1:01:01 The Reveal"
    )


def test_compute_chapters_prepends_zero_if_first_title_is_later() -> None:
    script = ScriptDocument(
        job_id="20261218_002",
        channel_id="demo_es",
        title="Prueba",
        language="es",
        target_duration_sec=200,
        scenes=[
            Scene(scene_id=1, chapter_title=None, narration_text="A", visual_prompt="V", mood="calm"),
            Scene(scene_id=2, chapter_title="El Descubrimiento", narration_text="B", visual_prompt="V", mood="tense"),
        ],
    )
    audio = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=200.0,
        lufs_measured=-14.0,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=45_000),
            SceneTiming(scene_id=2, start_ms=45_000, end_ms=200_000),
        ],
    )

    chapters = compute_chapters(script, audio)
    assert chapters == [
        Chapter(start_sec=0, title="Introducción"),
        Chapter(start_sec=45, title="El Descubrimiento"),
    ]


def test_compute_chapters_automatic_every_5_minutes_when_missing_titles() -> None:
    scenes = [
        Scene(scene_id=i, chapter_title=None, narration_text=f"Scene {i}", visual_prompt="V", mood="calm")
        for i in range(1, 7)
    ]
    timings = [
        SceneTiming(scene_id=1, start_ms=0, end_ms=150_000),
        SceneTiming(scene_id=2, start_ms=150_000, end_ms=310_000),
        SceneTiming(scene_id=3, start_ms=310_000, end_ms=480_000),
        SceneTiming(scene_id=4, start_ms=480_000, end_ms=620_000),
        SceneTiming(scene_id=5, start_ms=620_000, end_ms=900_000),
        SceneTiming(scene_id=6, start_ms=900_000, end_ms=1_000_000),
    ]
    script = ScriptDocument(
        job_id="20261218_003",
        channel_id="demo_en",
        title="Long Story",
        language="en",
        target_duration_sec=1000,
        scenes=scenes,
    )
    audio = AudioManifest(
        voice_clean_path="v.wav",
        master_audio_path="m.wav",
        duration_sec=1000.0,
        lufs_measured=-14.0,
        scene_timings=timings,
    )

    chapters = compute_chapters(script, audio)
    assert chapters == [
        Chapter(start_sec=0, title="Introduction"),
        Chapter(start_sec=310, title="Part 2"),
        Chapter(start_sec=620, title="Part 3"),
    ]


def test_metadata_llm_output_validates_exact_five_titles_and_hook_length() -> None:
    valid = _sample_llm_output()
    assert len(valid.title_options) == 5

    with pytest.raises(ValidationError):
        _sample_llm_output(titles=["T1", "T2", "T3", "T4"])

    with pytest.raises(ValidationError):
        _sample_llm_output(titles=["T1", "T2", "T3", "T4", "T5", "T6"])

    with pytest.raises(ValidationError):
        _sample_llm_output(titles=["T1", "   ", "T3", "T4", "T5"])

    with pytest.raises(ValidationError):
        _sample_llm_output(hook="RUN")

    with pytest.raises(ValidationError):
        _sample_llm_output(hook="   ...   ")

    assert _sample_llm_output(hook="  TWO   WORDS ").thumbnail_hook == "TWO WORDS"
    assert _sample_llm_output(hook="FOUR SHORT PUNCHY WORDS").thumbnail_hook == "FOUR SHORT PUNCHY WORDS"
    assert _sample_llm_output(hook="ONE TWO THREE FOUR FIVE").thumbnail_hook == "ONE TWO THREE FOUR"
    assert (
        _sample_llm_output(hook="DO NOT OPEN THE DOOR IN THE BASEMENT.").thumbnail_hook
        == "DO NOT OPEN"
    )
    assert (
        _sample_llm_output(hook="NO MIRES ATRÁS CUANDO ESCUCHES TU NOMBRE.").thumbnail_hook
        == "NO MIRES ATRÁS"
    )
    assert _sample_llm_output(hook='"THE HIDDEN ROOM."').thumbnail_hook == "THE HIDDEN ROOM"


def test_sanitize_thumbnail_hook_strips_punctuation_and_truncates() -> None:
    assert sanitize_thumbnail_hook("NEVER LOOK BACK.") == "NEVER LOOK BACK"
    assert sanitize_thumbnail_hook("SILENCE — DO NOT MAKE A SINGLE SOUND!") == "SILENCE DO NOT MAKE"
    assert sanitize_thumbnail_hook("THE LAST SIGNAL FROM THE ABANDONED TOWER...") == "THE LAST SIGNAL"
    assert sanitize_thumbnail_hook("   ---   ") == ""


def test_generate_metadata_sanitizes_long_thumbnail_hook_from_local_llm(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_014"
    run_dir = runs_dir / job_id

    init_db(db_path)
    script = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Basement Door",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(scene_id=1, chapter_title="The Door", narration_text="It was never locked.", visual_prompt="V", mood="eerie"),
        ],
    )
    audio = AudioManifest(
        voice_clean_path=str(run_dir / "03_voice_clean.wav"),
        master_audio_path=str(run_dir / "03_master.wav"),
        duration_sec=40.0,
        lufs_measured=-15.0,
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=40_000)],
    )
    save_json_model(script, run_dir / "02_script.json")
    save_json_model(audio, run_dir / "03_audio_manifest.json")

    raw_payload = {
        "title_options": [
            "The Door Beneath the Stairs",
            "Why Was the Basement Locked?",
            "Something Knocked From Below",
            "Never Open the Cellar at Night",
            "The Room Nobody Talked About",
        ],
        "description": "First paragraph.\n\nSecond paragraph.",
        "tags": ["mystery", "horror", "basement"],
        "thumbnail_hook": "DO NOT OPEN THE DOOR IN THE BASEMENT.",
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(
                content=raw_payload,  # type: ignore[arg-type]
                input_tokens=400,
                output_tokens=150,
                model="qwen3:8b",
                estimated_cost_usd=0.0,
            )
        ]
    )

    result = generate_metadata(
        job_id,
        channel_cfg=_sample_channel(),
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )
    assert not result.skipped
    assert result.metadata.thumbnail_hook == "DO NOT OPEN"
    assert len(result.metadata.thumbnail_hook.split()) <= 4
    prompt_text = str(fake_llm.calls[0]["system"])
    assert "DO NOT LOOK" in prompt_text
    assert "THE HIDDEN ROOM" in prompt_text
    assert "NO MIRES ATRÁS" in prompt_text


def test_build_description_replaces_hallucinated_trailing_chapters() -> None:
    raw = (
        "First paragraph.\n\n"
        "Second paragraph.\n\n"
        "Chapters:\n"
        "00:00 Fake Start\n"
        "09:99 Fake Middle"
    )
    chapters = [Chapter(start_sec=0, title="Real Start"), Chapter(start_sec=42, title="Real Middle")]
    result = build_description_with_chapters(raw, chapters, language="en")
    assert "Fake Start" not in result
    assert "09:99" not in result
    assert result.endswith("Chapters:\n00:00 Real Start\n00:42 Real Middle")


def test_merge_tags_deduplicates_and_caps() -> None:
    merged = merge_tags(
        llm_tags=["#Mystery", "ghosts", "night", "GHOSTS", "  "],
        default_tags=["storytelling", "mystery"],
        max_tags=4,
    )
    assert merged == ["storytelling", "mystery", "ghosts", "night"]


def test_generate_metadata_end_to_end_idempotent_and_updates_cost(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261218_010"
    run_dir = runs_dir / job_id

    init_db(db_path)
    create_job(job_id, "demo_en", status="completed", current_stage="03_video", estimated_cost_usd=0.0125, db_path=db_path)

    script = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Quiet Signal",
        language="en",
        target_duration_sec=80,
        scenes=[
            Scene(scene_id=1, chapter_title="Midnight Static", narration_text="The radio hissed.", visual_prompt="V", mood="eerie"),
            Scene(scene_id=2, chapter_title="The Name", narration_text="It spoke my name.", visual_prompt="V", mood="tense"),
        ],
    )
    audio = AudioManifest(
        voice_clean_path=str(run_dir / "03_voice_clean.wav"),
        master_audio_path=str(run_dir / "03_master.wav"),
        duration_sec=76.7,
        lufs_measured=-14.8,
        scene_timings=[
            SceneTiming(scene_id=1, start_ms=0, end_ms=35_000),
            SceneTiming(scene_id=2, start_ms=35_600, end_ms=76_700),
        ],
    )
    save_json_model(script, run_dir / "02_script.json")
    save_json_model(audio, run_dir / "03_audio_manifest.json")

    channel = _sample_channel()
    fake_llm = FakeLLM(
        [
            LLMResponse(
                content=_sample_llm_output(),
                input_tokens=500,
                output_tokens=200,
                model="gpt-4o-mini",
                estimated_cost_usd=0.0025,
            ),
            LLMResponse(
                content=_sample_llm_output(hook="DON'T ANSWER IT"),
                input_tokens=510,
                output_tokens=210,
                model="gpt-4o-mini",
                estimated_cost_usd=0.0030,
            ),
        ]
    )

    first = generate_metadata(
        job_id,
        channel_cfg=channel,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )
    assert not first.skipped
    assert first.metadata_path == run_dir / "06_metadata.json"
    assert len(first.metadata.title_options) == 5
    assert first.metadata.thumbnail_hook == "NEVER LOOK BACK"
    assert "00:00 Midnight Static" in first.metadata.description
    assert "00:35 The Name" in first.metadata.description
    assert "storytelling" in first.metadata.tags
    assert len(first.metadata.tags) == 14
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["json_schema"] is MetadataLLMOutput
    assert "00:00 Midnight Static" in str(fake_llm.calls[0]["system"])

    saved = load_json_model(MetadataDocument, first.metadata_path)
    assert saved == first.metadata

    job_after_first = get_job(job_id, db_path=db_path)
    assert job_after_first is not None
    assert job_after_first["estimated_cost_usd"] == pytest.approx(0.015)

    # Segunda ejecución sin force -> idempotente
    second = generate_metadata(
        job_id,
        channel_cfg=channel,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )
    assert second.skipped
    assert second.estimated_cost_usd == 0.0
    assert len(fake_llm.calls) == 1

    # Tercera ejecución con force -> regenera y acumula costo
    third = generate_metadata(
        job_id,
        channel_cfg=channel,
        force=True,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )
    assert not third.skipped
    assert third.metadata.thumbnail_hook == "DON'T ANSWER IT"
    assert len(fake_llm.calls) == 2

    job_after_third = get_job(job_id, db_path=db_path)
    assert job_after_third is not None
    assert job_after_third["estimated_cost_usd"] == pytest.approx(0.018)
