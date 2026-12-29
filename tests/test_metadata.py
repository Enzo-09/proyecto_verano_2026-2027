"""Tests unitarios para `src/metadata_gen.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from src.db import create_job, get_job, init_db
from src.metadata_gen import (
    MetadataLLMOutput,
    PackageMetadataLLMOutput,
    build_description_with_chapters,
    build_story_bible_eyebrow,
    compact_thumbnail_eyebrow,
    compute_chapters,
    count_eyebrow_words,
    format_chapters_block,
    format_timestamp,
    generate_metadata,
    merge_tags,
    sanitize_thumbnail_hook,
    validate_documentary_titles,
    validate_package_metadata,
    validate_thumbnail_eyebrow,
    validate_thumbnail_hook,
)
from src.models import (
    AudioConfig,
    AudioManifest,
    BlueprintBlock,
    ChannelConfig,
    Chapter,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    LLMConfig,
    MetadataDocument,
    PackagingConfig,
    Scene,
    SceneTiming,
    ScriptBlueprint,
    ScriptDocument,
    SourceConfig,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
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
    assert "DON'T LOOK" in prompt_text
    assert "THE HIDDEN ROOM" in prompt_text
    assert "thumbnail_eyebrow" in prompt_text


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
    assert fake_llm.calls[0]["json_schema"] is PackageMetadataLLMOutput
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


def test_long_script_truncation_snake_case_hook_and_fallback_regression(tmp_path: Path) -> None:
    """Regresión 20261219_014: guion largo (~24 min) + hook en snake_case o fallback de `thumbnail_hooks`."""
    assert sanitize_thumbnail_hook("franklin_expedition") == "franklin expedition"

    # Si `thumbnail_hook` es de 1 palabra pero `thumbnail_hooks` trae hooks válidos, hace fallback limpio.
    fallback_out = MetadataLLMOutput(
        title_options=["T1", "T2", "T3", "T4", "T5"],
        description="Paragraph one.\n\nParagraph two.",
        tags=["mystery", "arctic"],
        thumbnail_hooks=["TRAPPED IN ICE", "NO ONE RETURNED", "THE FROZEN SHIP"],
        thumbnail_hook="RUN",
    )
    assert fallback_out.thumbnail_hook == "TRAPPED IN ICE"

    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261219_014"
    run_dir = runs_dir / job_id
    init_db(db_path)

    # Guion largo de 45 escenas (~27.000 caracteres, ~24 min)
    scenes = [
        Scene(
            scene_id=i,
            chapter_title=f"Chapter {i}" if i in (1, 20, 45) else None,
            narration_text=(
                f"Scene {i} opening marker. " if i == 1
                else (f"Scene {i} midpoint turning point. " if i == 23 else (f"Scene {i} final climax reveal. " if i == 45 else ""))
            )
            + ("The two ships Erebus and Terror pushed deeper into the frozen arctic strait without a single sign of thaw. " * 6),
            visual_prompt="Frozen ships trapped in arctic pack ice",
            mood="tense",
        )
        for i in range(1, 46)
    ]
    timings = [
        SceneTiming(scene_id=i, start_ms=(i - 1) * 32_000, end_ms=i * 32_000)
        for i in range(1, 46)
    ]
    script = ScriptDocument(
        job_id=job_id,
        channel_id="demo_en",
        title="The Vanished Franklin Expedition",
        language="en",
        target_duration_sec=1440,
        scenes=scenes,
    )
    audio = AudioManifest(
        voice_clean_path=str(run_dir / "03_voice_clean.wav"),
        master_audio_path=str(run_dir / "03_master.wav"),
        duration_sec=1440.0,
        lufs_measured=-15.0,
        scene_timings=timings,
    )
    save_json_model(script, run_dir / "02_script.json")
    save_json_model(audio, run_dir / "03_audio_manifest.json")

    raw_payload = {
        "title_options": [
            "The Vanished Crew of the Franklin Expedition",
            "What Really Happened to HMS Erebus and Terror?",
            "Trapped in Arctic Ice for Three Years",
            "The Last Note Left on King William Island",
            "Why 129 Sailors Disappeared Without a Trace",
        ],
        "description": "In 1845 two British ships sailed into the Northwest Passage.\n\nSubscribe for more historical mysteries.",
        "tags": ["franklin expedition", "arctic mystery", "lost ships"],
        "thumbnail_hooks": ["franklin_expedition", "TRAPPED IN ICE", "129 MEN VANISHED"],
        "thumbnail_hook": "franklin_expedition",
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(
                content=raw_payload,  # type: ignore[arg-type]
                input_tokens=2200,
                output_tokens=260,
                model="qwen2.5:7b",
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
    assert result.metadata.thumbnail_hook == "franklin expedition"
    assert len(result.metadata.thumbnail_hooks) == 3
    assert result.metadata.thumbnail_hooks[0] == "franklin expedition"

    # Verifica recorte seguro del guion largo y envío de max_tokens para calcular num_ctx en Ollama
    system_sent = str(fake_llm.calls[0]["system"])
    assert "[...]" in system_sent
    assert "Scene 1 opening marker." in system_sent
    assert "Scene 45 final climax reveal." in system_sent
    assert len(system_sent) < 13_000
    assert fake_llm.calls[0]["max_tokens"] == 2048


def _franklin_blueprint() -> ScriptBlueprint:
    return ScriptBlueprint(
        working_topic="The Lost Franklin Expedition",
        era_and_setting="Canadian Arctic, 1845–1848",
        core_angle="How two reinforced Royal Navy ships, HMS Erebus and HMS Terror, vanished with 129 men in the Northwest Passage.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Sir John Franklin", type="person", verified_role_or_detail="Expedition commander"),
                FactSheetEntity(name="HMS Erebus", type="ship", verified_role_or_detail="Flagship bomb vessel"),
                FactSheetEntity(name="HMS Terror", type="ship", verified_role_or_detail="Escort bomb vessel"),
                FactSheetEntity(name="King William Island", type="place", verified_role_or_detail="Area where ships became icebound"),
            ],
            key_dates=[
                FactSheetDate(date="1845", event="Departure from Greenhithe, England with 129 crew"),
                FactSheetDate(date="1848", event="Victory Point cairn note left after abandoning the ships"),
            ],
            confirmed_facts=["Both ships became trapped in sea ice near King William Island."],
            disputed_or_unknown=["Exact sequence of deaths during the final march south."],
        ),
        visual_anchors=["Two wooden three-masted ships locked in Arctic pack ice"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Two Ships Into the Ice",
                target_words=300,
                purpose="hook_paradox",
                beats=["Departure from England in May 1845", "Final sighting in Baffin Bay"],
            ),
            BlueprintBlock(
                block_index=2,
                title="The Victory Point Note",
                target_words=300,
                purpose="turning_point",
                beats=["Cairn message dated April 1848", "105 survivors march toward Back River"],
            ),
        ],
    )


def test_validate_thumbnail_eyebrow_rejects_channel_slogans_and_excess_words() -> None:
    channel = ChannelConfig(
        channel_id="horror_nosleep_en",
        name="Uncharted archive",
        tagline="Forgotten Expeditions & Real Mysteries",
        description="Documentary stories about real mysteries and lost expeditions.",
        channel_mode="archive_documentary",
        language="en",
        niche="real_mysteries_and_lost_expeditions",
        source=SourceConfig(type="original", min_words=100),
        llm=LLMConfig(provider="ollama"),
        tts=TTSConfig(provider="edge", voice="en-US-ChristopherNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1920x1080"),
        packaging=PackagingConfig(
            thumbnail_template="templates/thumbnails/archive_documentary.html",
            brand_colors=["#0B1116", "#D97706"],
        ),
    )

    assert validate_thumbnail_eyebrow("REAL MYSTERIES AND LOST EXPEDITIONS", channel)
    assert validate_thumbnail_eyebrow("UNCHARTED ARCHIVE", channel)
    assert validate_thumbnail_eyebrow("FORGOTTEN EXPEDITIONS", channel)
    assert validate_thumbnail_eyebrow("LOST EXPEDITIONS", channel)
    assert validate_thumbnail_eyebrow("1845 ARCTIC EXPEDITION 129 MEN VANISHED FOREVER", channel)
    assert validate_thumbnail_eyebrow("1845", channel)
    assert validate_thumbnail_eyebrow("1845 · 129 MEN VANISHED", channel) == []
    assert validate_thumbnail_eyebrow("ARCTIC · 1845", channel) == []


def test_validate_thumbnail_hook_checks_length_blacklist_and_anchor_entities() -> None:
    bp = _franklin_blueprint()

    assert validate_thumbnail_hook("FROZEN", anchor_entities=["HMS Erebus"], blueprint=bp)
    assert validate_thumbnail_hook("TWO ROYAL NAVY SHIPS FROZEN", anchor_entities=["HMS Erebus"], blueprint=bp)

    for cliché in ("THE HIDDEN ROOM", "DON'T LOOK", "WHO IS THERE", "SECRET DOOR", "THE DARK TRUTH"):
        errs = validate_thumbnail_hook(cliché, anchor_entities=["HMS Erebus"], blueprint=bp)
        assert any("cliché prohibido" in e for e in errs), f"Debía rechazar {cliché}"

    # Entidades ancla inexistentes en blueprint/título
    errs_unanchored = validate_thumbnail_hook(
        "FROZEN IN ICE",
        anchor_entities=["Martian Colony", "Area 51"],
        blueprint=bp,
        title="The Lost Franklin Expedition: Two Ships, Zero Survivors",
    )
    assert any("thumbnail_anchor_entities" in e for e in errs_unanchored)

    # Caso válido
    assert (
        validate_thumbnail_hook(
            "FROZEN IN ICE",
            anchor_entities=["Franklin Expedition", "HMS Erebus"],
            blueprint=bp,
            title="The Lost Franklin Expedition: Two Ships, Zero Survivors",
        )
        == []
    )


def test_generate_metadata_uses_blueprint_and_retries_once_on_validation_failure(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261220_001"
    run_dir = runs_dir / job_id

    init_db(db_path)
    bp = _franklin_blueprint()
    script = ScriptDocument(
        job_id=job_id,
        channel_id="horror_nosleep_en",
        title="The Lost Franklin Expedition",
        language="en",
        target_duration_sec=1200,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Two Ships Into the Ice",
                narration_text="In May 1845, HMS Erebus and HMS Terror left England with 129 men aboard.",
                visual_prompt="Historic wooden ships in arctic ice",
                mood="mysterious",
            ),
        ],
    )
    audio = AudioManifest(
        voice_clean_path=str(run_dir / "03_voice_clean.wav"),
        master_audio_path=str(run_dir / "03_master.wav"),
        duration_sec=1200.0,
        lufs_measured=-15.0,
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=1_200_000)],
    )
    save_json_model(bp, run_dir / "02a_blueprint.json")
    save_json_model(script, run_dir / "02_script.json")
    save_json_model(audio, run_dir / "03_audio_manifest.json")

    channel = ChannelConfig(
        channel_id="horror_nosleep_en",
        name="Uncharted archive",
        channel_mode="archive_documentary",
        language="en",
        niche="real_mysteries_and_lost_expeditions",
        source=SourceConfig(type="original", min_words=100),
        llm=LLMConfig(provider="ollama", model="qwen3.5:9b"),
        tts=TTSConfig(provider="edge", voice="en-US-ChristopherNeural"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1920x1080"),
        packaging=PackagingConfig(
            thumbnail_template="templates/thumbnails/archive_documentary.html",
            brand_colors=["#0B1116", "#D97706", "#F8FAFC"],
            default_tags=["real mysteries", "lost expeditions"],
        ),
    )

    bad_attempt = {
        "title": "The Lost Franklin Expedition: Two Ships, Zero Survivors",
        "title_variants": [
            "What Happened to HMS Erebus and HMS Terror in 1845?",
            "129 Sailors Vanished in the Arctic Ice",
        ],
        "thumbnail_eyebrow": "REAL MYSTERIES AND LOST EXPEDITIONS",
        "thumbnail_hook": "THE HIDDEN ROOM",
        "thumbnail_anchor_entities": ["Haunted Attic"],
        "thumbnail_bg_prompt": "Two 1845 wooden ships trapped in Arctic ice on the right side, atmospheric dark shadow on the left, no text",
        "description": "In 1845 two Royal Navy ships vanished in the Arctic.\n\n#FranklinExpedition #ArcticHistory #LostShips",
        "tags": ["franklin expedition", "hms erebus", "hms terror"],
    }
    good_attempt = {
        "title": "The Lost Franklin Expedition: Two Ships, Zero Survivors",
        "title_variants": [
            "What Happened to HMS Erebus and HMS Terror in 1845?",
            "129 Sailors Vanished in the Arctic Ice",
        ],
        "thumbnail_eyebrow": "1845 · 129 MEN VANISHED",
        "thumbnail_hook": "FROZEN IN ICE",
        "thumbnail_anchor_entities": ["HMS Erebus", "Sir John Franklin"],
        "thumbnail_bg_prompt": "Wide 16:9 historical documentary scene of HMS Erebus and HMS Terror locked in sunlit Arctic sea ice on the right 60% of the frame, dark atmospheric shadow on the left 40% for text, no text, no watermark",
        "description": "In 1845 two Royal Navy ships vanished in the Arctic.\n\n#FranklinExpedition #ArcticHistory #LostShips",
        "tags": ["franklin expedition", "hms erebus", "hms terror"],
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(content=bad_attempt, input_tokens=300, output_tokens=120, model="qwen3.5:9b", estimated_cost_usd=0.001),  # type: ignore[arg-type]
            LLMResponse(content=good_attempt, input_tokens=340, output_tokens=130, model="qwen3.5:9b", estimated_cost_usd=0.002),  # type: ignore[arg-type]
        ]
    )

    result = generate_metadata(
        job_id,
        channel_cfg=channel,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 2
    system_prompt = str(fake_llm.calls[0]["system"])
    assert "HMS Erebus" in system_prompt
    assert "Canadian Arctic, 1845–1848" in system_prompt
    assert "Victory Point cairn note" in system_prompt

    retry_prompt = str(fake_llm.calls[1]["prompt"])
    assert "thumbnail_eyebrow" in retry_prompt
    assert "cliché prohibido" in retry_prompt

    assert result.metadata.thumbnail_eyebrow == "1845 · 129 MEN VANISHED"
    assert result.metadata.thumbnail_hook == "FROZEN IN ICE"
    assert result.metadata.thumbnail_anchor_entities == ["HMS Erebus", "Sir John Franklin"]
    assert result.metadata.thumbnail_bg_prompt is not None
    assert "HMS Erebus" in result.metadata.thumbnail_bg_prompt
    assert len(result.metadata.title_options) == 5
    assert result.metadata.title_options[0] == "The Lost Franklin Expedition: Two Ships, Zero Survivors"
    assert result.input_tokens == 640
    assert result.output_tokens == 250
    assert result.estimated_cost_usd == pytest.approx(0.003)


def test_generate_metadata_raises_after_retry_exhausted(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261220_002"
    run_dir = runs_dir / job_id

    init_db(db_path)
    save_json_model(_franklin_blueprint(), run_dir / "02a_blueprint.json")
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="demo_en",
            title="The Lost Franklin Expedition",
            language="en",
            target_duration_sec=60,
            scenes=[Scene(scene_id=1, narration_text="In 1845 two ships sailed.", visual_prompt="V", mood="mysterious")],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=60.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    always_bad = {
        "title": "The Lost Franklin Expedition",
        "title_variants": ["Franklin's Ships", "Arctic Mystery 1845"],
        "thumbnail_eyebrow": "1845 · 129 MEN VANISHED",
        "thumbnail_hook": "DON'T LOOK",
        "thumbnail_anchor_entities": ["HMS Erebus"],
        "thumbnail_bg_prompt": "Arctic ship on the right, dark shadow on the left, no text",
        "description": "Two ships vanished in 1845.",
        "tags": ["franklin"],
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(content=always_bad, input_tokens=100, output_tokens=50, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=always_bad, input_tokens=100, output_tokens=50, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )

    with pytest.raises(ValueError, match="cliché prohibido"):
        generate_metadata(
            job_id,
            channel_cfg=_sample_channel(),
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
        )
    assert len(fake_llm.calls) == 2


def test_validate_documentary_titles_and_broad_eyebrow_date_ranges() -> None:
    doc_channel = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    sleep_channel = _sample_channel().model_copy(update={"channel_mode": "sleep_history"})

    assert validate_documentary_titles(
        ["The Franklin Expedition: Theories and Evidence"], doc_channel
    )
    assert validate_documentary_titles(
        ["The Lost Ships of 1845: History and Theories"], doc_channel
    )
    assert (
        validate_documentary_titles(
            ["Why Did 129 Men Vanish on the Franklin Expedition?"], doc_channel
        )
        == []
    )
    assert (
        validate_documentary_titles(
            ["The Franklin Expedition: Theories and Evidence"], sleep_channel
        )
        == []
    )

    # Broad multi-century ranges must be rejected in thumbnail_eyebrow
    assert validate_thumbnail_eyebrow("300 BC - 300 AD", doc_channel)
    assert validate_thumbnail_eyebrow("ALEXANDRIA · 1400-1700", doc_channel)
    assert validate_thumbnail_eyebrow("ALEXANDRIA · 48 BC", doc_channel) == []


def test_generate_metadata_uses_historical_card_and_retries_essay_title(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261220_003"
    run_dir = runs_dir / job_id

    init_db(db_path)
    save_json_model(_franklin_blueprint(), run_dir / "02a_blueprint.json")
    save_json_model(
        HistoricalCard(
            exact_period="1845",
            thumbnail_date_label="MAY 1845",
            specific_location="Victoria Strait, Canadian Arctic",
            verifiable_facts=["HMS Erebus and HMS Terror sailed from Greenhithe in May 1845."],
            period_material_vocabulary=["wooden hulls", "brass sextants", "tallow candles"],
            anachronisms_to_avoid=["radar"],
        ),
        run_dir / "02a_historical_card.json",
    )
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="demo_en",
            title="The Lost Franklin Expedition",
            language="en",
            target_duration_sec=60,
            scenes=[Scene(scene_id=1, narration_text="In 1845 two ships sailed.", visual_prompt="V", mood="mysterious")],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=60.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    bad_essay_title = {
        "title": "The Franklin Expedition: Theories and Evidence",
        "title_variants": ["Why Did HMS Erebus Vanish?", "129 Men Lost in Arctic Ice"],
        "thumbnail_eyebrow": "MAY 1845 · ARCTIC",
        "thumbnail_hook": "TWO SHIPS GONE",
        "thumbnail_anchor_entities": ["HMS Erebus"],
        "thumbnail_bg_prompt": "Wooden Arctic ship on right, dark shadow on left, no text",
        "description": "Two ships vanished in May 1845.",
        "tags": ["franklin"],
    }
    good_doc_title = {
        "title": "Why Did 129 Men Vanish on the Franklin Expedition?",
        "title_variants": ["Two Royal Navy Ships Left in 1845 — Neither Returned", "What Happened to HMS Erebus?"],
        "thumbnail_eyebrow": "MAY 1845 · ARCTIC",
        "thumbnail_hook": "TWO SHIPS GONE",
        "thumbnail_anchor_entities": ["HMS Erebus"],
        "thumbnail_bg_prompt": "Wooden Arctic ship on right, dark shadow on left, no text",
        "description": "Two ships vanished in May 1845.",
        "tags": ["franklin"],
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(content=bad_essay_title, input_tokens=100, output_tokens=50, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=good_doc_title, input_tokens=100, output_tokens=50, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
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
    assert len(fake_llm.calls) == 2
    assert "MAY 1845" in str(fake_llm.calls[0]["system"])
    assert "Theories and Evidence" in str(fake_llm.calls[1]["prompt"])
    assert result.metadata.title_options[0] == "Why Did 129 Men Vanish on the Franklin Expedition?"


def test_generate_metadata_sanitizes_single_word_hook_after_retry(tmp_path: Path) -> None:
    """Regresión 20261221_002: si el LLM local devuelve 1 palabra ('DISCOVERED') incluso tras reintento, sanitiza/fallback."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261221_002"
    run_dir = runs_dir / job_id

    init_db(db_path)
    save_json_model(_franklin_blueprint(), run_dir / "02a_blueprint.json")
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="demo_en",
            title="The Oak Island Money Pit",
            language="en",
            target_duration_sec=60,
            scenes=[Scene(scene_id=1, narration_text="In 1795 a pit was dug on Oak Island.", visual_prompt="V", mood="calm")],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=60.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    one_word_hook = {
        "title": "The Oak Island Money Pit: 1795 Mystery",
        "title_variants": ["What Lies Beneath Oak Island", "The 1795 Nova Scotia Pit"],
        "thumbnail_eyebrow": "1795 · NOVA SCOTIA",
        "thumbnail_hook": "DISCOVERED",
        "thumbnail_anchor_entities": ["HMS Erebus"],
        "thumbnail_bg_prompt": "Misty island shoreline at twilight on the right, dark shadow on the left, no text",
        "description": "A calm nocturnal history of the 1795 discovery.",
        "tags": ["oak island", "sleep history"],
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(content=one_word_hook, input_tokens=100, output_tokens=50, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=one_word_hook, input_tokens=100, output_tokens=50, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )

    result = generate_metadata(
        job_id,
        channel_cfg=_sample_channel().model_copy(update={"channel_mode": "sleep_history"}),
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )
    assert len(fake_llm.calls) == 2
    assert result.metadata_path.is_file()
    assert result.metadata.thumbnail_hook is not None
    assert 2 <= len(result.metadata.thumbnail_hook.split()) <= 4
    assert len(result.metadata.thumbnail_hooks) == 3


def test_generate_metadata_backwards_compatible_without_blueprint_or_historical_card(tmp_path: Path) -> None:
    """`02_script.json` sin `02a_blueprint.json` ni `02a_historical_card.json` ni `environment` debe empaquetar bien."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261221_099"
    run_dir = runs_dir / job_id

    init_db(db_path)
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="demo_en",
            title="The Silent Lighthouse Keeper",
            language="en",
            target_duration_sec=45,
            scenes=[Scene(scene_id=1, narration_text="Fog rolled across the stone tower at dusk.", visual_prompt="Lighthouse", mood="mysterious")],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=45.0,
            lufs_measured=-16.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=45_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )
    payload = {
        "title": "The Silent Lighthouse Keeper",
        "title_variants": ["Alone in the Fog", "The Abandoned Stone Tower"],
        "thumbnail_eyebrow": "STONE TOWER · DUSK",
        "thumbnail_hook": "NOBODY ANSWERED BACK",
        "thumbnail_anchor_entities": ["Lighthouse Keeper"],
        "thumbnail_bg_prompt": "Foggy stone lighthouse on the right, dark shadow on the left, no text",
        "description": "A quiet mystery on the coast.",
        "tags": ["lighthouse"],
    }
    fake_llm = FakeLLM(
        [LLMResponse(content=payload, input_tokens=80, output_tokens=40, model="local", estimated_cost_usd=0.0)]  # type: ignore[arg-type]
    )
    result = generate_metadata(
        job_id,
        channel_cfg=_sample_channel(),
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )
    assert result.metadata_path.is_file()
    assert result.metadata.thumbnail_hook == "NOBODY ANSWERED BACK"


def test_eyebrow_rejects_bare_numbers_without_unit_and_resolves_cleanly() -> None:
    from src.metadata_gen import resolve_verified_eyebrow

    doc_ch = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    sleep_ch = _sample_channel().model_copy(update={"channel_mode": "sleep_history"})

    # Números sueltos sin unidad prohibidos
    errs_ourang = validate_thumbnail_eyebrow("1937 · 25 · OURANG MEDAN", doc_ch)
    assert any("número suelto sin unidad" in e for e in errs_ourang)

    errs_oak = validate_thumbnail_eyebrow("1795 · 3 · OAK ISLAND", sleep_ch)
    assert any("número suelto sin unidad" in e for e in errs_oak)

    # Formatos claros y legibles permitidos
    assert validate_thumbnail_eyebrow("JUNE 1947 · MALACCA STRAIT", doc_ch) == []
    assert validate_thumbnail_eyebrow("OAK ISLAND · 1795", sleep_ch) == []
    assert validate_thumbnail_eyebrow("1845 · 129 MEN VANISHED", doc_ch) == []

    # Resolución automática corrige badges con números sueltos
    ourang_card = HistoricalCard(
        exact_period="June 1947",
        thumbnail_date_label="JUNE 1947",
        specific_location="Malacca Strait, Indonesia",
        verifiable_facts=["Distress signal reported from the SS Ourang Medan in the Strait of Malacca."],
        period_material_vocabulary=["Morse telegraph", "cargo freighter"],
    )
    assert resolve_verified_eyebrow("1937 · 25 · OURANG MEDAN", historical_card=ourang_card) == "JUNE 1947 · MALACCA STRAIT"
    assert resolve_verified_eyebrow("1937 · 25 · OURANG MEDAN") == "1937 · OURANG MEDAN"


def test_validate_title_options_enforces_youtube_ctr_rules_and_channel_conventions() -> None:
    from src.metadata_gen import _build_five_title_options, validate_title_options

    doc_ch = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    sleep_ch = _sample_channel().model_copy(update={"channel_mode": "sleep_history"})
    bp = _franklin_blueprint()

    # 1. Prohibir títulos con metadata concatenada con puntos medios
    errs_meta = validate_title_options(
        ["1937 · 25 · Ourang Medan", "1795 · 3 Men"],
        doc_ch,
        blueprint=bp,
    )
    assert len([e for e in errs_meta if "puntos medios" in e]) == 2

    # 2. Prohibir duplicar exactamente el badge de la miniatura
    errs_dup = validate_title_options(
        ["1845 · 129 MEN VANISHED"],
        doc_ch,
        thumbnail_eyebrow="1845 · 129 MEN VANISHED",
        blueprint=bp,
    )
    assert any("duplica exactamente" in e for e in errs_dup)

    # 3. Prohibir títulos genéricos sin el sujeto principal
    errs_generic = validate_title_options(
        ["The Echo of 1937", "Mystery on the High Seas"],
        doc_ch,
        blueprint=bp,
    )
    assert len(errs_generic) >= 2

    # 4. Prohibir guiones largos con rangos de años innecesarios en `archive_documentary`
    errs_dash = validate_title_options(
        ["The Lost Franklin Expedition — Canadian Arctic, 1845–1848"],
        doc_ch,
        blueprint=bp,
    )
    assert any("rango de años" in e for e in errs_dash)

    # 5. Exigir `| Sleep History` consistente en `sleep_history`
    errs_sleep = validate_title_options(
        ["A Quiet Night on Oak Island in 1795"],
        sleep_ch,
        script_title="Oak Island 1795",
    )
    assert any("| Sleep History" in e for e in errs_sleep)

    # 6. `_build_five_title_options` nunca agrega `— era_and_setting` y normaliza `| Sleep History`
    doc_titles = _build_five_title_options(
        "What Happened to HMS Erebus?",
        [
            "The Lost Franklin Expedition of 1845",
            "Why Did 129 Sailors Vanish in the Arctic?",
            "Alone in the Pack Ice of King William Island",
            "Two Ships Vanished Forever",
        ],
        era_and_setting="Canadian Arctic, 1845–1848",
        channel_mode="archive_documentary",
    )
    assert len(doc_titles) == 5
    assert all("1845–1848" not in t for t in doc_titles)

    sleep_titles = _build_five_title_options(
        "The Quiet 1795 Mystery of Oak Island",
        [
            "Inside the Oak Island Money Pit | Sleep History",
            "What Lies Beneath Oak Island?",
            "Fog Over Oak Island in 1795",
            "Oak Island 1795",
        ],
        channel_mode="sleep_history",
    )
    assert len(sleep_titles) == 5
    assert all(t.endswith("| Sleep History") for t in sleep_titles)
    assert all(t.count("| Sleep History") == 1 for t in sleep_titles)


def test_lead_masks_middot_title_unearthed_hook_and_full_city_eyebrow_regression(tmp_path: Path) -> None:
    """Regresión Lead Masks 1966: título con `·`, hook de 1 palabra (`Unearthed`) y eyebrow sin cortar `RIO DE JANEIRO`."""
    from src.metadata_gen import (
        _truncate_eyebrow_safely,
        build_historical_eyebrow,
        normalize_thumbnail_hooks,
    )

    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261222_lead_masks"
    run_dir = runs_dir / job_id
    init_db(db_path)

    historical_card = HistoricalCard(
        exact_period="1966",
        thumbnail_date_label="1966",
        specific_location="Rio de Janeiro, Brazil",
        verifiable_facts=[
            "Two Brazilian electronic technicians were found dead on Vintém Hill wearing lead masks in August 1966."
        ],
        period_material_vocabulary=["lead eye masks", "raincoats", "handwritten notebook"],
        anachronisms_to_avoid=["smartphones"],
    )
    # 1. `build_historical_eyebrow` nunca debe cortar 'Rio de Janeiro' a '1966 · RIO DE'
    assert build_historical_eyebrow(historical_card) == "1966 · RIO DE JANEIRO"
    assert _truncate_eyebrow_safely("AUGUST 17 1966 · RIO DE JANEIRO") != "AUGUST 17 1966 · RIO DE"
    assert not _truncate_eyebrow_safely("1966 · RIO DE JANEIRO · MORRO DO VINTEM").endswith(" DE")

    # 2. Fallback de `thumbnail_hook` con 0/1 hooks válidos ('Unearthed'): 2-3 palabras, <= 20 chars, sin año ni ciudad del eyebrow
    fallback_hooks = normalize_thumbnail_hooks(
        ["Unearthed"],
        title_options=["Mystery Masks: 1966 — Rio de Janeiro"],
        story_title="The 1966 Lead Masks Case in Rio de Janeiro",
        language="en",
        count=3,
        eyebrow="1966 · RIO DE JANEIRO",
        historical_card=historical_card,
    )
    assert len(fallback_hooks) == 3
    for hook in fallback_hooks:
        words = hook.split()
        assert 2 <= len(words) <= 3
        assert len(hook) <= 20
        low = hook.casefold()
        assert "1966" not in low
        assert "rio" not in low
        assert "janeiro" not in low

    # 3. End-to-end en `generate_metadata`: incluso si tras el reintento el LLM insiste con
    #    'Mystery Masks: 1966 · Rio de Janeiro' y 'Unearthed', sanitiza deterministamente y pasa sin romper el pipeline.
    lead_masks_bp = ScriptBlueprint(
        working_topic="The 1966 Lead Masks Case",
        era_and_setting="Niterói, Rio de Janeiro, August 1966",
        core_angle="Two electronics technicians found dead on Vintém Hill wearing handmade lead masks and carrying a cryptic note.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Manoel Pereira da Cruz", type="person", verified_role_or_detail="Technician"),
                FactSheetEntity(name="Miguel José Viana", type="person", verified_role_or_detail="Technician"),
                FactSheetEntity(name="Vintém Hill", type="place", verified_role_or_detail="Hill near Niterói, Rio de Janeiro"),
            ],
            key_dates=[
                FactSheetDate(date="August 1966", event="Discovery of both bodies on Vintém Hill"),
            ],
            confirmed_facts=["Both men were found wearing lead eye masks on Vintém Hill in August 1966."],
            disputed_or_unknown=["Cause of death and purpose of the lead masks."],
        ),
        visual_anchors=["Handmade lead eye masks beside a weathered notebook on a misty hillside"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Two Men on Vintém Hill",
                target_words=300,
                purpose="hook_paradox",
                beats=["Discovery on August 20, 1966", "Cryptic note mentioning capsules and masks"],
            ),
        ],
    )
    save_json_model(historical_card, run_dir / "02a_historical_card.json")
    save_json_model(lead_masks_bp, run_dir / "02a_blueprint.json")
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="horror_nosleep_en",
            title="The 1966 Lead Masks Case",
            language="en",
            target_duration_sec=60,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Vintém Hill",
                    narration_text="In August 1966, two technicians were found on Vintém Hill near Rio de Janeiro wearing lead masks.",
                    visual_prompt="Misty hillside in 1966 Brazil",
                    mood="mysterious",
                )
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=60.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    stubborn_llm_payload = {
        "title": "Mystery Masks: 1966 · Rio de Janeiro",
        "title_variants": [
            "Lead Masks Case · 1966 · Rio de Janeiro",
            "Mystery Masks: 1966 · Rio de Janeiro",
            "What Happened on Vintém Hill in 1966?",
        ],
        "thumbnail_eyebrow": "1966 · RIO DE",
        "thumbnail_hook": "Unearthed",
        "thumbnail_anchor_entities": ["Vintém Hill", "Lead Masks"],
        "thumbnail_bg_prompt": "Misty 1966 Brazilian hillside with metallic lead masks on the right 60% of the frame, dark atmospheric shadow on the left, no text",
        "description": "In August 1966 two technicians were found dead wearing lead masks near Rio de Janeiro.",
        "tags": ["lead masks case", "rio de janeiro", "unsolved mystery"],
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(content=stubborn_llm_payload, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=stubborn_llm_payload, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )

    doc_channel = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    result = generate_metadata(
        job_id,
        channel_cfg=doc_channel,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 2
    system_prompt = str(fake_llm.calls[0]["system"])
    assert "The 1966 Lead Masks Case: Rio de Janeiro's Creepiest Unsolved Mystery" in system_prompt
    assert "middle dot" in system_prompt

    assert result.metadata_path.is_file()
    assert len(result.metadata.title_options) == 5
    for title in result.metadata.title_options:
        assert "·" not in title
        assert "•" not in title
        assert len(title) <= 100
    assert result.metadata.title_options[0] == "Mystery Masks: 1966 — Rio de Janeiro"
    assert len({t.casefold() for t in result.metadata.title_options}) == 5

    assert result.metadata.thumbnail_eyebrow == "1966 · RIO DE JANEIRO"
    assert result.metadata.thumbnail_hook is not None
    assert 2 <= len(result.metadata.thumbnail_hook.split()) <= 3
    assert len(result.metadata.thumbnail_hook) <= 20
    assert "1966" not in result.metadata.thumbnail_hook
    assert "rio" not in result.metadata.thumbnail_hook.casefold()
    assert "janeiro" not in result.metadata.thumbnail_hook.casefold()
    assert len(result.metadata.thumbnail_hooks) == 3
    for hook in result.metadata.thumbnail_hooks:
        assert 2 <= len(hook.split()) <= 3
        assert len(hook) <= 20
        assert "1966" not in hook
        assert "rio" not in hook.casefold()
        assert "janeiro" not in hook.casefold()


def test_title_entity_validation_normalizes_possessives_punctuation_and_aliases() -> None:
    """Regresión job 20261223_002: `'1966: Rio's Unsolved Riddle'` y alias de lugares/sujetos compuestos."""
    from src.metadata_gen import normalize_entity_text, validate_title_options

    assert normalize_entity_text("1966: Rio's Unsolved Riddle") == "1966 rio unsolved riddle"
    assert normalize_entity_text("Niterói’s 1966 Case!") == "niteroi 1966 case"

    doc_ch = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    historical_card = HistoricalCard(
        exact_period="1966",
        thumbnail_date_label="1966",
        specific_location="Rio de Janeiro, Brazil",
        verifiable_facts=["Lead masks found in 1966."],
        period_material_vocabulary=["lead masks"],
    )

    # Caso exacto del job 20261223_002: posesivo inglés `'s` y `’s` + alias "Rio" desde "Rio de Janeiro"
    assert (
        validate_title_options(
            [
                "1966: Rio's Unsolved Riddle",
                "1966: Rio’s Unsolved Riddle",
                "The Lead Masks Case of Brazil",
                "What Happened in Niteroi in 1966?",
                "Morro do Vintem: The 1966 Mystery",
            ],
            doc_ch,
            historical_card=historical_card,
            script_title="The Lead Masks Case of Brazil",
        )
        == []
    )

    # Un título completamente genérico sin entidad/alias sigue siendo rechazado
    errs = validate_title_options(
        ["An Unexplained Phenomenon of the Century"],
        doc_ch,
        historical_card=historical_card,
        script_title="The Lead Masks Case of Brazil",
    )
    assert len(errs) == 1
    assert "no menciona el sujeto principal" in errs[0]


def test_partial_title_repair_and_fallback_when_one_of_five_titles_fails(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Si 1 de 5 títulos falla en intento 1 y sigue fallando tras reintento, descarta el inválido y completa con fallback."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261223_002"
    run_dir = runs_dir / job_id
    init_db(db_path)

    historical_card = HistoricalCard(
        exact_period="1966",
        thumbnail_date_label="1966",
        specific_location="Rio de Janeiro, Brazil",
        verifiable_facts=[
            "Two technicians were found dead wearing handmade lead masks in August 1966 near Rio de Janeiro."
        ],
        period_material_vocabulary=["lead masks", "raincoats"],
    )
    bp = ScriptBlueprint(
        working_topic="The Lead Masks Case of Brazil",
        era_and_setting="Rio de Janeiro, Brazil, 1966",
        core_angle="Two Brazilian technicians found dead on Morro do Vintem wearing lead masks.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Rio de Janeiro", type="place", verified_role_or_detail="Location of the 1966 case"),
                FactSheetEntity(name="Lead Masks Case", type="event", verified_role_or_detail="1966 mystery on Morro do Vintem"),
            ],
            key_dates=[FactSheetDate(date="1966", event="Discovery of the lead masks case")],
            confirmed_facts=["Two bodies found wearing lead masks in 1966."],
            disputed_or_unknown=["Exact cause of death."],
        ),
        visual_anchors=["Handmade lead eye masks on a hillside near Rio de Janeiro"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Discovery on the Hill",
                target_words=300,
                purpose="hook_paradox",
                beats=["Discovery in August 1966"],
            )
        ],
    )
    save_json_model(historical_card, run_dir / "02a_historical_card.json")
    save_json_model(bp, run_dir / "02a_blueprint.json")
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id="horror_nosleep_en",
            title="The Lead Masks Case of Brazil",
            language="en",
            target_duration_sec=60,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Discovery",
                    narration_text="In August 1966 two men were found wearing lead masks near Rio de Janeiro.",
                    visual_prompt="Hillside in 1966 Brazil",
                    mood="mysterious",
                )
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=60.0,
            lufs_measured=-15.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    # 4 títulos válidos + 1 título inválido (#5 genérico sin sujeto) y hook de 5 palabras
    payload_one_bad_title = {
        "title": "The 1966 Lead Masks Case: What Happened in Rio?",
        "title_variants": [
            "Lead Masks of Brazil: The Unsolved 1966 Investigation",
            "Why Were Two Men Wearing Lead Masks in Rio de Janeiro?",
            "1966: Rio's Unsolved Riddle",
            "An Unexplained Phenomenon of the Century",  # Inválido: sin entidad/sujeto
        ],
        "thumbnail_eyebrow": "1966 · RIO DE JANEIRO",
        "thumbnail_hook": "THE STRANGE CASE OF BRAZIL",  # Inválido: 5 palabras
        "thumbnail_anchor_entities": ["Rio de Janeiro", "Lead Masks"],
        "thumbnail_bg_prompt": "Misty 1966 Brazilian hillside with lead masks on the right, dark shadow on the left, no text",
        "description": "In 1966 two men were found wearing lead masks near Rio de Janeiro.",
        "tags": ["lead masks", "rio de janeiro", "unsolved mystery"],
    }
    fake_llm = FakeLLM(
        [
            LLMResponse(content=payload_one_bad_title, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=payload_one_bad_title, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )

    doc_channel = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    with caplog.at_level("WARNING"):
        result = generate_metadata(
            job_id,
            channel_cfg=doc_channel,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm,
        )

    # 1. El prompt inicial y el de reintento exigen explícitamente 2-4 palabras en MAYÚSCULAS con ejemplos válidos e inválidos
    system_prompt = str(fake_llm.calls[0]["system"])
    for expected in ("TWO DEAD MEN", "THE LEAD MASKS", "1966 RIO MYSTERY", "Unearthed", "THE STRANGE CASE OF BRAZIL"):
        assert expected in system_prompt

    assert len(fake_llm.calls) == 2
    retry_prompt = str(fake_llm.calls[1]["prompt"])
    assert "REPARACIÓN PARCIAL DE TÍTULOS" in retry_prompt
    assert "An Unexplained Phenomenon of the Century" in retry_prompt
    assert "Entidades/lugares permitidos" in retry_prompt
    assert "Rio de Janeiro" in retry_prompt
    for expected in ("TWO DEAD MEN", "THE LEAD MASKS", "1966 RIO MYSTERY", "Unearthed", "THE STRANGE CASE OF BRAZIL"):
        assert expected in retry_prompt

    # 2. No abortó: conservó los 4 títulos válidos (incluido "1966: Rio's Unsolved Riddle"),
    #    descartó el inválido y completó el 5.º con plantilla limpia sin `·`, logueando WARNING.
    assert result.metadata_path.is_file()
    assert len(result.metadata.title_options) == 5
    assert "1966: Rio's Unsolved Riddle" in result.metadata.title_options
    assert "An Unexplained Phenomenon of the Century" not in result.metadata.title_options
    for title in result.metadata.title_options:
        assert "·" not in title
        assert "•" not in title
    assert len({t.casefold() for t in result.metadata.title_options}) == 5
    assert any("descartado(s) tras reintento" in rec.message for rec in caplog.records)

    # 3. `thumbnail_hook` de 5 palabras cayó en fallback limpio de 2 a 4 palabras
    assert result.metadata.thumbnail_hook is not None
    assert 2 <= len(result.metadata.thumbnail_hook.split()) <= 4


def _bronze_age_story_bible() -> StoryBible:
    return StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location="Aegean Sea, Eastern Mediterranean",
        canonical_timeframe="1250-1150 BC",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1250 BC", event="Mycenaean palaces fortify citadels."),
            StoryBibleTimelineEntry(date="1177 BC", event="Sea Peoples clash with Egypt."),
        ],
        canonical_entities=["Aegean Sea", "Cyprus", "Mycenae", "Hittite Empire"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Collapse of the Aegean Palaces",
                narrative_focus="The sudden fall of Bronze Age kingdoms.",
                time_window="1250 BC-1150 BC",
            ),
        ],
    )


def test_eyebrow_word_counter_ignores_typographic_separators() -> None:
    """El contador de palabras ignora separadores tipográficos (`·`, `|`, `-`, `—`, `/`)."""
    assert count_eyebrow_words("Late Bronze Age · 13th Century BC") == 6
    assert count_eyebrow_words("1250 BC · AEGEAN") == 3
    assert count_eyebrow_words("1250 BC | AEGEAN") == 3
    assert count_eyebrow_words("1250 BC - AEGEAN") == 3
    assert count_eyebrow_words("1250 BC — AEGEAN") == 3
    assert count_eyebrow_words("1250 BC / AEGEAN") == 3
    assert count_eyebrow_words("1250 BC · AEGEAN SEA") == 4
    assert count_eyebrow_words("AEGEAN") == 1
    assert count_eyebrow_words(" · | - — / ") == 0


def test_validate_and_compact_eyebrow_six_words_one_word_and_valid_four_words() -> None:
    """Cubre 'Late Bronze Age · 13th Century BC' (6 palabras), 1 palabra y 4 palabras válidas."""
    channel = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    story_bible = _bronze_age_story_bible()

    # 1. Caso de 6 palabras: 'Late Bronze Age · 13th Century BC'
    errs_six = validate_thumbnail_eyebrow("Late Bronze Age · 13th Century BC", channel)
    assert errs_six
    assert any("recibido: 6" in e and "sobran 1 palabra(s)" in e for e in errs_six)

    compacted_six = compact_thumbnail_eyebrow(
        "Late Bronze Age · 13th Century BC",
        story_bible=story_bible,
    )
    assert compacted_six == "Bronze Age · 13th BC"
    assert count_eyebrow_words(compacted_six) == 4
    assert validate_thumbnail_eyebrow(compacted_six, channel) == []

    # 1b. Caso donde tras quitar relleno aún excede 5 palabras -> recorta cada lado de `·` a máx. 2 palabras
    compacted_long_middot = compact_thumbnail_eyebrow(
        "Ancient Mediterranean Bronze Collapse · Eastern Aegean Sea Empire",
        story_bible=story_bible,
    )
    assert count_eyebrow_words(compacted_long_middot) <= 4
    assert "·" in compacted_long_middot
    assert validate_thumbnail_eyebrow(compacted_long_middot, channel) == []

    # 2. Caso de 1 palabra: 'AEGEAN' -> rechazado con faltan 1 palabra(s) y reconstruido desde Story Bible (2-4 palabras)
    errs_one = validate_thumbnail_eyebrow("AEGEAN", channel)
    assert errs_one
    assert any("recibido: 1" in e and "faltan 1 palabra(s)" in e for e in errs_one)

    compacted_one = compact_thumbnail_eyebrow("AEGEAN", story_bible=story_bible)
    assert compacted_one == "1250 BC · AEGEAN SEA"
    assert 2 <= count_eyebrow_words(compacted_one) <= 4
    assert validate_thumbnail_eyebrow(compacted_one, channel) == []

    # 3. Caso válido de 4 palabras: '1250 BC · AEGEAN SEA' -> pasa intacto
    assert validate_thumbnail_eyebrow("1250 BC · AEGEAN SEA", channel) == []
    assert compact_thumbnail_eyebrow("1250 BC · AEGEAN SEA", story_bible=story_bible) == "1250 BC · AEGEAN SEA"
    assert build_story_bible_eyebrow(story_bible) == "1250 BC · AEGEAN SEA"


def test_generate_metadata_guided_retry_and_deterministic_eyebrow_fallback_no_abort(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Si `thumbnail_eyebrow` excede 5 palabras o tiene 1 palabra tras reintento, compacta/reconstruye con WARNING sin abortar."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    init_db(db_path)
    doc_channel = _sample_channel().model_copy(update={"channel_mode": "archive_documentary"})
    story_bible = _bronze_age_story_bible()

    def _seed_job(job_id: str) -> None:
        run_dir = runs_dir / job_id
        save_json_model(story_bible, run_dir / "02a_story_bible.json")
        save_json_model(
            ScriptDocument(
                job_id=job_id,
                channel_id=doc_channel.channel_id,
                title="The Late Bronze Age Collapse in the Aegean",
                language="en",
                target_duration_sec=60,
                scenes=[
                    Scene(
                        scene_id=1,
                        chapter_title="Palaces in Flames",
                        narration_text="Around 1250 BC, kingdoms across the Aegean Sea and Cyprus began to collapse.",
                        visual_prompt="Bronze Age Aegean citadel at dusk",
                        mood="mysterious",
                    )
                ],
            ),
            run_dir / "02_script.json",
        )
        save_json_model(
            AudioManifest(
                voice_clean_path="v.wav",
                master_audio_path="m.wav",
                duration_sec=60.0,
                lufs_measured=-15.0,
                scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
            ),
            run_dir / "03_audio_manifest.json",
        )

    base_payload = {
        "title": "Why Did the Aegean Bronze Age Collapse Overnight?",
        "title_variants": [
            "The Late Bronze Age Collapse: How Aegean Kingdoms Fell",
            "What Destroyed the Mycenaean Palaces Around 1250 BC?",
            "1250 BC: The Silent Fall of the Aegean Sea",
            "The Collapse of the Bronze Age",
        ],
        "thumbnail_eyebrow": "Late Bronze Age · 13th Century BC",
        "thumbnail_hook": "EMPIRES VANISHED",
        "thumbnail_anchor_entities": ["Aegean", "Bronze Age"],
        "thumbnail_bg_prompt": "Ancient Bronze Age Aegean palace on coastal cliff at dusk on the right, dark shadow on the left, no text",
        "description": "Around 1250 BC, civilizations across the Aegean Sea collapsed in a single generation.",
        "tags": ["bronze age collapse", "aegean", "ancient history"],
    }

    # Caso A: 6 palabras persistentes tras reintento -> reintento guiado + compactación determinista + WARNING (NO aborta)
    _seed_job("20261229_eyebrow_6w")
    fake_llm_6w = FakeLLM(
        [
            LLMResponse(content=base_payload, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=base_payload, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )
    with caplog.at_level("WARNING"):
        res_6w = generate_metadata(
            "20261229_eyebrow_6w",
            channel_cfg=doc_channel,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm_6w,
        )

    assert len(fake_llm_6w.calls) == 2
    system_prompt = str(fake_llm_6w.calls[0]["system"])
    assert "1250 BC · AEGEAN" in system_prompt
    assert "BRONZE AGE · CYPRUS" in system_prompt

    retry_prompt = str(fake_llm_6w.calls[1]["prompt"])
    assert "Late Bronze Age · 13th Century BC" in retry_prompt
    assert "sobran 1 palabra(s)" in retry_prompt
    assert "reescribí SOLO estos campos" in retry_prompt

    assert res_6w.metadata.thumbnail_eyebrow == "Bronze Age · 13th BC"
    assert 2 <= count_eyebrow_words(res_6w.metadata.thumbnail_eyebrow or "") <= 5
    assert any("Compactando/sanitizando `thumbnail_eyebrow`" in rec.message for rec in caplog.records)

    # Caso B: 1 palabra persistente tras reintento -> reintento guiado + fallback Story Bible + WARNING (NO aborta)
    caplog.clear()
    _seed_job("20261229_eyebrow_1w")
    payload_1w = {**base_payload, "thumbnail_eyebrow": "AEGEAN"}
    fake_llm_1w = FakeLLM(
        [
            LLMResponse(content=payload_1w, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=payload_1w, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )
    with caplog.at_level("WARNING"):
        res_1w = generate_metadata(
            "20261229_eyebrow_1w",
            channel_cfg=doc_channel,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=fake_llm_1w,
        )

    assert len(fake_llm_1w.calls) == 2
    retry_prompt_1w = str(fake_llm_1w.calls[1]["prompt"])
    assert "'AEGEAN'" in retry_prompt_1w
    assert "faltan 1 palabra(s)" in retry_prompt_1w
    assert res_1w.metadata.thumbnail_eyebrow == "1250 BC · AEGEAN SEA"
    assert 2 <= count_eyebrow_words(res_1w.metadata.thumbnail_eyebrow or "") <= 4
    assert any("Compactando/sanitizando `thumbnail_eyebrow`" in rec.message for rec in caplog.records)

    # Caso C: eyebrow válido de 4 palabras -> pasa en intento 1 sin reintento ni fallback
    _seed_job("20261229_eyebrow_4w")
    payload_4w = {**base_payload, "thumbnail_eyebrow": "1250 BC · AEGEAN SEA"}
    fake_llm_4w = FakeLLM(
        [
            LLMResponse(content=payload_4w, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )
    res_4w = generate_metadata(
        "20261229_eyebrow_4w",
        channel_cfg=doc_channel,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm_4w,
    )
    assert len(fake_llm_4w.calls) == 1
    assert res_4w.metadata.thumbnail_eyebrow == "1250 BC · AEGEAN SEA"


def _sleep_appalachia_channel() -> ChannelConfig:
    return _sample_channel().model_copy(
        update={
            "channel_id": "scifi_hfy_en",
            "name": "Bedtime History",
            "channel_mode": "sleep_history",
            "niche": "relaxing_bedtime_history_for_sleep",
            "packaging": PackagingConfig(
                thumbnail_template="templates/thumbnails/sleep_history.html",
                brand_colors=["#0C1220", "#EAB308", "#F1F5F9"],
                default_tags=["bedtime history", "history for sleep"],
            ),
        }
    )


def _sleep_appalachia_blueprint() -> ScriptBlueprint:
    return ScriptBlueprint(
        working_topic="A Rainy Night Carriage Ride in the 1850s Appalachians",
        era_and_setting="1850s Appalachia, Blue Ridge Mountains",
        core_angle="A slow lantern-lit carriage journey along a muddy mountain road in 1850s Appalachia.",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(
            entities=[
                FactSheetEntity(name="Appalachians", type="place", verified_role_or_detail="Mountain range in eastern North America"),
                FactSheetEntity(name="Appalachia", type="place", verified_role_or_detail="1850s mountain region"),
                FactSheetEntity(name="Blue Ridge", type="place", verified_role_or_detail="Mountain ridge and forest road"),
            ],
            key_dates=[
                FactSheetDate(date="1850s", event="Horse-drawn carriage travel across mountain turnpikes"),
            ],
            confirmed_facts=["Travelers relied on wooden carriages and oil lanterns along mountain turnpikes in the 1850s."],
            disputed_or_unknown=[],
        ),
        visual_anchors=["Lantern-lit wooden carriage on a misty 1850s mountain road at night"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Rain on the Mountain Road",
                target_words=300,
                purpose="setting_scene",
                beats=["Steady rain on the wooden carriage roof", "Warm oil lantern glowing in the dusk"],
            ),
        ],
    )


def test_sleep_history_title_eyebrow_hook_and_description_validators() -> None:
    """Valida reglas deterministas específicas de Sleep History (títulos, anti-duplicación, eyebrow y descripción)."""
    from src.metadata_gen import validate_sleep_description, validate_title_options

    sleep_ch = _sleep_appalachia_channel()
    bp = _sleep_appalachia_blueprint()
    hc = HistoricalCard(
        exact_period="1850s",
        thumbnail_date_label="1850S",
        specific_location="Appalachia, Blue Ridge Mountains",
        verifiable_facts=["Horse-drawn carriages carried mail and travelers through 1850s Appalachia."],
        period_material_vocabulary=["oil lantern", "wooden carriage", "wool cloak"],
        anachronisms_to_avoid=["automobile", "highway"],
    )

    # 1. Títulos válidos (48–68 chars, inglés idiomático, sin anacronismos ni clickbait, sufijos Sleep/Bedtime History)
    valid_titles = [
        "A Rainy Night in the 1850s Appalachians | Sleep History",
        "A Slow Carriage Ride Through 1850s Appalachia | Bedtime History",
        "Lantern Light Along the 1850s Appalachian Road | Sleep History",
        "Evening Rain Over Quiet 1850s Appalachia | Bedtime History",
        "A Quiet Mountain Journey in 1850s Appalachia | Sleep History",
    ]
    assert validate_title_options(valid_titles, sleep_ch, blueprint=bp, historical_card=hc) == []

    # 2. Adjetivo suelto no idiomático ("in the 1850s Appalachian") -> rechazado
    errs_adj = validate_title_options(
        ["A Rainy Night in the 1850s Appalachian | Sleep History"],
        sleep_ch,
        blueprint=bp,
        historical_card=hc,
    )
    assert any("no idiomático" in e for e in errs_adj)

    # 3. Término anacrónico pre-automóvil ("Drive") -> rechazado
    errs_drive = validate_title_options(
        ["A Rainy Night Drive in 1850s Appalachia | Sleep History"],
        sleep_ch,
        blueprint=bp,
        historical_card=hc,
    )
    assert any("anacrónico" in e for e in errs_drive)

    # 4. Palabras de suspenso/clickbait ("Mystery", "Secret", "Shocking", "Dark Truth") -> rechazadas
    for bad_title in (
        "The Quiet Mystery of 1850s Appalachia Roads | Sleep History",
        "A Hidden Secret in the 1850s Appalachians | Sleep History",
        "The Shocking Night in 1850s Appalachia | Bedtime History",
        "The Dark Truth of the 1850s Appalachians | Sleep History",
    ):
        errs_cb = validate_title_options([bad_title], sleep_ch, blueprint=bp, historical_card=hc)
        assert any("suspenso/clickbait" in e for e in errs_cb), f"Debía rechazar {bad_title!r}"

    # 5. Longitud fuera de 48–68 caracteres -> rechazada
    errs_short = validate_title_options(
        ["1850s Appalachia Night | Sleep History"],
        sleep_ch,
        blueprint=bp,
        historical_card=hc,
    )
    assert any("48 y 68" in e for e in errs_short)
    errs_long = validate_title_options(
        ["A Very Long Rainy Midnight Wooden Carriage Journey Through 1850s Appalachia | Sleep History"],
        sleep_ch,
        blueprint=bp,
        historical_card=hc,
    )
    assert any("48 y 68" in e for e in errs_long)

    # 6. Eyebrow móvil en Sleep History: máximo 2–3 palabras
    assert validate_thumbnail_eyebrow("1850S · APPALACHIA", sleep_ch, historical_card=hc) == []
    errs_eyebrow = validate_thumbnail_eyebrow("LATE 1850S · APPALACHIAN MOUNTAINS", sleep_ch, historical_card=hc)
    assert any("2 y 3 palabras" in e for e in errs_eyebrow)

    # 7. Hook anti-duplicación título vs miniatura + sin guiones compuestos + 2–3 palabras
    title_1 = "A Rainy Night in the 1850s Appalachians | Sleep History"
    for valid_hook in ("MIDNIGHT CARRIAGE", "THE RAINY ROAD", "BY LANTERN LIGHT"):
        assert (
            validate_thumbnail_hook(
                valid_hook,
                anchor_entities=["Appalachia"],
                blueprint=bp,
                historical_card=hc,
                title=title_1,
                channel_mode="sleep_history",
            )
            == []
        )

    errs_dup_1 = validate_thumbnail_hook(
        "A RAINY NIGHT",
        anchor_entities=["Appalachia"],
        blueprint=bp,
        historical_card=hc,
        title=title_1,
        channel_mode="sleep_history",
    )
    assert any("repite las primeras" in e for e in errs_dup_1)

    errs_dup_2 = validate_thumbnail_hook(
        "RAINY NIGHT",
        anchor_entities=["Appalachia"],
        blueprint=bp,
        historical_card=hc,
        title=title_1,
        channel_mode="sleep_history",
    )
    assert any("repite las primeras" in e for e in errs_dup_2)

    errs_hyphen = validate_thumbnail_hook(
        "RAIN-SLICKED ROAD",
        anchor_entities=["Appalachia"],
        blueprint=bp,
        historical_card=hc,
        title=title_1,
        channel_mode="sleep_history",
    )
    assert any("guiones compuestos" in e for e in errs_hyphen)

    errs_4w_hook = validate_thumbnail_hook(
        "SOFT RAIN ON ROAD",
        anchor_entities=["Appalachia"],
        blueprint=bp,
        historical_card=hc,
        title=title_1,
        channel_mode="sleep_history",
    )
    assert any("2 y 3 palabras" in e for e in errs_4w_hook)

    # 8. Descripción: locomoción contradictoria y 2–3 oraciones calmas
    good_desc = (
        "Rain taps softly against the wooden roof of a slow carriage winding through the 1850s Appalachians. "
        "Warm oil lantern light spills across the muddy turnpike as distant pines sway in the cool evening air.\n\n"
        "#SleepHistory #BedtimeHistory #Appalachia"
    )
    assert validate_sleep_description(good_desc, sleep_ch, is_pre_automobile=True) == []

    bad_loco_desc = (
        "Drive a carriage down the dark mountain trail while wet gravel crunches underfoot. "
        "Settle into the quiet rhythm of the evening rain."
    )
    errs_loco = validate_sleep_description(bad_loco_desc, sleep_ch, is_pre_automobile=True)
    assert any("locomoción contradictoria" in e for e in errs_loco)

    bad_count_desc = "Rain taps softly against the wooden carriage roof."
    errs_count = validate_sleep_description(bad_count_desc, sleep_ch, is_pre_automobile=True)
    assert any("2 y 3 oraciones" in e for e in errs_count)


def test_generate_metadata_sleep_history_uses_dedicated_prompt_and_retries_cleanly(tmp_path: Path) -> None:
    """`generate_metadata` en `sleep_history` usa `04_package_metadata_sleep.md` y reintenta ante violaciones."""
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test.db"
    job_id = "20261229_sleep_appalachia"
    run_dir = runs_dir / job_id
    init_db(db_path)

    sleep_ch = _sleep_appalachia_channel()
    bp = _sleep_appalachia_blueprint()
    hc = HistoricalCard(
        exact_period="1850s",
        thumbnail_date_label="1850S",
        specific_location="Appalachia, Blue Ridge Mountains",
        verifiable_facts=["Horse-drawn carriages carried travelers through 1850s Appalachia."],
        period_material_vocabulary=["oil lantern", "wooden carriage"],
        anachronisms_to_avoid=["automobile"],
    )
    save_json_model(bp, run_dir / "02a_blueprint.json")
    save_json_model(hc, run_dir / "02a_historical_card.json")
    save_json_model(
        ScriptDocument(
            job_id=job_id,
            channel_id=sleep_ch.channel_id,
            title="A Rainy Night in the 1850s Appalachians",
            language="en",
            target_duration_sec=60,
            scenes=[
                Scene(
                    scene_id=1,
                    chapter_title="Rain on the Mountain Road",
                    narration_text="Steady rain taps against the roof of the wooden carriage in 1850s Appalachia.",
                    visual_prompt="Lantern-lit carriage on a rainy 1850s mountain road",
                    mood="calm",
                )
            ],
        ),
        run_dir / "02_script.json",
    )
    save_json_model(
        AudioManifest(
            voice_clean_path="v.wav",
            master_audio_path="m.wav",
            duration_sec=60.0,
            lufs_measured=-16.0,
            scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=60_000)],
        ),
        run_dir / "03_audio_manifest.json",
    )

    bad_sleep_attempt = {
        "title": "A Rainy Night Drive in the 1850s Appalachian | Sleep History",
        "title_variants": [
            "The Secret Mystery of 1850s Appalachia | Sleep History",
            "Lantern Light Along the 1850s Appalachian Road | Sleep History",
            "Evening Rain Over Quiet 1850s Appalachia | Bedtime History",
            "A Quiet Mountain Journey in 1850s Appalachia | Sleep History",
        ],
        "thumbnail_eyebrow": "LATE 1850S · APPALACHIAN MOUNTAINS",
        "thumbnail_hook": "A RAINY NIGHT",
        "thumbnail_anchor_entities": ["Appalachia"],
        "thumbnail_bg_prompt": "Warm lantern-lit 1850s wooden carriage on a rainy mountain road on the right 60% of the frame, dark atmospheric shadow on the left, no text",
        "description": "Drive a carriage through the rain as mud squelches underfoot.",
        "tags": ["sleep history", "1850s appalachia", "rainy night"],
    }
    good_sleep_attempt = {
        "title": "A Rainy Night in the 1850s Appalachians | Sleep History",
        "title_variants": [
            "A Slow Carriage Ride Through 1850s Appalachia | Bedtime History",
            "Lantern Light Along the 1850s Appalachian Road | Sleep History",
            "Evening Rain Over Quiet 1850s Appalachia | Bedtime History",
            "A Quiet Mountain Journey in 1850s Appalachia | Sleep History",
        ],
        "thumbnail_eyebrow": "1850S · APPALACHIA",
        "thumbnail_hook": "MIDNIGHT CARRIAGE",
        "thumbnail_anchor_entities": ["Appalachia"],
        "thumbnail_bg_prompt": "Warm lantern-lit 1850s wooden carriage on a rainy mountain road on the right 60% of the frame, dark atmospheric shadow on the left, no text",
        "description": (
            "Rain taps steadily against the wooden roof of a slow carriage winding through the 1850s Appalachians. "
            "Soft lantern light pools along the misty turnpike while distant pine trees rustle in the cool night air.\n\n"
            "#SleepHistory #BedtimeHistory #Appalachia"
        ),
        "tags": ["sleep history", "1850s appalachia", "rainy night"],
    }

    fake_llm = FakeLLM(
        [
            LLMResponse(content=bad_sleep_attempt, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
            LLMResponse(content=good_sleep_attempt, input_tokens=200, output_tokens=100, model="local", estimated_cost_usd=0.0),  # type: ignore[arg-type]
        ]
    )

    result = generate_metadata(
        job_id,
        channel_cfg=sleep_ch,
        runs_dir=runs_dir,
        prompts_dir=PROMPTS_DIR,
        db_path=db_path,
        llm=fake_llm,
    )

    assert len(fake_llm.calls) == 2
    system_prompt = str(fake_llm.calls[0]["system"])
    assert "A Rainy Night in the 1850s Appalachians | Sleep History" in system_prompt
    assert "MIDNIGHT CARRIAGE" in system_prompt
    assert "TWO DEAD MEN" not in system_prompt

    retry_prompt = str(fake_llm.calls[1]["prompt"])
    assert "REGLAS ESTRICTAS PARA SLEEP HISTORY" in retry_prompt
    assert "no idiomático" in retry_prompt
    assert "anacrónico" in retry_prompt
    assert "suspenso/clickbait" in retry_prompt
    assert "repite las primeras" in retry_prompt
    assert "locomoción contradictoria" in retry_prompt

    assert result.metadata.title_options[0] == "A Rainy Night in the 1850s Appalachians | Sleep History"
    assert result.metadata.title_options[1] == "A Slow Carriage Ride Through 1850s Appalachia | Bedtime History"
    assert result.metadata.thumbnail_eyebrow == "1850S · APPALACHIA"
    assert result.metadata.thumbnail_hook == "MIDNIGHT CARRIAGE"
    assert "00:00 Rain on the Mountain Road" in result.metadata.description





