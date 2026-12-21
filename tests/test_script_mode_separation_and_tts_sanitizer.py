"""Tests unitarios de separación estricta de modos, fact_sheet previo y sanitización TTS."""

from __future__ import annotations

import importlib
import math
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from src.models import (
    AudioConfig,
    BlockWriterOutput,
    BlueprintBlock,
    ChannelConfig,
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    GeneratedBlockRecord,
    HistoricalCard,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    ScriptQAReport,
    SourceConfig,
    TimestampsDocument,
    TTSConfig,
    VisualConfig,
    WordTimestamp,
    load_json_model,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.providers.tts import TTS_CHANNELS, TTS_SAMPLE_RATE, TTSProvider
from src.script_guards import (
    PerspectiveViolationError,
    detect_character_name_collision,
    detect_invented_dialogue,
    detect_second_person_perspective,
    detect_sleep_alert_words,
    detect_sleep_archetype_leakage,
    detect_sleep_fast_dialogue,
    detect_sleep_perspective_shift,
    normalize_channel_mode,
    validate_script_for_audio,
)
from src.tts_text_normalizer import normalize_text_for_tts, sanitize_text_for_tts

stage_script = importlib.import_module("src.stages.01_script")
stage_audio = importlib.import_module("src.stages.02_audio")

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "prompts"


class _FakeLLM(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: type | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append({"system": system, "prompt": prompt, "json_schema": json_schema})
        return self._responses.pop(0)


class _RecordingTTS(TTSProvider):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
        self.calls.append(text)
        path = Path(output_wav)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = bytearray()
        for i in range(int(TTS_SAMPLE_RATE * 0.2)):
            val = int(8000 * math.sin(2.0 * math.pi * 440.0 * i / TTS_SAMPLE_RATE))
            frames.extend(struct.pack("<h", val))
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(TTS_CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(TTS_SAMPLE_RATE)
            wf.writeframes(bytes(frames))
        return 0.2


def _fake_aligner(voice_clean_path: Path, language: str, *, test_mode: bool = False, output_json: Path | None = None):
    doc = TimestampsDocument(
        language=language,
        words=[
            WordTimestamp(word="The", start_ms=0, end_ms=80, probability=0.99),
            WordTimestamp(word="vessel", start_ms=90, end_ms=190, probability=0.98),
        ],
    )
    if output_json is not None:
        save_json_model(doc, output_json)
    return doc


def _make_channel(channel_mode: str) -> ChannelConfig:
    return ChannelConfig(
        channel_id="uncharted_test" if channel_mode == "archive_documentary" else "bedtime_test",
        name="Uncharted Archive" if channel_mode == "archive_documentary" else "Bedtime History",
        channel_mode=channel_mode,  # type: ignore[arg-type]
        language="en",
        niche="historical_mysteries" if channel_mode == "archive_documentary" else "sleep_history",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai", model="mock", temperature=0.5),
        tts=TTSConfig(provider="kokoro", voice="am_adam", speed=0.95),
        audio=AudioConfig(ambient_track=None, target_lufs=-16.0),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720", enable_doc_overlays=False),
        packaging=PackagingConfig(thumbnail_template="tpl.html", brand_colors=["#111111"]),
    )


# ---------------------------------------------------------------------------
# 1. Prompts aislados por modo y aliases
# ---------------------------------------------------------------------------


def test_mode_specific_prompts_exist_and_are_strictly_isolated() -> None:
    archive_writer = (PROMPTS_DIR / "01b_block_writer_archive.md").read_text(encoding="utf-8")
    sleep_writer = (PROMPTS_DIR / "01b_block_writer_sleep.md").read_text(encoding="utf-8")
    archive_fs = (PROMPTS_DIR / "01_fact_sheet_archive.md").read_text(encoding="utf-8")

    assert "TERCERA PERSONA OBJETIVA Y CRONOLÓGICA" in archive_writer
    assert "sleep_history" not in archive_writer.lower()
    assert "legend_or_unconfirmed" in archive_fs
    assert "verified_quotes" in archive_fs

    assert "PRIMERA ORACIÓN" in sleep_writer
    assert "thick with anticipation" in sleep_writer
    assert "archive_documentary" not in sleep_writer.lower()

    assert normalize_channel_mode("uncharted_archive") == "archive_documentary"
    assert normalize_channel_mode("bedtime_stories") == "sleep_history"


# ---------------------------------------------------------------------------
# 2. Separación de modos: Uncharted Archive (documental objetivo)
# ---------------------------------------------------------------------------


def test_archive_documentary_rejects_second_person_watchman_and_invented_dialogue() -> None:
    bad_block = GeneratedBlockRecord(
        block_index=1,
        title="Opening",
        purpose="hook_paradox",
        narration_text=(
            "You stand on the cold pier and you ponder the missing brigantine. "
            "Nearby, the watchman with a lantern looked toward the fog. "
            '"Nothing good comes from these waters," he whispered.'
        ),
        updated_rolling_summary="Opening scene.",
        updated_active_props_and_setting="Harbor pier.",
        new_facts_or_names_introduced=[],
    )
    issues = stage_script.run_deterministic_qa(
        [bad_block],
        channel_mode="archive_documentary",
        verified_quotes=["We are holding our own."],
    )
    quotes = [i.quote.lower() for i in issues]
    assert any("you" in q for q in quotes)
    assert any("watchman with a lantern" in q for q in quotes)
    assert any("whispered" in q for q in quotes)


def test_archive_documentary_allows_verified_quote_and_objective_third_person() -> None:
    good_block = GeneratedBlockRecord(
        block_index=1,
        title="Last Transmission",
        purpose="turning_point",
        narration_text=(
            "At 7:10 p.m. on November 10, 1975, Captain Ernest McSorley radioed the Arthur M. Anderson. "
            'When asked how the vessel was faring, he replied, "We are holding our own." '
            "No official record confirms what caused the hull failure minutes later."
        ),
        updated_rolling_summary="Final radio transmission logged.",
        updated_active_props_and_setting="Lake Superior, November 10, 1975.",
        new_facts_or_names_introduced=["Ernest McSorley", "Arthur M. Anderson"],
    )
    assert detect_second_person_perspective(good_block.narration_text) == []
    assert detect_sleep_archetype_leakage(good_block.narration_text) == []
    assert detect_invented_dialogue(
        good_block.narration_text,
        verified_quotes=["We are holding our own."],
    ) == []
    issues = stage_script.run_deterministic_qa(
        [good_block],
        channel_mode="archive_documentary",
        verified_quotes=["We are holding our own."],
    )
    assert issues == []


def test_archive_documentary_persists_fact_sheet_and_uses_archive_prompts(tmp_path: Path) -> None:
    channel_cfg = _make_channel("archive_documentary")
    card = HistoricalCard(
        exact_period="December 1872",
        thumbnail_date_label="1872",
        specific_location="Azores, North Atlantic Ocean",
        verifiable_facts=[
            "The brigantine Mary Celeste was found adrift on December 4, 1872.",
            "The Dei Gratia crew boarded the vessel and found the cargo intact.",
        ],
        period_material_vocabulary=["sextant", "chronometer", "canvas sails", "wooden hull"],
        anachronisms_to_avoid=["radar", "plastic"],
        real_entities=[
            FactSheetEntity(name="Mary Celeste", type="ship", verified_role_or_detail="Merchant brigantine"),
            FactSheetEntity(name="Benjamin Briggs", type="person", verified_role_or_detail="Captain of the Mary Celeste"),
        ],
        key_dates=[FactSheetDate(date="December 4, 1872", event="Dei Gratia sights Mary Celeste adrift")],
        verified_quotes=["Not a soul was on board."],
        legend_or_unconfirmed=["Popular legends claim warm cups of tea were left on the table; no official record confirms this."],
    )
    blueprint = ScriptBlueprint(
        working_topic="The Mary Celeste Disappearance",
        era_and_setting="December 1872, Azores, North Atlantic Ocean",
        environment="open_water",
        core_angle="Chronological examination of the Mary Celeste discovery.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(
            entities=[FactSheetEntity(name="Mary Celeste", type="ship", verified_role_or_detail="Merchant brigantine")],
            key_dates=[FactSheetDate(date="December 4, 1872", event="Vessel discovered adrift")],
            confirmed_facts=["Mary Celeste was found adrift near the Azores."],
            disputed_or_unknown=["Cause of abandonment remains unconfirmed."],
        ),
        visual_anchors=["Wooden brigantine drifting on gray Atlantic swells"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Discovery at Sea",
                target_words=100,
                purpose="hook_paradox",
                beats=["Dei Gratia sights Mary Celeste near the Azores under Benjamin Briggs's command."],
                do_not_reveal_yet=[],
            )
        ],
    )
    block_out = BlockWriterOutput(
        narration_text=(
            "## Chapter 1: Discovery\n"
            "1. On December 4, 1872, the crew of the Dei Gratia sighted the Mary Celeste drifting near the Azores. [pause] "
            "Captain Benjamin Briggs and his crew were gone, and no official record confirms the legend of warm tea on the cabin table."
        ),
        updated_rolling_summary="Mary Celeste sighted adrift on December 4, 1872.",
        updated_active_props_and_setting="Azores, Atlantic Ocean, December 1872.",
        new_facts_or_names_introduced=["Mary Celeste", "Benjamin Briggs", "December 4, 1872"],
    )
    qa_pass = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
    fake_llm = _FakeLLM(
        [
            LLMResponse(content=card, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=blueprint, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=block_out, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            LLMResponse(content=qa_pass, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
            # QA blocker por `## Chapter 1` / `[pause]` disparará 1 regeneración + 1 QA final
            LLMResponse(
                content=block_out.model_copy(
                    update={
                        "narration_text": (
                            "On December 4, 1872, the crew of the Dei Gratia sighted the Mary Celeste drifting near the Azores. "
                            "Captain Benjamin Briggs and his crew were gone, and no official record confirms the legend of warm tea on the cabin table."
                        )
                    }
                ),
                input_tokens=10,
                output_tokens=10,
                model="mock",
                estimated_cost_usd=0.0,
            ),
            LLMResponse(content=qa_pass, input_tokens=10, output_tokens=10, model="mock", estimated_cost_usd=0.0),
        ]
    )

    res = stage_script.run_script_stage(
        channel_cfg,
        job_id="20261221_test_archive",
        test_mode=True,
        runs_dir=tmp_path / "runs",
        prompts_dir=PROMPTS_DIR,
        db_path=tmp_path / "test.db",
        llm=fake_llm,
    )

    fact_sheet_file = tmp_path / "runs" / "20261221_test_archive" / "02a_fact_sheet.json"
    assert fact_sheet_file.is_file()
    saved_fs = load_json_model(FactSheet, fact_sheet_file)
    assert saved_fs.exact_location == "Azores, North Atlantic Ocean"
    assert "Not a soul was on board." in saved_fs.verified_quotes
    assert any("Benjamin Briggs" == e.name for e in saved_fs.entities)
    assert any("warm cups of tea" in item for item in saved_fs.disputed_or_unknown)

    # Verifica que usó prompts de archivo y no de sleep_history
    assert "TERCERA PERSONA OBJETIVA Y CRONOLÓGICA" in fake_llm.calls[2]["system"]
    assert "## Chapter 1" not in res.script.scenes[0].narration_text
    assert "[pause]" not in res.script.scenes[0].narration_text


# ---------------------------------------------------------------------------
# 3. Separación de modos: Bedtime Stories (Sleep History)
# ---------------------------------------------------------------------------


def test_sleep_history_detects_perspective_shift_name_collision_and_alert_words() -> None:
    # Salto prohibido: intro enciclopédica en 3.ª persona -> 2.ª persona en escena 2
    shift_texts = [
        "Florence in 1492 was a center of trade and craftsmanship along the Arno River.",
        "You step onto the quiet cobblestones and warm your hands beside a clay brazier.",
    ]
    shifts = detect_sleep_perspective_shift(shift_texts)
    assert len(shifts) == 1
    assert shifts[0][0] == 2

    # Perspectiva consistente desde la frase 1: OK
    consistent_texts = [
        "You step onto the quiet cobblestones of Florence as dusk settles over the Arno River.",
        "You pause beside a linen stall while soft lantern light warms the wooden shutters.",
    ]
    assert detect_sleep_perspective_shift(consistent_texts) == []

    # Colisión de nombre entre narrador y otro personaje
    collision_text = (
        "Your name is Marco, a quiet bookbinder working by tallow candlelight. "
        "Across the counter, your companion Marco handed you a bundle of stitched parchment."
    )
    assert detect_character_name_collision(collision_text) != []

    # Palabras de alerta y diálogos rápidos de suspenso
    tense_text = (
        'The corridor was thick with anticipation, almost like a trap. '
        '"Wait here!" he said. "Did you hear that?"'
    )
    alert_words = detect_sleep_alert_words(tense_text)
    assert "trap" in [w.lower() for w in alert_words]
    assert "thick with anticipation" in [w.lower() for w in alert_words]
    assert detect_sleep_fast_dialogue(tense_text) != []


# ---------------------------------------------------------------------------
# 4. Sanitización obligatoria antes del TTS
# ---------------------------------------------------------------------------


def test_sanitize_text_for_tts_strips_markdown_numbering_brackets_and_broken_quotes() -> None:
    raw = (
        "# The Franklin Expedition\n"
        "## Chapter 2: Frozen Waters\n\n"
        "Chapter 2: The Departure\n\n"
        "1. The ships left Greenhithe in 1845. [pause]\n"
        "Scene 1: Ice closed around the wooden hulls. [music]\n\n"
        '2. The logbook read, "All well.\n\n'
        "“A quiet wind crossed the bay."
    )
    cleaned = sanitize_text_for_tts(raw)

    assert "#" not in cleaned
    assert "Chapter 2" not in cleaned
    assert "Scene 1" not in cleaned
    assert "[pause]" not in cleaned
    assert "[music]" not in cleaned
    assert not any(line.lstrip().startswith(("1.", "2.")) for line in cleaned.splitlines())
    assert cleaned.count('"') % 2 == 0
    assert cleaned.count("“") == cleaned.count("”")
    assert "The ships left Greenhithe in 1845." in cleaned
    assert "Ice closed around the wooden hulls." in cleaned
    assert "The logbook read, All well." in cleaned
    assert "A quiet wind crossed the bay." in cleaned

    normalized = normalize_text_for_tts(raw, language="en")
    assert "eighteen forty-five" in normalized
    assert "Chapter 2" not in normalized
    assert "[pause]" not in normalized


# ---------------------------------------------------------------------------
# 5. Compuerta del pipeline de audio (ningún encabezado numerado ni cambio de perspectiva llega al TTS)
# ---------------------------------------------------------------------------


def test_audio_pipeline_strips_numbered_headers_before_tts(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "audio_sanitizer.db"
    job_id = "20261221_audio_clean"

    dirty_script = ScriptDocument(
        job_id=job_id,
        channel_id="uncharted_test",
        title="The Lost Brigantine",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "## Chapter 1: Departure\n"
                    "1. The vessel sailed north in November. [pause]"
                ),
                visual_prompt="Wooden ship at sea",
                mood="mysterious",
                pause_after_ms=200,
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Scene 2: Final Log\n"
                    '2. No official record confirms the rumor. [music] "Unclosed quote'
                ),
                visual_prompt="Old logbook",
                mood="somber",
                pause_after_ms=0,
            ),
        ],
    )
    save_json_model(dirty_script, runs_dir / job_id / "02_script.json")

    tts = _RecordingTTS()
    res = stage_audio.run_audio_stage(
        job_id,
        channel_cfg=_make_channel("archive_documentary"),
        test_mode=True,
        runs_dir=runs_dir,
        db_path=db_path,
        tts=tts,
        aligner=_fake_aligner,
    )

    assert res.skipped is False
    assert len(tts.calls) >= 2
    spoken_all = "\n".join(tts.calls)
    assert "##" not in spoken_all
    assert "Chapter 1" not in spoken_all
    assert "Scene 2" not in spoken_all
    assert "[pause]" not in spoken_all
    assert "[music]" not in spoken_all
    assert not any(call.lstrip().startswith(("1.", "2.")) for call in tts.calls)
    for call in tts.calls:
        assert call.count('"') % 2 == 0


def test_audio_pipeline_blocks_forbidden_perspective_in_archive_and_sleep_modes(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "audio_guard.db"

    # 1) Uncharted Archive con 2.ª persona filtrada -> bloqueado antes del TTS
    archive_job = "20261221_bad_archive"
    save_json_model(
        ScriptDocument(
            job_id=archive_job,
            channel_id="uncharted_test",
            title="The Missing Ship",
            language="en",
            target_duration_sec=30,
            scenes=[
                Scene(
                    scene_id=1,
                    narration_text="You stand at the harbor as the watchman with a lantern walks past.",
                    visual_prompt="Harbor",
                    mood="mysterious",
                    pause_after_ms=0,
                )
            ],
        ),
        runs_dir / archive_job / "02_script.json",
    )
    archive_tts = _RecordingTTS()
    with pytest.raises(PerspectiveViolationError, match="PERSPECTIVE_VIOLATION"):
        stage_audio.run_audio_stage(
            archive_job,
            channel_cfg=_make_channel("archive_documentary"),
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
            tts=archive_tts,
            aligner=_fake_aligner,
        )
    assert archive_tts.calls == []

    # 2) Bedtime Stories con salto 3.ª persona -> 2.ª persona -> bloqueado antes del TTS
    sleep_job = "20261221_bad_sleep"
    save_json_model(
        ScriptDocument(
            job_id=sleep_job,
            channel_id="bedtime_test",
            title="Evening in Florence",
            language="en",
            target_duration_sec=30,
            scenes=[
                Scene(
                    scene_id=1,
                    narration_text="In 1492, Florence was a prosperous Tuscan republic known for wool and silk.",
                    visual_prompt="Florence dusk",
                    mood="calm",
                    pause_after_ms=200,
                ),
                Scene(
                    scene_id=2,
                    narration_text="You walk slowly down the quiet lane and breathe the cool evening air.",
                    visual_prompt="Quiet lane",
                    mood="calm",
                    pause_after_ms=0,
                ),
            ],
        ),
        runs_dir / sleep_job / "02_script.json",
    )
    sleep_tts = _RecordingTTS()
    with pytest.raises(PerspectiveViolationError, match="PERSPECTIVE_VIOLATION"):
        stage_audio.run_audio_stage(
            sleep_job,
            channel_cfg=_make_channel("sleep_history"),
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
            tts=sleep_tts,
            aligner=_fake_aligner,
        )
    assert sleep_tts.calls == []

    # 3) validate_script_for_audio directo con alias de modo
    assert validate_script_for_audio(
        ["You ponder the wreck in silence."],
        channel_mode="uncharted_archive",
    )
    assert validate_script_for_audio(
        ["Rome in 120 AD had grand baths.", "You step into the warm marble hall."],
        channel_mode="bedtime_stories",
    )
