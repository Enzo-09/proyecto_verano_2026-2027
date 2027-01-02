"""Tests de regresión para las 3 correcciones del pipeline:
1. Relatos Nocturnos (`audio`): firma y llamada real de `trim_dead_silences_wav` tras Audio QA Gate.
2. Uncharted Archive (`script`): validación real de `ScriptBlueprint`/`StoryBible` + no-extracción de sub-objetos truncados en `extract_json_payload` + presupuesto de reintento local.
3. Bedtime Stories (`script`): filtrado de stopwords/3-gramas genéricos (`'the wood beneath'`), QA por escena y degradación a WARNING en `QA GATE SCRIPT-FINAL` salvo duplicación severa (>= 6 palabras o frase completa).
"""

from __future__ import annotations

import importlib
import json
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.audio_master import TTS_SAMPLE_RATE, trim_dead_silences_wav
from src.models import (
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    StoryBible,
    save_json_model,
)
from src.providers.llm import OpenAICompatibleLLM, extract_json_payload
from src.script_guards import (
    DeterministicQAGateError,
    detect_consecutive_sensory_motif_repetition,
    enforce_script_qa_gate,
    is_severe_consecutive_sensory_duplication,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config


def _write_tone_with_silence_wav(path: Path, *, silence_sec: float = 1.4, sr: int = TTS_SAMPLE_RATE) -> Path:
    """Genera un WAV mono PCM 16-bit con tono -14 dBFS + silencio largo + tono -14 dBFS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    amp = int(32767 * 0.20)
    samples: list[int] = []
    # 0.6s tone
    for i in range(int(sr * 0.6)):
        samples.append(int(amp * math.sin(2.0 * math.pi * 220.0 * (i / sr))))
    # silence
    samples.extend([0] * int(sr * silence_sec))
    # 0.6s tone
    for i in range(int(sr * 0.6)):
        samples.append(int(amp * math.sin(2.0 * math.pi * 220.0 * (i / sr))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


# ---------------------------------------------------------------------------
# 1. Relatos Nocturnos (`audio`): `trim_dead_silences_wav`
# ---------------------------------------------------------------------------


def test_trim_dead_silences_wav_supports_inplace_default_and_explicit_output(tmp_path: Path) -> None:
    """`trim_dead_silences_wav` funciona in-place sin `output_wav` y con `output_wav` explícito."""
    wav_inplace = _write_tone_with_silence_wav(tmp_path / "scene_001.wav", silence_sec=1.5)
    orig_size = wav_inplace.stat().st_size

    out_inplace = trim_dead_silences_wav(wav_inplace, max_silence_sec=0.85)
    assert out_inplace == wav_inplace
    assert wav_inplace.is_file() and wav_inplace.stat().st_size > 44
    assert wav_inplace.stat().st_size < orig_size

    wav_src = _write_tone_with_silence_wav(tmp_path / "scene_002.wav", silence_sec=1.5)
    wav_dst = tmp_path / "scene_002_trimmed.wav"
    out_explicit = trim_dead_silences_wav(wav_src, wav_dst, max_silence_sec=0.85)
    assert out_explicit == wav_dst
    assert wav_dst.is_file() and wav_dst.stat().st_size > 44


def test_relatos_nocturnos_audio_stage_calls_trim_dead_silences_without_error(tmp_path: Path) -> None:
    """La etapa `02_audio.py` en modo `relatos_nocturnos` invoca `trim_dead_silences_wav` tras Audio QA Gate sin TypeError."""
    stage_audio = importlib.import_module("src.stages.02_audio")
    cfg, _ = load_channel_config(Path("channels/relatos_nocturnos_es.yaml"))

    job_id = "20261230_relatos_trim"
    runs_dir = tmp_path / "runs"
    job_dir = runs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test.db"

    script = ScriptDocument(
        job_id=job_id,
        channel_id=cfg.channel_id,
        title="La parada vacía del kilómetro doce",
        language="es",
        target_duration_sec=35,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El andén desierto",
                narration_text=(
                    "Caminé por el andén vacío mientras la llovizna fría golpeaba las chapas oxidadas del techo. "
                    "A lo lejos sonó un silbido grave entre los pinos oscuros y el reloj viejo quedó detenido."
                ),
                visual_prompt="Dark misty rural train station at night",
                mood="eerie",
                pause_after_ms=900,
            )
        ],
    )
    save_json_model(script, job_dir / "02_script.json")

    trim_calls: list[tuple[Path, Path | None, float]] = []
    real_trim = trim_dead_silences_wav

    def _spy_trim(input_wav, output_wav=None, *, max_silence_sec=0.7, threshold_db=-45.0, logger=None):
        trim_calls.append((Path(input_wav), Path(output_wav) if output_wav is not None else None, max_silence_sec))
        return real_trim(
            input_wav,
            output_wav,
            max_silence_sec=max_silence_sec,
            threshold_db=threshold_db,
            logger=logger,
        )

    class _FakeTTS:
        def synthesize(self, text: str, voice: str, output_path: Path, *, speed: float = 1.0, **kwargs) -> Path:
            return _write_tone_with_silence_wav(Path(output_path), silence_sec=1.3)

        def synthesize_with_metadata(self, text: str, voice: str, output_path: Path, *, speed: float = 1.0, **kwargs):
            out = _write_tone_with_silence_wav(Path(output_path), silence_sec=1.3)
            return SimpleNamespace(
                output_path=out,
                duration_ms=2500,
                estimated_cost_usd=0.0,
                provider_name="fake",
                voice=voice,
            )

    from src.models import TimestampsDocument, WordTimestamp

    def _fake_aligner(*args, **kwargs) -> TimestampsDocument:
        return TimestampsDocument(
            language="es",
            words=[WordTimestamp(word="Caminé", start_ms=0, end_ms=500, probability=0.99)],
        )

    with (
        patch.object(stage_audio, "trim_dead_silences_wav", side_effect=_spy_trim),
        patch.object(stage_audio, "run_audio_clips_qa_gate", return_value=SimpleNamespace(passed=True, warnings=[], errors=[])),
        patch.object(stage_audio, "run_subtitles_qa_gate", return_value=SimpleNamespace(passed=True, warnings=[], errors=[])),
        patch.object(stage_audio, "enforce_script_qa_gate", return_value=None),
        patch.object(stage_audio, "align_timestamps_with_script", side_effect=lambda ts, sc, **_kw: ts),
        patch.object(
            stage_audio,
            "validate_subtitle_token_coverage",
            return_value=SimpleNamespace(
                overlong_cues=[],
                missing_ratio=0.0,
                missing_tokens=[],
                max_cue_duration_ms=500,
            ),
        ),
    ):
        result = stage_audio.run_audio_stage(
            job_id=job_id,
            channel_cfg=cfg,
            runs_dir=runs_dir,
            db_path=db_path,
            tts=_FakeTTS(),
            aligner=_fake_aligner,
            test_mode=True,
            force=True,
            ignore_stale_checkpoint=True,
        )

    assert result.manifest.duration_sec > 0
    assert len(trim_calls) == 1
    in_wav, out_wav, max_sil = trim_calls[0]
    assert in_wav.name == "scene_001.wav"
    assert out_wav == in_wav
    assert max_sil == pytest.approx(stage_audio.RELATOS_MAX_INTRA_SCENE_SILENCE_SEC)


# ---------------------------------------------------------------------------
# 2. Uncharted Archive (`script`): Story Bible / ScriptBlueprint schema & JSON extraction
# ---------------------------------------------------------------------------


def test_uncharted_archive_real_story_bible_and_blueprint_payload_validates() -> None:
    """Un payload real de `ScriptBlueprint` + `StoryBible` + `FactSheet` de Uncharted Archive valida sin `extra_forbidden`."""
    payload = {
        "working_topic": "The Lost City of Z and Percy Fawcett's 1925 Expedition",
        "era_and_setting": "1906-1925, Mato Grosso, Amazon rainforest, Brazil",
        "environment": "forest",
        "core_angle": "Tracing Percy Fawcett's documented expeditions and his final 1925 disappearance in Mato Grosso.",
        "tone_profile": "investigative_documentary",
        "story_bible": {
            "canonical_subject": "Percy Fawcett and Lost City Z",
            "canonical_location": "Mato Grosso, Brazil",
            "canonical_timeframe": "1906-1925",
            "verified_timeline": [
                {"date": "1906", "event": "Percy Fawcett begins surveying the Brazil-Bolivia border."},
                {"date": "1925-05-29", "event": "Fawcett sends his last confirmed dispatch from Dead Horse Camp."},
            ],
            "canonical_entities": [
                "Percy Fawcett",
                "Jack Fawcett",
                "Raleigh Rimell",
                "Mato Grosso",
                "Dead Horse Camp",
            ],
            "verified_facts": [
                {
                    "event_or_expedition": "1925 Mato Grosso Expedition",
                    "date_range": "1925",
                    "people": ["Percy Fawcett", "Jack Fawcett", "Raleigh Rimell"],
                    "places_and_ships": ["Cuiabá", "Dead Horse Camp", "Xingu River"],
                    "confirmed_facts": [
                        "Fawcett departed Cuiabá with his son Jack and Raleigh Rimell in April 1925."
                    ],
                }
            ],
            "scene_outline": [
                {
                    "scene_index": 1,
                    "scene_title": "Last Dispatch from Dead Horse Camp",
                    "narrative_focus": "Introduce the final May 1925 letter and sudden silence.",
                    "time_window": "1925",
                    "events_covered": ["Final letter sent from Dead Horse Camp on May 29, 1925."],
                    "do_not_cover_yet": [""],
                    "primary_milestone_date": "1925-05-29",
                    "primary_milestone": "Last confirmed dispatch from Dead Horse Camp.",
                    "allow_overview": True,
                }
            ],
        },
        "fact_sheet": {
            "canonical_subject": "Percy Fawcett and Lost City Z",
            "real_year": "1906-1925",
            "real_location": "Mato Grosso, Brazil",
            "setting_type": "forest",
            "exact_location": "Mato Grosso region of Brazil",
            "key_people": ["Percy Fawcett", "Jack Fawcett", "Raleigh Rimell"],
            "entities": [
                {
                    "name": "Percy Fawcett",
                    "type": "person",
                    "verified_role_or_detail": "British geographer and surveyor",
                }
            ],
            "verified_timeline": [
                {"date": "1906", "event": "First border survey expedition in South America"},
                {"date": "1925-05-29", "event": "Final letter dispatched from Dead Horse Camp"},
            ],
            "key_dates": [{"date": "1925-05-29", "event": "Last confirmed dispatch"}],
            "confirmed_facts": [
                "Percy Fawcett led multiple South American survey expeditions between 1906 and 1925."
            ],
            "core_mysteries": ["What became of Fawcett, Jack, and Rimell after Dead Horse Camp?"],
            "forbidden_tangents": ["Do not mix with unrelated El Dorado or Roanoke expeditions."],
            "verified_quotes": [],
            "disputed_or_unknown": ["Exact cause and location of the expedition's demise remain unconfirmed."],
        },
        "visual_anchors": ["Archival map of Mato Grosso and the Xingu River basin"],
        "blocks": [
            {
                "block_index": 1,
                "title": "Last Dispatch from Dead Horse Camp",
                "target_words": 225,
                "purpose": "hook_paradox",
                "beats": ["May 29, 1925 letter arrives from Dead Horse Camp before total silence."],
                "exclusive_facts": ["Final dispatch dated May 29, 1925."],
                "do_not_reveal_yet": [""],
            }
        ],
    }

    bp = ScriptBlueprint.model_validate(payload)
    assert bp.story_bible is not None
    assert isinstance(bp.story_bible, StoryBible)
    assert bp.fact_sheet.exact_location == "Mato Grosso region of Brazil"
    assert bp.fact_sheet.forbidden_tangents == ["Do not mix with unrelated El Dorado or Roanoke expeditions."]
    # Blank strings inside optional lists are filtered cleanly instead of failing validation
    assert bp.blocks[0].do_not_reveal_yet == []
    assert bp.story_bible.scene_outline[0].do_not_cover_yet == []


def test_extract_json_payload_does_not_return_nested_fact_sheet_from_truncated_root() -> None:
    """Ante un `ScriptBlueprint` truncado (`finish_reason=length`), `extract_json_payload` NO debe extraer el hijo `fact_sheet`."""
    truncated_blueprint = """{
  "working_topic": "The Lost City of Z",
  "era_and_setting": "1906-1925, Brazil",
  "fact_sheet": {
    "canonical_subject": "Percy Fawcett",
    "exact_location": "Mato Grosso region of Brazil",
    "key_people": ["Percy Fawcett"],
    "entities": [],
    "verified_timeline": [],
    "key_dates": [],
    "confirmed_facts": ["Expedition in 1925"],
    "core_mysteries": ["Disappearance"],
    "forbidden_tangents": ["No other cases"]
  },
  "blocks": [
    {
      "block_index": 1,
      "title": "Early Expeditions"""

    with pytest.raises(json.JSONDecodeError):
        extract_json_payload(truncated_blueprint)


def test_local_llm_validation_retry_does_not_stack_huge_assistant_payload() -> None:
    """En modo Ollama local, un reintento tras ValidationError no apila respuestas JSON > 1800 chars en `messages`."""
    captured_messages: list[list[dict[str, str]]] = []
    huge_bad_json = json.dumps({"wrong_key": "x" * 2500})
    good_json = json.dumps({"date": "1925-05-29", "event": "Final letter sent from Dead Horse Camp."})

    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=huge_bad_json), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=good_json), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=110, completion_tokens=30),
        ),
    ]

    llm = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        model="qwen2.5:7b",
        max_json_retries=2,
    )

    from src.models import StoryBibleTimelineEntry

    def _fake_ollama_chat(messages, **kwargs):
        captured_messages.append([dict(m) for m in messages])
        idx = len(captured_messages) - 1
        return responses[idx]

    with patch.object(llm, "_call_ollama_native_chat", side_effect=_fake_ollama_chat):
        res = llm.generate(
            system="Return JSON",
            prompt="Generate timeline entry",
            json_schema=StoryBibleTimelineEntry,
        )

    assert isinstance(res.content, StoryBibleTimelineEntry)
    assert len(captured_messages) == 2
    retry_roles = [m["role"] for m in captured_messages[1]]
    # No se adjunta el assistant gigante de 2500+ chars que estrangulaba `num_ctx`
    assert "assistant" not in retry_roles
    assert "VALIDATION_ERROR" in captured_messages[1][-1]["content"]


# ---------------------------------------------------------------------------
# 3. Bedtime Stories (`script`): `consecutive_sensory_repetition`
# ---------------------------------------------------------------------------


def test_sleep_consecutive_sensory_ignores_generic_short_ngram_like_the_wood_beneath() -> None:
    """No debe disparar falsos positivos por 3-gramas genéricos con stopwords como `'the wood beneath'`."""
    scenes = [
        Scene(
            scene_id=1,
            narration_text=(
                "You settle quietly into the oak chair as the wood beneath your boots stays dry and still. "
                "Outside the glass, steady rain softens the distant harbor."
            ),
            visual_prompt="Quiet wooden cabin at night",
            mood="calm",
        ),
        Scene(
            scene_id=2,
            narration_text=(
                "Across the hearth, the wood beneath the iron kettle holds a gentle warmth while shadows stretch. "
                "A low breeze moves past the shutters."
            ),
            visual_prompt="Hearth fire at night",
            mood="calm",
        ),
    ]
    assert detect_consecutive_sensory_motif_repetition(scenes) == []


def test_sleep_consecutive_sensory_warns_in_final_gate_for_short_motif_and_blocks_severe_duplication() -> None:
    """En `QA GATE SCRIPT-FINAL`: motivo corto -> WARNING (no aborta); duplicación severa (>=6 palabras) -> ERROR (bloquea)."""
    cfg, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))

    # Caso A: motivo sensorial corto distintivo -> detectado, pero WARNING en SCRIPT-FINAL (no bloquea)
    mild_script = ScriptDocument(
        job_id="20261230_sleep_mild",
        channel_id=cfg.channel_id,
        title="Harbor Watch at Midnight",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="The scent of leather settles gently beside the oak writing desk while oil lamplight softens the room.",
                visual_prompt="Wooden study at night",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text="Near the alcove, the scent of leather lingers quietly beside folded wool blankets and brass hinges.",
                visual_prompt="Quiet alcove at night",
                mood="calm",
            ),
        ],
    )
    mild_hits = detect_consecutive_sensory_motif_repetition(mild_script.scenes)
    assert mild_hits and mild_hits[0][0] == 2
    assert not is_severe_consecutive_sensory_duplication(
        mild_script.scenes[0].narration_text,
        mild_script.scenes[1].narration_text,
        mild_hits[0][1],
    )
    mild_report = run_script_console_qa_gate(mild_script, channel_cfg=cfg)
    assert any(w.category == "consecutive_sensory_repetition" for w in mild_report.warnings)
    assert not any(e.category == "consecutive_sensory_repetition" for e in mild_report.errors)
    # No debe abortar el job
    enforce_script_qa_gate(mild_script.job_id, mild_report, stage_label="QA GATE SCRIPT-FINAL")

    # Caso B: duplicación severa (>= 6 palabras idénticas) -> ERROR y bloquea en SCRIPT-FINAL
    severe_script = ScriptDocument(
        job_id="20261230_sleep_severe",
        channel_id=cfg.channel_id,
        title="Harbor Watch at Midnight",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "A gentle tide laps against the granite pier while fishermen coil their hemp ropes for the night. "
                    "Inside the watchhouse, warm golden tallow candlelight flickers softly across the weathered timber beams. "
                    "Outside, distant bells mark the quiet turning of the harbor hour as clouds drift seaward."
                ),
                visual_prompt="Wooden study at night",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Later in the loft above the storeroom, wool blankets stay neatly folded beside an old brass compass. "
                    "Across the ceiling, warm golden tallow candlelight flickers softly across the weathered timber beams. "
                    "Raindrops tap slowly on the slate shingles while the village settles into deep midnight rest."
                ),
                visual_prompt="Window at night",
                mood="calm",
            ),
        ],
    )
    severe_report = run_script_console_qa_gate(severe_script, channel_cfg=cfg)
    assert any(e.category == "consecutive_sensory_repetition" for e in severe_report.errors)
    with pytest.raises(DeterministicQAGateError, match="consecutive_sensory_repetition"):
        enforce_script_qa_gate(severe_script.job_id, severe_report, stage_label="QA GATE SCRIPT-FINAL")
