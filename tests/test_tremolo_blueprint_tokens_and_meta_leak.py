"""Tests unitarios para:
1. Clamp defensivo de FFmpeg `tremolo` (>= 0.1 Hz) y preset `relatos_nocturnos`.
2. Piso de `max_tokens >= 4096` para `ScriptBlueprint` y escalado + instrucción concisa ante `finish_reason=length`.
3. Regla refinada de `meta_commentary` para `"this scene"` (sin falsos positivos literarios) y auto-reparación
   dirigida para `meta_commentary` y `consecutive_sensory_repetition`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import re
import types

from pydantic import BaseModel
import pytest

from src.audio_master import (
    AMBIENT_BED_PRESETS,
    build_master_mix_filter,
    clamp_tremolo_freq,
    sanitize_tremolo_filters,
)
from src.models import Scene, ScriptDocument
from src.providers.llm import LLMResponse, OpenAICompatibleLLM
from src.script_guards import detect_script_meta_commentary, run_script_console_qa_gate
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
enforce_script_deterministic_qa_gate = stage_script.enforce_script_deterministic_qa_gate
SCRIPT_BLUEPRINT_MIN_MAX_TOKENS = stage_script.SCRIPT_BLUEPRINT_MIN_MAX_TOKENS

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. FFmpeg tremolo clamp >= 0.1 Hz
# ---------------------------------------------------------------------------


def test_tremolo_clamp_and_all_ambient_presets_in_valid_ffmpeg_range() -> None:
    assert clamp_tremolo_freq(0.08) == pytest.approx(0.1)
    assert clamp_tremolo_freq(0.0) == pytest.approx(0.1)
    assert clamp_tremolo_freq(-2.5) == pytest.approx(0.1)
    assert clamp_tremolo_freq(0.12) == pytest.approx(0.12)
    assert clamp_tremolo_freq(25000.0) == pytest.approx(20000.0)

    sanitized = sanitize_tremolo_filters(
        "anoisesrc=c=brown:r=48000:a=0.44,tremolo=f=0.08:d=0.22,tremolo=f=25000:d=0.5,volume=+13dB"
    )
    assert "tremolo=f=0.1:d=0.22" in sanitized
    assert "tremolo=f=20000:d=0.5" in sanitized

    tremolo_re = re.compile(r"tremolo=[^,;]*?\bf=(-?\d+(?:\.\d+)?)", re.IGNORECASE)
    for preset_name, chain in AMBIENT_BED_PRESETS.items():
        for match in tremolo_re.finditer(chain):
            freq = float(match.group(1))
            assert 0.1 <= freq <= 20000.0, f"Preset {preset_name!r} tiene tremolo f={freq} fuera de [0.1, 20000]"

    fg = build_master_mix_filter(
        voice_duration=30.0,
        music_gain_db=-28.0,
        fade_sec=2.0,
        has_music=False,
        ambient_bed_preset="relatos_nocturnos",
        ambient_bed_db=-30.0,
        sample_rate=48000,
    )
    matches = list(tremolo_re.finditer(fg))
    assert matches, "El filtergraph de relatos_nocturnos debe contener tremolo"
    for match in matches:
        assert float(match.group(1)) >= 0.1


# ---------------------------------------------------------------------------
# 2. ScriptBlueprint max_tokens floor & finish_reason=length retry escalation
# ---------------------------------------------------------------------------


class _MiniBlueprintSchema(BaseModel):
    title: str
    summary: str


def test_script_blueprint_min_max_tokens_and_length_retry_scaling() -> None:
    assert SCRIPT_BLUEPRINT_MIN_MAX_TOKENS >= 4096

    llm = OpenAICompatibleLLM(
        model="gemma3:12b",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        max_json_retries=2,
    )

    recorded_calls: list[dict[str, object]] = []

    def _fake_call(
        messages: list[dict[str, str]],
        *,
        model_name: str,
        temperature: float,
        max_tokens: int | None,
        json_schema: type[BaseModel] | None,
        **kwargs: object,
    ) -> object:
        recorded_calls.append(
            {
                "max_tokens": max_tokens,
                "messages": [dict(m) for m in messages],
            }
        )
        if len(recorded_calls) == 1:
            # Simular truncamiento JSON por finish_reason="length"
            content = '{"title": "Truncated Blueprint", "summary": "incomplete'
            finish_reason = "length"
        else:
            content = '{"title": "Compact Blueprint", "summary": "Complete concise summary."}'
            finish_reason = "stop"
        return types.SimpleNamespace(
            model=model_name,
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=500, completion_tokens=300),
        )

    llm._call_with_format_fallback = _fake_call  # type: ignore[method-assign]

    resp = llm.generate(
        system="Return valid JSON.",
        prompt="Generate a blueprint.",
        json_schema=_MiniBlueprintSchema,
        max_tokens=2143,
    )
    assert isinstance(resp.content, _MiniBlueprintSchema)
    assert resp.content.title == "Compact Blueprint"
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["max_tokens"] == 2143
    assert recorded_calls[1]["max_tokens"] == min(8192, int(2143 * 1.5))

    retry_msgs = recorded_calls[1]["messages"]
    assert isinstance(retry_msgs, list)
    assert any(
        "concise" in str(m.get("content", "")).lower() and "length" in str(m.get("content", "")).lower()
        for m in retry_msgs
    )


def test_length_retry_scaling_respects_8192_cap() -> None:
    llm = OpenAICompatibleLLM(
        model="gemma3:12b",
        api_key="test-key",
        base_url="https://api.example.com/v1",
        max_json_retries=2,
    )
    seen_max_tokens: list[int | None] = []

    def _fake_call(
        messages: list[dict[str, str]],
        *,
        model_name: str,
        temperature: float,
        max_tokens: int | None,
        json_schema: type[BaseModel] | None,
        **kwargs: object,
    ) -> object:
        seen_max_tokens.append(max_tokens)
        if len(seen_max_tokens) == 1:
            content = '{"title": "Cut off'
            finish_reason = "length"
        else:
            content = '{"title": "OK", "summary": "Short."}'
            finish_reason = "stop"
        return types.SimpleNamespace(
            model=model_name,
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=400, completion_tokens=200),
        )

    llm._call_with_format_fallback = _fake_call  # type: ignore[method-assign]
    llm.generate(
        system="Return valid JSON.",
        prompt="Generate a blueprint.",
        json_schema=_MiniBlueprintSchema,
        max_tokens=6000,
    )
    assert seen_max_tokens == [6000, 8192]


# ---------------------------------------------------------------------------
# 3. `meta_commentary` ("this scene") false positives vs real leaks + autorepair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "literary_text",
    [
        "Pale moonlight drifted across this scene of quiet stone walls and sleeping gardens.",
        "From the timber balcony, you surveyed this scene as the harbor lanterns dimmed.",
        "Amidst this scene of cedar roofs and cool rain, the distant bells fell silent.",
        "Standing before this scene, the mist curled slowly over the cobblestone square.",
    ],
)
def test_meta_commentary_allows_literary_this_scene_uses(literary_text: str) -> None:
    assert detect_script_meta_commentary(literary_text) == []


@pytest.mark.parametrize(
    "meta_leak_text",
    [
        "In this scene, we explore how the ancient aqueducts carried water into the valley.",
        "This scene introduces the harbor master and his midnight ledger.",
        "This scene shows the quiet square after sunset.",
        "This scene depicts the candlelit apothecary before dawn.",
        "This scene begins with the sound of rain against the shutters.",
        "This scene ends as the embers fade to ash.",
        "This scene focuses on the stonework along the eastern wall.",
        "This scene sets a calm atmosphere for the listener.",
        "[this scene fades slowly into midnight rain]",
        "(this scene transitions to the courtyard)",
        "The narrator pauses over this scene while the camera holds steady.",
    ],
)
def test_meta_commentary_catches_real_this_scene_leaks(meta_leak_text: str) -> None:
    hits = detect_script_meta_commentary(meta_leak_text)
    assert hits, f"Debió detectar fuga meta en: {meta_leak_text!r}"


def test_autorepair_recovers_meta_commentary_and_consecutive_sensory_repetition() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")

    # Caso A: meta_commentary en Escena 2 -> auto-reparación dirigida con frase prohibida
    script_meta = ScriptDocument(
        job_id="qa_meta_repair_01",
        channel_id="scifi_hfy_en",
        title="Midnight in Florence",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Quiet Courtyard",
                narration_text=(
                    "You rest your palm against the cool limestone ledge as twilight settles over the courtyard. "
                    "Soft rain taps against the terracotta tiles while distant footsteps fade down the lane."
                ),
                visual_prompt="renaissance courtyard at dusk",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                chapter_title="Lantern Passage",
                narration_text=(
                    "In this scene, we move slowly along the arched stone corridor toward the library. "
                    "Warm tallow wax scents the still air beside the oak doorway."
                ),
                visual_prompt="stone corridor candle",
                mood="calm",
            ),
        ],
    )
    meta_calls: list[str] = []

    class _FakeMetaRepairProvider:
        def generate(self, *, system: str, prompt: str, json_schema: object, **kwargs: object) -> LLMResponse:
            meta_calls.append(system)
            return LLMResponse(
                content=json_schema(
                    narration_text=(
                        "You move slowly along the arched stone corridor toward the quiet library. "
                        "Warm tallow wax scents the still air beside the carved oak doorway."
                    )
                ),
                input_tokens=80,
                output_tokens=60,
                model="gemma3:12b",
                estimated_cost_usd=0.0,
            )

    repaired_meta = enforce_script_deterministic_qa_gate(
        resolved_job_id="qa_meta_repair_01",
        script=script_meta,
        channel_cfg=cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=_FakeMetaRepairProvider(),  # type: ignore[arg-type]
        track=lambda r: r,
        temperature=0.6,
        configured_max_tokens=2000,
        test_mode=True,
    )
    assert len(meta_calls) == 1
    assert "FORBIDDEN_PHRASES" in meta_calls[0]
    assert "in this scene" in meta_calls[0].lower()
    assert detect_script_meta_commentary(repaired_meta.scenes[1].narration_text) == []

    # Caso B: consecutive_sensory_repetition en Escena 2 -> auto-reparación pasando motivo repetido
    repeated_motif = "the soft crackle of cedar embers drifting across the quiet hearth"
    script_sensory = ScriptDocument(
        job_id="qa_sensory_repair_01",
        channel_id="scifi_hfy_en",
        title="Midnight in Florence",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Hearthside",
                narration_text=(
                    f"You sit beneath a wool blanket listening to {repeated_motif}. "
                    "Outside the shuttered window, night mist settles over the narrow alley."
                ),
                visual_prompt="warm hearth room",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                chapter_title="Quiet Study",
                narration_text=(
                    f"You pause near the wooden shelf beside {repeated_motif}. "
                    "Ink bottles rest neatly along the dark walnut desk."
                ),
                visual_prompt="quiet study candle",
                mood="calm",
            ),
        ],
    )
    pre_report = run_script_console_qa_gate(script_sensory, channel_cfg=cfg, test_mode=True)
    assert any(f.category == "consecutive_sensory_repetition" for f in pre_report.errors)

    sensory_calls: list[str] = []

    class _FakeSensoryRepairProvider:
        def generate(self, *, system: str, prompt: str, json_schema: object, **kwargs: object) -> LLMResponse:
            sensory_calls.append(system)
            return LLMResponse(
                content=json_schema(
                    narration_text=(
                        "You pause near the wooden shelf where folded parchment rests in tidy stacks. "
                        "Glass ink bottles gleam softly along the dark walnut desk."
                    )
                ),
                input_tokens=80,
                output_tokens=60,
                model="gemma3:12b",
                estimated_cost_usd=0.0,
            )

    repaired_sensory = enforce_script_deterministic_qa_gate(
        resolved_job_id="qa_sensory_repair_01",
        script=script_sensory,
        channel_cfg=cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=_FakeSensoryRepairProvider(),  # type: ignore[arg-type]
        track=lambda r: r,
        temperature=0.6,
        configured_max_tokens=2000,
        test_mode=True,
    )
    assert len(sensory_calls) >= 1
    assert "cedar embers" in sensory_calls[0].lower()
    post_report = run_script_console_qa_gate(repaired_sensory, channel_cfg=cfg, test_mode=True)
    assert not any(f.category == "consecutive_sensory_repetition" for f in post_report.errors)
