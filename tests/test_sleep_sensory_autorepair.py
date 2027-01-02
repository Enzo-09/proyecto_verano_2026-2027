"""Tests unitarios para auto-reparación dirigida y precisión de `consecutive_sensory_repetition`
en el canal `sleep_history` (Bedtime Stories).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from src.models import Scene, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    detect_consecutive_sensory_motif_repetition,
    extract_consecutive_scene_avoid_phrases,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

script_stage = importlib.import_module("src.stages.01_script")


class _StubRepairLLM:
    """Proveedor LLM determinista para probar auto-reparación dirigida en QA GATE SCRIPT-FINAL."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: type[Any] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "prompt": prompt,
                "json_schema": json_schema,
                "temperature": temperature,
            }
        )
        text = self._responses.pop(0) if self._responses else "Quiet rain taps softly along the slate roof."
        content: Any = json_schema(narration_text=text) if json_schema is not None else text
        return LLMResponse(
            content=content,
            input_tokens=10,
            output_tokens=10,
            model="stub-prose",
            estimated_cost_usd=0.0,
        )


def _build_five_scene_sleep_script_with_scene5_sensory_error() -> ScriptDocument:
    """Construye un guion `sleep_history` de 5 escenas donde la Escena 5 repite un motivo sensorial
    severo (>= 6 palabras) de la Escena 4."""
    return ScriptDocument(
        job_id="20261231_sleep_autorepair",
        channel_id="scifi_hfy_en",
        title="Midnight in Old Port Royal",
        language="en",
        target_duration_sec=300,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Dusk settles quietly over the timber docks as fishing boats sway against hemp moorings. "
                    "Salt mist drifts along the narrow lane beside closed shuttered cottages."
                ),
                visual_prompt="Quiet 19th-century harbor at dusk",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Inside the chandlery, coiled rope and cedar planks rest in neat stacks along the wall. "
                    "A brass bell hangs silent above the oak counter."
                ),
                visual_prompt="Wooden chandlery interior at night",
                mood="calm",
            ),
            Scene(
                scene_id=3,
                narration_text=(
                    "Outside again, wet cobblestones reflect dim lantern frames along the curving wharf. "
                    "Distant waves fold slowly onto the gravel shore."
                ),
                visual_prompt="Cobblestone wharf at night",
                mood="calm",
            ),
            Scene(
                scene_id=4,
                narration_text=(
                    "Inside the harbor watchhouse, dry salt air drifts past the shutters while iron hooks hold coiled sounding lines along the plaster wall. "
                    "Beside the birch table, warm golden tallow candlelight flickers softly across the open shipping ledger. "
                    "Outside on the timber pier, quiet swells lift and lower the moored dories in a steady midnight rhythm. "
                    "Far down the channel, a distant buoy bell answers once before fading into calm fog."
                ),
                visual_prompt="Harbor watchhouse interior",
                mood="calm",
            ),
            Scene(
                scene_id=5,
                narration_text=(
                    "Up in the sleeping loft, folded blankets wait beside a low wooden bunk and a stoneware pitcher of cool water. "
                    "Across the cedar rafters, warm golden tallow candlelight flickers softly above the quiet hearthstone. "
                    "Steady harbor rain murmurs against the slate shingles while the village settles deeper into rest. "
                    "Every plank beneath the eaves remains still as gentle night air cools the narrow stairwell."
                ),
                visual_prompt="Watchhouse sleeping loft at midnight",
                mood="calm",
            ),
        ],
    )


def test_qa_gate_auto_repairs_consecutive_sensory_repetition_in_scene5_without_aborting() -> None:
    """Una Escena 5 con `consecutive_sensory_repetition` severo se repara automáticamente en
    `[QA GATE SCRIPT-FINAL]`, inyectando la frase prohibida y preservando las demás escenas."""
    cfg, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))
    script = _build_five_scene_sleep_script_with_scene5_sensory_error()

    # Verificar precondición: el gate determinístico detecta ERROR en Escena 5
    pre_report = run_script_console_qa_gate(script, channel_cfg=cfg)
    assert any(
        e.category == "consecutive_sensory_repetition" and e.scene_id == 5
        for e in pre_report.errors
    )

    replacement_sentence = (
        "Beneath the eaves, faint amber glow from a banked hearth rests calmly over the pine joists."
    )
    stub_llm = _StubRepairLLM([replacement_sentence])

    repaired = script_stage.enforce_script_deterministic_qa_gate(
        resolved_job_id=script.job_id,
        script=script,
        channel_cfg=cfg,
        prompts_root=Path("prompts"),
        provider=stub_llm,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
    )

    # Solo 1 llamada quirúrgica (intento 1/2) y el prompt inyectó el motivo prohibido
    assert len(stub_llm.calls) == 1
    assert "warm golden tallow candlelight" in stub_llm.calls[0]["system"].lower()

    # Escenas 1..4 permanecen 100% intactas; solo cambia la oración ofensora de Escena 5
    for idx in range(4):
        assert repaired.scenes[idx].narration_text == script.scenes[idx].narration_text
    assert replacement_sentence in repaired.scenes[4].narration_text
    assert "Up in the sleeping loft, folded blankets wait beside a low wooden bunk and a stoneware pitcher of cool water." in repaired.scenes[4].narration_text
    assert "Steady harbor rain murmurs against the slate shingles while the village settles deeper into rest." in repaired.scenes[4].narration_text

    # Re-verificación determinística final limpia (sin ERROR de consecutive_sensory_repetition)
    post_report = run_script_console_qa_gate(repaired, channel_cfg=cfg)
    assert not any(e.category == "consecutive_sensory_repetition" for e in post_report.errors)


def test_qa_gate_retries_up_to_two_attempts_and_aborts_only_if_repetition_persists() -> None:
    """Si el primer intento quirúrgico no elimina el motivo repetido, escala al 2.º intento dirigido
    con `01m_repair_scene_qa_sleep.md` y aborta solo si persiste tras los 2 intentos."""
    cfg, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))
    script = _build_five_scene_sleep_script_with_scene5_sensory_error()

    # Caso A: falla intento 1 (mantiene frase repetida), repara con éxito en intento 2
    repaired_scene5_attempt2 = (
        "Up in the sleeping loft, folded blankets wait beside a low wooden bunk and a stoneware pitcher of cool water. "
        "Along the cedar rafters, quiet shadows lengthen as a distant foghorn fades over the bay. "
        "Steady harbor rain murmurs against the slate shingles while the village settles deeper into rest. "
        "Every plank beneath the eaves remains still as gentle night air cools the narrow stairwell."
    )
    stub_second_try = _StubRepairLLM(
        [
            "Across the cedar rafters, warm golden tallow candlelight flickers softly above the quiet hearthstone.",
            repaired_scene5_attempt2,
        ]
    )
    repaired = script_stage.enforce_script_deterministic_qa_gate(
        resolved_job_id=script.job_id,
        script=script,
        channel_cfg=cfg,
        prompts_root=Path("prompts"),
        provider=stub_second_try,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
    )
    assert len(stub_second_try.calls) == 2
    assert "FORBIDDEN_PHRASES" in stub_second_try.calls[1]["system"]
    assert "warm golden tallow candlelight" in stub_second_try.calls[1]["system"].lower()
    assert repaired.scenes[4].narration_text == repaired_scene5_attempt2

    # Caso B: ambos intentos devuelven la frase repetida -> aborta tras 2 intentos
    stub_always_fails = _StubRepairLLM(
        [
            "Across the cedar rafters, warm golden tallow candlelight flickers softly above the quiet hearthstone.",
            script.scenes[4].narration_text,
        ]
    )
    with pytest.raises(DeterministicQAGateError, match="consecutive_sensory_repetition"):
        script_stage.enforce_script_deterministic_qa_gate(
            resolved_job_id=script.job_id,
            script=script,
            channel_cfg=cfg,
            prompts_root=Path("prompts"),
            provider=stub_always_fails,
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=1200,
        )
    assert len(stub_always_fails.calls) == 2


def test_wardrobe_historical_continuity_phrase_is_not_false_positive_sensory_repetition() -> None:
    """Detalles de continuidad histórica/vestimenta (`'woolen clothing and a waterproof cloak'`) no
    deben disparar falsos positivos en `detect_consecutive_sensory_motif_repetition` ni abortar el gate."""
    cfg, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))
    script = ScriptDocument(
        job_id="20261231_sleep_wardrobe_ok",
        channel_id=cfg.channel_id,
        title="Harbor Watch in 1848",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Wrapped in woolen clothing and a waterproof cloak, you pause beside the stone seawall "
                    "while slate clouds drift slowly above the harbor."
                ),
                visual_prompt="Seawall at night",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Still dressed in woolen clothing and a waterproof cloak, you step under the timber archway "
                    "where dry cedar boards creak faintly underfoot."
                ),
                visual_prompt="Timber archway at night",
                mood="calm",
            ),
        ],
    )
    assert detect_consecutive_sensory_motif_repetition(script.scenes) == []
    report = run_script_console_qa_gate(script, channel_cfg=cfg)
    assert not any(f.category == "consecutive_sensory_repetition" for f in report.findings)


def test_extract_consecutive_scene_avoid_phrases_feeds_next_scene_prompt() -> None:
    """El extractor de escenas consecutivas produce `avoid_phrases` desde la escena N (sin falsos
    positivos de vestimenta) y los templates de `sleep_history` incluyen el placeholder `{{avoid_phrases}}`."""
    scene_n_text = (
        "Wrapped in woolen clothing and a waterproof cloak, you rest beside the hearth. "
        "The scent of pine resin lingers while warm tallow candlelight flickers softly across the beams."
    )
    avoid = extract_consecutive_scene_avoid_phrases(scene_n_text, max_phrases=8)
    assert avoid, "Debe extraer frases sensoriales distintivas de la escena N"
    joined = " | ".join(avoid).lower()
    assert "scent of pine" in joined or "candlelight" in joined
    assert "woolen clothing and a waterproof cloak" not in joined

    en_prompt = Path("prompts/01b_block_writer_sleep.md").read_text(encoding="utf-8")
    es_prompt = Path("prompts/es/01b_block_writer_sleep.md").read_text(encoding="utf-8")
    assert "{{avoid_phrases}}" in en_prompt
    assert "{{avoid_phrases}}" in es_prompt
