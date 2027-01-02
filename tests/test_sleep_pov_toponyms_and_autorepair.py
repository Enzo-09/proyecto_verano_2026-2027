"""Tests unitarios para `pov_violation` (`second_person_pure`):
1. Exclusión de topónimos/lugares geográficos (`Loch Lomond`, `River Thames`, `Edinburgh Castle`) y whitelist de contexto.
2. Detección y auto-reparación dirigida en `[QA GATE SCRIPT-FINAL]` ante un protagonista paralelo humano real (`Thomas walked... he looked...`).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from src.models import HistoricalCard, Scene, ScriptDocument
from src.providers.llm import LLMResponse
from src.script_guards import (
    DeterministicQAGateError,
    detect_sleep_pov_violations,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

script_stage = importlib.import_module("src.stages.01_script")


class _StubPOVRepairLLM:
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
        self.calls.append({"system": system, "prompt": prompt})
        text = self._responses.pop(0) if self._responses else "You rest quietly beside the hearth."
        content: Any = json_schema(narration_text=text) if json_schema is not None else text
        return LLMResponse(
            content=content,
            input_tokens=10,
            output_tokens=10,
            model="stub-prose",
            estimated_cost_usd=0.0,
        )


def test_second_person_pure_allows_toponyms_like_loch_lomond_river_thames_and_edinburgh_castle() -> None:
    """Topónimos y monumentos (`Loch Lomond`, `River Thames`, `Edinburgh Castle`, `Glen Coe`,
    `St. Giles` y ubicaciones de `historical_card`) NO deben disparar `pov_violation`."""
    cfg, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))
    card = HistoricalCard(
        exact_period="1845",
        thumbnail_date_label="1845",
        specific_location="Loch Lomond, Balgownie, Scottish Highlands",
        verifiable_facts=["Peat hearths warmed stone cottages near Loch Lomond in winter."],
        period_material_vocabulary=["peat embers", "wool blanket", "tallow candle"],
        anachronisms_to_avoid=["electric lights"],
    )
    script = ScriptDocument(
        job_id="20261231_pov_toponyms_ok",
        channel_id=cfg.channel_id,
        title="Winter Night by Loch Lomond",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "You pull your heavy wool blanket tighter as Loch Lomond lies dark and glassy beneath pale clouds. "
                    "Far to the east, Edinburgh Castle stands silent above slate rooftops while soft mist drifts past St. Giles."
                ),
                visual_prompt="Loch Lomond at night",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "You remember how River Thames moves slowly past timber wharves before returning your gaze to the hearth. "
                    "Beyond the heather ridge, Glen Coe holds a deep winter hush while Balgownie rests under steady drizzle."
                ),
                visual_prompt="Stone cottage hearth",
                mood="calm",
            ),
        ],
    )

    assert detect_sleep_pov_violations(script.scenes, pov_mode="second_person_pure") == []
    report = run_script_console_qa_gate(script, channel_cfg=cfg, historical_card=card)
    assert not any(f.category == "pov_violation" for f in report.findings)


def test_second_person_pure_detects_and_auto_repairs_real_third_person_human_protagonist() -> None:
    """Un protagonista paralelo humano real en 3.ª persona (`Thomas walked... he looked...`)
    se detecta como `pov_violation` y se auto-repara en `[QA GATE SCRIPT-FINAL]` sin abortar el job."""
    cfg, _ = load_channel_config(Path("channels/scifi_hfy_en.yaml"))
    script = ScriptDocument(
        job_id="20261231_pov_autorepair",
        channel_id=cfg.channel_id,
        title="Midnight Along the Loch",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "You step onto the gravel path beside the stone cottage as Loch Lomond rests calm under silver cloud. "
                    "Peat smoke drifts gently from the low chimney into the still Highland air."
                ),
                visual_prompt="Stone cottage by Loch Lomond",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "You pause near the timber landing as dark ripples fade along the reeds. "
                    "Thomas walked slowly down the wet jetty while he looked across the bay and adjusted his lantern."
                ),
                visual_prompt="Timber jetty at night",
                mood="calm",
            ),
        ],
    )

    pre_report = run_script_console_qa_gate(script, channel_cfg=cfg)
    pov_errs = [e for e in pre_report.errors if e.category == "pov_violation"]
    assert len(pov_errs) == 1
    assert pov_errs[0].scene_id == 2
    assert "Thomas" in pov_errs[0].message
    assert "Thomas" in pov_errs[0].samples

    repaired_scene2 = (
        "You pause near the timber landing as dark ripples fade along the reeds. "
        "Slowly you walk down the wet jetty, looking across the bay while adjusting your brass lantern."
    )
    stub_llm = _StubPOVRepairLLM([repaired_scene2])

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

    assert len(stub_llm.calls) == 1
    assert "Thomas" in stub_llm.calls[0]["system"]
    assert "second_person_pure" in stub_llm.calls[0]["prompt"]
    # Escena 1 queda intacta; Escena 2 queda reparada en 2.ª persona pura
    assert repaired.scenes[0].narration_text == script.scenes[0].narration_text
    assert repaired.scenes[1].narration_text == repaired_scene2

    post_report = run_script_console_qa_gate(repaired, channel_cfg=cfg)
    assert not any(e.category == "pov_violation" for e in post_report.errors)

    # Si el LLM mantiene la violación tras 2 reintentos, aborta con DeterministicQAGateError
    stub_fails = _StubPOVRepairLLM([script.scenes[1].narration_text, script.scenes[1].narration_text])
    with pytest.raises(DeterministicQAGateError, match="pov_violation"):
        script_stage.enforce_script_deterministic_qa_gate(
            resolved_job_id=script.job_id,
            script=script,
            channel_cfg=cfg,
            prompts_root=Path("prompts"),
            provider=stub_fails,
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=1200,
        )
    assert len(stub_fails.calls) == 2
