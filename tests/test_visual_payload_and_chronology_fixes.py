from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from src.models import (
    ChannelConfig,
    Scene,
    SceneRegenerationOutput,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_consecutive_chronological_progression_issues,
    extract_chronological_years,
    is_unnatural_or_ungrammatical_chapter_title,
)
from src.visual_scenes import (
    EvidenceCardData,
    _extract_year_bounds,
    validate_card_year_consistency,
    validate_scenes_visual_payload,
)

stage_script = importlib.import_module("src.stages.01_script")
stage_video = importlib.import_module("src.stages.03_video")


def _make_archive_channel_cfg() -> ChannelConfig:
    return ChannelConfig.model_validate(
        {
            "channel_id": "horror_nosleep_en",
            "name": "Uncharted Archive",
            "channel_mode": "archive_documentary",
            "language": "en",
            "niche": "historical expeditions and archival survival",
            "source": {"type": "original"},
            "llm": {"provider": "openai_compatible", "model": "mock-model"},
            "tts": {"provider": "kokoro", "voice": "am_michael"},
            "audio": {},
            "visual": {
                "mode": "atmosphere",
                "resolution": "1920x1080",
                "fps": 30,
            },
            "packaging": {
                "thumbnail_template": "archive_documentary.html",
                "brand_colors": ["#E5A93C", "#11161D"],
            },
        }
    )


def _build_20261228_002_excerpt_script() -> ScriptDocument:
    """Reproduce fielmente las escenas problemáticas 1, 4 y 5 (más escenas puente) de `runs/20261228_002/02_script.json`."""
    return ScriptDocument(
        job_id="20261228_002",
        channel_id="horror_nosleep_en",
        title="Shackleton's Endurance: The Greatest Survival Story in Antarctica",
        language="en",
        target_duration_sec=810,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Events of 1874",
                narration_text=(
                    "Born on February 15, 1874, in County Kildare, Ireland, Ernest Henry Shackleton "
                    "would become a renowned Anglo-Irish Antarctic explorer."
                ),
                visual_prompt="Shipwrecked Endurance in pack ice, 1915-11-21",
                mood="mysterious",
                evidence_bullets=[
                    "Sir Ernest Henry Shackleton was born in 1874 in County Kildare, Ireland.",
                    "Preparations began in August 1914 with crew recruitment for the Weddell Sea expedition.",
                ],
                primary_year="1874-02-15",
                date_label="1874-02-15",
            ),
            Scene(
                scene_id=2,
                chapter_title="1880 Dublin Relocation",
                narration_text=(
                    "In 1880, Ernest Shackleton's father relocated the family to Dublin to study medicine "
                    "at Trinity College."
                ),
                visual_prompt="Victorian streetscape in Dublin, 1880",
                mood="atmospheric",
                evidence_bullets=[
                    "In 1880, Ernest Shackleton's father moved the family to Dublin to study medicine.",
                ],
                primary_year="1880",
                date_label="1880",
            ),
            Scene(
                scene_id=3,
                chapter_title="1888 Maritime Training",
                narration_text=(
                    "In 1888, Ernest Shackleton narrowly missed a Royal Navy cadetship at Dartmouth due to age limits."
                ),
                visual_prompt="Late nineteenth-century British merchant ship at port, 1888",
                mood="intriguing",
                evidence_bullets=[
                    "In 1888, Ernest Shackleton missed the Royal Navy cadetship due to financial and age limits.",
                ],
                primary_year="1888",
                date_label="1888",
            ),
            Scene(
                scene_id=4,
                chapter_title="1898 Maritime Records",
                narration_text=(
                    "Shackleton's early career culminated in his certification as a master mariner in 1898. "
                    "The subsequent year, 1900, saw Shackleton join Union-Castle Line on routes to South Africa. "
                    "Following the Endurance's catastrophic sinking in November 1915, Shackleton sailed toward "
                    "South Georgia Island. Upon landing at King George Bay in South Georgia, they crossed the "
                    "mountains to Stromness whaling station. A rescue mission then departed from Elephant Island "
                    "toward South Georgia."
                ),
                visual_prompt="Rescue mission departing from Elephant Island, 1916-05-21",
                mood="tense",
                evidence_bullets=[
                    "In 1898, Ernest Shackleton formally qualified as a master mariner following rigorous training.",
                    "In 1900, his employment with Union-Castle Line provided essential ocean navigation experience.",
                ],
                primary_year="1898",
                date_label="1898",
            ),
            Scene(
                scene_id=5,
                chapter_title="1907 Disappearance Investigation",
                narration_text=(
                    "Following the disastrous loss of the Endurance, Shackleton and his remaining crew sought "
                    "refuge on Elephant Island in the frigid Weddell Sea. During the Nimrod Expedition of "
                    "1907–1909, he established a new record Farthest South latitude of 88°23' S. His initial "
                    "foray into polar exploration came on Captain Robert Falcon Scott's Discovery expedition "
                    "of 1901–1904 before returning home early due to health concerns."
                ),
                visual_prompt="Shipwrecked Endurance in pack ice, 1915-11-21",
                mood="tense",
                evidence_bullets=[
                    "During 1907–1909, Shackleton set a new Farthest South record on the Nimrod Expedition.",
                    "Between 1901 and 1904, Shackleton served on Captain Scott's Discovery Expedition.",
                ],
                primary_year=None,
                date_label=None,
            ),
            Scene(
                scene_id=6,
                chapter_title="1916 Final Rescue",
                narration_text=(
                    "By August 1916, Shackleton returned aboard the Chilean tug Yelcho and evacuated every "
                    "remaining crew member from Elephant Island without a single fatality."
                ),
                visual_prompt="Steam tug approaching icy Antarctic shore, 1916-08-30",
                mood="reflective",
                evidence_bullets=[
                    "In August 1916, every stranded crew member was safely evacuated from Elephant Island.",
                ],
                primary_year="1916",
                date_label="1916",
            ),
        ],
    )


class _RecordingRepairLLM(LLMProvider):
    """LLM stub que registra prompts de reparación y devuelve un `SceneRegenerationOutput` predefinido."""

    def __init__(self, responses: list[SceneRegenerationOutput]) -> None:
        self.responses = list(responses)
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
        self.calls.append({"system": system, "prompt": prompt, "json_schema": json_schema})
        out = self.responses.pop(0) if self.responses else SceneRegenerationOutput(narration_text="Fallback text.")
        return LLMResponse(
            content=out,
            input_tokens=100,
            output_tokens=80,
            model="mock-model",
            estimated_cost_usd=0.0,
        )


def test_script_and_video_share_exact_visual_payload_validator() -> None:
    assert stage_script.validate_scenes_visual_payload is stage_video.validate_scenes_visual_payload
    assert stage_video.validate_scenes_visual_payload is validate_scenes_visual_payload


def test_chapter_title_quality_fixes_events_of_year_false_positive_and_subgenre_contamination() -> None:
    # 1) 'Events of 1874' NO debe disparar `dangling tail word 'of'`, pero SÍ `generic empty chapter_title`
    reason_events = is_unnatural_or_ungrammatical_chapter_title("Events of 1874")
    assert reason_events is not None
    assert "dangling tail word" not in reason_events
    assert "generic empty chapter_title" in reason_events

    reason_history = is_unnatural_or_ungrammatical_chapter_title("History of 1912")
    assert reason_history is not None
    assert "generic empty chapter_title" in reason_history

    # Un título realmente cortado en 'of' SÍ sigue disparando dangling tail word
    reason_dangling = is_unnatural_or_ungrammatical_chapter_title("The Events of")
    assert reason_dangling is not None
    assert "dangling tail word 'of'" in reason_dangling

    # 2) Contaminación de subgénero: '1907 Disappearance Investigation' en tema de expedición/supervivencia
    shackleton_topic = "Shackleton's Endurance: The Greatest Survival Story in Antarctica"
    reason_contaminated = is_unnatural_or_ungrammatical_chapter_title(
        "1907 Disappearance Investigation",
        topic=shackleton_topic,
    )
    assert reason_contaminated is not None
    assert "subgenre contamination" in reason_contaminated

    # En un tema que SÍ es de desaparición/investigación policial, se permite
    assert (
        is_unnatural_or_ungrammatical_chapter_title(
            "1948 Disappearance Investigation",
            topic="The Unexplained Disappearance of the Lighthouse Keepers",
        )
        is None
    )

    # 3) `derive_chapter_title_from_narration` no vuelve a generar 'Events of 1874' ni 'Disappearance Investigation'
    s1_derived = stage_script.derive_chapter_title_from_narration(
        "Born on February 15, 1874, in County Kildare, Ireland, Ernest Henry Shackleton became an explorer.",
        scene_id=1,
        total_scenes=6,
    )
    assert not s1_derived.lower().startswith("events of ")
    assert is_unnatural_or_ungrammatical_chapter_title(s1_derived, topic=shackleton_topic) is None

    s5_derived = stage_script.derive_chapter_title_from_narration(
        "During the Nimrod Expedition of 1907–1909 in Antarctica, Shackleton pushed toward the South Pole.",
        scene_id=5,
        total_scenes=6,
    )
    assert "disappearance" not in s5_derived.lower()
    assert is_unnatural_or_ungrammatical_chapter_title(s5_derived, topic=shackleton_topic) is None


def test_real_case_20261228_002_scenes_1_4_5_caught_by_visual_payload_validator() -> None:
    script = _build_20261228_002_excerpt_script()
    errors = validate_scenes_visual_payload(
        script,
        channel_mode="archive_documentary",
        requested_topic=script.title,
    )
    joined = "\n".join(errors)

    # Escena 1: título genérico + visual_prompt 1915 vs 1874-02-15 + evidence_bullet 1914 vs 1874-02-15
    assert any("scene 1 chapter_title" in e and "generic empty" in e for e in errors), joined
    assert any("scene 1 year discrepancy" in e and "visual_prompt" in e and "1915" in e for e in errors), joined
    assert any("scene 1 year discrepancy" in e and "evidence_bullets[2]" in e for e in errors), joined

    # Escena 4: visual_prompt 1916-05-21 vs 1898 + span > 5 años (1898–1915) + bullet 1900 vs 1898
    assert any("scene 4 year discrepancy" in e and "visual_prompt" in e and "1916" in e for e in errors), joined
    assert any("scene 4 temporal span discrepancy" in e and "1898–1915" in e for e in errors), joined
    assert any("scene 4 year discrepancy" in e and "evidence_bullets[2]" in e for e in errors), joined

    # Escena 5: título contaminado + visual_prompt 1915 vs 1907 + span > 5 años + rebobinado de evento ya resuelto
    # (el retroceso 1916 -> 1901-1909 es <= 25 años dentro del mismo período histórico central -> WARNING, no ERROR)
    assert any("scene 5 chapter_title" in e and "subgenre contamination" in e for e in errors), joined
    assert any("scene 5 year discrepancy" in e and "visual_prompt" in e and "1915" in e for e in errors), joined
    assert any("scene 5 chronological_progression (resolved_event_rewind)" in e for e in errors), joined
    prog_all = detect_consecutive_chronological_progression_issues(script.scenes)
    assert any(
        iss.scene_index == 5 and iss.kind == "backward_year_jump" and iss.severity == "warning"
        for iss in prog_all
    )


def test_chronological_progression_respects_is_flashback_true_in_outline() -> None:
    script = _build_20261228_002_excerpt_script()
    story_bible_flashback = StoryBible(
        canonical_subject="Shackleton's Endurance expedition",
        canonical_location="Weddell Sea, Antarctica",
        canonical_timeframe="1874-1916",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1898", event="Shackleton qualifies as master mariner."),
            StoryBibleTimelineEntry(date="1915", event="Endurance sinks in pack ice."),
        ],
        canonical_entities=["Ernest Shackleton", "Endurance", "Elephant Island", "South Georgia"],
        scene_outline=[
            StoryBibleSceneOutlineItem(scene_index=1, scene_title="Early Years", narrative_focus="Origins"),
            StoryBibleSceneOutlineItem(scene_index=2, scene_title="Dublin Move", narrative_focus="1880 move"),
            StoryBibleSceneOutlineItem(scene_index=3, scene_title="Training", narrative_focus="1888 sea training"),
            StoryBibleSceneOutlineItem(scene_index=4, scene_title="Rescue Departure", narrative_focus="1915-1916"),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Earlier Polar Expeditions",
                narrative_focus="Flashback to 1901-1909 expeditions",
                is_flashback=True,
            ),
            StoryBibleSceneOutlineItem(scene_index=6, scene_title="Final Rescue", narrative_focus="1916 rescue"),
        ],
    )
    issues = detect_consecutive_chronological_progression_issues(
        script.scenes,
        story_bible=story_bible_flashback,
    )
    assert not any(issue.scene_index == 5 for issue in issues)


def test_code_1171_slash_7_is_not_treated_as_year_anywhere() -> None:
    bullet_with_code = "Dry-cleaning code 1171/7 was found stitched inside the waistband of the trousers."
    assert extract_chronological_years(bullet_with_code, exclude_contextual_mentions=True) == []
    assert _extract_year_bounds(bullet_with_code) is None

    # ISO dates like 1916-05-21 ARE extracted accurately
    assert extract_chronological_years("Rescue mission departing from Elephant Island, 1916-05-21") == [1916]
    assert _extract_year_bounds("Rescue mission departing from Elephant Island, 1916-05-21") == (1916, 1916)

    # Validation on a 1948 scene with code 1171/7 produces ZERO year discrepancies
    somerton_script = ScriptDocument(
        job_id="test_1171",
        channel_id="horror_nosleep_en",
        title="The Somerton Man Mystery",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="1948 Forensic Evidence",
                narration_text=(
                    "In December 1948, Adelaide detectives inspected the garments and recorded "
                    "dry-cleaning code 1171/7 inside the waistband."
                ),
                visual_prompt="Archival forensic table with numbered garment tag, 1948-12-01",
                mood="mysterious",
                evidence_bullets=[bullet_with_code],
                primary_year="1948",
                date_label="DECEMBER 1948",
            )
        ],
    )
    assert validate_scenes_visual_payload(somerton_script, channel_mode="archive_documentary") == []

    card = EvidenceCardData(
        subject_header="SOMERTON MAN",
        file_number="FILE #1948-01",
        title="1948 Forensic Evidence",
        date="DECEMBER 1948",
        location="Adelaide, Australia",
        subjects="Unidentified Man",
        status="UNSOLVED",
        key_evidence=[bullet_with_code],
        excerpt_label="GARMENT TAG",
        excerpt_text="Code 1171/7 stitched inside waistband.",
    )
    assert validate_card_year_consistency(card) == []


def test_script_visual_payload_gate_reconciles_tight_range_and_repairs_scene_via_llm() -> None:
    channel_cfg = _make_archive_channel_cfg()
    prompts_root = Path("prompts")

    # Caso A: bullet refiere a un rango real y justificado (1898–1900) -> reconciliación determinista sin LLM
    tight_script = ScriptDocument(
        job_id="test_reconcile",
        channel_id="horror_nosleep_en",
        title="Shackleton's Endurance: The Greatest Survival Story in Antarctica",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="1898 Maritime Records",
                narration_text=(
                    "In 1898, Ernest Shackleton qualified as a master mariner, and by 1900 he joined "
                    "the Union-Castle Line on voyages between Britain and South Africa."
                ),
                visual_prompt="British merchant vessel departing port, 1898",
                mood="tense",
                evidence_bullets=[
                    "In 1898, Ernest Shackleton qualified as a master mariner after rigorous examinations.",
                    "In 1900, Shackleton joined Union-Castle Line on passenger routes to South Africa.",
                ],
                primary_year="1898",
                date_label="1898",
            )
        ],
    )
    idle_llm = _RecordingRepairLLM([])
    reconciled = stage_script.enforce_script_visual_payload_gate(
        resolved_job_id="test_reconcile",
        script=tight_script,
        channel_cfg=channel_cfg,
        prompts_root=prompts_root,
        provider=idle_llm,
        track=lambda r: r,
        temperature=0.5,
        configured_max_tokens=1024,
        requested_topic=tight_script.title,
    )
    assert len(idle_llm.calls) == 0
    assert reconciled.scenes[0].primary_year == "1898–1900"
    assert reconciled.scenes[0].date_label == "1898–1900"
    assert validate_scenes_visual_payload(reconciled, channel_mode="archive_documentary") == []

    # Caso B: visual_prompt contradictorio (1916-05-21 en escena 1898) -> dispara reparación dirigida con error exacto
    broken_script = ScriptDocument(
        job_id="test_repair",
        channel_id="horror_nosleep_en",
        title="Shackleton's Endurance: The Greatest Survival Story in Antarctica",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="1898 Maritime Records",
                narration_text=(
                    "In 1898, Ernest Shackleton earned his master mariner certificate in Britain."
                ),
                visual_prompt="Rescue mission departing from Elephant Island, 1916-05-21",
                mood="tense",
                evidence_bullets=[
                    "In 1898, Ernest Shackleton formally qualified as a master mariner.",
                ],
                primary_year="1898",
                date_label="1898",
            )
        ],
    )
    repair_llm = _RecordingRepairLLM(
        [
            SceneRegenerationOutput(
                narration_text="In 1898, Ernest Shackleton earned his master mariner certificate in Britain.",
                chapter_title="1898 Master Mariner Ticket",
                visual_prompt="British merchant ship logs and brass sextant in London port, 1898",
                evidence_bullets=[
                    "In 1898, Ernest Shackleton formally qualified as a British master mariner.",
                ],
                primary_year="1898",
                date_label="1898",
            )
        ]
    )
    repaired = stage_script.enforce_script_visual_payload_gate(
        resolved_job_id="test_repair",
        script=broken_script,
        channel_cfg=channel_cfg,
        prompts_root=prompts_root,
        provider=repair_llm,
        track=lambda r: r,
        temperature=0.5,
        configured_max_tokens=1024,
        requested_topic=broken_script.title,
    )
    assert len(repair_llm.calls) == 1
    assert "visual_prompt" in repair_llm.calls[0]["system"]
    assert "1916" in repair_llm.calls[0]["system"]
    assert "1898" in repaired.scenes[0].visual_prompt
    assert validate_scenes_visual_payload(repaired, channel_mode="archive_documentary") == []

    # Caso C: si el LLM no logra reparar el conflicto tras los reintentos, falla en `script` (nunca llega a `video`)
    failing_llm = _RecordingRepairLLM(
        [
            SceneRegenerationOutput(
                narration_text="In 1898, Ernest Shackleton earned his master mariner certificate.",
                visual_prompt="Rescue mission departing from Elephant Island, 1916-05-21",
            ),
            SceneRegenerationOutput(
                narration_text="In 1898, Ernest Shackleton earned his master mariner certificate.",
                visual_prompt="Rescue mission departing from Elephant Island, 1916-05-21",
            ),
        ]
    )
    with pytest.raises(RuntimeError, match="VISUAL_PAYLOAD_VALIDATION_ERROR"):
        stage_script.enforce_script_visual_payload_gate(
            resolved_job_id="test_fail",
            script=broken_script,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=failing_llm,
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=1024,
            requested_topic=broken_script.title,
        )


def test_scene8_stale_date_label_1237_1209_bc_vs_1190_1180_bc_and_1817_bullet_reconciles_and_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reproduce exactamente el fallo de Scene 8:
    `scene date '1237-1209 BC' conflicts with evidence_bullets[1] (1190 BC–1817) | [2] (1190 BC) | [3] (1180 BC)`.
    Verifica:
    1) Reconciliación inteligente de `date_label`/`primary_year` a `1190 BC–1180 BC` desde `narration_text` + mayoría de bullets.
    2) Reparación dirigida visual-only (`01p_repair_visual_metadata_only.md`) sin reescribir `narration_text`.
    3) Fallback determinista post-reparación si el LLM no corrige el bullet con `1817`: descarta ese bullet
       (quedan 2 bullets válidos en `1190 BC` y `1180 BC`), registra WARNING y no aborta `script`.
    """
    channel_cfg = _make_archive_channel_cfg()
    prompts_root = Path("prompts")

    scene8_narration = (
        "Between 1190 BC and 1180 BC, Ramses III mobilized Egyptian infantry and river fleets "
        "along the Nile Delta to repel the Sea Peoples coalition at the Battle of the Delta."
    )
    scene8_bullets = [
        "Reliefs carved after 1190 BC were later catalogued by European explorers in 1817.",
        "By 1190 BC, coastal fortresses along the Levant had already fallen to maritime raids.",
        "In 1180 BC, Ramses III recorded the naval victory at Medinet Habu.",
    ]

    bible = StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location="Eastern Mediterranean, Egypt",
        canonical_timeframe="1250 BC–1180 BC",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1237 BC", event="Early Sea Peoples raids strike Levantine coasts."),
            StoryBibleTimelineEntry(date="1190 BC", event="Coastal fortresses fall across the Levant."),
            StoryBibleTimelineEntry(date="1180 BC", event="Ramses III defeats the Sea Peoples at the Battle of the Delta."),
        ],
        canonical_entities=["Late Bronze Age Collapse", "Ramses III", "Sea Peoples", "Medinet Habu"],
        scene_outline=[
            *(
                StoryBibleSceneOutlineItem(
                    scene_index=i,
                    scene_title=f"Bronze Age Phase {i}",
                    narrative_focus=f"Regional crisis phase {i}.",
                    time_window=f"{1260 - i * 5} BC",
                )
                for i in range(1, 8)
            ),
            StoryBibleSceneOutlineItem(
                scene_index=8,
                scene_title="Battle of the Nile Delta",
                narrative_focus="Ramses III defends Egypt between 1190 BC and 1180 BC.",
                time_window="1190 BC–1180 BC",
                primary_milestone_date="1237-1209 BC",
                is_epilogue=False,
            ),
        ],
    )

    # 1) `derive_scene_date_from_own_context` deriva siempre desde la escena propia (`1190 BC–1180 BC`), nunca `1237-1209 BC`
    py, dl = stage_script.derive_scene_date_from_own_context(
        scene8_narration,
        outline_item=bible.scene_outline[-1],
        default_era="BC",
        is_epilogue=False,
    )
    assert py == "1190 BC–1180 BC"
    assert dl == "1190 BC–1180 BC"

    # 2) En `enforce_script_visual_payload_gate`, incluso si el LLM falla en quitar `1817` del bullet 1,
    #    Paso 1 corrige `date_label` a `1190 BC–1180 BC`, Paso 2 usa reparación solo de metadatos visuales
    #    sin tocar `narration_text`, y Paso 3 descarta el bullet outlier con WARNING.
    prior_scenes = [
        Scene(
            scene_id=i,
            chapter_title=f"Bronze Age Phase {i}",
            narration_text=f"Around {1260 - i * 5} BC, Eastern Mediterranean trade networks faced mounting disruption.",
            visual_prompt=f"Bronze Age harbor under dusk sky, {1260 - i * 5} BC",
            mood="tense",
            primary_year=f"{1260 - i * 5} BC",
            date_label=f"{1260 - i * 5} BC",
        )
        for i in range(1, 8)
    ]
    script_scene8 = ScriptDocument(
        job_id="20261229_scene8_test",
        channel_id="horror_nosleep_en",
        title="The Bronze Age Collapse",
        language="en",
        target_duration_sec=180,
        scenes=[
            *prior_scenes,
            Scene(
                scene_id=8,
                chapter_title="Battle of the Nile Delta",
                narration_text=scene8_narration,
                visual_prompt="Ancient Egyptian river fleet defending the Nile Delta, 1180 BC",
                mood="dramatic",
                evidence_bullets=list(scene8_bullets),
                primary_year="1237-1209 BC",
                date_label="1237-1209 BC",
            ),
        ],
    )

    # El validador inicial detecta el conflicto de `1237-1209 BC` + rango `BC–AD` (`1190 BC–1817`)
    initial_errs = validate_scenes_visual_payload(
        script_scene8,
        channel_mode="archive_documentary",
        story_bible=bible,
        requested_topic=script_scene8.title,
    )
    assert any("cross_era_range" in e and "1190 BC–1817" in e for e in initial_errs)
    assert any("1237-1209 BC" in e for e in initial_errs)

    stubborn_visual_llm = _RecordingRepairLLM(
        [
            SceneRegenerationOutput(
                narration_text="SHOULD NOT OVERWRITE APPROVED NARRATION.",
                evidence_bullets=list(scene8_bullets),
                primary_year="1190 BC–1180 BC",
                date_label="1190 BC–1180 BC",
            ),
            SceneRegenerationOutput(
                narration_text="SHOULD NOT OVERWRITE APPROVED NARRATION.",
                evidence_bullets=list(scene8_bullets),
                primary_year="1190 BC–1180 BC",
                date_label="1190 BC–1180 BC",
            ),
        ]
    )

    with caplog.at_level("WARNING"):
        repaired_script = stage_script.enforce_script_visual_payload_gate(
            resolved_job_id="20261229_scene8_test",
            script=script_scene8,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=stubborn_visual_llm,
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=1024,
            story_bible=bible,
            requested_topic=script_scene8.title,
        )

    # Paso 2 usó reparación visual-only sin tocar `narration_text`
    assert len(stubborn_visual_llm.calls) == 2
    assert "DO NOT rewrite `narration_text`" in str(stubborn_visual_llm.calls[0]["system"])
    repaired_s8 = repaired_script.scenes[-1]
    assert repaired_s8.narration_text == scene8_narration
    assert repaired_s8.date_label == "1190 BC–1180 BC"
    assert repaired_s8.primary_year == "1190 BC–1180 BC"
    # El bullet con `1817` fue descartado en el fallback determinista quedando 2 bullets limpios
    assert len(repaired_s8.evidence_bullets) == 2
    assert all("1817" not in b for b in repaired_s8.evidence_bullets)
    assert any(
        "VISUAL PAYLOAD FALLBACK" in rec.getMessage() and rec.levelname == "WARNING"
        for rec in caplog.records
    )
    assert (
        validate_scenes_visual_payload(
            repaired_script,
            channel_mode="archive_documentary",
            story_bible=bible,
            requested_topic=script_scene8.title,
        )
        == []
    )


def test_epilogue_allows_ancient_and_modern_bullets_but_bans_cross_millennium_date_label() -> None:
    """En escena final (`is_epilogue: true`), los bullets pueden mencionar hito antiguo + redescubrimiento moderno
    con un `date_label` limpio (`1190 BC–1180 BC` o `Aftermath & Legacy`), pero un `date_label` tipo `1190 BC–1817`
    siempre es rechazado.
    """
    epilogue_bible = StoryBible(
        canonical_subject="Late Bronze Age Collapse",
        canonical_location="Eastern Mediterranean, Egypt",
        canonical_timeframe="1250 BC–1817",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1180 BC", event="Ramses III defeats the Sea Peoples."),
            StoryBibleTimelineEntry(date="1817", event="Scholars document the Medinet Habu reliefs."),
        ],
        canonical_entities=["Late Bronze Age Collapse", "Ramses III", "Medinet Habu"],
        scene_outline=[
            *(
                StoryBibleSceneOutlineItem(
                    scene_index=i,
                    scene_title=f"Bronze Age Phase {i}",
                    narrative_focus=f"Regional crisis phase {i}.",
                    time_window=f"{1260 - i * 5} BC",
                )
                for i in range(1, 8)
            ),
            StoryBibleSceneOutlineItem(
                scene_index=8,
                scene_title="Legacy of the Collapse",
                narrative_focus="Historical aftermath and modern rediscovery.",
                time_window="1180 BC+",
                is_epilogue=True,
                open_end=True,
            ),
        ],
    )
    epilogue_prior = [
        Scene(
            scene_id=i,
            chapter_title=f"Bronze Age Phase {i}",
            narration_text=f"Around {1260 - i * 5} BC, coastal kingdoms recorded severe trade disruptions.",
            visual_prompt=f"Bronze Age citadel, {1260 - i * 5} BC",
            mood="tense",
            primary_year=f"{1260 - i * 5} BC",
            date_label=f"{1260 - i * 5} BC",
        )
        for i in range(1, 8)
    ]
    epilogue_scene_clean = Scene(
        scene_id=8,
        chapter_title="Legacy of the Collapse",
        narration_text=(
            "After the 1180 BC Battle of the Delta, palace economies vanished until archaeologists "
            "and epigraphers in 1817 began recording the reliefs at Medinet Habu."
        ),
        visual_prompt="Weathered temple reliefs at Medinet Habu at dusk.",
        mood="calm",
        evidence_bullets=[
            "Reliefs carved after 1190 BC were later catalogued by European explorers in 1817.",
            "In 1180 BC, Ramses III documented the naval clash on the walls of Medinet Habu.",
        ],
        primary_year="1190 BC–1180 BC",
        date_label="1190 BC–1180 BC",
    )
    clean_script = ScriptDocument(
        job_id="20261229_epilogue_ok",
        channel_id="horror_nosleep_en",
        title="The Bronze Age Collapse",
        language="en",
        target_duration_sec=120,
        scenes=[*epilogue_prior, epilogue_scene_clean],
    )
    assert (
        validate_scenes_visual_payload(
            clean_script,
            channel_mode="archive_documentary",
            story_bible=epilogue_bible,
            requested_topic=clean_script.title,
        )
        == []
    )

    # Pero un `date_label` absurdo `BC–AD` (`1190 BC–1817`) sí se rechaza explícitamente
    bad_label_script = clean_script.model_copy(
        update={
            "scenes": [
                *epilogue_prior,
                epilogue_scene_clean.model_copy(
                    update={"primary_year": "1190 BC–1817", "date_label": "1190 BC–1817"}
                ),
            ]
        }
    )
    bad_errs = validate_scenes_visual_payload(
        bad_label_script,
        channel_mode="archive_documentary",
        story_bible=epilogue_bible,
        requested_topic=clean_script.title,
    )
    assert any("cross_era_range" in e and "1190 BC–1817" in e for e in bad_errs)


def test_fake_code_1171_7_in_date_label_stays_hard_fail_while_narration_code_is_ignored() -> None:
    """Caso código `1171/7`:
    - Si `1171/7` está solo en `narration_text` o `evidence_bullets` con `date_label='1948'`, NO da falso positivo.
    - Si `date_label` contiene un código falso (`'1171-1948'` derivado de `1171/7` o `'1171/7'`),
      el fallback determinista NO lo oculta y mantiene HARD FAIL (`VISUAL_PAYLOAD_VALIDATION_ERROR`).
    """
    channel_cfg = _make_archive_channel_cfg()
    prompts_root = Path("prompts")

    clean_code_script = ScriptDocument(
        job_id="20261229_code_ok",
        channel_id="horror_nosleep_en",
        title="The Somerton Man",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Dry Cleaning Tag Evidence",
                narration_text=(
                    "In December 1948, Adelaide detectives examined dry-cleaning mark 1171/7 "
                    "stitched inside the coat pocket of the unidentified man."
                ),
                visual_prompt="Vintage wool coat pocket with stitched laundry tag, 1948.",
                mood="mysterious",
                evidence_bullets=[
                    "Detectives logged dry-cleaning code 1171/7 inside the coat in December 1948.",
                ],
                primary_year="1948",
                date_label="1948",
            )
        ],
    )
    assert (
        validate_scenes_visual_payload(
            clean_code_script,
            channel_mode="archive_documentary",
            requested_topic=clean_code_script.title,
        )
        == []
    )

    # Si `date_label` trae el código falso `1171-1948` y el LLM no lo corrige, DEBE mantenerse HARD FAIL
    bad_code_script = clean_code_script.model_copy(
        update={
            "scenes": [
                clean_code_script.scenes[0].model_copy(
                    update={"primary_year": "1171-1948", "date_label": "1171-1948"}
                )
            ]
        }
    )
    bad_code_llm = _RecordingRepairLLM(
        [
            SceneRegenerationOutput(
                narration_text=clean_code_script.scenes[0].narration_text,
                primary_year="1171-1948",
                date_label="1171-1948",
            ),
            SceneRegenerationOutput(
                narration_text=clean_code_script.scenes[0].narration_text,
                primary_year="1171-1948",
                date_label="1171-1948",
            ),
        ]
    )
    with pytest.raises(RuntimeError, match="VISUAL_PAYLOAD_VALIDATION_ERROR"):
        stage_script.enforce_script_visual_payload_gate(
            resolved_job_id="20261229_code_fail",
            script=bad_code_script,
            channel_cfg=channel_cfg,
            prompts_root=prompts_root,
            provider=bad_code_llm,
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=1024,
            requested_topic=bad_code_script.title,
        )


def test_mary_celeste_scene4_1872_to_scene5_1863_1867_in_story_bible_passes_qa_gate_without_error() -> None:
    """Caso exacto `job 20261230_002`: Scene 4 (1872) -> Scene 5 (1863–1867 antecedentes en Story Bible)
    debe pasar `QA GATE SCRIPT-FINAL` (`run_script_console_qa_gate`) sin ningún `ERROR` de
    `chronological_discipline` ni warning truncado de `'Arthur Conan'`.
    """
    from src.models import BlueprintBlock, FactSheet, ScriptBlueprint
    from src.script_guards import (
        detect_internal_fact_consistency_issues,
        normalize_story_bible_outline,
        run_script_console_qa_gate,
    )
    from src.utils import load_channel_config

    story_bible = StoryBible(
        canonical_subject="Mary Celeste",
        canonical_location="Atlantic Ocean, off the Azores",
        canonical_timeframe="1860-1885",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1861", event="Launched as Amazon in Parrsboro, Nova Scotia."),
            StoryBibleTimelineEntry(date="1863", event="Parker succeeded by William Thompson as captain until 1867."),
            StoryBibleTimelineEntry(date="1872", event="Dei Gratia finds Mary Celeste adrift off the Azores."),
        ],
        canonical_entities=[
            "Mary Celeste",
            "Benjamin Spooner Briggs",
            "Oliver Deveau",
            "Dei Gratia",
            "William Thompson",
            "Arthur Conan Doyle",
            "New York City",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Mysterious Departure",
                narrative_focus="Mary Celeste departs New York City in November 1872.",
                time_window="1872",
                events_covered=["Mary Celeste left New York City for Genoa on November 7, 1872."],
                is_flashback=False,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="Constructed in Nova Scotia",
                narrative_focus="Built as Amazon in Nova Scotia in 1860-1861.",
                time_window="1860–1861",
                events_covered=["Launched as Amazon in Parrsboro, Nova Scotia, on May 18, 1861."],
                is_flashback=False,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=3,
                scene_title="Discovered by Dei Gratia",
                narrative_focus="Dei Gratia discovers Mary Celeste adrift in December 1872.",
                time_window="1872",
                events_covered=["On December 4, 1872, Dei Gratia found Mary Celeste adrift."],
                is_flashback=False,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=4,
                scene_title="Last Log Entry",
                narrative_focus="Final logbook entry dated November 25, 1872.",
                time_window="1872",
                events_covered=["The last entry in the log was dated November 25, 1872."],
                is_flashback=False,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=5,
                scene_title="Chronicle (1863–1867)",
                narrative_focus="Captain Parker succeeded by William Thompson, who remained in command until 1867.",
                time_window="1861–1867",
                events_covered=["In 1863, Parker was succeeded by William Thompson, who remained in command until 1867."],
                is_flashback=False,
            ),
            StoryBibleSceneOutlineItem(
                scene_index=6,
                scene_title="Enduring Legacy",
                narrative_focus="Later accounts including Arthur Conan Doyle.",
                time_window="1872+",
                is_epilogue=True,
                open_end=True,
            ),
        ],
    )

    blueprint = ScriptBlueprint(
        working_topic="The Mary Celeste Mystery",
        era_and_setting="Atlantic Ocean, 1860–1885",
        core_angle="Maritime archive investigation of the Mary Celeste.",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(confirmed_facts=["Mary Celeste was found adrift in December 1872."]),
        visual_anchors=["brigantine under partial sail"],
        blocks=[
            BlueprintBlock(block_index=i, title=f"Block {i}", target_words=80, purpose="rising_detail", beats=[f"Beat {i}"])
            for i in range(1, 7)
        ],
        story_bible=story_bible,
    )

    script = ScriptDocument(
        job_id="20261230_002_test",
        channel_id="horror_nosleep_en",
        title="The Mary Celeste: Adrift and Abandoned in the Atlantic (1872)",
        language="en",
        target_duration_sec=300,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Departure from New York",
                narration_text=(
                    "On November 7, 1872, Captain Benjamin Spooner Briggs sailed the brigantine Mary Celeste "
                    "out of New York City bound for Genoa with a cargo of industrial alcohol. "
                    "First mate Oliver Deveau and seven seasoned sailors manned the decks."
                ),
                visual_prompt="Brigantine leaving New York harbor, 1872",
                mood="mysterious",
                primary_year="1872",
                date_label="1872",
            ),
            Scene(
                scene_id=2,
                chapter_title="Origins in Nova Scotia",
                narration_text=(
                    "Shipwrights laid the vessel's keel in late 1860 at Spencers Island in Nova Scotia. "
                    "Launched on May 18, 1861 under the name Amazon, she entered transatlantic commerce."
                ),
                visual_prompt="Shipyard on Spencers Island, 1861",
                mood="atmospheric",
                primary_year="1860–1861",
                date_label="1860–1861",
            ),
            Scene(
                scene_id=3,
                chapter_title="Sighting by Dei Gratia",
                narration_text=(
                    "On December 4, 1872, the Canadian brigantine Dei Gratia spotted Mary Celeste drifting "
                    "four hundred nautical miles west of the Azores. Her sails stood partially set and the lifeboat was gone."
                ),
                visual_prompt="Two brigantines meeting in the Atlantic, 1872",
                mood="intriguing",
                primary_year="1872",
                date_label="1872",
            ),
            Scene(
                scene_id=4,
                chapter_title="Final Logbook Entry",
                narration_text=(
                    "Inside the mate's cabin, boarders inspected the daily logbook whose final entry read "
                    "November 25, 1872 at eight in the morning. Supplies remained intact while the crew had vanished."
                ),
                visual_prompt="Open maritime logbook on wooden desk, 1872",
                mood="tense",
                primary_year="1872",
                date_label="1872",
            ),
            Scene(
                scene_id=5,
                chapter_title="Earlier Voyages of Amazon",
                narration_text=(
                    "Following Captain Parker's departure in 1863, William Thompson assumed command of the vessel "
                    "and sailed transatlantic timber routes until 1867. In October 1867 a storm drove Amazon ashore "
                    "near Cape Breton Island before salvors later refitted her."
                ),
                visual_prompt="Wooden brigantine navigating Atlantic swells, 1863-1867",
                mood="tense",
                primary_year="1863–1867",
                date_label="1863–1867",
            ),
            Scene(
                scene_id=6,
                chapter_title="Enduring Maritime Legacy",
                narration_text=(
                    "Years after 1872, writers including Arthur Conan Doyle popularized dramatic theories "
                    "around the abandoned brigantine, yet admiralty archives still record no definitive answer."
                ),
                visual_prompt="Archival maritime court ledger in dim light, 1884",
                mood="reflective",
                primary_year="1872+",
                date_label="1872+",
            ),
        ],
    )

    channel_cfg, _ = load_channel_config(Path("channels/horror_nosleep_en.yaml"))

    # 1) QA GATE SCRIPT-FINAL debe pasar SIN ERROR de `chronological_discipline`
    report = run_script_console_qa_gate(
        script,
        channel_cfg=channel_cfg,
        blueprint=blueprint,
    )
    chrono_errors = [f for f in report.errors if f.category == "chronological_discipline"]
    assert chrono_errors == [], [f.message for f in chrono_errors]
    assert report.errors == [], [f.message for f in report.errors]

    # 2) Ningún warning truncado por `'Arthur Conan'` cuando `Arthur Conan Doyle` está en Story Bible
    consistency_findings = detect_internal_fact_consistency_issues(
        script.scenes,
        story_bible=story_bible,
        channel_mode="archive_documentary",
    )
    assert not any("Arthur Conan" in msg for _, _, msg in consistency_findings), consistency_findings

    # 3) Normalización automática del outline marca `is_flashback=True` si el año inicial de Escena i
    #    es menor al año máximo alcanzado en CUALQUIER escena previa 1..i-1 (no solo i-1)
    norm_sb, changed = normalize_story_bible_outline(story_bible, blueprint=blueprint)
    assert changed is True
    assert norm_sb.scene_outline[1].is_flashback is True  # Scene 2 (1860-1861) < Scene 1 (1872)
    assert norm_sb.scene_outline[4].is_flashback is True  # Scene 5 (1861-1867) < Scene 4 (1872)


def test_modern_backward_jump_severity_and_qa_gate_autorepair() -> None:
    """Sin justificación en Story Bible:
    - Retroceso moderno <= 25 años -> `warning` (no `error`).
    - Retroceso moderno > 25 años -> `error` y entra al loop de auto-reparación dirigida de `QA GATE SCRIPT-FINAL`.
    """
    from src.script_guards import detect_internal_fact_consistency_issues
    from src.utils import load_channel_config

    # Caso A: retroceso de 9 años (1872 -> 1863) sin Story Bible -> WARNING
    scenes_warn = [
        Scene(scene_id=1, chapter_title="Departure", narration_text="In 1872, Mary Celeste left New York harbor.", visual_prompt="Harbor", mood="mysterious"),
        Scene(scene_id=2, chapter_title="Discovery", narration_text="In December 1872, Dei Gratia sighted the derelict vessel.", visual_prompt="Sea", mood="tense"),
        Scene(scene_id=3, chapter_title="Logbook", narration_text="The final log entry was written on November 25, 1872.", visual_prompt="Log", mood="tense"),
        Scene(scene_id=4, chapter_title="Background", narration_text="Between 1863 and 1867, William Thompson commanded the vessel across the Atlantic.", visual_prompt="Ship", mood="calm"),
    ]
    warn_issues = detect_consecutive_chronological_progression_issues(scenes_warn)
    assert any(iss.scene_index == 4 and iss.kind == "backward_year_jump" and iss.severity == "warning" for iss in warn_issues)
    assert not any(iss.scene_index == 4 and iss.severity == "error" for iss in warn_issues)

    # Caso B: retroceso de 42 años (1872 -> 1830) sin Story Bible -> ERROR y auto-reparado por `enforce_script_deterministic_qa_gate`
    scenes_err = [
        Scene(scene_id=1, chapter_title="Departure", narration_text="In 1872, Mary Celeste left New York harbor for Genoa with industrial alcohol aboard.", visual_prompt="Harbor", mood="mysterious"),
        Scene(scene_id=2, chapter_title="Discovery", narration_text="In December 1872, Dei Gratia sighted the derelict brigantine drifting off the Azores.", visual_prompt="Sea", mood="tense"),
        Scene(scene_id=3, chapter_title="Logbook", narration_text="On November 25, 1872, the mate recorded the ship's final coordinates near Santa Maria.", visual_prompt="Log", mood="tense"),
        Scene(scene_id=4, chapter_title="Hearing", narration_text="Back in 1830, coastal shipyards along the Atlantic drafted early maritime statutes for cargo ships.", visual_prompt="Court", mood="calm"),
    ]
    err_issues = detect_consecutive_chronological_progression_issues(scenes_err)
    assert any(iss.scene_index == 4 and iss.kind == "backward_year_jump" and iss.severity == "error" for iss in err_issues)

    channel_cfg, _ = load_channel_config(Path("channels/horror_nosleep_en.yaml"))
    script_err = ScriptDocument(
        job_id="20261230_chrono_repair",
        channel_id=channel_cfg.channel_id,
        title="The Mary Celeste Mystery",
        language="en",
        target_duration_sec=120,
        scenes=scenes_err,
    )
    repair_llm = _RecordingRepairLLM(
        [
            SceneRegenerationOutput(
                narration_text=(
                    "In early 1873, the Vice Admiralty Court in Gibraltar opened salvage hearings "
                    "to examine the vessel's hull, cargo manifests, and boarding testimony."
                )
            )
        ]
    )
    repaired = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261230_chrono_repair",
        script=script_err,
        channel_cfg=channel_cfg,
        prompts_root=Path("prompts"),
        provider=repair_llm,
        track=lambda r: r,
        temperature=0.5,
        configured_max_tokens=1024,
    )
    assert len(repair_llm.calls) == 1
    assert "1830" in repair_llm.calls[0]["system"]
    assert "1873" in repaired.scenes[3].narration_text

    # Caso C: extractor greedy de 2-4 palabras captura `Arthur Conan Doyle` completo (no `Arthur Conan`)
    empty_sb = StoryBible(
        canonical_subject="Mary Celeste",
        canonical_location="Atlantic Ocean",
        canonical_timeframe="1872",
        verified_timeline=[StoryBibleTimelineEntry(date="1872", event="Found adrift.")],
        canonical_entities=["Mary Celeste", "Dei Gratia"],
        scene_outline=[
            StoryBibleSceneOutlineItem(scene_index=1, scene_title="S1", narrative_focus="F1"),
            StoryBibleSceneOutlineItem(scene_index=2, scene_title="S2", narrative_focus="F2"),
            StoryBibleSceneOutlineItem(scene_index=3, scene_title="S3", narrative_focus="F3"),
        ],
    )
    unlisted_scenes = [
        Scene(scene_id=1, chapter_title="S1", narration_text="Mary Celeste sailed in 1872.", visual_prompt="Ship", mood="calm"),
        Scene(scene_id=2, chapter_title="S2", narration_text="Dei Gratia found her adrift.", visual_prompt="Sea", mood="tense"),
        Scene(scene_id=3, chapter_title="S3", narration_text="Later, Arthur Conan Doyle published a fictionalized story.", visual_prompt="Book", mood="reflective"),
    ]
    unlisted_findings = detect_internal_fact_consistency_issues(
        unlisted_scenes,
        story_bible=empty_sb,
        channel_mode="archive_documentary",
    )
    assert any("'Arthur Conan Doyle'" in msg for _, _, msg in unlisted_findings), unlisted_findings
    assert not any("'Arthur Conan'" in msg for _, _, msg in unlisted_findings), unlisted_findings
