"""Tests unitarios de regresión para el QA gate determinístico (pre-TTS y pre-render) — Prueba 10.

Valida los 5 bloqueos usando los casos reales de Roanoke (`20261227_002`) y
Bedtime Stories (`20261227_001`) de la prueba 10:
1. Meta-leak blocker (`sleep_history` y todos los perfiles).
2. Anti-restart / cross-scene duplication gate (`SCENE_CONTINUITY_OR_RESTART_ERROR`) +
   regeneración pasando bloque explícito `forbidden_repeated_facts`.
3. Grounding de visuales (`map_route`, `timeline`, `evidence_card`) con fallback automático.
4. Ban configurable por canal de clichés/nombres de LLM + penalización >40% mismo inicio de oración.
5. Diccionario de pronunciación `pronunciation_lexicon.json` pre-TTS (Kokoro) preservando subtítulos.
"""

from __future__ import annotations

import importlib
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.models import (
    AudioConfig,
    AudioManifest,
    ChannelConfig,
    FactSheet,
    FactSheetEntity,
    LLMConfig,
    PackagingConfig,
    Scene,
    SceneRegenerationOutput,
    SceneTiming,
    ScriptConfig,
    ScriptDocument,
    SourceConfig,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
    TTSConfig,
    TimestampsDocument,
    VisualConfig,
    WordTimestamp,
    save_json_model,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.providers.tts import TTS_CHANNELS, TTS_SAMPLE_RATE, KokoroTTSProvider, TTSProvider, build_tts_provider
from src.script_guards import (
    DeterministicQAGateError,
    SceneContinuityOrRestartError,
    build_forbidden_repeated_facts_block,
    detect_configurable_banned_cliches,
    detect_configurable_banned_names,
    detect_meta_leaks,
    detect_same_starter_monotony,
    detect_scene1_outro_patterns,
    detect_scene_continuity_or_restart,
    enforce_script_qa_gate,
    run_script_console_qa_gate,
)
from src.subtitles import align_timestamps_with_script, compile_ass_subtitles, compile_srt_captions
from src.tts_text_normalizer import (
    load_pronunciation_lexicon,
    normalize_text_for_tts,
    sanitize_text_for_tts,
)
from src.utils import load_channel_config
from src.visual_scenes import (
    EvidenceCardData,
    build_evidence_card_data,
    extract_distinct_timeline_entries,
    extract_map_place_labels,
    is_broken_or_incomplete_bullet,
    render_documentary_plate,
    validate_evidence_bullets,
    validate_evidence_card,
    validate_map_route_nodes,
    validate_map_route_waypoints,
    validate_timeline_entries,
)

stage_script = importlib.import_module("src.stages.01_script")
stage_audio = importlib.import_module("src.stages.02_audio")
stage_video = importlib.import_module("src.stages.03_video")

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Casos reales de la prueba 10 (Roanoke 20261227_002 y Bedtime Stories 20261227_001)
# ---------------------------------------------------------------------------

PRUEBA10_BEDTIME_SCENE_1 = (
    "The fire crackles softly in the hearth, casting a warm glow over the room. "
    "The walls are lined with wooden shelves, holding pottery and tools. "
    "The air is cool and slightly damp, with a hint of earth and pine. "
    "The stones of the hearth are warm to the touch, and the scent of burning wood fills the space. "
    "A wool blanket is draped over the back of a nearby chair, ready for use. "
    "The night is calm, with a gentle breeze rustling the leaves outside. "
    "The stars twinkle brightly through the window, casting a steady light. "
    "The silence is comforting, broken only by the occasional distant hoot of an owl. "
    "The room is simple and practical, with a low table in the center, a few chairs, and a small chest by the door. "
    "The narrator is seated beside the hearth, legs crossed, wearing a simple wool tunic and trousers, "
    "with a cloak draped over the chair beside them. "
    "The time is late evening, and the fire is the only source of light. "
    "The weather is mild, with a light breeze."
)

PRUEBA10_BEDTIME_SCENE_2 = (
    "Dr. Elena Vasquez stood at the edge of the silent mountain peak, her eyes scanning the starlit sky. "
    "The Astronomy Observatory was a marvel of modern engineering, its dome glistening under the moonlight. "
    "She adjusted her telescope, feeling the cool mountain air against her skin. "
    "The air was crisp, and the silence was comforting. "
    "Elena had spent countless nights here, each one bringing new wonders and insights into the vast expanse of the universe."
)

PRUEBA10_ROANOKE_SCENE_1 = (
    "In 1587, the Roanoke Colony, established on Roanoke Island in North Carolina, under the leadership of "
    "Governor John White, faced an unexplained disappearance. The colony was founded with 115 settlers, "
    "including men, women, and children, sent by Sir Walter Raleigh to establish a permanent English settlement "
    "in North America. Life at Roanoke Island was harsh, with settlers struggling against the unforgiving environment. "
    "The colony's survival depended on the local Native American tribes, particularly the Croatoan, who provided "
    "essential support. The settlers built wooden planks and iron tools, crafted pottery, and wore European clothing, "
    "all of which were crucial for their daily lives. They also stored gunpowder and other supplies to defend against "
    "potential threats. However, in 1590, when John White returned to Roanoke Island from a supply run, he found the "
    "colony abandoned. The only clue left behind was the word CROATOAN carved into a tree, sparking speculation about "
    "their fate. This enigma puzzled historians for centuries, leaving no definitive answer. The Roanoke Colony, a "
    "pivotal moment in early American history, remains a riddle wrapped in a mystery, its end still unknown. The word "
    "CROATOAN carved into the tree stump stood as a haunting reminder of the colony's vanishing act, a puzzle that "
    "continues to intrigue scholars and enthusiasts alike."
)

PRUEBA10_ROANOKE_SCENE_2 = (
    "Upon establishing the Roanoke Colony in 1587, the settlers faced immediate challenges in building a sustainable "
    "settlement. The colony, led by Governor John White, was composed of 115 settlers, including men, women, and "
    "children, all of whom had to endure harsh conditions and limited resources. They built shelters using wooden "
    "planks and iron tools, cultivated crops, and established a rudimentary economy. The settlers' daily lives were "
    "fraught with danger, as they faced the threat of Native American raids and the constant struggle to survive in a "
    "new and unforgiving environment. By early 1588, the situation had become dire, and John White, concerned about "
    "the growing threat of the Spanish Armada, returned to England for supplies and reinforcements. Upon his return, "
    "he found the colony abandoned, with no signs of conflict or death. The only clue left behind was the word "
    "CROATOAN carved into a tree. This mysterious message, coupled with the absence of the colonists, sparked theories "
    "and speculations that continue to intrigue historians and enthusiasts. The Roanoke Colony's fate remains one of "
    "the most enduring mysteries in early American history, with no concrete evidence to explain the disappearance of "
    "the 115 settlers."
)


def _write_dummy_wav(path: Path, duration_sec: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for i in range(int(TTS_SAMPLE_RATE * duration_sec)):
        val = int(8000 * math.sin(2.0 * math.pi * 440.0 * i / TTS_SAMPLE_RATE))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes(bytes(frames))


class _ShouldNotRunTTS(TTSProvider):
    def __init__(self) -> None:
        self.called = False

    def synthesize(self, text: str, voice: str, output_wav: Path, speed: float = 1.0) -> float:
        self.called = True
        _write_dummy_wav(output_wav)
        return 0.25


def _make_channel(
    mode: str = "archive_documentary",
    *,
    language: str = "en",
    banned_cliches: list[str] | None = None,
    banned_names: list[str] | None = None,
    max_same_starter_ratio: float = 0.40,
) -> ChannelConfig:
    return ChannelConfig(
        channel_id="test_qa_p10",
        name="Test QA P10",
        channel_mode=mode,  # type: ignore[arg-type]
        language=language,
        niche="historical mysteries",
        source=SourceConfig(type="original"),
        script=ScriptConfig(
            banned_cliches=banned_cliches or [],
            banned_names=banned_names or [],
            max_same_starter_ratio=max_same_starter_ratio,
        ),
        llm=LLMConfig(provider="openai"),
        tts=TTSConfig(provider="kokoro", voice="am_onyx"),
        audio=AudioConfig(ambient_track=None, target_lufs=-15.0),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720", burn_subtitles=False),
        packaging=PackagingConfig(thumbnail_template="tpl.html", brand_colors=["#111111"]),
    )


# ---------------------------------------------------------------------------
# 1. Meta-leak blocker (sleep_history y todos los perfiles)
# ---------------------------------------------------------------------------


def test_meta_leak_blocker_catches_bedtime_prueba10_and_all_profiles(tmp_path: Path) -> None:
    hits = detect_meta_leaks(PRUEBA10_BEDTIME_SCENE_1)
    hits_lower = [h.lower() for h in hits]
    assert any("the narrator is" in h for h in hits_lower)
    assert any("the time is" in h for h in hits_lower)
    assert any("the weather is" in h for h in hits_lower)

    # También patrones en español y acotaciones técnicas en cualquier perfil
    es_and_tech = (
        "El narrador está sentado frente a la chimenea. "
        "Scene 4 opens quietly as camera pans across the stone wall. "
        "Stage direction: lower the candle flame."
    )
    all_hits_lower = [h.lower() for h in detect_meta_leaks(es_and_tech)]
    assert any("el narrador está" in h for h in all_hits_lower)
    assert any("scene 4" in h for h in all_hits_lower)
    assert any("camera pans" in h for h in all_hits_lower)
    assert any("stage direction" in h for h in all_hits_lower)

    # Bloqueo pre-TTS en `run_audio_stage` para Bedtime Stories (prueba 10) SIN invocar TTS
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "p10_bedtime.db"
    job_id = "20261227_001_test"
    bedtime_script = ScriptDocument(
        job_id=job_id,
        channel_id="scifi_hfy_en",
        title="The Astronomy Observatory on a Silent Mountain Peak",
        language="en",
        target_duration_sec=1200,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Quiet Hearth",
                narration_text=PRUEBA10_BEDTIME_SCENE_1,
                visual_prompt="Quiet room",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                chapter_title="Observatory Peak",
                narration_text=PRUEBA10_BEDTIME_SCENE_2,
                visual_prompt="Observatory",
                mood="calm",
            ),
        ],
    )
    save_json_model(bedtime_script, runs_dir / job_id / "02_script.json")

    sleep_channel, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")
    tts_spy = _ShouldNotRunTTS()
    with pytest.raises(DeterministicQAGateError, match="META_LEAK_ERROR"):
        stage_audio.run_audio_stage(
            job_id,
            channel_cfg=sleep_channel,
            runs_dir=runs_dir,
            db_path=db_path,
            tts=tts_spy,
        )
    assert tts_spy.called is False

    # Bloqueo pre-render en `run_video_stage` antes de tocar FFmpeg
    master_wav = runs_dir / job_id / "03_master.wav"
    _write_dummy_wav(master_wav)
    save_json_model(
        AudioManifest(
            voice_clean_path=str(master_wav),
            master_audio_path=str(master_wav),
            duration_sec=1.0,
            lufs_measured=-16.0,
            scene_timings=[
                SceneTiming(scene_id=1, start_ms=0, end_ms=500),
                SceneTiming(scene_id=2, start_ms=500, end_ms=1000),
            ],
        ),
        runs_dir / job_id / "03_audio_manifest.json",
    )
    with pytest.raises(DeterministicQAGateError, match="META_LEAK_ERROR"):
        stage_video.run_video_stage(
            job_id,
            channel_cfg=sleep_channel,
            runs_dir=runs_dir,
            db_path=db_path,
        )


# ---------------------------------------------------------------------------
# 2. Anti-restart / cross-scene duplication gate + `forbidden_repeated_facts`
# ---------------------------------------------------------------------------


def test_roanoke_prueba10_triggers_scene_continuity_or_restart_error_pre_tts_and_pre_render(
    tmp_path: Path,
) -> None:
    # 1) Escena 1 contiene patrones de cierre/outro prohibidos
    outro_hits = [h.lower() for h in detect_scene1_outro_patterns(PRUEBA10_ROANOKE_SCENE_1)]
    assert any("remains a riddle" in h for h in outro_hits)
    assert any("continues to intrigue" in h for h in outro_hits)
    assert any("enigma puzzled historians" in h for h in outro_hits)

    # 2) Comparación directa Escena 1 vs Escena 2 supera el 25% y genera bloque forbidden_repeated_facts
    issues = detect_scene_continuity_or_restart(
        [PRUEBA10_ROANOKE_SCENE_1, PRUEBA10_ROANOKE_SCENE_2],
        threshold=0.25,
        excluded_entities=["The Roanoke Colony", "Roanoke Island", "John White", "Croatoan"],
    )
    kinds = {i.kind for i in issues}
    assert "scene1_outro_pattern" in kinds
    assert "scene_restart_duplication" in kinds
    restart_issue = next(i for i in issues if i.kind == "scene_restart_duplication")
    assert restart_issue.scene_index == 2
    assert restart_issue.compared_scene_index == 1
    assert restart_issue.overlap_ratio > 0.25
    forbidden_block = build_forbidden_repeated_facts_block(issues, scene_index=2)
    assert "forbidden_repeated_facts" in forbidden_block
    assert len(restart_issue.repeated_facts) >= 2

    # 3) Bloqueo en pre-TTS (`run_audio_stage`) y pre-render (`run_video_stage`) con SCENE_CONTINUITY_OR_RESTART_ERROR
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "p10_roanoke.db"
    job_id = "20261227_002_test"
    roanoke_script = ScriptDocument(
        job_id=job_id,
        channel_id="horror_nosleep_en",
        title="The Roanoke Colony: How 115 Settlers Vanished Without a Trace",
        language="en",
        target_duration_sec=810,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Establishment of the Roanoke Colony",
                narration_text=PRUEBA10_ROANOKE_SCENE_1,
                visual_prompt="Roanoke Island",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="Life at the Roanoke Colony",
                narration_text=PRUEBA10_ROANOKE_SCENE_2,
                visual_prompt="Roanoke settlement",
                mood="mysterious",
            ),
        ],
    )
    save_json_model(roanoke_script, runs_dir / job_id / "02_script.json")

    doc_channel, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    tts_spy = _ShouldNotRunTTS()
    with pytest.raises(SceneContinuityOrRestartError, match="SCENE_CONTINUITY_OR_RESTART_ERROR"):
        stage_audio.run_audio_stage(
            job_id,
            channel_cfg=doc_channel,
            runs_dir=runs_dir,
            db_path=db_path,
            tts=tts_spy,
        )
    assert tts_spy.called is False

    # También debe bloquear en pre-render (`run_video_stage`) antes de invocar FFmpeg
    master_wav = runs_dir / job_id / "03_master.wav"
    _write_dummy_wav(master_wav)
    save_json_model(
        AudioManifest(
            voice_clean_path=str(master_wav),
            master_audio_path=str(master_wav),
            duration_sec=1.0,
            lufs_measured=-15.0,
            scene_timings=[
                SceneTiming(scene_id=1, start_ms=0, end_ms=500),
                SceneTiming(scene_id=2, start_ms=500, end_ms=1000),
            ],
        ),
        runs_dir / job_id / "03_audio_manifest.json",
    )
    with pytest.raises(SceneContinuityOrRestartError, match="SCENE_CONTINUITY_OR_RESTART_ERROR"):
        stage_video.run_video_stage(
            job_id,
            channel_cfg=doc_channel,
            runs_dir=runs_dir,
            db_path=db_path,
        )


def test_per_scene_qa_regenerates_with_explicit_forbidden_repeated_facts_block() -> None:
    """Verifica que `_enforce_per_scene_story_bible_qa` dispare regeneración pasando `forbidden_repeated_facts`."""
    sb = StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1584-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1587", event="John White leads 115 settlers to Roanoke Island."),
            StoryBibleTimelineEntry(date="1588", event="Spanish Armada delays English supply convoys."),
            StoryBibleTimelineEntry(date="1590", event="Rescue expedition finds CROATOAN carved on a palisade post."),
        ],
        canonical_entities=["The Roanoke Colony", "Roanoke Island", "North Carolina", "John White", "Sir Walter Raleigh", "Croatoan"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Carved Palisade Post",
                narrative_focus="Opening hook at the silent timber palisade",
                primary_milestone_date="1587",
                primary_milestone="John White leads 115 settlers to Roanoke Island.",
            ),
            StoryBibleSceneOutlineItem(
                scene_index=2,
                scene_title="The Blockade at Sea",
                narrative_focus="Naval mobilization during the Spanish Armada",
                primary_milestone_date="1588",
                primary_milestone="Spanish Armada delays English supply convoys.",
            ),
        ],
    )
    script = ScriptDocument(
        job_id="20261227_regen_test",
        channel_id="horror_nosleep_en",
        title="The Roanoke Colony",
        language="en",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="The Carved Palisade Post",
                narration_text=(
                    "A single carved word stared back from the stripped timber palisade on Roanoke Island. "
                    "Sir Walter Raleigh dispatched 115 English colonists under Governor John White in 1587, "
                    "packing iron tools, wooden planks, and gunpowder for coastal survival. "
                    "Yet the settlement's fate remains a riddle and this enigma puzzled historians for centuries."
                ),
                visual_prompt="Roanoke Island",
                mood="mysterious",
            ),
            Scene(
                scene_id=2,
                chapter_title="The Blockade at Sea",
                narration_text=(
                    "Governor John White led 115 English colonists to Roanoke Island in 1587, packing iron tools, "
                    "wooden planks, and gunpowder for coastal survival. "
                    "A single carved word stared back from the stripped timber palisade on Roanoke Island."
                ),
                visual_prompt="English ships",
                mood="tense",
            ),
        ],
    )

    captured_systems: list[str] = []
    clean_replacements = {
        1: (
            "A single carved word stared back from the stripped timber palisade on Roanoke Island in 1590. "
            "Three summers earlier, Governor John White brought 115 English families ashore under Sir Walter Raleigh's charter, "
            "relying on coastal trade with neighboring Algonquian communities. "
            "No bodies lay inside the dismantled houses, and no distress cross stood beside the gate."
        ),
        2: (
            "Across the Atlantic, naval mobilisation against the Spanish Armada locked English merchant ships inside Plymouth harbour throughout 1588. "
            "Governor John White pleaded with admiralty officials for even a single pinnace to carry salted pork, seed grain, and fresh canvas westward. "
            "Privateering raids diverted two relief vessels before they cleared the Azores, stretching a promised three-month absence into three silent winters."
        ),
    }

    class _CapturingLLM(LLMProvider):
        def generate(self, system: str, prompt: str, json_schema: Any = None, **kwargs: Any) -> LLMResponse:
            captured_systems.append(system)
            target_sid = 1 if "ONLY Scene 1 of" in system else 2
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=clean_replacements[target_sid]),
                model="mock",
                input_tokens=100,
                output_tokens=120,
                estimated_cost_usd=0.0,
            )

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    repaired = stage_script._enforce_per_scene_story_bible_qa(
        resolved_job_id="20261227_regen_test",
        script=script,
        story_bible=sb,
        story_bible_json=sb.model_dump_json(),
        channel_cfg=channel_cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=_CapturingLLM(),
        track=lambda r: r,
        temperature=0.65,
        configured_max_tokens=1024,
    )

    assert len(captured_systems) >= 2
    # Verificar que la regeneración de Escena 2 recibió explícitamente el bloque `forbidden_repeated_facts`
    scene2_prompts = [s for s in captured_systems if "ONLY Scene 2 of" in s]
    assert scene2_prompts
    assert "forbidden_repeated_facts" in scene2_prompts[0]
    assert "115" in scene2_prompts[0] or "wooden planks" in scene2_prompts[0]
    # El guion reparado pasa el QA gate sin errores de continuidad/restart
    final_issues = detect_scene_continuity_or_restart(
        [s.narration_text for s in repaired.scenes],
        threshold=0.25,
        excluded_entities=["The Roanoke Colony", "Roanoke Island", "John White"],
    )
    assert final_issues == []


# ---------------------------------------------------------------------------
# 3. Grounding de visuales (Mapas, Timelines y Evidence Cards)
# ---------------------------------------------------------------------------


def test_map_route_blocks_nested_geographic_nodes_and_falls_back_automatically(tmp_path: Path) -> None:
    # Caso prohibido de prueba 10: isla + estado + nombre de la colonia + alias genérico
    ok, nodes, reasons = validate_map_route_nodes(
        ["Roanoke Island", "North Carolina", "The Roanoke Colony", "The Lost Colony"],
        canonical_location="Roanoke Island, North Carolina, United States",
    )
    assert ok is False
    assert nodes == []
    assert reasons

    # También bloquea contención geográfica directa sin canonical_location explícito
    assert validate_map_route_waypoints(["Roanoke Island", "North Carolina"]) == []
    assert validate_map_route_waypoints(["Plymouth", "England"]) == []
    assert validate_map_route_waypoints(["Roanoke Island", "The Lost Colony"]) == []

    # Caso válido: dos destinos reales de la misma granularidad (origen != destino)
    ok_valid, valid_nodes, _ = validate_map_route_nodes(["Plymouth", "Roanoke Island"])
    assert ok_valid is True
    assert valid_nodes == ["PLYMOUTH", "ROANOKE ISLAND"]

    # Fallback automático en `render_documentary_plate` cuando `map_route` no tiene >= 2 nodos válidos
    sb_nested = StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina, United States",
        canonical_timeframe="1587-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1587", event="John White leads 115 settlers onto Roanoke Island."),
        ],
        canonical_entities=["Roanoke Island", "North Carolina", "The Roanoke Colony", "The Lost Colony"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Empty Fort",
                narrative_focus="Roanoke inspection",
                primary_milestone_date="1590",
                primary_milestone="John White leads 115 settlers onto Roanoke Island.",
            )
        ],
    )
    assert (
        extract_map_place_labels(
            "Roanoke Colony stood on Roanoke Island in North Carolina.",
            story_bible=sb_nested,
        )
        == []
    )
    out_plate = tmp_path / "fallback_map.png"
    rendered = render_documentary_plate(
        out_plate,
        shot_type="map_route",
        theme="forest",
        segment_index=0,
        width=640,
        height=360,
        story_bible=sb_nested,
        scene_text="Searchers walked through the empty timber palisade on Roanoke Island in 1590.",
        evidence_bullets=["Searchers inspected the dismantled timber palisade on Roanoke Island in 1590."],
    )
    assert rendered.is_file() and rendered.stat().st_size > 0


def test_timeline_validator_catches_roanoke_prueba10_order_duplicates_contradictions_and_story_bible_mismatch() -> None:
    # Timeline real rota de `runs/20261227_002/02a_story_bible.json`
    roanoke_raw_entries = [
        ("1587-07-17", "John White leads the 1587 expedition to Roanoke Colony"),
        ("1587-08-18", "First settlement of Roanoke Colony by 115 settlers"),
        ("1588-06-10", "John White returns to England and is unable to return to Roanoke Colony due to the Spanish Armada"),
        ("1587-07-22", "Colonization begins"),
        ("1587-08-18", "Last known message 'CROATOAN'"),
        ("1588-05-10", "Governor John White returns to England"),
        ("1590-08-27", "Supply ship arrives, colony is gone"),
        ("1590", "Last known contact with the Roanoke Colony"),
        ("1590-09-23", "John White returns to Roanoke Colony and finds it abandoned"),
    ]
    sb = StoryBible(
        canonical_subject="The Roanoke Colony",
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1587-1590",
        verified_timeline=[StoryBibleTimelineEntry(date=d, event=e) for d, e in roanoke_raw_entries],
        canonical_entities=["Roanoke Island", "John White"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival",
                narrative_focus="1587 arrival",
                primary_milestone_date="1587-07-17",
                primary_milestone="John White leads the 1587 expedition to Roanoke Colony",
            )
        ],
    )

    # 1) La timeline cruda de prueba 10 DEBE fallar validación estricta
    ok_raw, reasons_raw = validate_timeline_entries(roanoke_raw_entries, story_bible=sb)
    assert ok_raw is False
    assert any("chronological order violation" in r for r in reasons_raw)
    assert any("duplicate/contradictory" in r for r in reasons_raw)
    assert any("duplicate/near-duplicate timeline description" in r for r in reasons_raw)

    # 2) Fecha ausente de `story_bible` DEBE rechazarse
    ok_mismatch, reasons_mismatch = validate_timeline_entries(
        [
            ("1587-07-17", "John White leads expedition to Roanoke."),
            ("1607-05-14", "Jamestown settlement established in Virginia."),
        ],
        story_bible=sb,
    )
    assert ok_mismatch is False
    assert any("does not match any date in story_bible" in r for r in reasons_mismatch)

    # 3) `extract_distinct_timeline_entries` limpia y ordena para que pase `validate_timeline_entries`
    cleaned = extract_distinct_timeline_entries(story_bible=sb)
    ok_clean, reasons_clean = validate_timeline_entries(cleaned, story_bible=sb)
    assert ok_clean is True, reasons_clean
    assert len(cleaned) >= 3


def test_evidence_card_grounding_blocks_consecutive_header_date_full_title_subject_and_broken_bullets() -> None:
    full_video_title = "The Roanoke Colony: How 115 Settlers Vanished Without a Trace"
    sb = StoryBible(
        canonical_subject=full_video_title,
        canonical_location="Roanoke Island, North Carolina",
        canonical_timeframe="1587-1590",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1587", event="John White leads 115 settlers onto Roanoke Island."),
            StoryBibleTimelineEntry(date="1590", event="Searchers find CROATOAN carved on a timber post."),
        ],
        canonical_entities=[full_video_title, "John White", "Sir Walter Raleigh", "Croatoan"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="Arrival at Roanoke",
                narrative_focus="1587 landing",
                primary_milestone_date="1587",
                primary_milestone="John White leads 115 settlers onto Roanoke Island.",
            )
        ],
    )

    # 1) `build_evidence_card_data` NO debe pegar el `video_title` completo en `subject_header` ni en `subjects`
    card1 = build_evidence_card_data(
        file_number=1,
        scene_text="Governor John White sailed to Roanoke Island with 115 settlers in 1587 under Sir Walter Raleigh.",
        chapter_title="Arrival at Roanoke",
        evidence_bullets=[
            "Governor John White landed 115 English colonists on Roanoke Island.",
            "Settlers brought provisions including tools, planks, and",  # lista incompleta -> rechazada
            "Broken trailing punctuation on archival ledger,.",  # puntuación rota -> rechazada
            "Sir Walter Raleigh funded the second Atlantic expedition in 1587.",
        ],
        story_bible=sb,
        video_title=full_video_title,
    )
    assert full_video_title.lower() not in card1.subject_header.lower()
    assert full_video_title.lower() not in card1.subjects.lower()
    assert len(card1.key_evidence) == 2
    ok1, reasons1 = validate_evidence_card(card1, video_title=full_video_title)
    assert ok1 is True, reasons1

    # 2) Prohibido pegar el `video_title` completo en `subject`
    bad_subject_card = EvidenceCardData(
        file_number=2,
        subject_header=full_video_title,
        title="RESCUE LOG · 1590",
        date="1590",
        location="Roanoke Island",
        subjects=full_video_title,
        status="UNRESOLVED",
        key_evidence=["Searchers found CROATOAN carved into a timber post."],
        excerpt_label="",
        excerpt_text="",
    )
    ok_subj, reasons_subj = validate_evidence_card(bad_subject_card, video_title=full_video_title)
    assert ok_subj is False
    assert any("subject_header pastes full video_title" in r for r in reasons_subj)
    assert any("subjects pastes full video_title" in r for r in reasons_subj)

    # 3) Prohibido repetir el mismo `header` o `date` en tarjetas consecutivas
    dup_date_card = EvidenceCardData(
        file_number=2,
        subject_header="THE ROANOKE COLONY",
        title="SUPPLY SHORTAGE · 1587",
        date=card1.date,
        location="Roanoke Island",
        subjects="John White",
        status="OPEN DOSSIER",
        key_evidence=["Drought reduced summer harvests across the coastal plain."],
        excerpt_label="",
        excerpt_text="",
    )
    ok_dup_dt, reasons_dup_dt = validate_evidence_card(dup_date_card, video_title=full_video_title, prev_card=card1)
    assert ok_dup_dt is False
    assert any("repeats the same date" in r for r in reasons_dup_dt)

    dup_header_card = EvidenceCardData(
        file_number=2,
        subject_header="THE ROANOKE COLONY",
        title=card1.title,
        date="1590",
        location="Roanoke Island",
        subjects="John White",
        status="UNRESOLVED",
        key_evidence=["Searchers found CROATOAN carved cleanly into a timber post."],
        excerpt_label="",
        excerpt_text="",
    )
    ok_dup_hdr, reasons_dup_hdr = validate_evidence_card(dup_header_card, video_title=full_video_title, prev_card=card1)
    assert ok_dup_hdr is False
    assert any("repeats the same header/title" in r for r in reasons_dup_hdr)

    # 4) Rechazar listas incompletas y puntuación rota en bullets
    for bad_bullet in (
        "Settlers packed tools, pottery, planks, and",
        "Supplies included wooden planks, gunpowder,",
        "Artifacts found at site such as:",
        "Carving on tree post read CROATOAN..",
        "Expedition led by Governor John White,.",
        "Notes mentioned (unclosed parenthesis in log",
        "Items listed: 1. Tools; 2.",
    ):
        assert is_broken_or_incomplete_bullet(bad_bullet) is not None, bad_bullet

    assert (
        validate_evidence_bullets(
            [
                "Settlers packed tools, pottery, planks, and",
                "Supplies included wooden planks, gunpowder,",
                "Carving on tree post read CROATOAN..",
                "Searchers inspected the empty timber palisade on Roanoke Island.",
            ]
        )
        == ["Searchers inspected the empty timber palisade on Roanoke Island."]
    )


# ---------------------------------------------------------------------------
# 4. Ban configurable de clichés/nombres LLM y penalización >40% mismo inicio
# ---------------------------------------------------------------------------


def test_configurable_cliches_banned_names_and_starter_monotony_over_40_percent() -> None:
    # Verificar que los YAMLs reales cargan listas configurables por canal
    doc_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    sleep_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")
    assert "Elena Vasquez" in sleep_cfg.script.banned_names
    assert "Vance" in sleep_cfg.script.banned_names
    assert "riddle wrapped in a mystery" in doc_cfg.script.banned_cliches
    assert sleep_cfg.script.max_same_starter_ratio == pytest.approx(0.45)
    assert doc_cfg.script.max_same_starter_ratio == pytest.approx(0.60)

    # Caso real Bedtime Stories prueba 10: Elena Vasquez + "the silence is comforting" + >40% "The ..."
    assert "Elena Vasquez" in detect_configurable_banned_names(
        PRUEBA10_BEDTIME_SCENE_2,
        extra_names=sleep_cfg.script.banned_names,
    )
    assert "Vance" in detect_configurable_banned_names("Inspector Vance arrived at dusk.")
    assert any(
        "the silence is comforting" in c.lower()
        for c in detect_configurable_banned_cliches(
            PRUEBA10_BEDTIME_SCENE_1,
            extra_cliches=sleep_cfg.script.banned_cliches,
        )
    )
    assert any(
        "riddle wrapped in a mystery" in c.lower()
        for c in detect_configurable_banned_cliches(
            PRUEBA10_ROANOKE_SCENE_1,
            extra_cliches=doc_cfg.script.banned_cliches,
        )
    )

    # Lista custom por canal funciona con nombres/frases nuevas arbitrarias
    custom_cfg = _make_channel(
        "sleep_history",
        banned_cliches=["velvet hush of eternity"],
        banned_names=["Julian Mercer"],
    )
    custom_script = ScriptDocument(
        job_id="20261227_custom_ban",
        channel_id="test_qa_p10",
        title="Quiet Lantern",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Julian Mercer listened to the velvet hush of eternity outside the stone doorway. "
                    "Warm cedar smoke drifted slowly along the rafters."
                ),
                visual_prompt="Lantern room",
                mood="calm",
            )
        ],
    )
    custom_report = run_script_console_qa_gate(custom_script, channel_cfg=custom_cfg)
    cats = {f.category for f in custom_report.errors}
    assert "banned_llm_name" in cats
    assert "banned_cliche" in cats

    # Penalización >40% mismo artículo/estructura: Bedtime prueba 10 Escena 1 tiene 11/12 (92%) "The ..."
    en_monotony = detect_same_starter_monotony(PRUEBA10_BEDTIME_SCENE_1, max_ratio=0.40)
    assert en_monotony
    assert "'The ...'" in en_monotony[0]

    # También en español ("El ..." / "La ...")
    es_monotone = (
        "El viento golpea las persianas de madera. "
        "El reloj del pasillo marca la medianoche. "
        "El fuego de la estufa ilumina los ladrillos. "
        "Nadie camina por la calle empedrada. "
        "El silencio cubre toda la casa antigua."
    )
    es_hits = detect_same_starter_monotony(es_monotone, max_ratio=0.40)
    assert es_hits
    assert "'El ...'" in es_hits[0]

    es_la_monotone = (
        "La lluvia cae sobre las tejas oscuras. "
        "La lámpara proyecta una luz tibia en la mesa. "
        "La ventana permanece cerrada contra el frío. "
        "Afuera un grillo canta entre las hojas. "
        "La noche avanza con calma serena."
    )
    assert detect_same_starter_monotony(es_la_monotone, max_ratio=0.40)

    # Exactamente 40% (2 de 5 oraciones) NO debe penalizarse
    varied_scene = (
        "The lantern casts amber light across the cedar bench. "
        "Warm rain drums softly against the leaded windowpane. "
        "Outside, tall pines sway under a slow coastal breeze. "
        "The kettle hums over low embers beside the stone hearth. "
        "Quiet footsteps fade down the wooden corridor."
    )
    assert detect_same_starter_monotony(varied_scene, max_ratio=0.40) == []


# ---------------------------------------------------------------------------
# 5. Diccionario de pronunciación pre-TTS (`pronunciation_lexicon.json` Kokoro)
# ---------------------------------------------------------------------------


def test_pronunciation_lexicon_json_applies_only_to_kokoro_tts_and_keeps_subtitles_intact(
    tmp_path: Path,
) -> None:
    # 1) Lexicón global por idioma (`config/pronunciation_lexicon.json`)
    en_lex = load_pronunciation_lexicon("en", lexicon_path=REPO_ROOT / "config" / "pronunciation_lexicon.json")
    es_lex = load_pronunciation_lexicon("es", lexicon_path=REPO_ROOT / "config" / "pronunciation_lexicon.json")
    assert en_lex["Croatoan"] == "Kroh-uh-toh-uhn"
    assert en_lex["Roanoke"] == "Roh-uh-nohk"
    assert es_lex["Croatoan"] == "Cro-a-tó-an"

    # 2) Override opcional por job en `runs/{job_id}/pronunciation_lexicon.json`
    job_dir = tmp_path / "runs" / "20261227_lex_job"
    job_dir.mkdir(parents=True)
    (job_dir / "pronunciation_lexicon.json").write_text(
        json.dumps({"Croatoan": "Kroh-ah-toh-an", "Hatteras": "Hat-er-uhs"}),
        encoding="utf-8",
    )

    merged = load_pronunciation_lexicon(
        "en",
        job_dir=job_dir,
        lexicon_path=REPO_ROOT / "config" / "pronunciation_lexicon.json",
    )
    assert merged["Croatoan"] == "Kroh-ah-toh-an"  # job override gana sobre global
    assert merged["Hatteras"] == "Hat-er-uhs"
    assert merged["Roanoke"] == "Roh-uh-nohk"  # heredado del global

    # 3) KokoroTTSProvider envía el input fonético al motor, preservando `02_script.json` y subtítulos intactos
    captured_tts_inputs: list[str] = []

    class _FakeKokoroEngine:
        def create(self, text: str, *, voice: Any, speed: float, lang: str) -> tuple[np.ndarray, int]:
            captured_tts_inputs.append(text)
            return np.zeros(2400, dtype=np.float32), 24000

    provider = build_tts_provider("kokoro", language="en", job_dir=job_dir)
    assert isinstance(provider, KokoroTTSProvider)
    provider._kokoro = _FakeKokoroEngine()

    original_text = "Searchers found CROATOAN carved near Roanoke and Hatteras."
    provider.synthesize(original_text, voice="am_onyx", output_wav=tmp_path / "out.wav")

    assert len(captured_tts_inputs) == 1
    spoken = captured_tts_inputs[0]
    assert "Kroh-ah-toh-an" in spoken
    assert "Roh-uh-nohk" in spoken
    assert "Hat-er-uhs" in spoken
    assert "CROATOAN" not in spoken

    # Texto original intacto para subtítulos (sanitize_text_for_tts y align_timestamps_with_script)
    assert sanitize_text_for_tts(original_text) == original_text
    script = ScriptDocument(
        job_id="20261227_lex_job",
        channel_id="horror_nosleep_en",
        title="The Roanoke Colony",
        language="en",
        target_duration_sec=30,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Carving",
                narration_text=original_text,
                visual_prompt="Palisade post",
                mood="mysterious",
            )
        ],
    )
    whisper_ts = TimestampsDocument(
        language="en",
        words=[
            WordTimestamp(word="Searchers", start_ms=0, end_ms=300, probability=0.98),
            WordTimestamp(word="found", start_ms=300, end_ms=550, probability=0.98),
            WordTimestamp(word="Croatan", start_ms=550, end_ms=1050, probability=0.91),
            WordTimestamp(word="carved", start_ms=1050, end_ms=1350, probability=0.97),
            WordTimestamp(word="near", start_ms=1350, end_ms=1550, probability=0.98),
            WordTimestamp(word="Roanoke", start_ms=1550, end_ms=1950, probability=0.96),
            WordTimestamp(word="and", start_ms=1950, end_ms=2100, probability=0.99),
            WordTimestamp(word="Hatteras.", start_ms=2100, end_ms=2500, probability=0.96),
        ],
    )
    aligned = align_timestamps_with_script(whisper_ts, script)
    srt_path = tmp_path / "05_captions.srt"
    ass_path = tmp_path / "04_subtitles.ass"
    compile_srt_captions(aligned, srt_path)
    compile_ass_subtitles(aligned, {}, ass_path)

    srt_content = srt_path.read_text(encoding="utf-8")
    ass_content = ass_path.read_text(encoding="utf-8")
    assert "CROATOAN" in srt_content and "Roanoke" in srt_content and "Hatteras" in srt_content
    assert "CROATOAN" in ass_content and "Roanoke" in ass_content and "Hatteras" in ass_content
    assert "Kroh-ah-toh-an" not in srt_content and "Kroh-ah-toh-an" not in ass_content
    assert "Roh-uh-nohk" not in srt_content and "Roh-uh-nohk" not in ass_content
