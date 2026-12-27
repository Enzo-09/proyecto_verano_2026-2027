"""Tests de regresión para generadores de motion graphics, validación geográfica, coherencia temporal y ritmo visual."""

from __future__ import annotations

import importlib
from pathlib import Path

from src.models import (
    FactSheet,
    FactSheetDate,
    FactSheetEntity,
    HistoricalCard,
    Scene,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.video_render import (
    DOC_MAX_CONSECUTIVE_VECTOR_PLATES,
    DOC_STATIC_GRAPHIC_MAX_SEC,
    DocumentaryBeatSpec,
    plan_documentary_segments,
    validate_documentary_beat_plan,
)
from src.visual_scenes import (
    DocumentaryOverlay,
    EvidenceCardData,
    MapRouteNode,
    _compact_timeline_caption,
    build_diegetic_card_title,
    build_evidence_card_data,
    extract_documentary_overlay,
    extract_map_place_labels,
    is_broken_or_incomplete_bullet,
    is_non_geographic_entity,
    is_truncated_or_broken_title,
    resolve_scene_date_truth,
    resolve_verified_geographic_node,
    sanitize_evidence_bullet,
    validate_evidence_card,
    validate_hud_card_date_consistency,
    validate_map_route_node_specs,
    validate_map_route_nodes,
    validate_timeline_entries,
)

stage_script = importlib.import_module("src.stages.01_script")
stage_video = importlib.import_module("src.stages.03_video")


# ---------------------------------------------------------------------------
# 1. Prohibición de truncamiento bruto y fragmentos rotos
# ---------------------------------------------------------------------------


def test_blocks_truncated_titles_garbage_prefixes_and_broken_bullets() -> None:
    # Títulos rotos/truncados reportados en revisión de video
    assert is_truncated_or_broken_title("1940 INITIAL REPORTS CONCERNING") is not None
    assert is_truncated_or_broken_title("Story The 1940 version of the vessel") is not None
    assert is_truncated_or_broken_title("Proceedings of the Merchant") is not None
    assert is_truncated_or_broken_title("A Very Long Six Word Title Example") is not None
    assert is_truncated_or_broken_title("1947 Distress Call...") is not None

    # Títulos completos y concisos (<= 5 palabras semánticas) pasan validación
    assert is_truncated_or_broken_title("1940 Press Reports") is None
    assert is_truncated_or_broken_title("THE DISTRESS SIGNAL · JUNE 5, 1947") is None

    # `derive_chapter_title_from_narration` nunca corta las primeras N palabras dejando "1940 Initial Reports Concerning"
    derived = stage_script.derive_chapter_title_from_narration(
        "Initial reports concerning the stranded freighter first appeared in 1940 across regional bulletins.",
        scene_id=1,
        total_scenes=6,
    )
    assert is_truncated_or_broken_title(derived, max_words=5) is None
    assert not derived.upper().endswith("CONCERNING")

    # Bullets rotos/sin verbo/prefijos basura rechazados
    assert is_broken_or_incomplete_bullet("On June fifth, nineteen forty-seven, two merchant vessels.") is not None
    assert is_broken_or_incomplete_bullet("Proceedings of the Merchant.") is not None
    assert is_broken_or_incomplete_bullet("Story The 1940 version appeared in Trieste newspapers.") is not None
    assert sanitize_evidence_bullet("On June fifth, nineteen forty-seven, two merchant vessels.") is None
    assert sanitize_evidence_bullet("Proceedings of the Merchant.") is None
    assert sanitize_evidence_bullet("Story The 1940 version appeared in Trieste newspapers.") is None

    # Bullet completo de 8 a 18 palabras pasa validación
    clean = sanitize_evidence_bullet(
        "Two merchant vessels intercepted a fragmented Morse distress signal on June fifth, nineteen forty-seven."
    )
    assert clean is not None
    assert "June 5, 1947" in clean
    assert 8 <= len(clean.split()) <= 18

    # `_compact_timeline_caption` nunca corta a mitad de frase
    assert _compact_timeline_caption("Story The 1940 version appeared in Trieste.") == "The 1940 version appeared in Trieste."
    ok_tl, tl_reasons = validate_timeline_entries(
        [
            ("1940", "Story The 1940 version appeared in Trieste."),
            ("1947", "Distress signal reported concerning"),
        ]
    )
    assert ok_tl is False
    assert any("garbage prefix" in r for r in tl_reasons)
    assert any("truncated or incomplete" in r for r in tl_reasons)

    # `build_diegetic_card_title` ignora un `chapter_title` truncado
    safe_title = build_diegetic_card_title(
        chapter_title="1940 INITIAL REPORTS CONCERNING",
        canonical_date="1940",
        theme="open_water",
    )
    assert is_truncated_or_broken_title(safe_title) is None
    assert "CONCERNING" not in safe_title


# ---------------------------------------------------------------------------
# 2. Validación estricta de entidades geográficas en Mapas
# ---------------------------------------------------------------------------


def test_map_validator_rejects_newspapers_ships_orgs_and_accepts_verified_geo_nodes() -> None:
    for non_geo in (
        "IL PICCOLO",
        "EN ADVERTENTIE",
        "De Locomotief",
        "SS Ourang Medan",
        "Silver Star",
        "City of Baltimore",
        "U.S. Coast Guard",
        "Merchant Marine Council",
        "Captain Silvio Scherli",
    ):
        assert is_non_geographic_entity(non_geo) is not None, non_geo
        assert resolve_verified_geographic_node(non_geo) is None, non_geo

    ok_bad, nodes_bad, reasons_bad = validate_map_route_nodes(["IL PICCOLO", "EN ADVERTENTIE"])
    assert ok_bad is False
    assert nodes_bad == []
    assert any("non-geographic" in r for r in reasons_bad)

    # Entidades geográficas reales con coordenadas válidas
    malacca = resolve_verified_geographic_node("Strait of Malacca")
    singapore = resolve_verified_geographic_node("Singapore")
    assert malacca is not None and malacca.geo_type == "strait"
    assert singapore is not None and singapore.geo_type == "port"

    ok_good, good_nodes, good_reasons = validate_map_route_nodes(
        ["IL PICCOLO", "Strait of Malacca", "EN ADVERTENTIE", "Singapore"]
    )
    assert ok_good is False  # `reasons` registra el rechazo de los diarios
    assert good_nodes == ["STRAIT OF MALACCA", "SINGAPORE"]
    assert any("non-geographic" in r for r in good_reasons)

    # Schema estructurado `validate_map_route_node_specs`
    ok_spec_bad, _, spec_reasons = validate_map_route_node_specs(
        [
            {"name": "IL PICCOLO", "geo_type": "newspaper", "lat": 45.65, "lon": 13.78},
            {"name": "EN ADVERTENTIE", "geo_type": "city", "lat": -6.97, "lon": 110.42},
        ]
    )
    assert ok_spec_bad is False
    assert spec_reasons

    ok_spec_good, valid_specs, spec_good_reasons = validate_map_route_node_specs(
        [
            MapRouteNode(name="STRAIT OF MALACCA", geo_type="strait", lat=2.5, lon=101.2),
            MapRouteNode(name="SINGAPORE", geo_type="port", lat=1.35, lon=103.82),
        ]
    )
    assert ok_spec_good is True, spec_good_reasons
    assert len(valid_specs) == 2

    # `extract_map_place_labels` filtra diarios mal etiquetados como `place` en FactSheet
    fs = FactSheet(
        canonical_subject="SS Ourang Medan",
        real_location="Strait of Malacca, Indonesia",
        entities=[
            FactSheetEntity(name="Il Piccolo", type="place", verified_role_or_detail="Trieste newspaper"),
            FactSheetEntity(name="En Advertentie", type="place", verified_role_or_detail="Dutch newspaper"),
            FactSheetEntity(name="Strait of Malacca", type="place", verified_role_or_detail="Maritime strait"),
            FactSheetEntity(name="Singapore", type="place", verified_role_or_detail="Regional port"),
        ],
    )
    extracted = extract_map_place_labels(
        "The distress call echoed across the Strait of Malacca toward Singapore.",
        fact_sheet=fs,
    )
    assert "IL PICCOLO" not in extracted
    assert "EN ADVERTENTIE" not in extracted
    assert extracted == ["STRAIT OF MALACCA", "SINGAPORE"]


# ---------------------------------------------------------------------------
# 3. Coherencia de fechas HUD vs. Tarjeta vs. Narración
# ---------------------------------------------------------------------------


def test_unified_scene_date_truth_prevents_hud_card_narration_contradiction() -> None:
    sb = StoryBible(
        canonical_subject="SS Ourang Medan",
        canonical_location="Strait of Malacca",
        canonical_timeframe="1940-1952",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1940", event="Early Italian newspaper reports describe a drifting ship."),
            StoryBibleTimelineEntry(date="1948", event="Dutch Indonesian newspaper publishes serialized account."),
            StoryBibleTimelineEntry(date="1952", event="U.S. Coast Guard Proceedings prints the maritime story."),
        ],
        canonical_entities=["SS Ourang Medan", "Strait of Malacca", "Silver Star"],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Distress Signal",
                narrative_focus="1947 distress call",
                primary_milestone_date="1948",
                primary_milestone="Dutch Indonesian newspaper publishes serialized account.",
            )
        ],
    )

    # Caso 1: La escena tiene `date_label` / narración de June 5, 1947 -> HUD y Tarjeta DEBEN decir JUNE 5, 1947 (nunca 1948)
    scene_1947 = Scene(
        scene_id=1,
        chapter_title="The Distress Signal",
        narration_text="On June 5, 1947, two merchant vessels received a chilling distress signal in the Strait of Malacca.",
        visual_prompt="Dark strait at night",
        mood="tense",
        primary_year="1947",
        date_label="June 5, 1947",
        evidence_bullets=[
            "Two merchant vessels received a chilling Morse distress signal on June 5, 1947."
        ],
    )
    yr, label = resolve_scene_date_truth(scene=scene_1947, story_bible=sb)
    assert yr == "1947"
    assert label == "JUNE 5, 1947"

    card = build_evidence_card_data(
        file_number=1,
        scene=scene_1947,
        story_bible=sb,
    )
    hud = extract_documentary_overlay(
        scene_1947.narration_text,
        scene=scene_1947,
        canonical_date_override=label,
        story_bible=sb,
        chapter_title=scene_1947.chapter_title,
        chapter_changed=True,
    )
    assert card.date == "JUNE 5, 1947"
    assert "1948" not in card.title
    assert hud is not None
    assert "JUNE 5, 1947" in hud.secondary_text
    assert "1948" not in hud.secondary_text
    ok_card, card_reasons = validate_evidence_card(card, hud_overlay=hud, scene_text=scene_1947.narration_text)
    assert ok_card is True, card_reasons

    # Caso 2: Segmento que cubre un rango (1940–1952) -> mostrar rango unificado en HUD y Tarjeta
    scene_range = Scene(
        scene_id=2,
        chapter_title="Archive Timeline",
        narration_text="Between 1940 and 1952, maritime journals repeated conflicting versions of the incident.",
        visual_prompt="Archival newspapers",
        mood="analytical",
        evidence_bullets=[
            "Trieste newspapers first published a similar maritime account back in 1940.",
            "The U.S. Coast Guard Proceedings reprinted the dramatic narrative in 1952.",
        ],
    )
    r_yr, r_label = resolve_scene_date_truth(scene=scene_range, story_bible=sb)
    assert r_yr == "1940–1952"
    assert r_label == "1940–1952"

    range_card = build_evidence_card_data(file_number=2, scene=scene_range, story_bible=sb)
    range_hud = extract_documentary_overlay(
        scene_range.narration_text,
        scene=scene_range,
        canonical_date_override=r_label,
        story_bible=sb,
    )
    assert range_card.date == "1940–1952"
    assert range_hud is not None and "1940–1952" in range_hud.primary_text
    ok_rng, rng_reasons = validate_evidence_card(range_card, hud_overlay=range_hud, scene_text=scene_range.narration_text)
    assert ok_rng is True, rng_reasons

    # Caso 3: Validador determinístico bloquea contradicción explícita (header/date=1948 vs bullet=1947)
    contradictory_card = EvidenceCardData(
        file_number=3,
        subject_header="SS OURANG MEDAN",
        title="DISTRESS LOG · 1948",
        date="1948",
        location="Strait of Malacca",
        subjects="Silver Star",
        status="UNRESOLVED",
        key_evidence=["Two merchant vessels received a chilling Morse distress signal on June 5, 1947."],
        excerpt_label="",
        excerpt_text="",
    )
    ok_contra, contra_reasons = validate_evidence_card(contradictory_card)
    assert ok_contra is False
    assert any("year discrepancy" in r for r in contra_reasons)

    hud_1948 = DocumentaryOverlay(kind="dateline", primary_text="1948 · MALACCA", secondary_text="ARCHIVE LOG")
    ok_hud, hud_reasons = validate_hud_card_date_consistency(hud_1948, canonical_date="JUNE 5, 1947")
    assert ok_hud is False
    assert any("HUD year discrepancy" in r for r in hud_reasons)


# ---------------------------------------------------------------------------
# 4. Ritmo visual (<= 10s), anti-repetición y cuota mínima de B-roll + Validador pre-render
# ---------------------------------------------------------------------------


def test_visual_pacing_broll_quota_and_prerender_scene_validator() -> None:
    # 1) `plan_documentary_segments` impone <= 10s incluso si se solicita max_sec=18s
    count, seg_dur, fade_d = plan_documentary_segments(180.0, min_sec=10.0, max_sec=18.0, crossfade_sec=0.8)
    assert count >= 18
    assert seg_dur <= DOC_STATIC_GRAPHIC_MAX_SEC
    assert 0.6 <= fade_d <= 1.0

    # 2) Validador de beat plan bloquea: plano congelado de 20s, timeline repetida seguida y falta de B-roll
    bad_beats = [
        DocumentaryBeatSpec(0, 20.0, False, "period_artifact"),
        DocumentaryBeatSpec(1, 8.5, False, "timeline_card"),
        DocumentaryBeatSpec(2, 8.5, False, "timeline_card"),
        DocumentaryBeatSpec(3, 8.5, False, "evidence_dossier"),
    ]
    ok_bad, bad_reasons = validate_documentary_beat_plan(bad_beats, has_broll_pool=True)
    assert ok_bad is False
    assert any("exceeds max static graphic duration" in r for r in bad_reasons)
    assert any("repeats identical graphic layout 'timeline_card'" in r for r in bad_reasons)
    assert any("exceeds B-roll interleave quota" in r for r in bad_reasons)

    # 3) Plan dinámico válido: gráficos <= 10s, sin layouts repetidos, B-roll cada 2 planos vectoriales
    good_beats = [
        DocumentaryBeatSpec(0, 8.2, False, "evidence_dossier"),
        DocumentaryBeatSpec(1, 8.2, False, "map_route"),
        DocumentaryBeatSpec(2, 8.2, True, None, broll_path=Path("assets/loops/ocean.mp4")),
        DocumentaryBeatSpec(3, 8.2, False, "timeline_card"),
        DocumentaryBeatSpec(4, 8.2, False, "period_artifact"),
        DocumentaryBeatSpec(5, 8.2, True, None, broll_path=Path("assets/loops/ocean.mp4")),
    ]
    ok_good, good_reasons = validate_documentary_beat_plan(
        good_beats,
        has_broll_pool=True,
        max_consecutive_vectors=DOC_MAX_CONSECUTIVE_VECTOR_PLATES,
    )
    assert ok_good is True, good_reasons

    # 4) Validador pre-render `validate_scenes_visual_payload` bloquea los 3 errores determinísticamente
    bad_script = ScriptDocument(
        job_id="20261227_test",
        channel_id="horror_nosleep_en",
        title="The Mystery of the SS Ourang Medan",
        language="en",
        target_duration_sec=60,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="1940 INITIAL REPORTS CONCERNING",
                narration_text="On June 5, 1947, two merchant vessels heard the distress signal.",
                visual_prompt="Dark ocean at night",
                mood="tense",
                primary_year="1948",
                date_label="1948",
                evidence_bullets=[
                    "Proceedings of the Merchant.",
                    "Two merchant vessels heard the distress call on June 5, 1947.",
                ],
            )
        ],
    )
    payload_errors = stage_video.validate_scenes_visual_payload(
        bad_script,
        channel_mode="archive_documentary",
        map_nodes=[
            {"name": "IL PICCOLO", "geo_type": "newspaper", "lat": 45.65, "lon": 13.78},
            {"name": "EN ADVERTENTIE", "geo_type": "organization", "lat": -6.97, "lon": 110.42},
        ],
    )
    assert any("chapter_title" in e for e in payload_errors)
    assert any("evidence_bullets[1]" in e for e in payload_errors)
    assert any("year discrepancy" in e for e in payload_errors)
    assert any("map_nodes" in e for e in payload_errors)
