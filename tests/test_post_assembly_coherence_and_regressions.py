"""Tests de regresión reales para la pasada de coherencia post-ensamblado y Cross-Genre Guard."""

from __future__ import annotations

from src.models import (
    BlueprintBlock,
    FactSheet,
    HistoricalCard,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
    StoryBible,
    StoryBibleSceneOutlineItem,
    StoryBibleTimelineEntry,
)
from src.script_guards import (
    detect_cross_genre_violations,
    detect_cross_scene_lexical_fatigue,
    detect_protagonist_name_overuse,
    run_post_assembly_coherence_check,
)
from src.utils import load_channel_config


def test_regression_confesiones_titanic_tlatelolco_cross_genre_leak() -> None:
    """Fixture real: fuga de Titanic / Tlatelolco / efeméride < 1990 en Confesiones de Venganza."""
    cfg, _ = load_channel_config("confesiones_venganza_es", channels_dir="channels")
    script = ScriptDocument(
        job_id="reg_conf_001",
        channel_id="confesiones_venganza_es",
        title="Mi cuñado me robó el bono y le devolví la jugada",
        language="es",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Durante dos años ahorré cada peso de mi trabajo en la oficina para pagar el enganche del departamento. "
                    "Mi cuñado siempre sonreía en las cenas familiares mientras revisaba mis recibos."
                ),
                visual_prompt="Modern apartment desk at night",
                mood="tense",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Aquella traición me recordó al hundimiento del Titanic en 1912 y a lo ocurrido en Tlatelolco en 1968. "
                    "Frente a todos, firmó un acuerdo tan frío como el Tratado de Versalles."
                ),
                visual_prompt="Dark living room conversation",
                mood="dramatic",
            ),
        ],
    )

    report = run_post_assembly_coherence_check(script, channel_cfg=cfg)
    cg_errors = [f for f in report.errors if f.category == "cross_genre_leak"]
    assert len(cg_errors) == 1
    assert cg_errors[0].scene_id == 2
    joined_samples = " | ".join(cg_errors[0].samples)
    assert "Titanic" in joined_samples
    assert "Tlatelolco" in joined_samples
    assert "Tratado de" in joined_samples


def test_regression_relatos_nocturnos_300_vs_317_and_el_can() -> None:
    """Fixture real: contradicción horaria 3:00 vs 3:17 y sustantivo alucinado 'el can' en Relatos Nocturnos."""
    cfg, _ = load_channel_config("relatos_nocturnos_es", channels_dir="channels")
    script = ScriptDocument(
        job_id="reg_relatos_001",
        channel_id="relatos_nocturnos_es",
        title="El último tren de la madrugada",
        language="es",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Cada noche de invierno el tren fantasma pasaba por el andén vacío exactamente a las 3:00 de la madrugada. "
                    "Yo escuchaba el chirrido lento de sus ruedas de hierro sobre la niebla fría."
                ),
                visual_prompt="Foggy empty train station at night",
                mood="eerie",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Pero esa noche el tren llegó exactamente a las 3:17 y se detuvo sin hacer ruido. "
                    "Cuando abrí la linterna, el can metálico brillaba bajo los faroles rotos del andén."
                ),
                visual_prompt="Dim railway platform in fog",
                mood="mysterious",
            ),
        ],
    )

    report = run_post_assembly_coherence_check(script, channel_cfg=cfg)
    anchor_errors = [f for f in report.errors if f.category == "internal_anchor_contradiction"]
    assert len(anchor_errors) >= 1
    assert any(f.scene_id == 2 for f in anchor_errors)
    combined = " ".join(f.message.lower() for f in anchor_errors)
    assert "3:17" in combined or "3:00" in combined or "can" in combined


def test_regression_bedtime_paperbacks_electricity_and_you_abraham_pov_mix() -> None:
    """Fixture real: 'paperbacks' + 'electricity' en 1850s y mezcla 'you' + protagonista paralelo Abraham en Bedtime."""
    cfg, _ = load_channel_config("scifi_hfy_en", channels_dir="channels")
    card = HistoricalCard(
        exact_period="1854",
        thumbnail_date_label="1854",
        specific_location="Appalachian cabin, Virginia",
        verifiable_facts=["Oil lamps and tallow candles lit winter cabins in 1854."],
        period_material_vocabulary=["tallow candle", "wool blanket", "cedar hearth"],
        anachronisms_to_avoid=["paperbacks", "electricity"],
    )
    bp = ScriptBlueprint(
        working_topic="A quiet winter evening in an 1854 Appalachian cabin",
        era_and_setting="Appalachian mountains, 1854",
        core_angle="Warm nocturnal calm by the hearth",
        tone_profile="calm_sleep",
        fact_sheet=FactSheet(confirmed_facts=["Winter nights in 1854 were lit by candles."]),
        visual_anchors=["cedar cabin hearth"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="Hearth Glow",
                target_words=100,
                purpose="setting_scene",
                beats=["Settling beside the hearth"],
            )
        ],
    )
    script = ScriptDocument(
        job_id="reg_sleep_001",
        channel_id="scifi_hfy_en",
        title="Winter Hearth in 1854",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "You pull the wool blanket around your shoulders while soft rain taps the wooden shutters. "
                    "Beside the hearth sits a small stack of worn paperbacks under the faint hum of electricity."
                ),
                visual_prompt="Dark wooden cabin interior at night",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text=(
                    "Abraham Lincoln stepped quietly toward the window and rested his hand on the sill. "
                    "Abraham Lincoln listened to the wind moving through the pines while you closed your eyes."
                ),
                visual_prompt="Rainy window at night",
                mood="calm",
            ),
        ],
    )

    report = run_post_assembly_coherence_check(
        script,
        channel_cfg=cfg,
        blueprint=bp,
        historical_card=card,
    )
    categories = {f.category for f in report.errors}
    assert "cross_genre_leak" in categories or "period_anachronism" in categories
    assert "pov_violation" in categories
    anach_msgs = " ".join(
        f.message.lower() for f in report.errors if f.category in {"cross_genre_leak", "period_anachronism"}
    )
    assert "paperbacks" in anach_msgs
    assert "electricity" in anach_msgs


def test_regression_uncharted_rubaiyat_allowed_but_real_spanish_flagged() -> None:
    """Fixture real: `Rubáiyát` y nombres de Story Bible permitidos en Uncharted sin relajar `mixed_language` real."""
    cfg, _ = load_channel_config("horror_nosleep_en", channels_dir="channels")
    story_bible = StoryBible(
        canonical_subject="The Somerton Man",
        canonical_location="Adelaide, South Australia",
        canonical_timeframe="1948-1949",
        verified_timeline=[
            StoryBibleTimelineEntry(date="1948-12-01", event="Body found on Somerton Beach."),
        ],
        canonical_entities=[
            "Somerton Beach",
            "Adelaide",
            "Rubáiyát of Omar Khayyám",
            "Tamám Shud",
            "Jestyn",
        ],
        scene_outline=[
            StoryBibleSceneOutlineItem(
                scene_index=1,
                scene_title="The Torn Slip",
                narrative_focus="Discovery of the torn phrase",
                time_window="1948",
            )
        ],
    )
    bp = ScriptBlueprint(
        working_topic="The Somerton Man",
        era_and_setting="Adelaide, Australia, 1948",
        core_angle="Unsolved coastal mystery",
        tone_profile="investigative_documentary",
        story_bible=story_bible,
        fact_sheet=FactSheet(confirmed_facts=["A slip reading Tamám Shud was torn from the Rubáiyát."]),
        visual_anchors=["Adelaide archive ledger"],
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="The Torn Slip",
                target_words=100,
                purpose="hook_paradox",
                beats=["Hidden pocket slip"],
            )
        ],
    )

    clean_script = ScriptDocument(
        job_id="reg_doc_ok",
        channel_id="horror_nosleep_en",
        title="The Somerton Man",
        language="en",
        target_duration_sec=90,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Detectives in Adelaide examined a rolled scrap of paper printed with the phrase Tamám Shud. "
                    "Investigators traced the typeface to a rare edition of the Rubáiyát of Omar Khayyám."
                ),
                visual_prompt="Archival photograph of Adelaide desk in 1948",
                mood="mysterious",
            ),
        ],
    )
    clean_report = run_post_assembly_coherence_check(clean_script, channel_cfg=cfg, blueprint=bp)
    assert not [f for f in clean_report.findings if f.category == "mixed_language"]

    leaked_script = ScriptDocument(
        job_id="reg_doc_leak",
        channel_id="horror_nosleep_en",
        title="The Somerton Man",
        language="en",
        target_duration_sec=90,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Detectives in Adelaide examined the Rubáiyát, pero además estaba claro porque nadie sabía nada."
                ),
                visual_prompt="Archival desk",
                mood="mysterious",
            ),
        ],
    )
    leaked_report = run_post_assembly_coherence_check(leaked_script, channel_cfg=cfg, blueprint=bp)
    mixed_findings = [f for f in leaked_report.findings if f.category == "mixed_language"]
    assert len(mixed_findings) == 1
    assert "Rubáiyát" not in mixed_findings[0].samples


def test_cross_scene_lexical_fatigue_and_protagonist_name_overuse() -> None:
    """Detecta n-gramas sensoriales repetidos (4+ palabras) entre escenas y abuso del nombre completo."""
    scenes = [
        Scene(
            scene_id=1,
            narration_text=(
                "Martin Alvarez walked down the corridor while warm amber lantern light flickered softly across the stones."
            ),
            visual_prompt="Stone corridor",
            mood="calm",
        ),
        Scene(
            scene_id=2,
            narration_text=(
                "Outside the rain continued, and warm amber lantern light flickered softly across the stones near Martin Alvarez."
            ),
            visual_prompt="Rainy window",
            mood="calm",
        ),
        Scene(
            scene_id=3,
            narration_text=(
                "Martin Alvarez paused beside the wooden bench listening to distant bells."
            ),
            visual_prompt="Wooden bench",
            mood="calm",
        ),
        Scene(
            scene_id=4,
            narration_text="The courtyard settled into silence before dawn.",
            visual_prompt="Quiet courtyard",
            mood="calm",
        ),
    ]

    fatigue = detect_cross_scene_lexical_fatigue(scenes, min_ngram=4)
    assert len(fatigue) == 1
    assert fatigue[0][0] == 2
    assert "amber lantern light" in fatigue[0][1] or "warm amber lantern light" in fatigue[0][1]

    overuse = detect_protagonist_name_overuse(scenes)
    assert len(overuse) == 1
    assert "Martin Alvarez" in overuse[0][1]

    # También verificar helper directo `detect_cross_genre_violations`
    cg_hits = detect_cross_genre_violations(
        "Aquel día recordé el hundimiento del Titanic en 1912.",
        forbidden_topics=["Titanic"],
        forbidden_patterns=[r"\ben\s+1912\b"],
    )
    assert len(cg_hits) == 2
