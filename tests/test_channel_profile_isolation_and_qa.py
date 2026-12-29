"""Tests de separación estricta de prompts, QA gates y subtítulos por perfil de canal:
- Confesiones de Venganza (`confesiones_venganza`)
- Relatos Nocturnos (`relatos_nocturnos`)
- Bedtime Stories (`sleep_history`)
- No-regresión de `archive_documentary` (`horror_nosleep_en` / Uncharted Archive)
"""

from __future__ import annotations

from pathlib import Path

from src.models import HistoricalCard, Scene, ScriptDocument, TimestampsDocument, WordTimestamp
from src.script_guards import (
    detect_confession_historical_intrusion,
    detect_confession_spatial_transition_jump,
    detect_consecutive_sensory_motif_repetition,
    detect_internal_story_anchor_contradictions,
    detect_sleep_period_anachronisms,
    detect_sleep_pov_violations,
    detect_spanish_tense_drift,
    is_historical_anchors_disabled,
    run_script_console_qa_gate,
)
from src.subtitles import (
    compile_ass_subtitles,
    compile_srt_captions,
    normalize_conversational_subtitle_punctuation,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


# ---------------------------------------------------------------------------
# 1. Confesiones de Venganza (ES)
# ---------------------------------------------------------------------------


def test_confesiones_disables_historical_anchors_and_blocks_historical_intrusions() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert cfg.script.disable_historical_anchors is True
    assert is_historical_anchors_disabled(cfg) is True

    # Texto contaminado con datos históricos bizarros ("1912 Titanic", "Tratado de Tlatelolco")
    bad_text = (
        "Cuando mi jefe me quitó el bono, sentí que todo se hundía como el Titanic en 1912. "
        "Incluso pensé en el Tratado de Tlatelolco mientras revisaba los correos en mi celular."
    )
    hits = detect_confession_historical_intrusion(bad_text)
    assert any("titanic" in h.lower() for h in hits)
    assert any("1912" in h for h in hits)
    assert any("tratado de tlatelolco" in h.lower() for h in hits)

    script = ScriptDocument(
        job_id="20261229_conf01",
        channel_id=cfg.channel_id,
        title="Mi jefe intentó robarme el bono",
        language="es",
        target_duration_sec=120,
        scenes=[Scene(scene_id=1, narration_text=bad_text, visual_prompt="Oficina nocturna", mood="tense")],
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg)
    assert any(e.category == "confession_historical_intrusion" for e in report.errors)

    # Texto limpio en 1ª persona oral real pasa sin errores de intrusión histórica
    clean_text = (
        "Cuando mi jefe me quitó el bono frente a todo el equipo, respiré hondo y guardé cada correo "
        "en una carpeta privada. Esa misma noche revisé mi contrato y preparé una reunión con recursos humanos."
    )
    clean_script = script.model_copy(
        update={"scenes": [Scene(scene_id=1, narration_text=clean_text, visual_prompt="Oficina", mood="tense")]}
    )
    clean_report = run_script_console_qa_gate(clean_script, channel_cfg=cfg)
    assert not any(e.category == "confession_historical_intrusion" for e in clean_report.errors)


def test_confesiones_detects_chat_to_eye_contact_spatial_jump_and_prompts_enforce_rules() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")

    jump_text = (
        "Todo empezó cuando recibí un mensaje suyo por WhatsApp pidiéndome dinero. "
        "Sin responder el chat, la miré a los ojos y le dije que no iba a pagar nada."
    )
    assert detect_confession_spatial_transition_jump(jump_text)

    # Con transición física explícita no dispara falso positivo
    smooth_text = (
        "Todo empezó cuando recibí un mensaje suyo por WhatsApp pidiéndome dinero. "
        "Al día siguiente fui a su oficina, entré sin avisar, la miré a los ojos y le entregué las copias."
    )
    assert detect_confession_spatial_transition_jump(smooth_text) == []

    writer_prompt = (PROMPTS_DIR / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    assert "CERO DATOS HISTÓRICOS" in writer_prompt
    assert "la miré a los ojos" in writer_prompt
    assert "TONO ORAL NATURAL" in writer_prompt

    # No se contamina archive_documentary con la regla de confesiones
    uncharted_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "horror_nosleep_en.yaml")
    assert is_historical_anchors_disabled(uncharted_cfg) is False
    doc_script = ScriptDocument(
        job_id="20261229_doc01",
        channel_id=uncharted_cfg.channel_id,
        title="The 1912 Titanic Wireless Logs",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="In April 1912, wireless operators aboard Titanic logged ice warnings across the North Atlantic.",
                visual_prompt="North Atlantic ice field 1912",
                mood="investigative",
            )
        ],
    )
    doc_report = run_script_console_qa_gate(doc_script, channel_cfg=uncharted_cfg)
    assert not any(e.category == "confession_historical_intrusion" for e in doc_report.errors)


def test_confesiones_subtitle_postprocessing_replaces_semicolon_and_em_dash(tmp_path: Path) -> None:
    raw = "Guardé el correo; nadie sospechó nada — ni siquiera mi jefe — hasta el lunes."
    normalized = normalize_conversational_subtitle_punctuation(raw)
    assert ";" not in normalized
    assert "—" not in normalized
    assert "," in normalized

    tokens = ["Guardé", "el", "correo;", "nadie", "sospechó", "—", "ni", "siquiera", "él."]
    ts = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word=w, start_ms=i * 300, end_ms=(i + 1) * 300, probability=0.99)
            for i, w in enumerate(tokens)
        ],
    )
    srt_conf = tmp_path / "conf.srt"
    ass_conf = tmp_path / "conf.ass"
    compile_srt_captions(ts, srt_conf, channel_mode="confesiones_venganza")
    compile_ass_subtitles(ts, None, ass_conf, channel_mode="confesiones_venganza")

    srt_text = srt_conf.read_text(encoding="utf-8")
    ass_text = ass_conf.read_text(encoding="utf-8")
    assert ";" not in srt_text
    assert "—" not in srt_text
    assert ";" not in ass_text.split("[Events]", 1)[1]
    assert "—" not in ass_text.split("[Events]", 1)[1]


# ---------------------------------------------------------------------------
# 2. Relatos Nocturnos / Terror (ES)
# ---------------------------------------------------------------------------


def test_relatos_nocturnos_tense_anchors_and_cliches_qa_gates() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")
    assert cfg.script.narrative_tense == "past"

    cliches_lower = {c.lower() for c in cfg.script.banned_cliches}
    for required in ("como ojos vacíos", "espectros silenciosos", "silencio casi palpable", "cala los huesos"):
        assert required in cliches_lower

    # 1) Deriva de tiempo verbal: YAML fija `past` pero escena salta a `present`
    present_scene = (
        "El tren avanza por el túnel oscuro y llega a la estación vacía. "
        "Miro el andén, escucho pasos lentos y siento un frío extraño en la espalda."
    )
    assert detect_spanish_tense_drift(present_scene, expected_tense="past")

    past_scene = (
        "El tren avanzaba lentamente por el túnel oscuro a las 3:17 AM mientras la lluvia golpeaba los vidrios. "
        "Miré el andén vacío y escuché un crujido metálico detrás de la puerta."
    )
    assert detect_spanish_tense_drift(past_scene, expected_tense="past") == []

    # 2) Contradicciones de anclas internas: 3:17 AM vs 3:00 AM, lento vs a toda velocidad, "el can" vs "el tren"
    contradictory_scenes = [
        Scene(
            scene_id=1,
            narration_text=(
                "A las 3:17 AM el tren avanzaba lentamente por la vía cubierta de niebla hacia la estación vieja."
            ),
            visual_prompt="Estación nocturna",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            narration_text=(
                "El reloj marcaba las 3:00 AM cuando el can cruzó a toda velocidad por el andén "
                "bajo un silencio casi palpable que cala los huesos."
            ),
            visual_prompt="Andén oscuro",
            mood="tense",
        ),
    ]
    anchor_issues = detect_internal_story_anchor_contradictions(contradictory_scenes)
    joined_anchor_msgs = " | ".join(msg for _, msg in anchor_issues).lower()
    assert "3:17 am" in joined_anchor_msgs and "3:00 am" in joined_anchor_msgs
    assert "velocidad" in joined_anchor_msgs
    assert "el can" in joined_anchor_msgs

    script = ScriptDocument(
        job_id="20261229_rel01",
        channel_id=cfg.channel_id,
        title="El último tren nocturno",
        language="es",
        target_duration_sec=120,
        scenes=contradictory_scenes,
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg)
    assert any(e.category == "internal_anchor_contradiction" for e in report.errors)
    assert any(e.category == "banned_cliche" for e in report.errors)


# ---------------------------------------------------------------------------
# 3. Bedtime Stories / Sleep History (EN)
# ---------------------------------------------------------------------------


def test_sleep_history_pov_modes_sensory_repetition_and_period_anachronisms() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "scifi_hfy_en.yaml")
    assert cfg.script.pov_mode == "second_person_pure"

    # 1) second_person_pure: mezcla `you` con protagonista paralelo "Abraham Brooks"
    mixed_pov_scenes = [
        Scene(
            scene_id=1,
            narration_text=(
                "You step into the quiet parlor and warm your hands near the hearth. "
                "Abraham Brooks sits beside the oak desk sorting letters."
            ),
            visual_prompt="Warm parlor 1850",
            mood="calm",
        ),
        Scene(
            scene_id=2,
            narration_text=(
                "You hear soft rain on the pane while Abraham Brooks turns another page."
            ),
            visual_prompt="Rainy window 1850",
            mood="calm",
        ),
    ]
    pov_issues_2p = detect_sleep_pov_violations(mixed_pov_scenes, pov_mode="second_person_pure")
    assert pov_issues_2p and any("Abraham Brooks" in msg for _, msg in pov_issues_2p)

    # 2) third_person_intimate: prohíbe `you/your` y limita nombre completo a máx. 1 vez cada 3 escenas
    third_p_bad = [
        Scene(scene_id=1, narration_text="Abraham Brooks lights a beeswax candle beside the oak ledger.", visual_prompt="v1", mood="calm"),
        Scene(scene_id=2, narration_text="Abraham Brooks folds the wool coat neatly over the chair.", visual_prompt="v2", mood="calm"),
        Scene(scene_id=3, narration_text="You listen to the quiet rain tapping against the leaded glass.", visual_prompt="v3", mood="calm"),
    ]
    pov_issues_3p = detect_sleep_pov_violations(third_p_bad, pov_mode="third_person_intimate")
    assert any(sid == 2 and "Abraham Brooks" in msg for sid, msg in pov_issues_3p)
    assert any(sid == 3 and "2.ª persona" in msg for sid, msg in pov_issues_3p)

    # Válido en third_person_intimate: nombre completo en Escena 1 y Escena 4 (separación >= 3), pronombres/pila en 2 y 3
    third_p_good = [
        Scene(scene_id=1, narration_text="Abraham Brooks lights a beeswax candle beside the oak ledger.", visual_prompt="v1", mood="calm"),
        Scene(scene_id=2, narration_text="Abraham folds the wool coat neatly over the wooden chair.", visual_prompt="v2", mood="calm"),
        Scene(scene_id=3, narration_text="He listens to steady rain tapping against the leaded glass.", visual_prompt="v3", mood="calm"),
        Scene(scene_id=4, narration_text="Abraham Brooks settles into the quilted armchair as embers fade.", visual_prompt="v4", mood="calm"),
    ]
    assert detect_sleep_pov_violations(third_p_good, pov_mode="third_person_intimate") == []

    # 3) Repetición de motivos sensoriales idénticos en escenas consecutivas
    sensory_scenes = [
        Scene(
            scene_id=1,
            narration_text="The scent of leather rises from the saddlebags while the dance of candlelight softens the timber beams.",
            visual_prompt="v1",
            mood="calm",
        ),
        Scene(
            scene_id=2,
            narration_text="Across the shelf, the scent of leather lingers beside bound journals and brass inkwells.",
            visual_prompt="v2",
            mood="calm",
        ),
    ]
    sensory_issues = detect_consecutive_sensory_motif_repetition(sensory_scenes)
    assert sensory_issues and any(sid == 2 and "scent of leather" in motif for sid, motif in sensory_issues)

    # 4) Anacronismos de período ("paperbacks" en 1850)
    card_1850 = HistoricalCard(
        exact_period="1850",
        thumbnail_date_label="1850",
        specific_location="Rural Vermont, United States",
        verifiable_facts=["Leather-bound volumes and tallow candles lit winter evenings."],
        period_material_vocabulary=["linen sheets", "beeswax candle", "leather-bound ledger"],
        anachronisms_to_avoid=["electric lights", "paperbacks"],
    )
    anach_hits = detect_sleep_period_anachronisms(
        "Stacked along the pine shelf rest worn paperbacks beside a beeswax candle.",
        historical_card=card_1850,
        era_and_setting="Rural Vermont, 1850",
    )
    assert any("paperbacks" in h.lower() for h in anach_hits)

    # Integración completa en run_script_console_qa_gate para sleep_history
    sleep_script = ScriptDocument(
        job_id="20261229_sleep01",
        channel_id=cfg.channel_id,
        title="Winter Bookshop in 1850",
        language="en",
        target_duration_sec=120,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="You pause beside stacked paperbacks as Abraham Brooks trims the wick amid the scent of leather.",
                visual_prompt="Bookshop 1850",
                mood="calm",
            ),
            Scene(
                scene_id=2,
                narration_text="The scent of leather fills the quiet corner while you rest your elbows on the oak counter.",
                visual_prompt="Oak counter 1850",
                mood="calm",
            ),
        ],
    )
    sleep_report = run_script_console_qa_gate(
        sleep_script,
        channel_cfg=cfg,
        historical_card=card_1850,
    )
    err_cats = {e.category for e in sleep_report.errors}
    assert "pov_violation" in err_cats
    assert "consecutive_sensory_repetition" in err_cats
    assert "period_anachronism" in err_cats
