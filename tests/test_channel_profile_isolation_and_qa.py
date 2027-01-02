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
    warn_cats = {w.category for w in sleep_report.warnings}
    assert "pov_violation" in err_cats
    assert "consecutive_sensory_repetition" in warn_cats
    assert "consecutive_sensory_repetition" not in err_cats
    assert "period_anachronism" in err_cats


# ---------------------------------------------------------------------------
# 4. Auditoría de prompts finales de Confesiones (cero leaks históricos) + auto-reparación
# ---------------------------------------------------------------------------


def test_confesiones_rendered_prompts_have_zero_historical_date_or_century_leaks() -> None:
    """Renderiza TODOS los prompts del flujo 01_script para `confesiones_venganza` y verifica cero instrucciones históricas."""
    import importlib
    import re

    stage_script = importlib.import_module("src.stages.01_script")
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert is_historical_anchors_disabled(cfg) is True

    topic = "Mi suegra arruinó mi cena familiar para humillarme y al día siguiente dejé de pagar su alquiler"

    outline_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_OUTLINE, cfg.channel_mode, language=cfg.language
    )
    writer_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_BLOCK_WRITER, cfg.channel_mode, language=cfg.language
    )
    qa_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_SCRIPT_QA, cfg.channel_mode, language=cfg.language
    )
    preflight_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_SCRIPT_PREFLIGHT_QA, cfg.channel_mode, language=cfg.language
    )
    expand_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_EXPAND_SHORT_SCENE, cfg.channel_mode, language=cfg.language
    )
    repair_file = stage_script._resolve_mode_prompt(
        PROMPTS_DIR, stage_script.PROMPT_REPAIR_SCENE_QA, cfg.channel_mode, language=cfg.language
    )

    assert outline_file == "01a_outline_confesiones_venganza.md"
    assert writer_file == "01b_block_writer_confesiones_venganza.md"
    assert qa_file == "01c_script_qa_confesiones_venganza.md"
    assert preflight_file == "01f_script_preflight_qa_confesiones_venganza.md"
    assert expand_file == "01i_expand_short_scene_confesiones_venganza.md"
    assert repair_file == "01m_repair_scene_qa_confesiones_venganza.md"

    rendered: dict[str, str] = {
        "outline": stage_script._render_prompt(
            PROMPTS_DIR,
            outline_file,
            channel_name=cfg.name,
            channel_mode=cfg.channel_mode,
            target_minutes=15,
            target_wpm=144,
            topic=topic,
            language=cfg.language,
        ),
        "block_writer": stage_script._render_prompt(
            PROMPTS_DIR,
            writer_file,
            block_index=1,
            total_blocks=10,
            channel_name=cfg.name,
            channel_mode=cfg.channel_mode,
            language=cfg.language,
            topic=topic,
            protagonist_entity="yo",
            cast_bible_block="",
            era_and_setting="presente, departamento en la ciudad",
            scene_beats="- Mi suegra me humilló en la cena",
            scene_key_facts="- Yo pagaba su alquiler cada mes",
            assigned_exclusive_facts="- Guardé los comprobantes de transferencia",
            last_two_sentences="(inicio)",
            active_props_and_setting="comedor familiar, celular",
            covered_facts="(ninguno)",
            used_imagery="(ninguno)",
            target_words=240,
        ),
        "script_qa": stage_script._render_prompt(
            PROMPTS_DIR,
            qa_file,
            channel_name=cfg.name,
            channel_mode=cfg.channel_mode,
            language=cfg.language,
            topic=topic,
            fact_sheet_json="{}",
            assembled_blocks_json="[]",
        ),
        "preflight_qa": stage_script._render_prompt(
            PROMPTS_DIR,
            preflight_file,
            channel_name=cfg.name,
            channel_mode=cfg.channel_mode,
            language=cfg.language,
            script_json="{}",
        ),
        "expand_short_scene": stage_script._render_prompt(
            PROMPTS_DIR,
            expand_file,
            scene_id=2,
            total_scenes=10,
            chapter_title="La humillación",
            channel_name=cfg.name,
            channel_mode=cfg.channel_mode,
            language=cfg.language,
            topic=topic,
            current_words=110,
            target_scene_words=220,
            min_scene_words=175,
            fact_sheet_json="{}",
            this_scene_only_block="Foco: escena 2",
            already_covered_summary="Escena 1",
            prev_scene_tail="Salí de la cena en silencio.",
            next_scene_opening="Al día siguiente abrí el banco.",
            current_scene_text="Ella se rió de mí delante de todos.",
        ),
        "repair_scene_qa": stage_script._render_prompt(
            PROMPTS_DIR,
            repair_file,
            scene_id=2,
            total_scenes=10,
            channel_name=cfg.name,
            channel_mode=cfg.channel_mode,
            language=cfg.language,
            failure_details="- Escena 2: dato histórico prohibido.",
            forbidden_repeated_phrases_block="",
            scene_scope_block="",
            continuity_advance_instruction="Avanza al siguiente hecho cotidiano.",
            max_same_starter_pct=60,
            target_words=220,
            prev_scene_tail="Salí de la cena.",
            failed_scene_text="Texto fallido.",
        ),
    }

    forbidden_patterns = [
        r"\b1[0-9]{3}\b",  # años históricos como 1948, 1912, 1250
        r"\bsiglos?\b",
        r"\ba\.\s*C\.|\bd\.\s*C\.|\bBCE\b",
        r"STORY BIBLE",
        r"FICHA HIST[ÓO]RICA",
        r"detalles hist[óo]ricos verificables",
        r"concrete historical detail",
        r"time_window",
        r"verified_dates",
        r"historical_facts",
        r"year_range",
        r"exact_period",
        r"VENTANA TEMPORAL",
        r"Titanic|Tlatelolco",
    ]
    for stage_name, prompt_text in rendered.items():
        for pat in forbidden_patterns:
            assert not re.search(pat, prompt_text, re.IGNORECASE), (
                f"Leak histórico ({pat!r}) detectado en prompt `{stage_name}` de confesiones_venganza."
            )

    # Confirmar que los prompts contemporáneos incluyen anclas cotidianas y fechas relativas
    for stage_name in ("outline", "block_writer", "expand_short_scene", "repair_scene_qa"):
        text_lower = rendered[stage_name].lower()
        assert "whatsapp" in text_lower or "recibo" in text_lower
        assert "martes pasado" in text_lower or "hace tres meses" in text_lower


def test_confesiones_expand_and_qa_autorepair_capture_clean_prompts_and_fix_historical_leak(tmp_path: Path) -> None:
    """Verifica que expansión de escena y auto-reparación QA envían prompts limpios y corrigen fuga histórica."""
    import importlib

    from src.models import SceneRegenerationOutput
    from src.providers.llm import LLMResponse

    stage_script = importlib.import_module("src.stages.01_script")
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")

    captured_calls: list[tuple[str, str]] = []

    class CapturingProvider:
        def generate(self, *, system: str, prompt: str, json_schema=None, **kwargs):
            captured_calls.append((system, prompt))
            clean_narration = (
                "El martes pasado abrí la aplicación del banco en mi celular y revisé todas las transferencias "
                "que hice durante los últimos ocho meses para pagar el alquiler del departamento de mi suegra. "
                "Guardé cada comprobante en PDF y también descargué las capturas de pantalla de sus mensajes de "
                "WhatsApp donde me pedía el dinero sin dar ni las gracias. Al día siguiente llamé a la inmobiliaria "
                "para avisar que cancelaba el débito automático desde mi cuenta personal. No levanté la voz ni "
                "busqué pelea. Simplemente envié el correo formal con mi notificación y dejé que el contrato "
                "hablara por sí solo cuando llegara el próximo vencimiento."
            )
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=clean_narration),
                input_tokens=100,
                output_tokens=120,
                estimated_cost_usd=0.0,
                model="mock",
            )

    script_path = tmp_path / "02_script.json"
    short_clean_script = ScriptDocument(
        job_id="20261230_004",
        channel_id=cfg.channel_id,
        title="Mi suegra arruinó mi cena familiar y dejé de pagar su alquiler",
        language="es",
        target_duration_sec=900,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="La cena familiar",
                narration_text="Anoche mi suegra me humilló delante de toda mi familia y nadie me defendió.",
                visual_prompt="Comedor oscuro contemporáneo",
                mood="tense",
            ),
        ],
    )
    leaked_script = ScriptDocument(
        job_id="20261230_004",
        channel_id=cfg.channel_id,
        title="Mi suegra arruinó mi cena familiar y dejé de pagar su alquiler",
        language="es",
        target_duration_sec=900,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="La cena familiar",
                narration_text=(
                    "Anoche mi suegra me humilló delante de toda mi familia. En 1948 se firmaron normas "
                    "y las costumbres del siglo XX tampoco justificaban su actitud."
                ),
                visual_prompt="Comedor oscuro contemporáneo",
                mood="tense",
            ),
        ],
    )
    script_path.write_text(short_clean_script.model_dump_json(indent=2), encoding="utf-8")
    provider = CapturingProvider()

    # 1) Expansión de escena corta: no debe pedir "concrete historical detail" ni fechas históricas
    expanded = stage_script._enforce_script_word_count_gate(
        resolved_job_id="20261230_004",
        script=short_clean_script,
        script_path=script_path,
        channel_cfg=cfg,
        target_words=100,
        blueprint=None,
        historical_card=None,
        story_bible=None,
        prompts_root=PROMPTS_DIR,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
    )
    assert len(expanded.scenes[0].narration_text.split()) >= 85
    assert captured_calls, "Debió dispararse la expansión de escena corta"
    exp_sys, exp_usr = captured_calls[0]
    assert "concrete historical detail" not in exp_usr.lower()
    assert "1948" not in exp_sys
    assert "1912" not in exp_sys
    assert "siglo" not in exp_sys.lower()
    assert "STORY BIBLE" not in exp_sys

    # 2) Auto-reparación QA determinista sobre el script con fuga histórica (`1948`, `siglo XX`)
    captured_calls.clear()
    repaired = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261230_004",
        script=leaked_script,
        channel_cfg=cfg,
        prompts_root=PROMPTS_DIR,
        provider=provider,
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
        blueprint=None,
        historical_card=None,
        test_mode=False,
    )
    assert captured_calls, "Debió dispararse la auto-reparación puntual de QA"
    rep_sys, rep_usr = captured_calls[0]
    assert "1912" not in rep_sys
    assert "1250" not in rep_sys
    assert "VENTANA TEMPORAL" not in rep_sys
    assert "STORY BIBLE" not in rep_sys
    assert "no historical" in rep_usr.lower() or "remove any past years" in rep_usr.lower()

    # El guion reparado pasa el QA gate sin errores históricos ni cross_genre_leak
    final_report = run_script_console_qa_gate(repaired, channel_cfg=cfg)
    assert not any(
        e.category in {"confession_historical_intrusion", "cross_genre_leak"}
        for e in final_report.errors
    )


# ---------------------------------------------------------------------------
# 5. Refinamiento `tense_consistency` (homógrafos/diálogos/umbral) + auto-reparación en gate final
# ---------------------------------------------------------------------------


def test_spanish_tense_detector_ignores_homographs_demonstratives_and_dialogue() -> None:
    from src.script_guards import analyze_spanish_tense_drift

    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")

    # 1) Frase exacta del reporte: "en esta noche el camino estaba oscuro" + otros homógrafos nominales
    homograph_text = (
        "En esta noche el camino estaba oscuro y húmedo. "
        "El paso por la calle vacía me dejó sin aliento bajo la sombra de la puerta vieja. "
        "La vista se perdía en el silencio mientras el viento traía un recuerdo lejano y un miedo frío."
    )
    sev, hits = analyze_spanish_tense_drift(homograph_text, expected_tense="past")
    assert sev == "none"
    assert hits == []
    assert detect_spanish_tense_drift(homograph_text, expected_tense="past") == []

    # 2) Diálogos citados en presente ("...", «...», —...—) dentro de narración en pasado
    dialogue_text = (
        'El guardia me miró desde la cabina y dijo: "El tren llega ahora, las luces están encendidas y el túnel ilumina la vía". '
        "Yo asentí en silencio mientras la lluvia golpeaba el techo. "
        "«Mira hacia adelante, escucha cómo suena y siente el frío», murmuró el pasajero. "
        "—El andén está vacío, nadie entra ni sale esta noche— agregó antes de desaparecer en la niebla."
    )
    sev_dlg, hits_dlg = analyze_spanish_tense_drift(dialogue_text, expected_tense="past")
    assert sev_dlg == "none"
    assert hits_dlg == []

    # 3) 1-3 verbos sueltos en presente -> solo WARNING, nunca ERROR
    mild_text = (
        "El tren avanzaba lento por el túnel oscuro mientras la lluvia golpeaba los vidrios. "
        "Miré el reloj, escuché el crujido de los rieles y sentí un frío helado. "
        "De pronto la lámpara ilumina el asiento vacío y el vagón suena metálico."
    )
    sev_mild, hits_mild = analyze_spanish_tense_drift(mild_text, expected_tense="past")
    assert sev_mild == "warning"
    assert len(hits_mild) <= 3
    assert detect_spanish_tense_drift(mild_text, expected_tense="past") == []

    mild_script = ScriptDocument(
        job_id="20261230_003_warn",
        channel_id=cfg.channel_id,
        title="El último tren nocturno",
        language="es",
        target_duration_sec=120,
        scenes=[Scene(scene_id=1, narration_text=mild_text, visual_prompt="Tren nocturno", mood="tense")],
    )
    mild_report = run_script_console_qa_gate(mild_script, channel_cfg=cfg)
    assert not any(e.category == "tense_consistency" for e in mild_report.errors)
    assert any(w.category == "tense_consistency" for w in mild_report.warnings)


def test_qa_gate_script_final_autorepairs_single_scene_tense_error_and_fails_only_after_2_retries() -> None:
    import importlib

    import pytest

    from src.models import SceneRegenerationOutput
    from src.providers.llm import LLMResponse
    from src.script_guards import DeterministicQAGateError

    stage_script = importlib.import_module("src.stages.01_script")
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "relatos_nocturnos_es.yaml")

    good_scene_1 = (
        "Aquella madrugada el tren avanzaba lentamente por el valle cubierto de niebla. "
        "Miré por la ventanilla empañada y escuché el zumbido metálico de los rieles."
    )
    good_scene_2 = (
        "En esta noche el camino estaba oscuro junto a la estación abandonada. "
        "Abrí la puerta del vagón, bajé al andén desierto y sentí el aire helado en el rostro."
    )
    bad_scene_3 = (
        "De repente el tren avanza sin conductor, llega al cruce y las luces están parpadeando. "
        "Una linterna ilumina el andén, suena una campana lejana y la niebla cubre la vía."
    )
    repaired_scene_3 = (
        "De repente el tren avanzó sin conductor, llegó al cruce y las luces estaban parpadeando. "
        "Una linterna iluminó el andén, sonó una campana lejana y la niebla cubrió la vía."
    )

    script = ScriptDocument(
        job_id="20261230_003",
        channel_id=cfg.channel_id,
        title="El tren de la madrugada",
        language="es",
        target_duration_sec=180,
        scenes=[
            Scene(scene_id=1, chapter_title="La partida", narration_text=good_scene_1, visual_prompt="Tren", mood="tense"),
            Scene(scene_id=2, chapter_title="El andén", narration_text=good_scene_2, visual_prompt="Andén", mood="tense"),
            Scene(scene_id=3, chapter_title="El cruce", narration_text=bad_scene_3, visual_prompt="Cruce", mood="tense"),
        ],
    )

    captured_repair_calls: list[tuple[str, str]] = []

    class RepairingProvider:
        def generate(self, *, system: str, prompt: str, json_schema=None, **kwargs):
            captured_repair_calls.append((system, prompt))
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=repaired_scene_3),
                input_tokens=100,
                output_tokens=90,
                estimated_cost_usd=0.0,
                model="mock",
            )

    repaired_doc = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261230_003",
        script=script,
        channel_cfg=cfg,
        prompts_root=PROMPTS_DIR,
        provider=RepairingProvider(),
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
        blueprint=None,
        historical_card=None,
        test_mode=False,
    )
    # Solo se regeneró la Escena 3 (1 llamada), dejando intactas Escenas 1 y 2
    assert len(captured_repair_calls) == 1
    sys_prompt, _ = captured_repair_calls[0]
    assert "FORBIDDEN_PHRASES" in sys_prompt
    assert "avanza" in sys_prompt or "llega" in sys_prompt
    assert repaired_doc.scenes[0].narration_text == good_scene_1
    assert repaired_doc.scenes[1].narration_text == good_scene_2
    assert repaired_doc.scenes[2].narration_text == repaired_scene_3

    # Si el error persiste tras 2 intentos, recién ahí falla el gate con DeterministicQAGateError
    stubborn_calls = 0

    class StubbornProvider:
        def generate(self, *, system: str, prompt: str, json_schema=None, **kwargs):
            nonlocal stubborn_calls
            stubborn_calls += 1
            return LLMResponse(
                content=SceneRegenerationOutput(narration_text=bad_scene_3),
                input_tokens=100,
                output_tokens=90,
                estimated_cost_usd=0.0,
                model="mock",
            )

    with pytest.raises(DeterministicQAGateError, match="tense_consistency"):
        stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id="20261230_003",
            script=script,
            channel_cfg=cfg,
            prompts_root=PROMPTS_DIR,
            provider=StubbornProvider(),
            track=lambda r: r,
            temperature=0.7,
            configured_max_tokens=1200,
            blueprint=None,
            historical_card=None,
            test_mode=False,
        )
    assert stubborn_calls == 2


def test_qa_gate_failure_never_writes_02_script_json_and_blocks_worker_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Si `QA GATE SCRIPT-FINAL` falla:
    1) NO debe quedar `02_script.json` en disco (solo `debug/02_script_failed.json`).
    2) `stage_status.json` marca `script` como `failed`.
    3) `02_audio.py` rechaza avanzar y `StudioWorker` NO avanza a `audio` (ni siquiera si existiera un archivo previo).
    4) Al relanzar `script` tras `failed`, limpia `01_outline.json` / `01_story_bible.json` y NO salta la etapa.
    """
    import asyncio
    import importlib
    import pytest

    from src.checkpoints import load_stage_status
    from src.models import (
        BlueprintBlock,
        BlockWriterOutput,
        ContemporaryBlockWriterOutput,
        CastBible,
        ContemporaryConfessionOutline,
        ContemporaryOutlineBlock,
        ContemporarySceneRegenerationOutput,
        FactSheet,
        SceneRegenerationOutput,
        ScriptBlueprint,
        ScriptQAReport,
    )
    from src.providers.llm import LLMResponse
    from src.web.worker import StudioWorker

    stage_script = importlib.import_module("src.stages.01_script")
    stage_audio = importlib.import_module("src.stages.02_audio")

    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test_poison.db"
    job_id = "20261230_004_poison"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Sembrar artefactos legados viejos que deben borrarse en `confesiones_venganza`
    (run_dir / "01_outline.json").write_text('{"stale": true}', encoding="utf-8")
    (run_dir / "01_story_bible.json").write_text('{"stale": true}', encoding="utf-8")

    # Provider que genera siempre un texto con intrusión histórica ("en 1948") imposible de reparar
    bad_text = (
        "Todo comenzó el martes pasado cuando mi cuñada Sofía decidió ocupar mi departamento sin permiso. "
        "Hablé con Carlos y recordé la ley de alquileres de 1948 mientras guardaba las capturas de WhatsApp con los recibos."
    )

    class FailingQAConfessionLLM:
        def generate(self, *, system: str, prompt: str, json_schema=None, **kwargs):
            if json_schema is ContemporaryConfessionOutline:
                content = ContemporaryConfessionOutline(
                    protagonist_name="Martín",
                    protagonist_gender="M",
                    antagonist_name="Sofía",
                    antagonist_gender="F",
                    working_topic="Mi cuñada ocupó mi departamento",
                    setting="Departamento familiar contemporáneo",
                    core_angle="Venganza legal con contrato vigente y recibos",
                    characters=["Sofía (mi cuñada)", "Carlos (mi hermano)"],
                    relationship="cuñada",
                    conflict="Yo soy el único propietario y pagador del departamento.",
                    relative_timeline=["el martes pasado: ocupó el departamento"],
                    modern_props=["capturas de WhatsApp", "recibos de expensas"],
                    visual_anchors=["contrato de alquiler y capturas de WhatsApp"],
                    blocks=[
                        ContemporaryOutlineBlock(
                            block_index=1,
                            title="La traición en el departamento",
                            target_words=80,
                            purpose="hook_paradox",
                            beats=["Sofía ocupa el departamento sin pagar."],
                        )
                    ],
                )
            elif json_schema is CastBible:
                content = CastBible(
                    narrator_gender="male",
                    narrator_role="propietario del departamento",
                    antagonist_name="Sofía",
                    antagonist_relation="cuñada",
                    supporting_characters=["Carlos (mi hermano)"],
                    core_asset_or_conflict="Yo soy el único propietario y pagador del departamento.",
                    scene_beats=["Escena 1: Sofía intenta quedarse con el departamento sin pagar."],
                )
            elif json_schema is ContemporaryBlockWriterOutput:
                content = BlockWriterOutput(
                    narration_text=bad_text,
                    updated_rolling_summary="Sofía ocupó mi departamento sin permiso.",
                    updated_active_props_and_setting="Departamento y capturas de WhatsApp.",
                    new_facts_or_names_introduced=["Sofía"],
                    used_imagery=["capturas de WhatsApp"],
                )
            elif json_schema is ScriptQAReport:
                content = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
            elif json_schema is ContemporarySceneRegenerationOutput:
                content = ContemporarySceneRegenerationOutput(narration_text=bad_text)
            elif json_schema is None:  # reparación puntual de la presentación de Carlos
                content = bad_text
            else:
                raise AssertionError(f"Schema inesperado: {json_schema}")
            return LLMResponse(
                content=content,
                input_tokens=50,
                output_tokens=50,
                estimated_cost_usd=0.0,
                model="mock",
            )

    with pytest.raises(RuntimeError, match="DETERMINISTIC_QA_GATE_FAILED"):
        stage_script.run_script_stage(
            cfg,
            job_id=job_id,
            test_mode=True,
            runs_dir=runs_dir,
            prompts_dir=PROMPTS_DIR,
            db_path=db_path,
            llm=FailingQAConfessionLLM(),
        )

    # 1) NO existe `02_script.json`, SÍ existe `debug/02_script_failed.json` y se borraron legados
    assert not (run_dir / "02_script.json").exists()
    assert (run_dir / "debug" / "02_script_failed.json").is_file()
    assert not (run_dir / "01_outline.json").exists()
    assert not (run_dir / "01_story_bible.json").exists()

    # 2) `stage_status.json` marca `script` como `failed`
    st = load_stage_status(run_dir)
    assert st is not None
    assert st.stages["script"].status == "failed"

    # 3) `02_audio.py` rechaza ejecutar si `stage_status.json` marca `script=failed`
    with pytest.raises(RuntimeError, match="script"):
        stage_audio.run_audio_stage(
            job_id,
            channel_cfg=cfg,
            test_mode=True,
            runs_dir=runs_dir,
            db_path=db_path,
        )

    # 4) `StudioWorker` NO avanza a `audio` si `stage_status.json` marca `script=failed`
    executed_stages: list[str] = []

    async def _run_worker_check() -> None:
        worker = StudioWorker(
            runs_dir=runs_dir,
            db_path=db_path,
            gpu_slots=1,
            audio_slots=1,
            render_slots=1,
            package_slots=1,
        )

        def _fake_build(stage: str, *, job_id: str, channel_id: str, test_mode: bool = False, force: bool = False) -> list[str]:
            executed_stages.append(stage)
            # Simula un proceso que devuelve 0 pero deja `stage_status.json` en `failed` sin `02_script.json`
            return ["python3", "-c", "import sys; sys.exit(0)"]

        monkeypatch.setattr(worker, "build_stage_command", _fake_build)
        await worker.start()
        try:
            await worker.enqueue(job_id=job_id, channel_id=cfg.channel_id, test_mode=True)
            for _ in range(80):
                state = worker.get_job_state(job_id)
                if state and state.get("status") in {"failed", "completed"}:
                    break
                await asyncio.sleep(0.05)
            final_state = worker.get_job_state(job_id)
            assert final_state is not None
            assert final_state["status"] == "failed"
        finally:
            await worker.stop()

    asyncio.run(_run_worker_check())
    assert executed_stages == ["script"]


def test_cast_bible_qa_detects_undeclared_antagonist_and_gender_contradiction() -> None:
    """`QA GATE SCRIPT-FINAL` en `confesiones_venganza` marca `ERROR` (`cast_bible_violation`) si:
    - Aparece un antagonista/nombre no declarado ('Ana María' cuando `cast_bible` define 'Sofía').
    - La escena contradice el género gramatical del narrador ('male' vs 'mi esposo' / 'estaba cansada').
    """
    from src.models import BlueprintBlock, CastBible, FactSheet, ScriptBlueprint
    from src.script_guards import detect_cast_bible_violations, run_script_console_qa_gate

    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="propietario del departamento y hermano menor",
        antagonist_name="Sofía",
        antagonist_relation="cuñada",
        supporting_characters=["Carlos (mi hermano)", "Laura (abogada)"],
        core_asset_or_conflict="Yo soy el único dueño y pagador del departamento.",
        scene_beats=[
            "Escena 1: Mi cuñada Sofía intenta mudarse sin pagar.",
            "Escena 2: Reúno el contrato y los recibos de transferencia.",
        ],
    )
    blueprint = ScriptBlueprint(
        working_topic="Mi cuñada quiso quedarse con mi departamento",
        era_and_setting="Departamento familiar contemporáneo",
        core_angle="Defensa legal con contrato y recibos",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(confirmed_facts=["Soy dueño del departamento."]),
        visual_anchors=["llaves y contrato"],
        blocks=[
            BlueprintBlock(block_index=1, title="Bloque 1", target_words=80, purpose="hook_paradox", beats=["Beat 1"]),
            BlueprintBlock(block_index=2, title="Bloque 2", target_words=80, purpose="aftermath", beats=["Beat 2"]),
        ],
        cast_bible=cast_bible,
    )

    # Escena 1 limpia (respeta CastBible: narrador hombre + Sofía + Carlos)
    clean_text = (
        "El martes pasado mi cuñada Sofía me escribió por WhatsApp exigiendo las llaves de mi departamento. "
        "Llamé a mi hermano Carlos para aclarar que yo era el único dueño y pagaba todas las expensas."
    )
    assert detect_cast_bible_violations(clean_text, cast_bible) == []

    # Escena 2 mutada: introduce 'Ana María' (no declarada) y contradice género del narrador ('mi esposo', 'estaba cansada')
    mutated_text = (
        "Al día siguiente, mi suegra Ana María apareció en el edificio gritando que le correspondía el alquiler. "
        "Yo estaba cansada de sus reclamos y le envié el contrato a mi esposo para revisar las pruebas."
    )
    raw_violations = detect_cast_bible_violations(mutated_text, cast_bible)
    assert any(kind == "undeclared_character_name" and "Ana María" in tok for kind, tok in raw_violations), raw_violations
    assert any(kind == "narrator_gender_contradiction" for kind, _ in raw_violations), raw_violations

    script = ScriptDocument(
        job_id="20261230_004_cast_check",
        channel_id=cfg.channel_id,
        title="Mi cuñada quiso quedarse con mi departamento",
        language="es",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=1, chapter_title="El reclamo", narration_text=clean_text, visual_prompt="Departamento", mood="tense"),
            Scene(scene_id=2, chapter_title="La discusión", narration_text=mutated_text, visual_prompt="Pasillo", mood="tense"),
        ],
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg, blueprint=blueprint)
    cast_errors = [f for f in report.errors if f.category == "cast_bible_violation"]
    assert len(cast_errors) == 1
    assert cast_errors[0].scene_id == 2
    assert "narrator_gender_contradiction" in cast_errors[0].message
    cast_warnings = [f for f in report.warnings if f.category == "cast_bible_violation"]
    assert any(w.scene_id == 2 and "Ana María" in w.message for w in cast_warnings), cast_warnings


def test_confesiones_script_force_invalidation_clean_schemas_and_qa_parity(tmp_path: Path) -> None:
    """Test de regresión integral para `confesiones_venganza`:
    1) `script --force` no reutiliza `01_story_bible.json` ni `01_outline.json` previos.
    2) Ningún prompt ni JSON schema enviado a Ollama pide fechas, años, `story_bible`, `time_window` ni contexto histórico.
    3) Cambiar un prompt template invalida automáticamente el hash de `script` en `stage_status.json`.
    4) `confession_historical_intrusion` permite 'siglo XXI' y rechaza siglos I–XX y años < 2000 (1948, 1987, 1929).
    5) `QA GATE SCRIPT-FINAL` bloquea exactamente los mismos errores que `QA GATE PRE-TTS`.
    """
    import importlib
    import json
    import shutil
    import pytest

    from src.checkpoints import compute_stage_input_hash, load_stage_status
    from src.models import (
        BlockWriterOutput,
        ContemporaryBlockWriterOutput,
        CastBible,
        ContemporaryConfessionOutline,
        ContemporaryOutlineBlock,
        ContemporarySceneRegenerationOutput,
        ScriptQAReport,
    )
    from src.providers.llm import LLMResponse
    from src.script_guards import (
        DeterministicQAGateError,
        detect_confession_historical_intrusion,
        enforce_script_qa_gate,
        run_script_console_qa_gate,
    )

    stage_script = importlib.import_module("src.stages.01_script")
    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))

    # Copiar prompts a tmp_path para poder mutar un template y verificar invalidación de hash
    tmp_prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS_DIR, tmp_prompts)

    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "test_confesiones_reg.db"
    job_id = "20261230_004_reg"
    run_dir = runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Sembrar artefactos viejos que `--force` debe eliminar sin reutilizar
    (run_dir / "01_outline.json").write_text('{"old_year": 1948}', encoding="utf-8")
    (run_dir / "01_story_bible.json").write_text('{"canonical_timeframe": "1928-1952"}', encoding="utf-8")

    captured_calls: list[dict[str, object]] = []
    clean_narration = (
        "El martes pasado mi cuñada Sofía me escribió por WhatsApp exigiendo las llaves de mi departamento. "
        "Llamé a mi hermano Carlos esa misma noche para confirmar que el contrato y las transferencias "
        "estaban exclusivamente a mi nombre. Al día siguiente reuní cada recibo digital y le envié la "
        "notificación formal por correo electrónico sin levantar la voz."
    )

    class AuditingConfessionLLM:
        def generate(self, *, system: str, prompt: str, json_schema=None, **kwargs):
            schema_json = (
                json.dumps(json_schema.model_json_schema(), ensure_ascii=False)
                if json_schema is not None and hasattr(json_schema, "model_json_schema")
                else ""
            )
            captured_calls.append(
                {
                    "schema_name": getattr(json_schema, "__name__", None),
                    "schema_json": schema_json,
                    "system": system,
                    "prompt": prompt,
                }
            )
            if json_schema is ContemporaryConfessionOutline:
                content = ContemporaryConfessionOutline(
                    protagonist_name="Martín",
                    protagonist_gender="M",
                    antagonist_name="Sofía",
                    antagonist_gender="F",
                    working_topic="Mi cuñada quiso quedarse con mi departamento",
                    setting="Departamento familiar contemporáneo",
                    core_angle="Defensa legal con contrato y recibos",
                    characters=["Sofía (mi cuñada)", "Carlos (mi hermano)"],
                    relationship="cuñada",
                    conflict="Yo soy el único dueño y pagador del departamento.",
                    relative_timeline=["día 1: mensaje de WhatsApp", "esa noche: llamada", "al día siguiente: aviso"],
                    modern_props=["WhatsApp", "transferencia bancaria", "recibo digital"],
                    visual_anchors=["pantalla de teléfono y contrato de alquiler"],
                    blocks=[
                        ContemporaryOutlineBlock(
                            block_index=1,
                            title="El reclamo por WhatsApp",
                            target_words=80,
                            purpose="hook_paradox",
                            beats=["Sofía exige las llaves por WhatsApp."],
                        )
                    ],
                )
            elif json_schema is CastBible:
                content = CastBible(
                    narrator_gender="male",
                    narrator_role="propietario del departamento",
                    antagonist_name="Sofía",
                    antagonist_relation="cuñada",
                    supporting_characters=["Carlos (mi hermano)"],
                    core_asset_or_conflict="Yo soy el único propietario y pagador del departamento.",
                    scene_beats=["Escena 1: Sofía exige las llaves y yo muestro recibos y contrato."],
                )
            elif json_schema is ContemporaryBlockWriterOutput:
                content = BlockWriterOutput(
                    narration_text=clean_narration,
                    updated_rolling_summary="Sofía pidió las llaves y reuní mis pruebas.",
                    updated_active_props_and_setting="Departamento, WhatsApp y recibos.",
                    new_facts_or_names_introduced=["Sofía", "Carlos"],
                    used_imagery=["pantalla de WhatsApp"],
                )
            elif json_schema is ScriptQAReport:
                content = ScriptQAReport(passed=True, severity="none", issues=[], blocks_to_regenerate=[])
            elif json_schema is ContemporarySceneRegenerationOutput:
                content = ContemporarySceneRegenerationOutput(narration_text=clean_narration)
            else:
                raise AssertionError(f"Schema histórico o inesperado recibido en confesiones: {json_schema}")
            return LLMResponse(
                content=content,
                input_tokens=40,
                output_tokens=40,
                estimated_cost_usd=0.0,
                model="mock",
            )

    res = stage_script.run_script_stage(
        cfg,
        job_id=job_id,
        test_mode=True,
        force=True,
        runs_dir=runs_dir,
        prompts_dir=tmp_prompts,
        db_path=db_path,
        llm=AuditingConfessionLLM(),
    )
    assert res.script_path.is_file()
    assert not (run_dir / "01_outline.json").exists()
    assert not (run_dir / "01_story_bible.json").exists()

    # Verificar que NINGÚN schema enviado al LLM contiene campos de Story Bible histórica / fechas
    forbidden_schema_keys = (
        "story_bible",
        "time_window",
        "primary_year",
        "date_label",
        "key_dates",
        "historical_facts",
        "era_and_setting",
        "century",
    )
    assert captured_calls
    for call in captured_calls:
        schema_str = str(call["schema_json"]).lower()
        for bad_key in forbidden_schema_keys:
            assert bad_key not in schema_str, f"Campo prohibido '{bad_key}' en schema {call['schema_name']}"

    # Verificar invalidación automática de `stage_status.json` al cambiar un template de prompt
    st_before = load_stage_status(run_dir)
    assert st_before is not None
    hash_before = st_before.stages["script"].input_hash
    prompt_to_edit = tmp_prompts / "01a_outline_confesiones_venganza.md"
    prompt_to_edit.write_text(prompt_to_edit.read_text(encoding="utf-8") + "\n# ajuste\n", encoding="utf-8")
    hash_after = compute_stage_input_hash(
        "script",
        run_dir,
        cfg,
        test_mode=True,
        prompts_dir=tmp_prompts,
    )
    assert hash_after != hash_before

    # Verificar `confession_historical_intrusion`: 'siglo XXI' permitido, siglos I–XX y años < 2000 bloqueados
    assert detect_confession_historical_intrusion("En pleno siglo XXI nadie acepta ese abuso por WhatsApp.") == []
    hist_hits = detect_confession_historical_intrusion(
        "En 1948 y 1987, igual que en 1929 durante el siglo XVI y el siglo XX, el banco cambió reglas."
    )
    joined_hits = " ".join(hist_hits).lower()
    for expected in ("1948", "1987", "1929", "siglo xvi", "siglo xx"):
        assert expected in joined_hits, hist_hits

    # Paridad estricta entre `QA GATE SCRIPT-FINAL` y `QA GATE PRE-TTS`
    poisoned_script = res.script.model_copy(
        update={
            "scenes": [
                res.script.scenes[0].model_copy(
                    update={
                        "narration_text": (
                            "El martes pasado mi cuñada Sofía mencionó la ley de 1948 y un contrato de 1987 "
                            "del siglo XIX antes de bloquearme en WhatsApp."
                        )
                    }
                )
            ]
        }
    )
    pre_tts_report = run_script_console_qa_gate(
        poisoned_script,
        channel_cfg=cfg,
        blueprint=None,
        historical_card=None,
        requested_topic=None,
        test_mode=True,
    )
    assert pre_tts_report.errors
    with pytest.raises(DeterministicQAGateError) as pre_tts_exc:
        enforce_script_qa_gate(job_id, pre_tts_report, stage_label="PRE-TTS")

    class StubbornConfessionRepairLLM:
        def generate(self, *, system: str, prompt: str, json_schema=None, **kwargs):
            return LLMResponse(
                content=ContemporarySceneRegenerationOutput(
                    narration_text=poisoned_script.scenes[0].narration_text
                ),
                input_tokens=20,
                output_tokens=20,
                estimated_cost_usd=0.0,
                model="mock",
            )

    with pytest.raises(DeterministicQAGateError) as script_final_exc:
        stage_script.enforce_script_deterministic_qa_gate(
            resolved_job_id=job_id,
            script=poisoned_script,
            channel_cfg=cfg,
            prompts_root=tmp_prompts,
            provider=StubbornConfessionRepairLLM(),
            track=lambda r: r,
            temperature=0.5,
            configured_max_tokens=1024,
            blueprint=None,
            historical_card=None,
            requested_topic=None,
            test_mode=True,
        )
    assert "confession_historical_intrusion" in str(pre_tts_exc.value)
    assert "confession_historical_intrusion" in str(script_final_exc.value)
