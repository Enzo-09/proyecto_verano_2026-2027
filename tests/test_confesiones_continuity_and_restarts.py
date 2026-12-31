"""Tests de continuidad estricta, detección de reinicios y contradicciones de día en `confesiones_venganza` (regresiones 20261230_004)."""

from __future__ import annotations

import importlib
from pathlib import Path

from src.models import (
    AudioConfig,
    ChannelConfig,
    ContemporarySceneRegenerationOutput,
    LLMConfig,
    PackagingConfig,
    Scene,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    VisualConfig,
)
from src.providers.llm import LLMProvider, LLMResponse
from src.script_guards import (
    detect_confession_beat_restart_and_weekday_contradictions,
    detect_scene_continuity_or_restart,
    run_script_console_qa_gate,
)

stage_script = importlib.import_module("src.stages.01_script")


def _confesiones_channel_cfg() -> ChannelConfig:
    return ChannelConfig(
        channel_id="confesiones_venganza_es",
        name="Confesiones de Venganza",
        channel_mode="confesiones_venganza",
        language="es",
        niche="confesiones_venganza_reddit",
        source=SourceConfig(type="original"),
        llm=LLMConfig(provider="openai", temperature=0.7),
        tts=TTSConfig(provider="edge", voice="es-CO-GonzaloNeural", speed=1.02),
        audio=AudioConfig(ambient_track=None, target_lufs=-15.0),
        visual=VisualConfig(mode="atmosphere", resolution="1920x1080", burn_subtitles=True),
        packaging=PackagingConfig(thumbnail_template="templates/thumbnails/confesiones_venganza.html", brand_colors=["#12090D"]),
    )


# ---------------------------------------------------------------------------
# 1. Detección exacta de los dos casos de 20261230_004
# ---------------------------------------------------------------------------


def test_detects_20261230_004_scene1_scene2_duplicate_dinner_and_weekday_contradiction() -> None:
    scene_1 = (
        "La cena del sábado pasado fue un caos total, y no precisamente por la comida. "
        "Mi suegra, María, hizo todo lo posible para arruinarla. Habíamos invitado a mi hermano Carlos "
        "para celebrar mi ascenso, pero ella empezó con comentarios sarcásticos sobre mis finanzas."
    )
    scene_2 = (
        "El martes pasado la cena fue un desastre total. La habíamos organizado en casa para celebrar "
        "el ascenso de Carlos y mi mamá estaba emocionada hasta que llegó ella. Mi suegra empezó a "
        "criticar cada plato delante de todos como si fuera comida de pobre."
    )

    issues = detect_scene_continuity_or_restart(
        [scene_1, scene_2],
        threshold=0.25,
        channel_mode="confesiones_venganza",
    )
    kinds = {issue.kind for issue in issues}
    assert "confession_beat_restart" in kinds
    assert "confession_weekday_contradiction" in kinds
    assert all(issue.scene_index == 2 for issue in issues)

    # También debe bloquear en `run_script_console_qa_gate` bajo `scene_continuity_or_restart`
    script = ScriptDocument(
        job_id="20261230_004_test1",
        channel_id="confesiones_venganza_es",
        title="Mi suegra arruinó mi cena familiar",
        language="es",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=1, chapter_title="La cena", narration_text=scene_1, visual_prompt="dark room", mood="tense"),
            Scene(scene_id=2, chapter_title="El martes", narration_text=scene_2, visual_prompt="dark room", mood="tense"),
        ],
    )
    report = run_script_console_qa_gate(script, channel_cfg=_confesiones_channel_cfg(), test_mode=False)
    cont_errors = [f for f in report.errors if f.category == "scene_continuity_or_restart"]
    assert len(cont_errors) >= 2
    assert any(f.scene_id == 2 and "cena" in f.message for f in cont_errors)
    assert any(f.scene_id == 2 and "sabado" in f.message and "martes" in f.message for f in cont_errors)


def test_detects_20261230_004_scene7_scene8_duplicate_contract_email_opening() -> None:
    scene_7 = (
        "Abrí el correo electrónico con un poco de fastidio, ahí estaba: el contrato de alquiler "
        "del departamento de mi suegra. Lo revisé línea por línea buscando alguna cláusula que me diera "
        "pie a actuar y luego le envié un pantallazo del contrato resaltando las condiciones de pago."
    )
    scene_8 = (
        "Al día siguiente, revisé mi correo y ahí estaba, el PDF del contrato de alquiler que María "
        "me había enviado. Me reí en voz alta y respondí con un simple recibido antes de esperar su llamada."
    )

    issues = detect_confession_beat_restart_and_weekday_contradictions([scene_7, scene_8])
    assert len(issues) == 1
    assert issues[0].kind == "confession_beat_restart"
    assert issues[0].scene_index == 2
    assert issues[0].compared_scene_index == 1
    assert "correo" in issues[0].reason and "contrato" in issues[0].reason


def test_progressive_confession_scenes_pass_without_false_positive() -> None:
    scenes = [
        (
            "La cena del sábado pasado fue un caos total porque mi suegra María empezó a humillarme "
            "frente a mi hermano Carlos por el alquiler del departamento. Guardé silencio para no arruinar "
            "la noche de mi madre, pero esa misma madrugada decidí actuar."
        ),
        (
            "Al amanecer abrí la aplicación del banco en mi teléfono y cancelé el débito automático "
            "que cubría su cuota mensual. Después le mandé un audio breve a Carlos avisándole que ya no "
            "iba a financiar los caprichos de nadie."
        ),
        (
            "El martes siguiente me escribió el propietario original del edificio para confirmar que el "
            "pago del mes figuraba pendiente. Le reenvié las capturas de WhatsApp donde María aseguraba "
            "que ella se hacía cargo de todo."
        ),
    ]
    issues = detect_scene_continuity_or_restart(
        scenes,
        threshold=0.25,
        channel_mode="confesiones_venganza",
    )
    assert issues == []


# ---------------------------------------------------------------------------
# 2. Auto-reparación dirigida sobre la escena repetida en QA GATE SCRIPT-FINAL
# ---------------------------------------------------------------------------


def test_enforce_qa_gate_auto_repairs_confession_restart_and_weekday_contradiction() -> None:
    cfg = _confesiones_channel_cfg()
    bad_script = ScriptDocument(
        job_id="20261230_004_repair",
        channel_id=cfg.channel_id,
        title="Mi suegra arruinó mi cena familiar para humillarme",
        language="es",
        target_duration_sec=180,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="La cena del sábado",
                narration_text=(
                    "La cena del sábado pasado fue un caos total, y no precisamente por la comida. "
                    "Mi suegra, María, hizo todo lo posible para arruinarla delante de mi hermano Carlos "
                    "haciendo comentarios sarcásticos sobre mi sueldo y el departamento."
                ),
                visual_prompt="dark apartment dining table night",
                mood="tense",
            ),
            Scene(
                scene_id=2,
                chapter_title="El desastre repetido",
                narration_text=(
                    "El martes pasado la cena fue un desastre total. La habíamos organizado en casa para "
                    "celebrar el ascenso y María volvió a criticar cada plato delante de todos mientras "
                    "Carlos se ponía rojo de vergüenza."
                ),
                visual_prompt="dark apartment dining table night",
                mood="tense",
            ),
            Scene(
                scene_id=3,
                chapter_title="El correo del contrato",
                narration_text=(
                    "Abrí el correo electrónico con un poco de fastidio, ahí estaba el contrato de alquiler "
                    "del departamento de María. Revisé cada cláusula sobre pagos mensuales y tomé capturas "
                    "de pantalla para consultar con un abogado amigo."
                ),
                visual_prompt="laptop email contract night",
                mood="tense",
            ),
            Scene(
                scene_id=4,
                chapter_title="Otra vez el correo",
                narration_text=(
                    "Al día siguiente, revisé mi correo y ahí estaba, el PDF del contrato de alquiler que "
                    "María me había enviado. Me reí en voz alta y le respondí con un simple recibido antes "
                    "de esperar su reacción furiosa."
                ),
                visual_prompt="laptop email contract night",
                mood="tense",
            ),
        ],
    )

    captured_prompts: list[str] = []

    class _RepairMockLLM(LLMProvider):
        def generate(self, prompt: str, system: str | None = None, json_schema=None, **kwargs):  # type: ignore[override]
            captured_prompts.append(system or "")
            if "Escena 2" in (system or ""):
                repaired = (
                    "Al día siguiente me levanté temprano todavía con el enojo a flor de piel por lo ocurrido "
                    "aquel sábado. Entré en la aplicación de mi banco, cancelé la transferencia automática "
                    "del departamento y le envié un audio a Carlos contándole mi decisión."
                )
            else:
                repaired = (
                    "Horas después de enviar esas capturas al abogado, sonó mi teléfono con cinco mensajes "
                    "seguidos de María preguntando por qué el banco había rechazado el cobro. Le respondí con "
                    "calma que a partir de ese mes cada uno pagaría su propia vivienda."
                )
            content = ContemporarySceneRegenerationOutput(
                narration_text=repaired,
                chapter_title=None,
                visual_prompt=None,
            )
            return LLMResponse(
                content=content,
                input_tokens=10,
                output_tokens=20,
                estimated_cost_usd=0.0,
                model="mock-es",
            )

    repaired_script = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id=bad_script.job_id,
        script=bad_script,
        channel_cfg=cfg,
        prompts_root=Path("prompts"),
        provider=_RepairMockLLM(),
        track=lambda resp: resp,
        temperature=0.7,
        configured_max_tokens=2048,
        test_mode=False,
    )

    assert len(captured_prompts) == 2
    # El prompt de reparación debe inyectar el cierre exacto de la escena anterior y las frases prohibidas
    assert "comentarios sarcásticos sobre mi sueldo" in captured_prompts[0]
    assert "FORBIDDEN_PHRASES" in captured_prompts[0]

    final_report = run_script_console_qa_gate(repaired_script, channel_cfg=cfg, test_mode=False)
    assert not [f for f in final_report.errors if f.category == "scene_continuity_or_restart"]


# ---------------------------------------------------------------------------
# 3. Verificación de prompts de redacción y CastBible para `confesiones`
# ---------------------------------------------------------------------------


def test_confesiones_prompts_include_exact_tail_completed_beats_and_progressive_rules() -> None:
    writer_tpl = Path("prompts/01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    assert "{{prev_scene_exact_tail}}" in writer_tpl
    assert "{{completed_beats}}" in writer_tpl
    assert "Continúa directamente después de ese punto" in writer_tpl
    assert "cambiar el día de la semana de un evento ya fijado" in writer_tpl

    cast_tpl = Path("prompts/01_cast_bible_confesiones_venganza.md").read_text(encoding="utf-8")
    assert "objetivo narrativo distinto y estrictamente progresivo" in cast_tpl
    assert "repitan la misma cena" in cast_tpl
