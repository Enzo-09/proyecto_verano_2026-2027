from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from src.models import (
    ContemporarySceneRegenerationOutput,
    Scene,
    ScriptDocument,
)
from src.providers.llm import LLMResponse
from src.script_guards import (
    detect_script_meta_commentary,
    detect_truncated_block_ending,
    detect_unbalanced_spanish_punctuation,
    normalize_spanish_paired_punctuation,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"


class _StubRepairProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: Any = None,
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
                "max_tokens": max_tokens,
            }
        )
        next_text = self._responses.pop(0)
        return LLMResponse(
            content=ContemporarySceneRegenerationOutput(narration_text=next_text),
            model="stub-model",
            input_tokens=10,
            output_tokens=10,
            estimated_cost_usd=0.0,
        )


def _make_es_script(scene_text: str, *, job_id: str = "20261231_001") -> ScriptDocument:
    return ScriptDocument(
        job_id=job_id,
        channel_id="confesiones_venganza_es",
        title="Mi cuñado intentó quedarse con mi departamento",
        language="es",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El primer aviso",
                narration_text=scene_text,
                visual_prompt="Modern apartment living room at dusk",
                mood="tense",
            )
        ],
    )


# ---------------------------------------------------------------------------
# 1. Detector contextual de `meta_commentary` (`este capítulo` / `esta escena`)
# ---------------------------------------------------------------------------


def test_meta_commentary_allows_natural_spanish_idiomatic_este_capitulo() -> None:
    natural_samples = [
        "Sabía que este capítulo de mi vida había terminado.",
        "Quería cerrar este capítulo oscuro de nuestra historia y seguir adelante.",
        "Decidí terminar este capítulo sin mirar atrás.",
        "Era momento de dejar atrás este capítulo y recuperar mi paz.",
        "Nunca olvidaré esta escena en la cocina cuando dejó las llaves sobre la mesa.",
    ]
    for text in natural_samples:
        assert detect_script_meta_commentary(text) == [], f"Falso positivo en: {text!r}"

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    doc = _make_es_script(
        "Sabía que este capítulo de mi vida había terminado. "
        'Le dije con calma: "Ya firmé la rescisión del contrato y mañana mismo cambiás las llaves." '
        "Cerré la carpeta y salí de la oficina sin girar la cabeza."
    )
    report = run_script_console_qa_gate(doc, channel_cfg=channel_cfg, test_mode=True)
    assert not any(f.category == "meta_commentary" for f in report.errors)


def test_meta_commentary_blocks_real_spanish_meta_narrative_constructions() -> None:
    meta_samples = [
        "En este capítulo veremos cómo cayó la empresa.",
        "En este capítulo, vamos a analizar cada correo que envió.",
        "En este capítulo les contaré cómo empezó la traición.",
        "Al final de este capítulo descubriremos quién robó los fondos.",
        "Como vimos en este capítulo, nadie sospechaba de ella.",
        "[En este capítulo se presenta el conflicto principal]",
        "(este capítulo abre con tensión)",
        "Esta escena introduce el conflicto legal entre los socios.",
    ]
    for text in meta_samples:
        hits = detect_script_meta_commentary(text)
        assert hits, f"Debió bloquearse como meta_commentary: {text!r}"

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    doc = _make_es_script(
        "En este capítulo veremos cómo cayó la empresa. "
        'Me miró a los ojos y dijo: "No tienes pruebas de nada."'
    )
    report = run_script_console_qa_gate(doc, channel_cfg=channel_cfg, test_mode=True)
    meta_errors = [f for f in report.errors if f.category == "meta_commentary"]
    assert len(meta_errors) == 1
    assert "META_LEAK_ERROR" in meta_errors[0].message


# ---------------------------------------------------------------------------
# 2. Normalizador suave de puntuación española `¿/?` y `¡/!` y separación de errores
# ---------------------------------------------------------------------------


def test_normalize_spanish_paired_punctuation_fixes_period_closed_question() -> None:
    raw = (
        "¿Por qué me mintió frente a todos? "
        "¿Cómo iba a saberlo. Seguí caminando. "
        "¿Cómo iba a hacer? Simplemente no lo sabía."
    )
    assert raw.count("¿") == 3 and raw.count("?") == 2

    sanitized = normalize_spanish_paired_punctuation(raw)
    assert sanitized.count("¿") == 3 and sanitized.count("?") == 3
    assert "¿Cómo iba a saberlo? Seguí caminando." in sanitized
    assert detect_unbalanced_spanish_punctuation(sanitized) is None
    assert detect_truncated_block_ending(sanitized, language="es") is None

    # También cubre puntos suspensivos, comillas de cierre, exclamaciones y abreviaturas/decimales
    assert (
        normalize_spanish_paired_punctuation("¿Por qué haría algo así... No tenía sentido.")
        == "¿Por qué haría algo así? No tenía sentido."
    )
    assert (
        normalize_spanish_paired_punctuation('Le pregunté: "¿Cómo iba a saberlo." Seguí caminando.')
        == 'Le pregunté: "¿Cómo iba a saberlo?" Seguí caminando.'
    )
    assert (
        normalize_spanish_paired_punctuation('Le pregunté: "¿Cómo iba a saberlo". Seguí caminando.')
        == 'Le pregunté: "¿Cómo iba a saberlo?" Seguí caminando.'
    )
    assert (
        normalize_spanish_paired_punctuation("¡No podía creerlo. Me quedé helado.")
        == "¡No podía creerlo! Me quedé helado."
    )
    assert (
        normalize_spanish_paired_punctuation("¿Dónde estaba el Dr. Pérez. Pagó 3.5 millones.")
        == "¿Dónde estaba el Dr. Pérez? Pagó 3.5 millones."
    )


def test_qa_gate_separates_unbalanced_punctuation_from_truncated_block_ending() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")

    # Caso A: desbalance de signos (falta '¿') pero la última oración está completa -> `unbalanced_punctuation` (WARNING, NO ERROR)
    unbal_doc = _make_es_script(
        "Cómo iba a saberlo? Seguí caminando por el pasillo. "
        'Ella murmuró: "Todo salió como esperaba." Simplemente no lo sabía.'
    )
    unbal_report = run_script_console_qa_gate(unbal_doc, channel_cfg=channel_cfg, test_mode=True)
    assert any(f.category == "unbalanced_punctuation" for f in unbal_report.warnings)
    assert not any(f.category == "unbalanced_punctuation" for f in unbal_report.errors)
    assert not any(f.category == "truncated_block_ending" for f in unbal_report.errors)

    # Caso B: truncado real al final de la escena -> `truncated_block_ending` (ERROR bloqueante)
    trunc_doc = _make_es_script(
        "Abrí la carpeta con las transferencias bancarias y caminé hacia la"
    )
    trunc_report = run_script_console_qa_gate(trunc_doc, channel_cfg=channel_cfg, test_mode=True)
    assert any(f.category == "truncated_block_ending" for f in trunc_report.errors)
    assert not any(f.category == "unbalanced_punctuation" for f in trunc_report.errors)


# ---------------------------------------------------------------------------
# 3. Auto-sanitización y auto-reparación en `enforce_script_deterministic_qa_gate`
# ---------------------------------------------------------------------------


def test_enforce_qa_gate_sanitizes_period_closed_question_without_llm_call() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    doc = _make_es_script(
        "¿Por qué me mintió frente a todos? "
        "¿Cómo iba a saberlo. Seguí caminando hasta el ascensor. "
        'Mi hermana dijo: "No te quedes callado esta vez." '
        "¿Cómo iba a hacer? Simplemente no lo sabía."
    )
    provider = _StubRepairProvider([])
    repaired = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261231_001",
        script=doc,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=provider,  # type: ignore[arg-type]
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
        test_mode=True,
    )
    assert provider.calls == []
    assert repaired.scenes[0].narration_text.count("¿") == 3
    assert repaired.scenes[0].narration_text.count("?") == 3


def test_enforce_qa_gate_autorepairs_unbalanced_punctuation_and_meta_commentary() -> None:
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")

    # 1) Missing opening '¿' -> auto-sanitized deterministically before QA with 0 LLM calls
    unbal_doc = _make_es_script(
        "Cómo iba a saberlo? Seguí caminando por el pasillo. "
        'Ella murmuró: "Ya firmé todo." Simplemente no lo sabía.'
    )
    provider_punct = _StubRepairProvider([])
    repaired_punct = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261231_001",
        script=unbal_doc,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=provider_punct,  # type: ignore[arg-type]
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
        test_mode=True,
    )
    assert provider_punct.calls == []
    assert repaired_punct.scenes[0].narration_text.startswith("¿Cómo iba a saberlo?")
    assert repaired_punct.scenes[0].narration_text.count("¿") == 1
    assert repaired_punct.scenes[0].narration_text.count("?") == 1

    # 2) Real meta_commentary -> routed to LLM scene auto-repair (up to 2 attempts)
    meta_doc = _make_es_script(
        "En este capítulo veremos cómo cayó la empresa familiar. "
        'Mi socio sonrió y dijo: "Nadie va a revisar esas facturas."'
    )
    meta_fixed = (
        "Aquella tarde entendí que la empresa familiar estaba al borde del abismo. "
        'Mi socio sonrió y dijo: "Nadie va a revisar esas facturas."'
    )
    provider_meta = _StubRepairProvider([meta_fixed])
    repaired_meta = stage_script.enforce_script_deterministic_qa_gate(
        resolved_job_id="20261231_001",
        script=meta_doc,
        channel_cfg=channel_cfg,
        prompts_root=PROMPTS_DIR,
        provider=provider_meta,  # type: ignore[arg-type]
        track=lambda r: r,
        temperature=0.7,
        configured_max_tokens=1200,
        test_mode=True,
    )
    assert len(provider_meta.calls) == 1
    assert "META_LEAK_ERROR" in provider_meta.calls[0]["system"]
    assert repaired_meta.scenes[0].narration_text == meta_fixed


def test_bidirectional_spanish_punctuation_sanitizer_and_non_blocking_residual() -> None:
    from src.script_guards import enforce_script_qa_gate

    # Test 1 solicitado: "En serio? No lo podía creer." -> "¿En serio? No lo podía creer." (¿=1, ?=1)
    fixed = normalize_spanish_paired_punctuation("En serio? No lo podía creer.")
    assert fixed == "¿En serio? No lo podía creer."
    assert fixed.count("¿") == 1 and fixed.count("?") == 1

    # También cubre signos repetidos (??, !!), comillas, coma, dos puntos y raya
    assert normalize_spanish_paired_punctuation("Dije que no. Qué esperabas??") == "Dije que no. ¿Qué esperabas?"
    assert (
        normalize_spanish_paired_punctuation('Ella gritó: "No puede ser!!" y salió.')
        == 'Ella gritó: "¡No puede ser!" y salió.'
    )
    assert (
        normalize_spanish_paired_punctuation("Pero, cómo iba a saberlo? Seguí caminando.")
        == "Pero, ¿cómo iba a saberlo? Seguí caminando."
    )
    assert normalize_spanish_paired_punctuation("—En serio? —preguntó.") == "—¿En serio? —preguntó."

    # Un conteo residual de ¿/? NO bloquea el QA gate (solo WARNING)
    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    residual_doc = _make_es_script(
        "¿Por qué lo hizo? Nadie respondió, ¿sabías? Simplemente guardé silencio."
        .replace("¿sabías?", "sabías?")
    )
    qa_report = run_script_console_qa_gate(residual_doc, channel_cfg=channel_cfg, test_mode=True)
    assert not any(f.category == "unbalanced_punctuation" for f in qa_report.errors)
    assert any(f.category == "unbalanced_punctuation" for f in qa_report.warnings)
    enforce_script_qa_gate("20261231_001", qa_report, stage_label="SCRIPT-FINAL")


def test_confession_temporal_contradiction_ignores_dialogue_quotes_and_retrospective_refs() -> None:
    from src.script_guards import detect_confession_temporal_contradictions, enforce_script_qa_gate

    channel_cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")

    # Test 2 solicitado: Escena 3 con "Días después..." y Escena 4 con diálogo "¿Te acordás de la semana pasada?"
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="El brindis",
            narration_text='El sábado pasado levantó su copa frente a todos y dijo: "Hoy empieza mi nueva etapa."',
            visual_prompt="Dinner party",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            chapter_title="El archivo",
            narration_text='Al día siguiente reuní las escrituras originales y le comenté a mi abogado: "Todo está firmado."',
            visual_prompt="Office desk",
            mood="calm",
        ),
        Scene(
            scene_id=3,
            chapter_title="La notificación",
            narration_text='Días después llegó la carta certificada al estudio. Mi socio murmuró: "No esperaba esta jugada."',
            visual_prompt="Envelope on desk",
            mood="tense",
        ),
        Scene(
            scene_id=4,
            chapter_title="La reunión final",
            narration_text=(
                'Ella entró furiosa a la sala y me gritó: "¿Te acordás de la semana pasada cuando te reíste de mí?" '
                "Yo respiré hondo pensando en todo lo de la semana pasada que había quedado registrado en el acta. "
                'Le respondí con calma: "Los papeles hablan por sí solos."'
            ),
            visual_prompt="Meeting room",
            mood="dramatic",
        ),
    ]

    assert detect_confession_temporal_contradictions([s.narration_text for s in scenes]) == []

    doc = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa intentó quedarse con mi departamento",
        language="es",
        target_duration_sec=40,
        scenes=scenes,
    )
    qa_report = run_script_console_qa_gate(doc, channel_cfg=channel_cfg, test_mode=True)
    assert not any(f.category == "confession_temporal_contradiction" for f in qa_report.errors), qa_report.errors
    enforce_script_qa_gate("20261231_001", qa_report, stage_label="SCRIPT-FINAL")
